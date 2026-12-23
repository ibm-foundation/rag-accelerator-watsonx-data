# © Copyright IBM Corporation 2026.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

from rag_accelerator.spark.common.retry import retry

from .models import WATSONX_PROVIDER, LLMSettings

BEDROCK_CONNECT_TIMEOUT_S = 10
WATSONX_CONNECT_TIMEOUT_S = 10
WATSONX_API_VERSION = "2024-01-29"
IBM_CLOUD_IAM_URL = "https://iam.cloud.ibm.com/identity/token"
TOKEN_REFRESH_MARGIN_S = 60
ERROR_BODY_CHARS = 300


class ChatClient:
    """LLMProtocol over a model service. Subclasses implement complete()."""

    def __init__(self, settings: LLMSettings):
        self.settings = settings

    def complete(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError

    async def chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        s = self.settings
        text = await asyncio.to_thread(
            retry, lambda: self.complete(messages), s.tries, s.retry_pause_s
        )
        return {"choices": [{"message": {"content": text}}]}


class BedrockChat(ChatClient):
    """Amazon Bedrock through the model-agnostic Converse API.

    Credentials come from the settings when given, else from boto3's default chain (environment, instance or pod
    role). boto3 comes from the libs bundle, so it is imported when the client is first used, after prepare_libs.
    """

    def __init__(self, settings: LLMSettings, client: Any = None):
        super().__init__(settings)
        self._client = client
        self._lock = threading.Lock()

    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import boto3
                from botocore.config import Config

                s = self.settings
                credentials: dict[str, str] = {}
                if s.aws_access_key_id:
                    credentials = {
                        "aws_access_key_id": s.aws_access_key_id,
                        "aws_secret_access_key": s.aws_secret_access_key,
                    }
                    if s.aws_session_token:
                        credentials["aws_session_token"] = s.aws_session_token
                self._client = boto3.client(
                    "bedrock-runtime",
                    region_name=s.region,
                    # retries are made by chat(), so botocore makes a single attempt
                    config=Config(
                        read_timeout=s.timeout_s,
                        connect_timeout=BEDROCK_CONNECT_TIMEOUT_S,
                        retries={"max_attempts": 1},
                    ),
                    **credentials,
                )
            return self._client

    @staticmethod
    def converse_messages(
        messages: list[dict[str, str]],
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        """System texts and the user/assistant turns in the Converse layout."""
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        turns = [
            {"role": m["role"], "content": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        return system, turns

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Text blocks of the reply joined; reasoning blocks are left out."""
        s = self.settings
        system, turns = self.converse_messages(messages)
        request: dict[str, Any] = {
            "modelId": s.model_id,
            "messages": turns,
            "inferenceConfig": {
                "maxTokens": s.max_tokens,
                "temperature": s.temperature,
            },
        }
        if system:
            request["system"] = system
        reply = self.client().converse(**request)
        blocks = reply.get("output", {}).get("message", {}).get("content") or []
        return "".join(b["text"] for b in blocks if "text" in b)


class WatsonxChat(ChatClient):
    """IBM watsonx.ai through the chat REST API (POST {url}/ml/v1/text/chat).

    The API key is exchanged for an IBM Cloud IAM bearer token, which is reused until shortly before it expires.
    Requests run in the project, or else the space, named in the settings.
    """

    def __init__(self, settings: LLMSettings, session: Any = None):
        super().__init__(settings)
        self._session = session
        self._lock = threading.Lock()
        self._token = ""
        self._expires_at = 0.0

    def http(self) -> Any:
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    @staticmethod
    def check(reply: Any, what: str) -> None:
        if not reply.ok:
            raise RuntimeError(
                f"watsonx.ai {what} failed with HTTP {reply.status_code}: {reply.text[:ERROR_BODY_CHARS]}"
            )

    def token(self) -> str:
        with self._lock:
            if time.time() >= self._expires_at - TOKEN_REFRESH_MARGIN_S:
                reply = self.http().post(
                    IBM_CLOUD_IAM_URL,
                    data={
                        "apikey": self.settings.watsonx_api_key,
                        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                    },
                    headers={"Accept": "application/json"},
                    timeout=(WATSONX_CONNECT_TIMEOUT_S, self.settings.timeout_s),
                )
                self.check(reply, "token request")
                body = reply.json()
                self._token = body["access_token"]
                self._expires_at = time.time() + float(body.get("expires_in", 3600))
            return self._token

    def request(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        s = self.settings
        body: dict[str, Any] = {
            "model_id": s.model_id,
            "messages": messages,
            "max_tokens": s.max_tokens,
            "temperature": s.temperature,
        }
        if s.watsonx_project_id:
            body["project_id"] = s.watsonx_project_id
        else:
            body["space_id"] = s.watsonx_space_id
        return body

    def complete(self, messages: list[dict[str, str]]) -> str:
        s = self.settings
        reply = self.http().post(
            f"{s.watsonx_url.rstrip('/')}/ml/v1/text/chat",
            params={"version": WATSONX_API_VERSION},
            json=self.request(messages),
            headers={"Authorization": f"Bearer {self.token()}"},
            timeout=(WATSONX_CONNECT_TIMEOUT_S, s.timeout_s),
        )
        self.check(reply, "chat request")
        choices = reply.json().get("choices") or [{}]
        return choices[0].get("message", {}).get("content") or ""


PROVIDERS: dict[str, Callable[[LLMSettings], ChatClient]] = {
    "bedrock": BedrockChat,
    WATSONX_PROVIDER: WatsonxChat,
}


def create_llm(settings: LLMSettings) -> ChatClient:
    """The chat client of settings.provider. To support another provider, add a ChatClient subclass to PROVIDERS."""
    try:
        factory = PROVIDERS[settings.provider]
    except KeyError:
        raise ValueError(
            f"unknown LLM provider '{settings.provider}'; supported: {', '.join(sorted(PROVIDERS))}"
        ) from None
    return factory(settings)
