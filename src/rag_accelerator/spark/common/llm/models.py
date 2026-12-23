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

import re
from typing import Any, Protocol

from pydantic import BaseModel, Field, model_validator

DEFAULT_PROVIDER = "bedrock"
WATSONX_PROVIDER = "watsonx_ai"
BEDROCK_DEFAULT_MODEL = "openai.gpt-oss-120b-1:0"


class LLMProtocol(Protocol):
    """Chat interface the labeler calls"""

    async def chat(self, messages: list[dict[str, str]]) -> dict[str, Any]: ...


class LLMOutput(BaseModel):
    """Structured representation of an LLM generation with separated reasoning and answer."""

    answer: str = Field(description="The actual clean answer text")
    reasoning: str | None = Field(
        default=None, description="Model reasoning/thinking process trace"
    )
    raw_content: str = Field(
        default="", description="Original raw response from provider"
    )

    @classmethod
    def from_raw(cls, raw: str | None) -> "LLMOutput":
        if not raw:
            return cls(answer="", reasoning=None, raw_content="")

        raw_str = str(raw)
        pattern = r"<(reasoning|thought|think)>([\s\S]*?)</\1>"
        match = re.search(pattern, raw_str, flags=re.IGNORECASE)

        if match:
            reasoning_text = match.group(2).strip()
            answer_text = re.sub(pattern, "", raw_str, flags=re.IGNORECASE).strip()
            return cls(
                answer=answer_text,
                reasoning=reasoning_text if reasoning_text else None,
                raw_content=raw_str,
            )

        unclosed_match = re.search(
            r"<(reasoning|thought|think)>([\s\S]*)$", raw_str, flags=re.IGNORECASE
        )
        if unclosed_match:
            reasoning_text = unclosed_match.group(2).strip()
            answer_text = re.sub(
                r"<(reasoning|thought|think)>[\s\S]*$", "", raw_str, flags=re.IGNORECASE
            ).strip()
            return cls(
                answer=answer_text,
                reasoning=reasoning_text if reasoning_text else None,
                raw_content=raw_str,
            )

        return cls(answer=raw_str.strip(), reasoning=None, raw_content=raw_str)


class LLMSettings(BaseModel):
    """Chat model used to label the tree.

    The aws_* fields and region belong to Bedrock, the default provider. The watsonx_* fields belong to
    provider watsonx_ai, which has no default model: model_id must name one.
    """

    provider: str = DEFAULT_PROVIDER
    model_id: str = BEDROCK_DEFAULT_MODEL
    max_tokens: int = Field(512, ge=1)
    temperature: float = Field(0.0, ge=0.0)
    timeout_s: float = Field(120.0, gt=0)
    tries: int = Field(3, ge=1)
    retry_pause_s: float = Field(2.0, ge=0)
    region: str = "us-east-1"
    aws_access_key_id: str = Field("", repr=False)
    aws_secret_access_key: str = Field("", repr=False)
    aws_session_token: str = Field("", repr=False)
    watsonx_url: str = ""
    watsonx_api_key: str = Field("", repr=False)
    watsonx_project_id: str = ""
    watsonx_space_id: str = ""

    @model_validator(mode="after")
    def check_credentials(self) -> "LLMSettings":
        if bool(self.aws_access_key_id) != bool(self.aws_secret_access_key):
            raise ValueError("aws_access_key_id and aws_secret_access_key go together")
        if self.provider == WATSONX_PROVIDER:
            if self.model_id == BEDROCK_DEFAULT_MODEL:
                raise ValueError(
                    f"provider {WATSONX_PROVIDER} needs a watsonx.ai model id (LLM_MODEL_ID), "
                    "the default is a Bedrock model"
                )
            missing = [
                name
                for name, value in (
                    ("watsonx_url", self.watsonx_url),
                    ("watsonx_api_key", self.watsonx_api_key),
                )
                if not value
            ]
            if not (self.watsonx_project_id or self.watsonx_space_id):
                missing.append("watsonx_project_id or watsonx_space_id")
            if missing:
                raise ValueError(
                    f"provider {WATSONX_PROVIDER} needs " + ", ".join(missing)
                )
        return self
