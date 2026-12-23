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

import sys
import time
from collections.abc import Callable
from typing import Any

import requests

from .settings import ClusterSettings

TERMINAL_STATES = ("finished", "failed", "stopped")
TOKEN_TTL_S = 20 * 60


class CpdClient:
    """Cloud Pak for Data authorization and the watsonx.data Spark applications REST API."""

    def __init__(self, settings: ClusterSettings, session: Any = None):
        self.settings = settings
        self.session = session or requests.Session()
        self._token = ""
        self._token_at = 0.0
        if not settings.verify:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    def token(self) -> str:
        """Bearer token, renewed when older than TOKEN_TTL_S."""
        if self._token and time.time() - self._token_at < TOKEN_TTL_S:
            return self._token
        s = self.settings
        body = {"username": s.cpd_user}
        if s.cpd_api_key:
            body["api_key"] = s.cpd_api_key
        else:
            body["password"] = s.cpd_password or ""
        response = self.session.post(
            f"{s.cpd_url.rstrip('/')}/icp4d-api/v1/authorize",
            json=body,
            verify=s.verify,
            timeout=30,
        )
        if response.status_code >= 400:
            text = getattr(response, "text", "")
            if text:
                print(
                    f"CPD Authorization Error ({response.status_code}): {text}",
                    file=sys.stderr,
                )
        response.raise_for_status()
        self._token = response.json()["token"]
        self._token_at = time.time()
        return self._token

    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token()}",
            "LhInstanceId": self.settings.instance_id,
        }

    def submit(self, payload: dict[str, Any]) -> str:
        response = self.session.post(
            self.settings.app_endpoint,
            headers=self.headers(),
            json=payload,
            verify=self.settings.verify,
            timeout=60,
        )
        if response.status_code >= 400:
            text = getattr(response, "text", "")
            if text:
                print(
                    f"CPD Error Response ({response.status_code}): {text}",
                    file=sys.stderr,
                )
        response.raise_for_status()
        return response.json()["id"]

    def details(self, app_id: str) -> dict[str, Any]:
        response = self.session.get(
            f"{self.settings.app_endpoint}/{app_id}",
            headers=self.headers(),
            verify=self.settings.verify,
            timeout=30,
        )
        if response.status_code >= 400:
            text = getattr(response, "text", "")
            if text:
                print(
                    f"CPD Error Response ({response.status_code}): {text}",
                    file=sys.stderr,
                )
        response.raise_for_status()
        return response.json()

    def cancel(self, app_id: str) -> int:
        """HTTP status of the stop request; 200, 202 and 204 mean the application is being stopped."""
        response = self.session.delete(
            f"{self.settings.app_endpoint}/{app_id}",
            headers=self.headers(),
            verify=self.settings.verify,
            timeout=30,
        )
        return response.status_code

    def wait(
        self,
        app_id: str,
        poll_s: float = 5.0,
        timeout_s: float | None = None,
        on_state: Callable[[str, float], None] | None = None,
        on_poll: Callable[[str, float], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Poll until the application reaches a terminal state and return its details.

        Connection errors and non-200 answers are skipped, so a flaky route does not lose a long run.
        on_state runs when the state changes; on_poll runs after every answer that has a state and is best effort:
        an exception inside it is ignored. Raises TimeoutError when timeout_s passes first.
        """
        start = time.time()
        last = None
        while True:
            try:
                details = self.details(app_id)
            except requests.RequestException:
                details = {}
            state = str(details.get("state", "")).lower()
            if state and state != last:
                if on_state:
                    on_state(state, time.time() - start)
                last = state
            if state and on_poll:
                try:
                    on_poll(state, time.time() - start)
                except Exception:
                    pass
            if state in TERMINAL_STATES:
                return details
            if timeout_s is not None and time.time() - start > timeout_s:
                raise TimeoutError(
                    f"application {app_id} still '{last}' after {timeout_s:.0f}s"
                )
            sleep(poll_s)
