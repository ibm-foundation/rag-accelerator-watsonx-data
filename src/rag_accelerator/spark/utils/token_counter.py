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

from functools import cache

ENCODING = "cl100k_base"


@cache
def _encoding():
    import tiktoken

    return tiktoken.get_encoding(ENCODING)


class TokenCounter:
    """Token length with tiktoken's cl100k_base, the encoding core's splitter ends up with for the e5 models.

    tiktoken downloads the encoding file on first use. When that fails (no internet on the executor and no
    TIKTOKEN_CACHE_DIR), counting falls back to len(text) // 4 and `approximate` becomes True.
    """

    def __init__(self) -> None:
        self.approximate = False

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if not self.approximate:
            try:
                return len(_encoding().encode(text, disallowed_special=()))
            except Exception:
                self.approximate = True
        return len(text) // 4
