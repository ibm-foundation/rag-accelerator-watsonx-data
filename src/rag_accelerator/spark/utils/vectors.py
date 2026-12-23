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

import json
from typing import Any


def extract_vector(v: Any) -> list[float] | dict[str, float] | None:
    """Extract an embedding vector from various raw storage formats."""
    if v is None:
        return None

    if isinstance(v, (int, float)):
        return None

    if isinstance(v, str):
        try:
            v = json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return None

    if isinstance(v, dict):
        if all(isinstance(val, (int, float)) for val in v.values()):
            return {k: float(val) for k, val in v.items() if isinstance(k, str)}
        for key in ("vector", "embedding", "values", "data"):
            if key in v:
                candidate = v[key]
                inner: list[Any] = (
                    list(candidate) if not isinstance(candidate, list) else candidate
                )
                if inner and all(isinstance(x, (int, float)) for x in inner):
                    return [float(x) for x in inner]
        return None

    if isinstance(v, (list, tuple)):
        vec: list[Any] = list(v)
        if vec and all(isinstance(x, (int, float)) for x in vec):
            return [float(x) for x in vec]
        return None

    try:
        coerced: list[Any] = list(v)
        if coerced and all(isinstance(x, (int, float)) for x in coerced):
            return [float(x) for x in coerced]
    except (TypeError, ValueError):
        pass

    return None
