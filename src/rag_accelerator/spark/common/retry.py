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

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def retry(
    fn: Callable[[], T],
    tries: int = 3,
    pause: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn(); on an exception wait pause * attempt seconds and try again, at most tries calls in all.

    Milvus answers bursts of writes now and then with PERMISSION_DENIED (AMS 401); a short wait usually clears it.
    """
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception:
            if attempt == tries:
                raise
            sleep(pause * attempt)
    raise ValueError("tries must be at least 1")
