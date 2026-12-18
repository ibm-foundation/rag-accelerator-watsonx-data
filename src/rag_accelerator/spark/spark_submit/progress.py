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
from typing import Any

BATCH_DOCS = re.compile(r"-n(\d+)\.jsonl$")


def count_recorded(s3: Any, bucket: str, prefix: str) -> int:
    """Documents recorded under one run's progress prefix, read from the batch key names (-n<docs>.jsonl).

    No object is downloaded. A retried partition attempt writes its own batches, so a retry can count a document twice.
    """
    return sum(
        int(match.group(1))
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix
        )
        for obj in page.get("Contents", [])
        if (match := BATCH_DOCS.search(obj["Key"]))
    )
