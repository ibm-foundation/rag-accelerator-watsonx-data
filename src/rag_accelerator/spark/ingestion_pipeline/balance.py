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

"""Size-balanced work groups: pack (key, size, ...) items into groups of about equal total size.

Spark's default split of a sorted key list gives every task the same number of files, so one task with a few large
PDFs finishes long after the others. Here each group gets about the same number of bytes, and inside a group the
largest files come first so the tail of the job is made of small files.
"""

import heapq
from collections.abc import Iterable, Iterator
from typing import Any


def balance_by_size(items: Iterable[tuple], n: int) -> list[list[tuple]]:
    """At most n non-empty groups, longest-processing-time-first packing.

    Items whose size is None weigh as much as the average known size.
    """
    items = list(items)
    if not items:
        return []
    n = max(1, min(n, len(items)))
    known = [it[1] for it in items if it[1]]
    default = (sum(known) / len(known)) if known else 1

    def weight(it: tuple) -> float:
        return it[1] if it[1] else default

    order = sorted(range(len(items)), key=lambda i: (-weight(items[i]), i))
    heap = [(0.0, g) for g in range(n)]
    heapq.heapify(heap)
    groups: list[list[tuple]] = [[] for _ in range(n)]
    for i in order:
        total, g = heapq.heappop(heap)
        groups[g].append(items[i])
        heapq.heappush(heap, (total + weight(items[i]), g))
    return [g for g in groups if g]


def flatten_items(rows: Iterable[Any]) -> Iterator[tuple]:
    """Items (key, size, etag) from the elements of a Spark partition.

    Elements are items, plain keys, or groups of items (what balance_by_size returns). Short items are padded
    with None.
    """
    for r in rows:
        if isinstance(r, str):
            yield (r, None, None)
        elif r and isinstance(r[0], str):
            yield tuple(r) + (None,) * (3 - len(r))
        else:
            yield from flatten_items(r)
