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

"""Reading a corpus on the Spark executors for any analytics job: count the rows and read one slice of the store, with
the vectors ingestion stored. It also holds CorpusChunk, the entry every job clusters or judges, and the value helpers
that read a scanned row.
"""

import math
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from rag_accelerator.spark.common.bootstrap import preload_libstdcxx, prepare_libs

from .config import AnalyticsJobConfig

DOCUMENT_SAMPLE_SEED = 0


@dataclass
class CorpusChunk:
    """A corpus entry with its text and raw embedding (a chunk, or a whole document in document mode)."""

    chunk_id: str
    doc_id: str
    text: str
    embedding: list[float] | dict[str, float] | None = field(default=None)
    source: str | None = field(default=None)
    source_id: str | None = field(default=None)


def clean_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def chunk_order(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.inf
    return math.inf if math.isnan(number) else number


def sample_items(items: list[Any], sample_rate: float) -> list[Any]:
    if sample_rate >= 1.0 or not items:
        return items
    k = round(len(items) * sample_rate)
    if sample_rate > 0:
        k = max(1, k)
    chosen = random.Random(DOCUMENT_SAMPLE_SEED).sample(range(len(items)), k)
    return [items[i] for i in sorted(chosen)]


# --- distributed scan and load ------------------------------------------------------------------


RowReader = Callable[[AnalyticsJobConfig, int], Iterable[dict[str, Any]]]


def read_slice(cfg: AnalyticsJobConfig, slice_id: int) -> Iterator[dict[str, Any]]:
    if cfg.store == "milvus":
        from rag_accelerator.spark.utils.stores.milvus_reader import milvus_rows

        assert cfg.milvus is not None
        return milvus_rows(
            cfg.milvus,
            cfg.index_name,
            cfg.fields,
            slice_id,
            cfg.slices,
        )
    from rag_accelerator.spark.utils.stores.elasticsearch_reader import (
        elasticsearch_rows,
    )

    assert cfg.elasticsearch is not None
    return elasticsearch_rows(
        cfg.elasticsearch, cfg.index_name, cfg.fields, slice_id, cfg.slices
    )


def count_rows(cfg: AnalyticsJobConfig) -> int:
    if cfg.store == "milvus":
        from rag_accelerator.spark.utils.stores.milvus_reader import milvus_count

        assert cfg.milvus is not None
        return milvus_count(cfg.milvus, cfg.index_name)
    from rag_accelerator.spark.utils.stores.elasticsearch_reader import (
        elasticsearch_count,
    )

    assert cfg.elasticsearch is not None
    return elasticsearch_count(cfg.elasticsearch, cfg.index_name)


def prepare_executor(cfg: AnalyticsJobConfig) -> None:
    preload_libstdcxx()
    prepare_libs(cfg.app_s3, cfg.bundles, "cpu")
