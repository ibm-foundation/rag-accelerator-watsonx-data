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

"""Document index records: one record per document of a partition, written in batches when the documents finish.

Executor side only. The pipeline result of a document carries a "document" detail (metadata and chunk ids of what was
written to the chunk index); recorded_partition pops it before the result goes to the progress records.
"""

import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from rag_accelerator.spark.common.config import IngestionConfig
from rag_accelerator.spark.common.retry import retry
from rag_accelerator.spark.utils.ids import generate_document_id, source_id_of
from rag_accelerator.spark.utils.stores.base import DocumentIndex, DocumentRecord

from .chunking import document_location, document_metadata


def build_document_record(
    cfg: IngestionConfig, result: dict[str, Any], detail: dict[str, Any] | None
) -> DocumentRecord:
    """Record of one finished document, with a fresh document_id when the chunks carry none.

    filepath and markdownfilepath are full S3 URLs. markdownfilepath is the markdown cache object that was written
    or read for the document; it is empty when the document failed before that.
    """
    key = result["source"]
    completed = result.get("status") == "ok"
    base = (
        detail["meta"]
        if detail
        else document_metadata(key, None, generate_document_id())
    )
    document_id = base["document_id"]
    chunk_count = len(detail["chunk_ids"]) if detail and completed else 0
    filepath = document_location(cfg.input_s3, key)
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    created_at = (detail.get("created_at") if detail else None) or now
    return DocumentRecord(
        document_id=document_id,
        chunk_count=chunk_count,
        created_at=created_at,
        modified_at=now,
        status="completed" if completed else "failed",
        metadata={
            "source_id": source_id_of(document_id),
            "source_system": "",
            "doc_version": result.get("etag"),
            "filepath": filepath,
            "title": base["title"],
            "markdownfilepath": detail.get("markdownfilepath", "") if detail else "",
        },
    )


class DocumentRecorder:
    """Buffers document records and upserts them as one batch.

    A batch goes out when it holds flush_docs records or flush_s seconds passed since the last write (checked on
    add), and on close(). Writes are retried; a batch that still fails is counted in .errors and never stops the run.
    The index is built on the first write, so a store that cannot be reached counts as write errors.
    """

    def __init__(
        self,
        index_factory: Callable[[], DocumentIndex],
        *,
        flush_docs: int = 25,
        flush_s: float = 60.0,
        tries: int = 3,
        pause_s: float = 2.0,
        clock: Callable[[], float] = time.time,
    ):
        self.index_factory = index_factory
        self.index: DocumentIndex | None = None
        self.flush_docs = max(1, flush_docs)
        self.flush_s = flush_s
        self.tries = tries
        self.pause_s = pause_s
        self.clock = clock
        self.buf: list[DocumentRecord] = []
        self.errors = 0
        self.written = 0
        self.last_flush = clock()

    def add(self, record: DocumentRecord) -> None:
        self.buf.append(record)
        if (
            len(self.buf) >= self.flush_docs
            or self.clock() - self.last_flush >= self.flush_s
        ):
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        batch, self.buf = self.buf, []
        try:
            if self.index is None:
                self.index = self.index_factory()
            index = self.index
            retry(lambda: index.upsert(batch), self.tries, self.pause_s)
            self.written += len(batch)
        except Exception:
            self.errors += len(batch)
        self.last_flush = self.clock()

    def close(self) -> None:
        self.flush()
