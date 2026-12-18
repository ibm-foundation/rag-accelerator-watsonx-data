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

from abc import ABC, abstractmethod
from typing import Any, NamedTuple


class ChunkRecord(NamedTuple):
    """One chunk ready to be stored: UUID id, parent document id, text, metadata and its vector.

    metadata holds title, page_number, chunk_seq and document_url.
    """

    id: str
    document_id: str
    text: str
    metadata: dict[str, Any]
    vector: list[float] | None = None


class DocumentRecord(NamedTuple):
    """One document of the document index.

    created_at and modified_at are ISO 8601 UTC strings. metadata holds source_id, source_system, doc_version,
    filepath (including the file name), title and markdownfilepath.
    """

    document_id: str
    chunk_count: int
    created_at: str
    modified_at: str
    status: str
    metadata: dict[str, Any]


class ExistingDocument(NamedTuple):
    """Result of looking up an existing document in the document index."""

    document_id: str
    created_at: str


def unique_records(records: list[ChunkRecord]) -> list[ChunkRecord]:
    """Records without repeated ids (first one wins), in input order."""
    seen: set[str] = set()
    unique: list[ChunkRecord] = []
    for record in records:
        if record.id in seen:
            continue
        seen.add(record.id)
        unique.append(record)
    return unique


class VectorStore(ABC):
    """What the ingestion job needs from a vector database; every method raises on failure."""

    @abstractmethod
    def ensure_index(self) -> None:
        """Create the index when missing, otherwise check that it can take what the job writes."""

    @abstractmethod
    def add(self, records: list[ChunkRecord]) -> None: ...

    @abstractmethod
    def delete_ids(self, ids: list[str]) -> None: ...

    @abstractmethod
    def delete_by_document(self, document_id: str) -> None: ...

    @abstractmethod
    def count(self) -> int:
        """Number of rows (chunks) in the index."""


def unique_documents(records: list[DocumentRecord]) -> list[DocumentRecord]:
    """Records without repeated document ids (last one wins), in order of first appearance."""
    latest = {record.document_id: record for record in records}
    return list(latest.values())


class DocumentIndex(ABC):
    """One record per ingested document, next to the chunk index; every method raises on failure."""

    @abstractmethod
    def ensure_index(self) -> None:
        """Create the index when missing, otherwise check that it can take what the job writes."""

    @abstractmethod
    def upsert(self, records: list[DocumentRecord]) -> None:
        """Insert the records, replacing any record with the same document id."""

    @abstractmethod
    def lookup(self, filepath: str) -> ExistingDocument | None:
        """Find an existing document by filepath; when several match, returns the one with the oldest created_at."""

    @abstractmethod
    def count(self) -> int:
        """Number of documents in the index."""
