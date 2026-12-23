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

from typing import Any

from elasticsearch.helpers import streaming_bulk

from .base import DocumentIndex, DocumentRecord, ExistingDocument, unique_documents

OLD_LAYOUT_FIELDS = ("source_id", "chunk_ids", "ingestion_timestamp")
REQUIRED_FIELDS = {
    "document_id",
    "chunk_count",
    "created_at",
    "modified_at",
    "status",
    "metadata",
}


class ElasticsearchDocumentIndex(DocumentIndex):
    """Elasticsearch index with the mapping of the target document index: _id is the document id, _source the record."""

    def __init__(
        self,
        client: Any,
        index: str,
        number_of_shards: int = 1,
        number_of_replicas: int = 0,
    ):
        self.client = client
        self.index = index
        self.number_of_shards = number_of_shards
        self.number_of_replicas = number_of_replicas

    def mappings(self) -> dict[str, Any]:
        return {
            "properties": {
                "document_id": {"type": "keyword"},
                "chunk_count": {"type": "integer"},
                "created_at": {"type": "date"},
                "modified_at": {"type": "date"},
                "status": {"type": "keyword"},
                "metadata": {
                    "properties": {
                        "source_id": {"type": "keyword"},
                        "source_system": {"type": "keyword"},
                        "doc_version": {"type": "keyword"},
                        "filepath": {"type": "keyword"},
                        "title": {"type": "text"},
                        "markdownfilepath": {"type": "keyword"},
                    }
                },
            }
        }

    def verify(self, mapping: dict[str, Any]) -> None:
        """Fail fast when the index has the old layout or is missing required fields."""
        properties = mapping[next(iter(mapping))]["mappings"].get("properties", {})
        old = [name for name in OLD_LAYOUT_FIELDS if name in properties]
        if old:
            raise ValueError(
                f"index '{self.index}' has an old layout (contains {old}); "
                f"use a new index name"
            )
        missing = sorted(REQUIRED_FIELDS - properties.keys())
        if missing:
            raise ValueError(
                f"index '{self.index}' is missing required fields {missing}"
            )

    def ensure_index(self) -> None:
        if not self.client.indices.exists(index=self.index):
            self.client.options(ignore_status=400).indices.create(
                index=self.index,
                mappings=self.mappings(),
                settings={
                    "number_of_shards": self.number_of_shards,
                    "number_of_replicas": self.number_of_replicas,
                },
            )
        self.verify(self.client.indices.get_mapping(index=self.index))

    def lookup(self, filepath: str) -> ExistingDocument | None:
        response = self.client.search(
            index=self.index,
            query={"bool": {"filter": [{"term": {"metadata.filepath": filepath}}]}},
            sort=[{"created_at": {"order": "asc"}}],
            size=1,
            _source=["document_id", "created_at"],
        )
        hits = response.get("hits", {}).get("hits", [])
        if not hits:
            return None
        source = hits[0]["_source"]
        return ExistingDocument(
            document_id=source["document_id"],
            created_at=source["created_at"],
        )

    def upsert(self, records: list[DocumentRecord]) -> None:
        actions = [
            {"_index": self.index, "_id": r.document_id, "_source": r._asdict()}
            for r in unique_documents(records)
        ]
        if not actions:
            return
        errors = [
            info
            for _, info in streaming_bulk(
                self.client, actions, raise_on_error=False, yield_ok=False
            )
        ]
        if errors:
            raise RuntimeError(
                f"{len(errors)} of {len(actions)} documents were not indexed, first: {errors[0]}"
            )

    def count(self) -> int:
        self.client.indices.refresh(index=self.index)
        return int(self.client.count(index=self.index)["count"])
