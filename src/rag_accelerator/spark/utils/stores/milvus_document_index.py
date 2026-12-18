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

from pymilvus import CollectionSchema, DataType, FieldSchema

from .base import DocumentIndex, DocumentRecord, ExistingDocument, unique_documents

OLD_LAYOUT_FIELDS = (
    "source_id",
    "chunk_ids",
    "chunk_ids_json",
    "ingestion_timestamp",
    "source",
    "metadata_json",
)
REQUIRED_FIELDS = {
    "document_id",
    "chunk_count",
    "created_at",
    "modified_at",
    "status",
    "metadata",
    "dummy_vector",
}


class MilvusDocumentIndex(DocumentIndex):
    """Milvus collection with document records: document_id as primary key, JSON metadata, timestamps, chunk count, and status."""

    def __init__(self, client: Any, collection: str):
        self.client = client
        self.collection = collection

    def build_schema(self) -> CollectionSchema:
        def varchar(name: str, max_length: int = 64, **kw: Any) -> FieldSchema:
            return FieldSchema(name, DataType.VARCHAR, max_length=max_length, **kw)

        return CollectionSchema(
            [
                varchar("document_id", max_length=64, is_primary=True, auto_id=False),
                FieldSchema("chunk_count", DataType.INT32),
                varchar("created_at", max_length=64),
                varchar("modified_at", max_length=64),
                varchar("status", max_length=32),
                FieldSchema("metadata", DataType.JSON),
                FieldSchema("dummy_vector", DataType.FLOAT_VECTOR, dim=2),
            ],
            description="Document metadata storage",
            enable_dynamic_field=False,
        )

    def create_collection(self) -> None:
        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="document_id", index_type="INVERTED")
        index_params.add_index(
            field_name="dummy_vector", index_type="FLAT", metric_type="L2"
        )
        self.client.create_collection(
            collection_name=self.collection,
            schema=self.build_schema(),
            index_params=index_params,
            consistency_level="Strong",
        )

    def verify(self, description: dict[str, Any]) -> None:
        """Fail fast when the collection has the old layout or is missing required fields."""
        fields = {f["name"]: f for f in description["fields"]}
        old = [name for name in OLD_LAYOUT_FIELDS if name in fields]
        if old:
            raise ValueError(
                f"collection '{self.collection}' has the old layout (field {old}); "
                f"use a new index name or re-ingest into an empty collection"
            )
        missing = sorted(REQUIRED_FIELDS - fields.keys())
        if missing:
            raise ValueError(
                f"collection '{self.collection}' has no field {missing}; it is not a document index"
            )

    def ensure_index(self) -> None:
        if not self.client.has_collection(self.collection):
            self.create_collection()
        self.verify(self.client.describe_collection(self.collection))
        self.client.load_collection(self.collection)

    def lookup(self, filepath: str) -> ExistingDocument | None:
        filter_expr = f'metadata["filepath"] == {json.dumps(filepath)}'
        rows = self.client.query(
            collection_name=self.collection,
            filter=filter_expr,
            output_fields=["document_id", "created_at"],
        )
        if not rows:
            return None
        oldest = min(rows, key=lambda r: r["created_at"])
        return ExistingDocument(
            document_id=oldest["document_id"],
            created_at=oldest["created_at"],
        )

    def row(self, record: DocumentRecord) -> dict[str, Any]:
        return {
            "document_id": record.document_id,
            "chunk_count": record.chunk_count,
            "created_at": record.created_at,
            "modified_at": record.modified_at,
            "status": record.status,
            "metadata": record.metadata,
            "dummy_vector": [0.0, 0.0],
        }

    def upsert(self, records: list[DocumentRecord]) -> None:
        unique = unique_documents(records)
        if not unique:
            return
        self.client.delete(
            collection_name=self.collection,
            filter=f"document_id in {json.dumps([r.document_id for r in unique])}",
        )
        self.client.insert(
            collection_name=self.collection, data=[self.row(r) for r in unique]
        )

    def count(self) -> int:
        rows = self.client.query(
            collection_name=self.collection, filter="", output_fields=["count(*)"]
        )
        return int(rows[0]["count(*)"])
