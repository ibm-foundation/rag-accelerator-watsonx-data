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

from pymilvus import CollectionSchema, DataType, FieldSchema, Function, FunctionType

from .base import ChunkRecord, VectorStore, unique_records

VECTOR_FIELD = "dense"
OLD_LAYOUT_FIELDS = ("vector", "source_id")
MAX_LENGTH = 65535


class MilvusStore(VectorStore):
    """Milvus chunk collection: id, document_id, title, document_url, dense, text and a JSON metadata, plus a BM25 sparse field when hybrid.

    title and document_url are copies of the same keys of the metadata.
    """

    def __init__(
        self,
        client: Any,
        collection: str,
        dimension: int,
        hybrid_search: bool = True,
        metric_type: str = "COSINE",
        index_type: str = "IVF_FLAT",
        nlist: int = 1024,
        sparse_drop_ratio: float = 0.2,
    ):
        self.client = client
        self.collection = collection
        self.dimension = dimension
        self.hybrid_search = hybrid_search
        self.metric_type = metric_type
        self.index_type = index_type
        self.nlist = nlist
        self.sparse_drop_ratio = sparse_drop_ratio

    def build_schema(self) -> CollectionSchema:
        def varchar(name: str, **kw: Any) -> FieldSchema:
            return FieldSchema(name, DataType.VARCHAR, max_length=MAX_LENGTH, **kw)

        pk = varchar("id", is_primary=True, auto_id=False)
        document_id = varchar("document_id")
        title = varchar("title")
        document_url = varchar("document_url")
        vector = FieldSchema(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=self.dimension)
        metadata = FieldSchema("metadata", DataType.JSON)
        if not self.hybrid_search:
            return CollectionSchema(
                [
                    pk,
                    document_id,
                    title,
                    document_url,
                    vector,
                    varchar("text"),
                    metadata,
                ],
                auto_id=False,
                enable_dynamic_field=False,
            )
        schema = CollectionSchema(
            [
                pk,
                document_id,
                title,
                document_url,
                vector,
                FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR),
                varchar("text", enable_analyzer=True),
                metadata,
            ]
        )
        schema.add_function(
            Function(
                name="bm25_text",
                function_type=FunctionType.BM25,
                input_field_names=["text"],
                output_field_names=["sparse"],
            )
        )
        return schema

    def create_collection(self) -> None:
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name=VECTOR_FIELD,
            index_type=self.index_type,
            metric_type=self.metric_type,
            params={"nlist": self.nlist},
        )
        if self.hybrid_search:
            index_params.add_index(
                field_name="sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={"drop_ratio_build": self.sparse_drop_ratio},
            )
        index_params.add_index(field_name="document_id", index_type="INVERTED")
        self.client.create_collection(
            collection_name=self.collection,
            schema=self.build_schema(),
            index_params=index_params,
            consistency_level="Strong",
        )

    def verify(self, description: dict[str, Any]) -> None:
        """Fail fast when the collection has the old layout, another field set or another vector dimension than this job writes."""
        expected = {
            "id",
            "document_id",
            "title",
            "document_url",
            VECTOR_FIELD,
            "text",
            "metadata",
        } | ({"sparse"} if self.hybrid_search else set())
        fields = {f["name"]: f for f in description["fields"]}
        old = [name for name in OLD_LAYOUT_FIELDS if name in fields]
        if old:
            raise ValueError(
                f"collection '{self.collection}' has the old layout (field {old}); "
                f"use a new index name or re-ingest into an empty collection"
            )
        missing = sorted(expected - fields.keys())
        if missing:
            raise ValueError(
                f"collection '{self.collection}' has no field {missing}; it was not created "
                f"with hybrid_search={self.hybrid_search}"
            )
        actual = int(fields[VECTOR_FIELD].get("params", {}).get("dim") or 0)
        if actual != self.dimension:
            raise ValueError(
                f"collection '{self.collection}' has embedding dimension {actual}, "
                f"the job produces {self.dimension}"
            )

    def ensure_index(self) -> None:
        if not self.client.has_collection(self.collection):
            self.create_collection()
        self.verify(self.client.describe_collection(self.collection))
        self.client.load_collection(self.collection)

    def row(self, record: ChunkRecord) -> dict[str, Any]:
        return {
            "id": record.id,
            "document_id": record.document_id,
            "title": str(record.metadata.get("title") or "")[:MAX_LENGTH],
            "document_url": str(record.metadata.get("document_url") or "")[:MAX_LENGTH],
            VECTOR_FIELD: record.vector,
            "text": record.text[:MAX_LENGTH],
            "metadata": record.metadata,
        }

    def add(self, records: list[ChunkRecord]) -> None:
        rows = [self.row(r) for r in unique_records(records)]
        if rows:
            self.client.insert(collection_name=self.collection, data=rows)

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self.client.delete(collection_name=self.collection, ids=ids)

    def delete_by_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            filter=f"document_id == {json.dumps(document_id)}",
        )

    def count(self) -> int:
        rows = self.client.query(
            collection_name=self.collection, filter="", output_fields=["count(*)"]
        )
        return int(rows[0]["count(*)"])
