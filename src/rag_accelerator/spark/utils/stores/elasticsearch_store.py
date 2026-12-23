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

from .base import ChunkRecord, VectorStore, unique_records

SERVER_SIDE_BULK_CHUNK_SIZE = 25
SERVER_SIDE_BULK_MAX_RETRIES = 6
SERVER_SIDE_BULK_INITIAL_BACKOFF = 2.0
SERVER_SIDE_BULK_MAX_BACKOFF = 60.0
SERVER_SIDE_BULK_TIMEOUT = 300


class ElasticsearchStore(VectorStore):
    """Elasticsearch index with client-side vectors: _source is {document_id, title, document_url, text, metadata, content_vector}, _id is the chunk id.

    title and document_url are copies of the same keys of the metadata.
    """

    def __init__(
        self,
        client: Any,
        index: str,
        dimension: int,
        vector_field: str = "content_vector",
        text_field: str = "text",
        model_id: str | None = None,
    ):
        self.client = client
        self.index = index
        self.dimension = dimension
        self.vector_field = vector_field
        self.text_field = text_field
        self.model_id = model_id

    def mappings(self) -> dict[str, Any]:
        return {
            "properties": {
                "document_id": {"type": "keyword"},
                "title": {
                    "type": "text",
                    "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
                },
                "document_url": {"type": "keyword"},
                self.text_field: {"type": "text"},
                self.vector_field: {
                    "type": "dense_vector",
                    "dims": self.dimension,
                    "index": True,
                    "similarity": "cosine",
                },
                "metadata": {
                    "properties": {
                        "title": {
                            "type": "text",
                            "fields": {
                                "keyword": {"type": "keyword", "ignore_above": 256}
                            },
                        },
                        "document_url": {"type": "keyword"},
                        "page_number": {"type": "integer"},
                        "chunk_seq": {"type": "integer"},
                    }
                },
            }
        }

    def verify(self, mapping: dict[str, Any]) -> None:
        """Fail fast when the index holds vectors of another dimension than this job writes."""
        properties = mapping[next(iter(mapping))]["mappings"].get("properties", {})
        metadata_properties = properties.get("metadata", {}).get("properties", {})
        if "vector" in properties or "source_id" in metadata_properties:
            raise ValueError(
                f"index '{self.index}' has an old layout (contains "
                f"{'vector' if 'vector' in properties else 'metadata.source_id'}). "
                f"Please use a new index name."
            )
        if "document_id" not in properties:
            raise ValueError(
                f"index '{self.index}' is missing required field 'document_id'"
            )
        if self.vector_field not in properties:
            raise ValueError(
                f"index '{self.index}' is missing required vector field '{self.vector_field}'"
            )
        dims = properties.get(self.vector_field, {}).get("dims")
        if dims is not None and int(dims) != self.dimension:
            raise ValueError(
                f"index '{self.index}' has embedding dimension {dims}, "
                f"the job produces {self.dimension}"
            )

    def validate_inference_model(self) -> int:
        """Validate that the model_id is deployed and functional in Elasticsearch, returning the model's output vector dimension.

        The configured embedding dimension belongs to the client-side model and is not compared here: ensure_index
        adopts the model's dimension and verify() checks it against the mapping of an existing index.
        """
        if not self.model_id:
            return self.dimension
        try:
            res = self.client.options(request_timeout=60).ingest.simulate(
                pipeline={
                    "processors": [
                        {
                            "inference": {
                                "model_id": self.model_id,
                                "input_output": [
                                    {
                                        "input_field": self.text_field,
                                        "output_field": "_validate_vector",
                                    }
                                ],
                            }
                        }
                    ]
                },
                docs=[{"_source": {self.text_field: "validation test"}}],
            )
        except Exception as e:
            raise ValueError(
                f"Elasticsearch model validation failed for '{self.model_id}': {e}"
            ) from e

        docs = res.get("docs", [])
        if not docs:
            raise ValueError(
                f"Elasticsearch model validation failed for '{self.model_id}': empty simulation response"
            )
        doc = docs[0]
        if "error" in doc:
            error_reason = doc["error"].get("reason") or str(doc["error"])
            raise ValueError(
                f"Elasticsearch inference model '{self.model_id}' is invalid or not deployed: {error_reason}"
            )
        vector = doc.get("doc", {}).get("_source", {}).get("_validate_vector")
        if not vector or not isinstance(vector, list):
            raise ValueError(
                f"Elasticsearch inference model '{self.model_id}' did not produce a vector output"
            )
        return len(vector)

    def ensure_index(self) -> None:
        if self.model_id:
            model_dim = self.validate_inference_model()
            self.dimension = model_dim
            pipeline_id = f"{self.index}-dense-pipeline"
            self.client.ingest.put_pipeline(
                id=pipeline_id,
                processors=[
                    {
                        "inference": {
                            "model_id": self.model_id,
                            "input_output": [
                                {
                                    "input_field": self.text_field,
                                    "output_field": self.vector_field,
                                }
                            ],
                        }
                    }
                ],
            )
            if not self.client.indices.exists(index=self.index):
                self.client.options(ignore_status=400).indices.create(
                    index=self.index,
                    mappings=self.mappings(),
                    settings={
                        "index": {
                            "default_pipeline": pipeline_id,
                        }
                    },
                )
            else:
                self.client.indices.put_settings(
                    index=self.index,
                    settings={"index": {"default_pipeline": pipeline_id}},
                )
        else:
            if not self.client.indices.exists(index=self.index):
                self.client.options(ignore_status=400).indices.create(
                    index=self.index, mappings=self.mappings()
                )
        self.verify(self.client.indices.get_mapping(index=self.index))

    def bulk_options(self) -> dict[str, Any]:
        """Server-side inference runs the model per chunk, so use small bulks and retry 429s with exponential backoff."""
        if not self.model_id:
            return {}
        return {
            "chunk_size": SERVER_SIDE_BULK_CHUNK_SIZE,
            "max_retries": SERVER_SIDE_BULK_MAX_RETRIES,
            "initial_backoff": SERVER_SIDE_BULK_INITIAL_BACKOFF,
            "max_backoff": SERVER_SIDE_BULK_MAX_BACKOFF,
            "retry_on_status": (429,),
        }

    def run_bulk(self, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Failed items of the bulk request. Transport errors raise."""
        client = self.client
        if self.model_id:
            client = client.options(request_timeout=SERVER_SIDE_BULK_TIMEOUT)
        return [
            info
            for _, info in streaming_bulk(
                client,
                actions,
                raise_on_error=False,
                yield_ok=False,
                **self.bulk_options(),
            )
        ]

    def add(self, records: list[ChunkRecord]) -> None:
        actions = []
        for r in unique_records(records):
            source = {
                "document_id": r.document_id,
                "title": r.metadata.get("title") or "",
                "document_url": r.metadata.get("document_url") or "",
                self.text_field: r.text,
                "metadata": r.metadata,
            }
            if r.vector is not None:
                source[self.vector_field] = r.vector
            actions.append(
                {
                    "_index": self.index,
                    "_id": r.id,
                    "_source": source,
                }
            )
        if not actions:
            return
        errors = self.run_bulk(actions)
        if errors:
            raise RuntimeError(
                f"{len(errors)} of {len(actions)} chunks were not indexed, first: {errors[0]}"
            )

    def delete_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        errors = [
            info
            for info in self.run_bulk(
                [{"_op_type": "delete", "_index": self.index, "_id": i} for i in ids]
            )
            if next(iter(info.values())).get("status") != 404
        ]
        if errors:
            raise RuntimeError(
                f"{len(errors)} of {len(ids)} chunks were not deleted, first: {errors[0]}"
            )

    def delete_by_document(self, document_id: str) -> None:
        response = self.client.delete_by_query(
            index=self.index,
            query={"term": {"document_id": document_id}},
            refresh=True,
            conflicts="proceed",
        )
        if response["failures"]:
            raise RuntimeError(
                f"delete of document {document_id} failed: {response['failures'][0]}"
            )

    def count(self) -> int:
        self.client.indices.refresh(index=self.index)
        return int(self.client.count(index=self.index)["count"])
