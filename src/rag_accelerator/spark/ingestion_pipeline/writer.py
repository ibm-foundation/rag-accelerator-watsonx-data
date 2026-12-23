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

"""Store factory and writer: chunks with precomputed vectors go to Milvus or Elasticsearch behind one interface."""

import ssl
from typing import Any

from rag_accelerator.spark.common.config import IngestionConfig
from rag_accelerator.spark.common.retry import retry
from rag_accelerator.spark.utils.stores.base import (
    ChunkRecord,
    DocumentIndex,
    VectorStore,
)

from .chunking import chunk_id_for
from .pipelined_embed import Item


def build_milvus_client(cfg: IngestionConfig) -> Any:
    from pymilvus import MilvusClient

    milvus = cfg.milvus
    if milvus is None:
        raise ValueError("milvus settings are missing")
    options: dict[str, Any] = {}
    ca_file = milvus.existing_ca_file()
    if ca_file:
        options["server_pem_path"] = ca_file
    return MilvusClient(
        uri=milvus.url,
        user=milvus.username,
        password=milvus.password,
        db_name=milvus.database,
        secure=True,
        **options,
    )


def build_milvus_store(cfg: IngestionConfig) -> VectorStore:
    from rag_accelerator.spark.utils.stores.milvus_store import MilvusStore

    milvus = cfg.milvus
    if milvus is None:
        raise ValueError("milvus settings are missing")
    return MilvusStore(
        build_milvus_client(cfg),
        cfg.index_name,
        cfg.embedding.dimension,
        hybrid_search=milvus.hybrid_search,
        metric_type=milvus.metric_type,
        index_type=milvus.index_type,
    )


def build_elasticsearch_client(cfg: IngestionConfig) -> Any:
    from elasticsearch import Elasticsearch

    es = cfg.elasticsearch
    if es is None:
        raise ValueError("elasticsearch settings are missing")
    options: dict[str, Any] = {
        "hosts": [es.url],
        "request_timeout": 300,
        "max_retries": 3,
        "retry_on_timeout": True,
    }
    if es.api_key:
        options["api_key"] = es.api_key
    else:
        options["basic_auth"] = (es.username, es.password)
    if es.ca_certificate:
        context = ssl.create_default_context()
        context.load_verify_locations(cadata=es.ca_certificate)
        options["ssl_context"] = context
    return Elasticsearch(**options)


def build_elasticsearch_store(cfg: IngestionConfig) -> VectorStore:
    from rag_accelerator.spark.utils.stores.elasticsearch_store import (
        ElasticsearchStore,
    )

    es = cfg.elasticsearch
    model_id = es.model_id if es else None
    return ElasticsearchStore(
        build_elasticsearch_client(cfg),
        cfg.index_name,
        cfg.embedding.dimension,
        model_id=model_id,
    )


def build_store(cfg: IngestionConfig) -> VectorStore:
    """Store of the configured backend; the index is created or checked by ensure_index()."""
    if cfg.store == "milvus":
        return build_milvus_store(cfg)
    return build_elasticsearch_store(cfg)


def build_document_index(cfg: IngestionConfig) -> DocumentIndex:
    """Document index of the configured backend, named cfg.document_index_name; created by ensure_index()."""
    if cfg.store == "milvus":
        from rag_accelerator.spark.utils.stores.milvus_document_index import (
            MilvusDocumentIndex,
        )

        return MilvusDocumentIndex(build_milvus_client(cfg), cfg.document_index_name)
    from rag_accelerator.spark.utils.stores.elasticsearch_document_index import (
        ElasticsearchDocumentIndex,
    )

    return ElasticsearchDocumentIndex(
        build_elasticsearch_client(cfg), cfg.document_index_name
    )


def to_record(item: Item, vector: Any) -> ChunkRecord:
    meta = {k: v for k, v in item.meta.items() if k != "document_id"}
    meta["chunk_seq"] = item.idx + 1
    return ChunkRecord(
        chunk_id_for(item.text, item.meta),
        item.meta["document_id"],
        item.text,
        meta,
        [float(x) for x in vector] if vector is not None else None,
    )


class StoreWriter:
    """Writes chunks with precomputed vectors; every store call is retried."""

    def __init__(
        self, store: VectorStore, tries: int, pause_s: float, replace_existing: bool
    ):
        self.store = store
        self.tries = tries
        self.pause_s = pause_s
        self.replace_existing = replace_existing

    @classmethod
    def create(cls, cfg: IngestionConfig) -> "StoreWriter":
        store = build_store(cfg)
        store.ensure_index()
        return cls(store, cfg.write_tries, cfg.retry_pause_s, cfg.replace_existing)

    def delete_document(self, document_id: str) -> None:
        """Remove the chunks of an earlier ingestion of the same document, so a changed document leaves no stale rows."""
        if not self.replace_existing:
            return
        retry(
            lambda: self.store.delete_by_document(document_id),
            self.tries,
            self.pause_s,
        )

    def write(self, pairs: list[tuple[Item, Any]]) -> None:
        """Store (Item, vector) pairs. A retry first removes the ids of the failed attempt, so rows never double up."""
        if not pairs:
            return
        records = [to_record(item, vec) for item, vec in pairs]
        attempts = [0]

        def insert() -> None:
            if attempts[0]:
                self.store.delete_ids([r.id for r in records])
            attempts[0] += 1
            self.store.add(records)

        retry(insert, self.tries, self.pause_s)
