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

"""Where a finished analytics report goes: a JSON object on S3, and the analytics collection or index the Portal reads."""

import json
from typing import Any

from rag_accelerator.spark.common.config import (
    ElasticsearchSettings,
    MilvusSettings,
)
from rag_accelerator.spark.common.retry import retry
from rag_accelerator.spark.utils.stores.clients import (
    elasticsearch_client,
    milvus_client,
)

from .config import AnalyticsJobConfig

MILVUS_REPORT_FIELDS = (
    "report_type",
    "report_version",
    "generated_at",
    "status",
    "description",
    "data_path",
)
MILVUS_ID_LENGTH = 36

ELASTICSEARCH_ANALYTICS_MAPPINGS: dict[str, Any] = {
    "properties": {
        "id": {"type": "keyword"},
        "report_type": {"type": "keyword"},
        "report_version": {"type": "keyword"},
        "generated_at": {"type": "date"},
        "status": {"type": "keyword"},
        "description": {"type": "text"},
        "data_path": {"type": "keyword"},
    }
}


def milvus_row(doc_id: str, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": doc_id,
        **{name: str(body.get(name, "")) for name in MILVUS_REPORT_FIELDS},
        "dummy_vector": [0.0, 0.0],
    }


def create_milvus_collection(client: Any, collection: str) -> None:
    from pymilvus import CollectionSchema, DataType, FieldSchema

    schema = CollectionSchema(
        [
            FieldSchema(
                "id", DataType.VARCHAR, is_primary=True, max_length=MILVUS_ID_LENGTH
            ),
            FieldSchema("report_type", DataType.VARCHAR, max_length=32),
            FieldSchema("report_version", DataType.VARCHAR, max_length=64),
            FieldSchema("generated_at", DataType.VARCHAR, max_length=64),
            FieldSchema("status", DataType.VARCHAR, max_length=32),
            FieldSchema("description", DataType.VARCHAR, max_length=65535),
            FieldSchema("data_path", DataType.VARCHAR, max_length=1024),
            FieldSchema("dummy_vector", DataType.FLOAT_VECTOR, dim=2),
        ],
        description="Analytics reports",
        enable_dynamic_field=False,
    )
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dummy_vector", index_type="FLAT", metric_type="L2"
    )
    client.create_collection(
        collection_name=collection,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )


def save_to_milvus(
    settings: MilvusSettings,
    collection: str,
    doc_id: str,
    body: dict[str, Any],
    tries: int = 3,
    pause: float = 2.0,
) -> None:
    client = milvus_client(settings)
    # list_collections instead of has_collection: has_collection calls
    # DescribeCollection, a privilege this job's Milvus user may not hold.
    if collection not in client.list_collections():
        create_milvus_collection(client, collection)
    client.load_collection(collection)
    retry(
        lambda: client.insert(
            collection_name=collection, data=[milvus_row(doc_id, body)]
        ),
        tries,
        pause,
    )
    client.flush(collection)


def save_to_elasticsearch(
    settings: ElasticsearchSettings,
    index: str,
    doc_id: str,
    body: dict[str, Any],
    tries: int = 3,
    pause: float = 2.0,
) -> None:
    client = elasticsearch_client(settings)
    if not client.indices.exists(index=index):
        client.options(ignore_status=400).indices.create(
            index=index, mappings=ELASTICSEARCH_ANALYTICS_MAPPINGS
        )
    retry(lambda: client.index(index=index, id=doc_id, document=body), tries, pause)
    client.indices.refresh(index=index)


def save_report_object(
    s3: Any, cfg: AnalyticsJobConfig, version: str, document: dict[str, Any]
) -> str:
    """The report as one JSON object on S3; returns its URI."""
    key = cfg.report_key(version)
    bucket = cfg.output_s3.bucket
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(document, indent=2).encode(),
        ContentType="application/json",
    )
    return f"s3://{bucket}/{key}"


def save_description_object(
    s3: Any, cfg: AnalyticsJobConfig, version: str, description: str
) -> str:
    """The report description as a text object on S3, next to the report; returns its URI."""
    key = cfg.description_key(version)
    bucket = cfg.output_s3.bucket
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=description.encode(),
        ContentType="text/plain; charset=utf-8",
    )
    return f"s3://{bucket}/{key}"


def promote_latest(s3: Any, cfg: AnalyticsJobConfig, version: str) -> dict[str, str]:
    """Copy the saved report and description of this version to their latest_* keys, server side; returns their URIs."""
    copies = {
        "report": (cfg.report_key(version), cfg.latest_report_key),
        "description": (cfg.description_key(version), cfg.latest_description_key),
    }
    bucket = cfg.output_s3.bucket
    for source, target in copies.values():
        s3.copy_object(
            Bucket=bucket,
            Key=target,
            CopySource={"Bucket": bucket, "Key": source},
            MetadataDirective="COPY",
        )
    return {name: f"s3://{bucket}/{target}" for name, (_, target) in copies.items()}


def save_to_store(
    cfg: AnalyticsJobConfig, doc_id: str, document: dict[str, Any]
) -> str:
    """Save the report into the analytics collection or index of the job's store"""
    index = cfg.report.analytics_index
    if cfg.store == "milvus":
        assert cfg.milvus is not None
        save_to_milvus(
            cfg.milvus, index, doc_id, document, cfg.write_tries, cfg.retry_pause_s
        )
    else:
        assert cfg.elasticsearch is not None
        save_to_elasticsearch(
            cfg.elasticsearch,
            index,
            doc_id,
            document,
            cfg.write_tries,
            cfg.retry_pause_s,
        )
    return f"{index}/{doc_id}"
