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

"""Elasticsearch corpus reader: one slice of an index per call (sliced scroll), so Spark executors scan in parallel."""

from collections.abc import Iterator
from typing import Any

from rag_accelerator.spark.common.config import CorpusFields, ElasticsearchSettings

from .clients import elasticsearch_client

PAGE = 2000


def hit_vector(hit: dict[str, Any], source: dict[str, Any], path: str) -> Any:
    """Vector of a hit: from _source, else from the fields section.

    Newer Elasticsearch versions leave dense_vector fields out of _source in search responses, whether the vector
    was sent by the client or computed by an ingest inference pipeline; the fields option returns them.
    """
    vector = dotted(source, path)
    if vector is not None or not path:
        return vector
    values = (hit.get("fields") or {}).get(path)
    if isinstance(values, list) and values and isinstance(values[0], list):
        return values[0]
    return values or None


def dotted(source: dict[str, Any], path: str) -> Any:
    if not path:
        return None
    value: Any = source
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def elasticsearch_count(settings: ElasticsearchSettings, index: str) -> int:
    client = elasticsearch_client(settings)
    client.indices.refresh(index=index)
    return int(client.count(index=index)["count"])


def elasticsearch_rows(
    settings: ElasticsearchSettings,
    index: str,
    fields: CorpusFields,
    slice_id: int,
    slices: int,
) -> Iterator[dict[str, Any]]:
    from elasticsearch.helpers import scan

    client = elasticsearch_client(settings)
    query: dict[str, Any] = {"query": {"match_all": {}}}
    if slices > 1:
        query["slice"] = {"id": slice_id, "max": slices}
    includes = [
        f
        for f in (
            fields.text,
            fields.vector,
            fields.document_id,
            fields.chunk_seq,
        )
        if f
    ]
    extra: dict[str, Any] = {"fields": [fields.vector]} if fields.vector else {}
    for hit in scan(
        client,
        index=index,
        query=query,
        _source=includes,
        size=PAGE,
        scroll="10m",
        **extra,
    ):
        source = hit.get("_source", {})
        yield {
            "chunk_id": hit["_id"],
            "text": dotted(source, fields.text),
            "vector": hit_vector(hit, source, fields.vector),
            "document_id": dotted(source, fields.document_id),
            "chunk_seq": dotted(source, fields.chunk_seq),
        }
