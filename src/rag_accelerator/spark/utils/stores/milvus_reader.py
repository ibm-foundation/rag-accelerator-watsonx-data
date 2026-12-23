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

"""Milvus corpus reader: one slice of a collection per call, so Spark executors scan in parallel."""

from collections.abc import Iterator
from typing import Any

from rag_accelerator.spark.common.config import CorpusFields, MilvusSettings
from rag_accelerator.spark.common.retry import retry

from .clients import milvus_client

HEX_SPACE = 16**4
PAGE = 2000


def milvus_range(slice_id: int, slices: int) -> str:
    """Filter of the primary-key range of one slice; the ranges cover every id exactly once."""
    if not 0 <= slice_id < slices:
        raise ValueError(f"slice {slice_id} is outside 0..{slices - 1}")
    low = slice_id * HEX_SPACE // slices
    high = (slice_id + 1) * HEX_SPACE // slices
    clauses = []
    if slice_id > 0:
        clauses.append(f'id >= "{low:04x}"')
    if slice_id < slices - 1:
        clauses.append(f'id < "{high:04x}"')
    return " and ".join(clauses)


def milvus_vector_field(description: dict[str, Any], configured: str) -> str:
    """The configured vector field if the collection has it. Other layouts are read only through --vector-field."""
    names = {f["name"] for f in description["fields"]}
    if configured and configured in names:
        return configured
    raise ValueError(
        f"collection has no vector field '{configured}'; fields are {sorted(names)}. "
        "A collection of another layout needs --vector-field"
    )


def milvus_column(path: str) -> str:
    """Column to request for a field path: a JSON subpath such as metadata["chunk_seq"] is read from its parent column,
    because Milvus does not accept the subpath as an output field."""
    return path.partition("[")[0]


def milvus_value(row: dict[str, Any], path: str) -> Any:
    """Value of a field or of a JSON subpath such as metadata["chunk_seq"], whether the row is flat or nested."""
    if path in row:
        return row[path]
    name, bracket, rest = path.partition("[")
    if not bracket or name not in row:
        return None
    parent = row[name]
    key = rest.rstrip("]").strip("\"'")
    return parent.get(key) if isinstance(parent, dict) else None


def milvus_count(settings: MilvusSettings, collection: str) -> int:
    client = milvus_client(settings)
    rows = client.query(
        collection_name=collection, filter="", output_fields=["count(*)"]
    )
    return int(rows[0]["count(*)"])


def milvus_rows(
    settings: MilvusSettings,
    collection: str,
    fields: CorpusFields,
    slice_id: int,
    slices: int,
) -> Iterator[dict[str, Any]]:
    client = milvus_client(settings)
    vector_field = milvus_vector_field(
        retry(lambda: client.describe_collection(collection), tries=3, pause=2.0),
        fields.vector,
    )
    wanted = [
        "id",
        fields.text,
        vector_field,
        fields.document_id,
        milvus_column(fields.chunk_seq),
    ]
    iterator = client.query_iterator(
        collection_name=collection,
        batch_size=PAGE,
        filter=milvus_range(slice_id, slices),
        output_fields=list(dict.fromkeys(f for f in wanted if f)),
    )
    try:
        while True:
            batch = retry(iterator.next, tries=3, pause=2.0)
            if not batch:
                break
            for row in batch:
                yield {
                    "chunk_id": row["id"],
                    "text": row.get(fields.text),
                    "vector": row.get(vector_field),
                    "document_id": row.get(fields.document_id),
                    "chunk_seq": milvus_value(row, fields.chunk_seq),
                }
    finally:
        iterator.close()
