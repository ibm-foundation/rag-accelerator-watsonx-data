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

"""Markdown cache on S3: what --stage convert writes and --from-markdown reads.

For a source object <key> the cache holds
    <markdown prefix><key without extension>.md          the Docling markdown
    <markdown prefix><key without extension>.meta.json   title, page and table/picture counts, source key, etag, size
The meta file is written last, so a document counts as cached only when both objects exist. A cached document is
stale when the etag stored in the meta file differs from the etag of the listed source object.
"""

import json
import os
from collections.abc import Callable
from typing import Any, NamedTuple

from .prefetch import Fetch, Item, item_etag

Put = Callable[[str, bytes], None]


class MarkdownMissing(RuntimeError):
    pass


class MarkdownStale(RuntimeError):
    pass


class CachedMarkdown(NamedTuple):
    text: str
    meta: dict[str, Any]
    size: int


def markdown_key(markdown_prefix: str, source_key: str) -> str:
    return f"{markdown_prefix}{os.path.splitext(source_key)[0]}.md"


def meta_key(markdown_prefix: str, source_key: str) -> str:
    return f"{markdown_prefix}{os.path.splitext(source_key)[0]}.meta.json"


def build_meta(
    source_key: str, etag: str | None, size: int | None, docling_meta: dict[str, Any]
) -> dict[str, Any]:
    return {
        "title": docling_meta.get("title"),
        "page_count": docling_meta.get("page_count") or 0,
        "table_count": docling_meta.get("table_count") or 0,
        "picture_count": docling_meta.get("picture_count") or 0,
        "source": source_key,
        "etag": etag,
        "size": size,
    }


def write_markdown(
    put: Put,
    markdown_prefix: str,
    source_key: str,
    markdown: str,
    meta: dict[str, Any],
) -> str:
    """Store the markdown and then its meta file; returns the markdown key."""
    key = markdown_key(markdown_prefix, source_key)
    put(key, markdown.encode("utf-8"))
    put(meta_key(markdown_prefix, source_key), json.dumps(meta).encode("utf-8"))
    return key


def is_missing(error: Exception) -> bool:
    response = getattr(error, "response", None) or {}
    return response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound")


def markdown_fetcher(
    get_client: Callable[[], Any], bucket: str, markdown_prefix: str
) -> Fetch:
    """fetch(item) for prefetch(): the cached markdown of a source item as CachedMarkdown.

    Raises MarkdownMissing when the markdown or meta object does not exist and MarkdownStale when the stored
    etag differs from the item's etag (checked only when the item has one).
    """

    def read(client: Any, key: str) -> bytes:
        try:
            return client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as e:
            if is_missing(e):
                raise MarkdownMissing(
                    f"s3://{bucket}/{key} not found; run --stage convert for this document"
                ) from e
            raise

    def fetch(item: Item) -> CachedMarkdown:
        source_key, etag = item[0], item_etag(item)
        client = get_client()
        text = read(client, markdown_key(markdown_prefix, source_key)).decode("utf-8")
        meta = json.loads(read(client, meta_key(markdown_prefix, source_key)))
        if etag is not None and meta.get("etag") != etag:
            raise MarkdownStale(
                f"cached markdown of {source_key} was made from etag {meta.get('etag')}, "
                f"the source now has {etag}; run --stage convert again"
            )
        return CachedMarkdown(text, meta, meta.get("size") or 0)

    return fetch
