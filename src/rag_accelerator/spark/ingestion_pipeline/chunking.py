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

"""Markdown to chunk texts with the copied CombinedMarkdownSplitter, and the metadata every chunk of a document shares."""

from typing import Any

from rag_accelerator.spark.common.access import S3Settings
from rag_accelerator.spark.common.config import ChunkingSettings
from rag_accelerator.spark.utils.ids import chunk_uuid, generate_chunk_id


def build_splitter(settings: ChunkingSettings) -> Any:
    from rag_accelerator.spark.utils.splitter import CombinedMarkdownSplitter

    return CombinedMarkdownSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


def split_markdown(splitter: Any, markdown: str) -> list[str]:
    """Chunk texts of one document: empty chunks and repeated texts are dropped, order is kept."""
    from langchain_core.documents import Document

    seen: set[str] = set()
    chunks: list[str] = []
    for doc in splitter.split_documents([Document(page_content=markdown)]):
        text = doc.page_content
        if not text.strip() or text in seen:
            continue
        seen.add(text)
        chunks.append(text)
    return chunks


def title_from_key(key: str) -> str:
    """File name without extension, as the API's metadata extraction derives it."""
    return key.split("/")[-1].split("#")[-1].split(".")[0]


def document_location(s3: S3Settings, key: str) -> str:
    """Full S3 URL of a source object, https://<endpoint>/<bucket>/<key>, including the file name."""
    return s3.object_url(key)


def chunk_id_for(text: str, meta: dict[str, Any]) -> str:
    """Id of a chunk in the vector store: UUID5 of meta["document_id"] and the hash of the chunk."""
    page_number = meta.get("page_number")
    chunk_hash = generate_chunk_id(
        text,
        str(meta.get("title", "")),
        str(meta.get("document_url", "")),
        "" if page_number is None else str(page_number),
    )
    return chunk_uuid(meta["document_id"], chunk_hash)


def document_metadata(
    key: str,
    docling_title: str | None,
    document_id: str,
    document_url: str = "",
) -> dict[str, Any]:
    """Metadata shared by all chunks of a document, with its document_id.

    document_url is the full S3 URL of the source object, the same value as the filepath of the document record.
    The writer moves document_id out of the chunk metadata and adds chunk_seq per chunk.
    """
    return {
        "document_id": document_id,
        "title": docling_title or title_from_key(key),
        "document_url": document_url,
        "page_number": None,
    }
