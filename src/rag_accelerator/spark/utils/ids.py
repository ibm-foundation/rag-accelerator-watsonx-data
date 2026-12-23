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

import hashlib
import uuid


def generate_document_id() -> str:
    """New random document id: a UUID4 in its hyphenated form."""
    return str(uuid.uuid4())


def source_id_of(document_id: str) -> str:
    """32-character hex form of a document id, without hyphens."""
    return uuid.UUID(document_id).hex


def chunk_uuid(document_id: str, chunk_hash: str) -> str:
    """Chunk id: UUID5 of the document id and the chunk hash, so it is stable for one document."""
    return str(uuid.uuid5(uuid.UUID(document_id), chunk_hash))


def generate_chunk_id(
    text: str, title: str = "", document_url: str = "", page_number: str = ""
) -> str:
    """Chunk id as core's BaseVectorStore._generate_hash builds it, so reruns overwrite instead of duplicating."""
    content = f"{text}\nTitle: {title}\nUrl: {document_url}\nPage: {page_number}"
    return hashlib.sha256(content.encode()).hexdigest()
