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

"""Markdown splitter copied from core's CombinedMarkdownSplitter, without semantic chunking and debug output."""

import re
from collections.abc import Callable, Generator, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, TextSplitter

from .token_counter import TokenCounter

_CODE_FENCE_RE = re.compile(r"(?ms)```.*?```")
_TABLE_BLOCK_RE = re.compile(r"(?m)(?:^\|.*\|\s*$\n?)+")
_LIST_BLOCK_RE = re.compile(r"(?m)(?:^[ \t]*(?:-|\*|\d+\.) .+\n?)+")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\-\[\*#])")

SMALL_CHUNK_RATIO = 0.3

_ATOMIC_PATTERNS = [
    (_CODE_FENCE_RE, "code"),
    (_TABLE_BLOCK_RE, "table"),
    (_LIST_BLOCK_RE, "list"),
]


def _yield_atomic_segments(text: str) -> Generator[tuple[str, str], None, None]:
    """Yield (segment_type, text): code fences, table blocks and list blocks are atomic, the rest is 'text'."""
    spans = sorted(
        (m.start(), m.end(), seg_type)
        for pattern, seg_type in _ATOMIC_PATTERNS
        for m in pattern.finditer(text)
    )

    merged: list[tuple[int, int, str]] = []
    for span in spans:
        if merged and span[0] < merged[-1][1]:
            continue
        merged.append(span)

    cursor = 0
    for start, end, seg_type in merged:
        if cursor < start:
            yield "text", text[cursor:start]
        yield seg_type, text[start:end]
        cursor = end

    if cursor < len(text):
        yield "text", text[cursor:]


def _split_on_sentences(
    text: str, chunk_size: int, length_fn: Callable[[str], int]
) -> list[str]:
    """Split prose at sentence boundaries into chunks within chunk_size; whitespace splitting is the fallback."""
    if length_fn(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    remaining = text.strip()

    while length_fn(remaining) > chunk_size:
        best_cut = -1
        for m in _SENTENCE_END_RE.finditer(remaining):
            if length_fn(remaining[: m.start() + 1]) <= chunk_size:
                best_cut = m.start() + 1
            else:
                break

        if best_cut == -1:
            words = remaining.split()
            if not words:
                break

            accumulated = ""
            for i, word in enumerate(words):
                test_text = accumulated + (" " if accumulated else "") + word
                if length_fn(test_text) > chunk_size:
                    if i == 0:
                        accumulated = word
                        best_cut = len(word)
                    else:
                        best_cut = len(accumulated)
                    break
                accumulated = test_text
            else:
                best_cut = len(accumulated)

        chunk = remaining[:best_cut].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[best_cut:].strip()

    if remaining:
        chunks.append(remaining)

    return chunks


class CombinedMarkdownSplitter(TextSplitter):
    """Token-aware markdown splitter: header split first, atomic code/table/list blocks, then sentence splits.

    Text segments longer than chunk_size tokens are split at sentence boundaries, chunks shorter than 30% of the
    longest one are merged into their predecessor while the result stays within chunk_size + chunk_overlap.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 128):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_fn = TokenCounter().count_tokens
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False,
        )

    def split_text(self, text: str) -> list[str]:
        return [
            doc.page_content
            for doc in self.split_documents([Document(page_content=text)])
        ]

    def split_documents(self, documents: Iterable[Document]) -> list[Document]:
        all_chunks: list[Document] = []
        for doc in documents:
            sections = self._markdown_splitter.split_text(doc.page_content)
            all_chunks.extend(
                self._split_sections(self._merge_small_sections(sections))
            )
        return all_chunks

    def _merge_small_sections(self, sections: list[Document]) -> list[Document]:
        if not sections:
            return sections

        min_size = max(1, self._chunk_size // 10)
        merged: list[Document] = []
        pending: Document | None = None

        for section in sections:
            if pending is None:
                pending = section
                continue

            if self._length_fn(pending.page_content) < min_size:
                pending = Document(
                    page_content=pending.page_content + "\n\n" + section.page_content,
                    metadata={**section.metadata, **pending.metadata},
                )
            else:
                merged.append(pending)
                pending = section

        if pending is not None:
            if merged and self._length_fn(pending.page_content) < min_size:
                last = merged[-1]
                merged[-1] = Document(
                    page_content=last.page_content + "\n\n" + pending.page_content,
                    metadata={**pending.metadata, **last.metadata},
                )
            else:
                merged.append(pending)

        return merged

    def _split_sections(self, sections: list[Document]) -> list[Document]:
        raw_chunks: list[Document] = []

        for section_index, section in enumerate(sections):
            base_meta = {**section.metadata, "section_index": section_index}

            for seg_type, seg_text in _yield_atomic_segments(section.page_content):
                if not seg_text.strip():
                    continue

                sub_texts = (
                    [seg_text.strip()]
                    if (seg_type != "text" and len(seg_text) <= 60000)
                    or self._length_fn(seg_text) <= self._chunk_size
                    else _split_on_sentences(
                        seg_text, self._chunk_size, self._length_fn
                    )
                )

                for sub_text in sub_texts:
                    raw_chunks.append(
                        Document(
                            page_content=sub_text,
                            metadata={
                                **base_meta,
                                "segment_type": seg_type,
                            },
                        )
                    )

        return self._merge_small_chunks(raw_chunks)

    def _merge_small_chunks(self, chunks: list[Document]) -> list[Document]:
        if not chunks:
            return chunks

        threshold = int(
            max(self._length_fn(c.page_content) for c in chunks) * SMALL_CHUNK_RATIO
        )
        result: list[Document] = []

        for chunk in chunks:
            chunk_size = self._length_fn(chunk.page_content)
            segment_type = chunk.metadata.get("segment_type")

            if (
                chunk_size < threshold
                and result
                and result[-1].metadata.get("section_index")
                == chunk.metadata.get("section_index")
            ):
                prev = result[-1]
                prev_type = prev.metadata.get("segment_type")

                if segment_type == "text" and prev_type == "text":
                    merged_content = prev.page_content + "\n\n" + chunk.page_content
                elif segment_type in ("code", "table", "list"):
                    merged_content = prev.page_content + "\n" + chunk.page_content
                else:
                    result.append(chunk)
                    continue

                if (
                    self._length_fn(merged_content)
                    <= self._chunk_size + self._chunk_overlap
                ):
                    result[-1] = Document(
                        page_content=merged_content,
                        metadata=prev.metadata,
                    )
                else:
                    result.append(chunk)
            else:
                result.append(chunk)

        return result
