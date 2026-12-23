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

"""Corpus loading for the job, split so that Spark executors can scan the store in parallel."""

import hashlib
import logging
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rag_accelerator.spark.utils.analytics.corpus_scan import (
    CorpusChunk,
    RowReader,
    chunk_order,
    clean_str,
    prepare_executor,
    read_slice,
    sample_items,
)
from rag_accelerator.spark.utils.vectors import extract_vector

from .job_config import TaxonomyJobConfig

logger = logging.getLogger(__name__)


MAX_LOGGED_DUPLICATES = 20


@dataclass
class DocPartial:
    source: str | None = None
    texts: list[tuple[float, str, str, str]] = field(default_factory=list)
    vector_sum: np.ndarray | None = None
    vector_count: int = 0

    def add_text(self, order: float, chunk_id: str, text: str, limit: int) -> None:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.texts.append((order, chunk_id, text[:limit], digest))

    def add_vector(self, vector: list[float] | dict[str, float] | None) -> None:
        if not isinstance(vector, list):
            return
        arr = np.asarray(vector, dtype=np.float64)
        if self.vector_sum is None:
            self.vector_sum = arr.copy()
        elif arr.shape != self.vector_sum.shape:
            return
        else:
            self.vector_sum += arr
        self.vector_count += 1

    def merge(self, other: "DocPartial") -> "DocPartial":
        if self.source is None:
            self.source = other.source
        self.texts.extend(other.texts)
        if other.vector_sum is not None:
            if self.vector_sum is None:
                self.vector_sum = other.vector_sum.copy()
                self.vector_count = other.vector_count
            elif other.vector_sum.shape == self.vector_sum.shape:
                self.vector_sum += other.vector_sum
                self.vector_count += other.vector_count
        return self

    def ordered(self) -> list[tuple[float, str, str, str]]:
        return sorted(self.texts, key=lambda t: (t[0], t[1]))

    def fingerprint(self) -> str:
        """Hash of the ordered full chunk texts, independent of the text cap."""
        return hashlib.sha256(
            "".join(t[3] for t in self.ordered()).encode()
        ).hexdigest()

    def joined_text(self, limit: int) -> str:
        return "\n".join(t[2] for t in self.ordered())[:limit]

    def pooled_vector(self) -> list[float] | None:
        if self.vector_sum is None or self.vector_count == 0:
            return None
        mean = self.vector_sum / self.vector_count
        norm = float(np.linalg.norm(mean))
        if norm == 0.0 or not math.isfinite(norm):
            return None
        return (mean / norm).tolist()


def merge_partials(a: DocPartial, b: DocPartial) -> DocPartial:
    return a.merge(b)


def fold_documents(rows: Any, doc_size_limit: int) -> tuple[dict[str, DocPartial], int]:
    """Fold scanned rows into one partial per document_id, and count the rows.

    The chunk index does not hold the document name, so partial.source stays empty and no duplicates are collapsed.
    """
    documents: dict[str, DocPartial] = {}
    scanned = 0
    for row in rows:
        scanned += 1
        key = clean_str(row.get("document_id")) or f"_chunk_{row['chunk_id']}"
        partial = documents.get(key)
        if partial is None:
            partial = documents[key] = DocPartial()
        text = row.get("text")
        partial.add_text(
            chunk_order(row.get("chunk_seq")),
            str(row["chunk_id"]),
            text if isinstance(text, str) else "",
            doc_size_limit,
        )
        partial.add_vector(extract_vector(row.get("vector")))
    return documents, scanned


def collapse_duplicates(
    documents: list[tuple[str, DocPartial]],
) -> tuple[list[tuple[str, DocPartial]], list[tuple[str, DocPartial]]]:
    """Drop later documents with the same source name and identical content"""
    kept: list[tuple[str, DocPartial]] = []
    collapsed: list[tuple[str, DocPartial]] = []
    seen: set[tuple[str, str]] = set()
    for key, partial in documents:
        if partial.source is not None:
            signature = (partial.source, partial.fingerprint())
            if signature in seen:
                collapsed.append((key, partial))
                continue
            seen.add(signature)
        kept.append((key, partial))
    return kept, collapsed


def build_document_corpus(
    documents: dict[str, DocPartial],
    scanned: int,
    sample_rate: float,
    doc_size_limit: int,
) -> tuple[list[CorpusChunk], dict[str, int], dict[str, str]]:
    """Document entries and loader stats from the merged partials; the third value maps a collapsed key to its name."""
    unique, collapsed = collapse_duplicates(sorted(documents.items()))
    selected = sample_items(unique, sample_rate)
    result: list[CorpusChunk] = []
    dropped = 0
    for key, partial in selected:
        embedding = partial.pooled_vector()
        if embedding is None:
            dropped += 1
            continue
        result.append(
            CorpusChunk(
                chunk_id=key,
                doc_id=key,
                source_id=key,
                text=partial.joined_text(doc_size_limit),
                embedding=embedding,
                source=partial.source,
            )
        )
    stats = {
        "chunks_scanned": scanned,
        "documents_found": len(documents),
        "duplicates_collapsed": len(collapsed),
        "sampled_out": len(unique) - len(selected),
        "dropped_no_vector": dropped,
        "returned": len(result),
    }
    return result, stats, {key: partial.source or key for key, partial in collapsed}


def flat_row(row: dict[str, Any], doc_size_limit: int) -> dict[str, Any]:
    """Row reduced to what chunk mode keeps, with the text cut to the size limit (so the driver holds less)."""
    text = row.get("text")
    return {
        "chunk_id": str(row["chunk_id"]),
        "text": (text if isinstance(text, str) else "")[:doc_size_limit],
        "vector": extract_vector(row.get("vector")),
        "document_id": clean_str(row.get("document_id")),
    }


def build_flat_corpus(
    rows: list[dict[str, Any]], sample_rate: float
) -> list[CorpusChunk]:
    """Chunk entries named chunk_<n> / doc_<n> by position in chunk id order, so a rescan numbers them the same."""
    ordered = sorted(rows, key=lambda r: r["chunk_id"])
    selected = sample_items(ordered, sample_rate)
    return [
        CorpusChunk(
            chunk_id=f"chunk_{i}",
            doc_id=f"doc_{i}",
            text=row["text"],
            embedding=row["vector"],
            source_id=row["document_id"],
        )
        for i, row in enumerate(selected)
    ]


def document_partition(
    slice_ids: Iterable[int],
    cfg: TaxonomyJobConfig,
    reader: RowReader | None = None,
    prepare: bool = True,
) -> Iterator[tuple[str, DocPartial]]:
    if prepare:
        prepare_executor(cfg)
    read = reader or read_slice
    for slice_id in slice_ids:
        documents, scanned = fold_documents(
            read(cfg, slice_id), cfg.taxonomy.doc_size_limit
        )
        logger.info(
            "slice %d/%d: %d chunks, %d documents",
            slice_id,
            cfg.slices,
            scanned,
            len(documents),
        )
        yield from documents.items()


def flat_partition(
    slice_ids: Iterable[int],
    cfg: TaxonomyJobConfig,
    reader: RowReader | None = None,
    prepare: bool = True,
) -> Iterator[dict[str, Any]]:
    """Chunk rows of the slices in this Spark partition, reduced to what chunk mode keeps."""
    if prepare:
        prepare_executor(cfg)
    read = reader or read_slice
    for slice_id in slice_ids:
        for row in read(cfg, slice_id):
            yield flat_row(row, cfg.taxonomy.doc_size_limit)


def scan_documents(sc: Any, cfg: TaxonomyJobConfig) -> dict[str, DocPartial]:
    return dict(
        sc.parallelize(range(cfg.slices), cfg.slices)
        .mapPartitions(lambda ids: document_partition(ids, cfg))
        .reduceByKey(merge_partials, cfg.slices)
        .collect()
    )


def scan_flat(sc: Any, cfg: TaxonomyJobConfig) -> list[dict[str, Any]]:
    return (
        sc.parallelize(range(cfg.slices), cfg.slices)
        .mapPartitions(lambda ids: flat_partition(ids, cfg))
        .collect()
    )


def load_corpus(
    sc: Any,
    cfg: TaxonomyJobConfig,
    documents_scan: Callable[[], dict[str, DocPartial]] | None = None,
    flat_scan: Callable[[], list[dict[str, Any]]] | None = None,
) -> tuple[list[CorpusChunk], str, dict[str, int]]:
    tax = cfg.taxonomy
    scan_docs = documents_scan or (lambda: scan_documents(sc, cfg))
    scan_chunks = flat_scan or (lambda: scan_flat(sc, cfg))

    def load_flat() -> tuple[list[CorpusChunk], str, dict[str, int]]:
        rows = scan_chunks()
        entries = build_flat_corpus(rows, tax.sample_rate)
        logger.info("Flat load complete: %d chunks", len(entries))
        return entries, "chunks", {}

    if tax.level == "document" and not cfg.fields.document_id:
        logger.warning(
            "Document level requested but no document_id field is mapped; loading chunks"
        )
    if tax.level != "document" or not cfg.fields.document_id:
        return load_flat()

    partials = scan_docs()
    scanned = sum(len(p.texts) for p in partials.values())
    entries, stats, _ = build_document_corpus(
        partials, scanned, tax.sample_rate, tax.doc_size_limit
    )
    if tax.min_document_threshold > 0 and len(entries) < tax.min_document_threshold:
        logger.info(
            "Document mode yielded %d valid documents, below threshold of %d; "
            "falling back to chunk-based mode",
            len(entries),
            tax.min_document_threshold,
        )
        return load_flat()
    logger.info(
        "Document load complete: %d chunks scanned, %d documents found, %d duplicates collapsed, "
        "%d sampled out, %d dropped without a valid vector, %d returned",
        stats["chunks_scanned"],
        stats["documents_found"],
        stats["duplicates_collapsed"],
        stats["sampled_out"],
        stats["dropped_no_vector"],
        stats["returned"],
    )
    return entries, "documents", stats
