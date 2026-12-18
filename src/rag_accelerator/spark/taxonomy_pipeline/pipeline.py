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

"""Driver-side taxonomy pipeline: build the tree, label it and account for every entry."""

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from rag_accelerator.spark.common.llm.models import LLMProtocol
from rag_accelerator.spark.utils.analytics.corpus_scan import CorpusChunk

from .builder import TaxonomyBuilder
from .config import TaxonomyConfig
from .labeler import TaxonomyLabeler
from .models import TaxonomyNode, TaxonomyReport
from .naming import infer_canonical_names

logger = logging.getLogger(__name__)

UNKNOWN_REASON = "unknown"


def roll_up_sources(
    nodes: list[TaxonomyNode],
    source_id_map: dict[str, str | None],
) -> list[str]:
    """Fill source_ids on every node bottom-up; returns the sorted union over nodes."""
    all_ids: set[str] = set()
    for node in nodes:
        if node.children:
            found_ids = set(roll_up_sources(node.children, source_id_map))
        else:
            found_ids = {
                sid
                for doc_id in node.document_ids
                if (sid := source_id_map.get(doc_id))
            }
        node.source_ids = sorted(found_ids)
        all_ids |= found_ids
    return sorted(all_ids)


def build_accounting(
    documents: list[dict],
    size_in_taxonomy: int,
    loader_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Count loaded entries by outcome and check that the totals reconcile.

    Every loaded entry is either in a leaf or unassigned with one reason, and the number in leaves must equal the
    combined size of the top-level branches. With loader stats, the documents found in the index must also equal
    collapsed duplicates, sampled out, dropped without a vector and loaded entries.
    """
    by_reason = Counter(
        d["unassigned_reason"] for d in documents if d["leaf_node_id"] is None
    )
    in_taxonomy = sum(d["leaf_node_id"] is not None for d in documents)
    unassigned = sum(by_reason.values())
    reconciled = in_taxonomy == size_in_taxonomy and (
        in_taxonomy + unassigned == len(documents)
    )
    accounting: dict[str, Any] = {
        "loaded": len(documents),
        "in_taxonomy": in_taxonomy,
        "unassigned": unassigned,
        "unassigned_by_reason": dict(by_reason),
    }
    if loader_stats and "documents_found" in loader_stats:
        accounting["loader"] = loader_stats
        reconciled = reconciled and (
            loader_stats["documents_found"]
            == loader_stats["duplicates_collapsed"]
            + loader_stats["sampled_out"]
            + loader_stats["dropped_no_vector"]
            + len(documents)
        )
    accounting["reconciled"] = reconciled
    return accounting


def collect_leaves(root: TaxonomyNode) -> dict[str, str]:
    """doc_id -> node_id of the leaf holding it."""
    assignments: dict[str, str] = {}

    def visit(node: TaxonomyNode) -> None:
        if not node.children:
            for doc_id in node.document_ids:
                assignments[doc_id] = node.node_id
        else:
            for child in node.children:
                visit(child)

    for child in root.children:
        visit(child)
    return assignments


async def run_pipeline(
    chunks: list[CorpusChunk],
    config: TaxonomyConfig,
    unit: str,
    loader_stats: dict[str, int],
    llm: LLMProtocol | None,
    version: str,
) -> TaxonomyReport:
    """Build, label and account for the loaded entries.

    unit is documents or chunks. llm may be None only when config.use_genai_labels is off.
    """
    if config.use_genai_labels and llm is None:
        raise ValueError("use_genai_labels needs an llm")
    builder = TaxonomyBuilder()
    root = builder.build(chunks, config)
    logger.info("Taxonomy tree built (max_levels=%d)", config.max_levels)

    canonical_names = infer_canonical_names([c.text for c in chunks])
    logger.info("Inferred %d canonical names", len(canonical_names))

    labeler = TaxonomyLabeler(
        llm,  # type: ignore[arg-type]
        domain_description=config.domain_description,
    )
    description_source = "configured"
    if config.use_genai_labels and not config.domain_description:
        await labeler.infer_domain_description(root, canonical_names)
        description_source = "inferred"
    root = await labeler.label(root, config, canonical_names)
    logger.info("Taxonomy labeling complete")

    source_map = {c.doc_id: c.source for c in chunks}
    source_id_map = {c.doc_id: c.source_id for c in chunks}
    leaf_assignments = collect_leaves(root)
    report_source_ids = roll_up_sources(root.children, source_id_map)

    documents = []
    for c in chunks:
        leaf_node_id = leaf_assignments.get(c.doc_id)
        reason = (
            None
            if leaf_node_id is not None
            else builder.unassigned.get(c.doc_id, UNKNOWN_REASON)
        )
        documents.append(
            {
                "doc_id": c.doc_id,
                "source_id": source_id_map.get(c.doc_id),
                "source": source_map.get(c.doc_id),
                "leaf_node_id": leaf_node_id,
                "unassigned_reason": reason,
            }
        )

    chunks_in_taxonomy = sum(c.size for c in root.children)
    accounting = build_accounting(documents, chunks_in_taxonomy, dict(loader_stats))
    if not accounting["reconciled"]:
        logger.warning("Taxonomy accounting does not reconcile: %s", accounting)

    # in document mode the entries are documents, so the chunk count is what the loader scanned
    total_chunks = loader_stats.get("chunks_scanned", len(chunks))
    distinct_source_ids = {c.source_id for c in chunks if c.source_id}
    if unit == "documents":
        total_docs = len(chunks)
    elif distinct_source_ids:
        total_docs = len(distinct_source_ids)
    else:
        total_docs = len({c.doc_id for c in chunks})

    return TaxonomyReport(
        version=version,
        timestamp=datetime.now(timezone.utc),
        total_chunks=total_chunks,
        total_documents=total_docs,
        max_levels=config.max_levels,
        root_theme_title=root.theme_title,
        root_children=root.children,
        source_ids=report_source_ids,
        documents=documents,
        metadata={
            "unit": unit,
            "chunks_loaded": len(chunks),
            "chunks_in_taxonomy": chunks_in_taxonomy,
            "chunks_filtered": builder.stats.get("chunks_filtered", 0),
            "chunks_noise": builder.stats.get("chunks_noise", 0),
            "accounting": accounting,
            "sample_rate": config.sample_rate,
            "max_levels": config.max_levels,
            "max_branches": config.max_branches,
            "use_genai_labels": config.use_genai_labels,
            "domain_description": labeler.domain_description,
            "domain_description_source": description_source,
        },
    )
