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

"""The taxonomy report: document object and index record, built using shared analytics utilities."""

from datetime import datetime
from typing import Any

from rag_accelerator.spark.utils.analytics.report import (
    build_index_record,
    build_report_document,
    build_report_metadata,
    iso_timestamp,
)

from .models import TaxonomyNode, TaxonomyReport

REPORT_TYPE = "taxonomy"
S3_REPORT_TYPE = REPORT_TYPE
INDEX_REPORT_TYPE = REPORT_TYPE

timestamp = iso_timestamp


def flatten_nodes(node: TaxonomyNode, parent_id: str | None = None) -> list[dict]:
    rows: list[dict] = [
        {
            "node_id": node.node_id,
            "level": node.level,
            "theme_title": node.theme_title,
            "size": node.size,
            "keywords": node.keywords or [],
            "parent_id": parent_id or "",
            "source_ids": node.source_ids,
        }
    ]
    for child in node.children:
        rows.extend(flatten_nodes(child, parent_id=node.node_id))
    return rows


def flat_nodes(report: TaxonomyReport) -> list[dict]:
    """Virtual root first, then every node depth-first with its parent id."""
    rows = [
        {
            "node_id": "root",
            "level": 0,
            "theme_title": report.root_theme_title or "Corpus Overview",
            "size": sum(c.size for c in report.root_children),
            "keywords": [],
            "parent_id": "",
            "source_ids": report.source_ids,
        }
    ]
    for child in report.root_children:
        rows.extend(flatten_nodes(child, parent_id="root"))
    return rows


MAX_DESCRIPTION_KEYWORDS = 20


def format_taxonomy_for_description(report: TaxonomyReport) -> str:
    """Format the taxonomy as an indented bulleted topic tree followed by one keyword line.

    The keywords of all nodes are merged, shallowest level first so that top-level
    topics are never crowded out, de-duplicated and limited to MAX_DESCRIPTION_KEYWORDS.
    """
    if not report.root_children:
        return ""

    lines: list[str] = ["The knowledge base covers the following topics:"]
    node_keywords: list[tuple[int, list[str]]] = []
    for node in report.root_children:
        _render_node(node, lines, node_keywords)

    text = "\n".join(lines)
    ordered = (kw for _, kws in sorted(node_keywords, key=lambda p: p[0]) for kw in kws)
    top = list(dict.fromkeys(ordered))[:MAX_DESCRIPTION_KEYWORDS]
    if top:
        text += f"\n\nKeywords: {', '.join(top)}"
    return text


def _render_node(
    node: TaxonomyNode, lines: list[str], node_keywords: list[tuple[int, list[str]]]
) -> None:
    """Recursively append a node and its descendants as indented bullet lines,
    recording each node's keywords with its level.
    """
    lines.append(f"{'  ' * (node.level - 1)}- {node.theme_title}")
    node_keywords.append((node.level, node.keywords or []))
    for child in node.children:
        _render_node(child, lines, node_keywords)


def build_taxonomy_data(report: TaxonomyReport) -> dict[str, Any]:
    """Taxonomy-specific data payload."""
    return {
        "taxonomy_total_chunks": report.total_chunks,
        "taxonomy_max_levels": report.max_levels,
        "taxonomy_nodes": flat_nodes(report),
    }


def report_document(
    report: TaxonomyReport,
    index_name: str,
    report_version: str,
    generated_at: datetime,
) -> dict[str, Any]:
    """The taxonomy report object saved on S3."""
    metadata = build_report_metadata(
        index_name=index_name,
        report_type=S3_REPORT_TYPE,
        report_version=report_version,
        generated_at=generated_at,
    )
    return build_report_document(metadata, build_taxonomy_data(report))


def index_record(
    data_path: str,
    report_version: str,
    generated_at: datetime,
    description: str = "",
) -> dict[str, Any]:
    """The row saved in the analytics collection or index; data_path points to the S3 report."""
    return build_index_record(
        report_type=INDEX_REPORT_TYPE,
        data_path=data_path,
        report_version=report_version,
        generated_at=generated_at,
        status="success",
        description=description,
    )
