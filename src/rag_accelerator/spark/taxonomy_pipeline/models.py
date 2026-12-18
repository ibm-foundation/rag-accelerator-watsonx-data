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

"""Taxonomy tree and report models, copied from core's rag_accelerator_core.models.analyzers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class TaxonomyNode(BaseModel):
    node_id: str = Field(
        description="Unique identifier for this node (level-index path)"
    )
    level: int = Field(
        ge=0, description="Depth level in the taxonomy tree (0 = virtual root)"
    )
    theme_title: str = Field(
        default="", description="LLM-generated theme label for this node"
    )
    size: int = Field(ge=0, description="Number of corpus chunks in this subtree")
    keywords: list[str] = Field(
        default_factory=list, description="Representative keywords for this node"
    )
    keyword_coverage: dict[str, float] = Field(
        default_factory=dict,
        exclude=True,
        description="Share of the node's source documents containing each keyword",
    )
    sample_doc_ids: list[str] = Field(
        default_factory=list, description="Sample document IDs in this node"
    )
    sample_texts: list[str] = Field(
        default_factory=list,
        description="Sample document text excerpts for LLM labeling",
    )
    document_ids: list[str] = Field(
        default_factory=list,
        description="Document IDs assigned to this node (populated for leaf nodes)",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Sorted distinct source IDs of the documents in this subtree",
    )
    children: list["TaxonomyNode"] = Field(
        default_factory=list, description="Child nodes"
    )


TaxonomyNode.model_rebuild()


class TaxonomyReport(BaseModel):
    version: str = Field(description="Report version identifier")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="When the report was generated",
    )
    total_chunks: int = Field(
        ge=0, description="Total number of corpus chunks processed"
    )
    total_documents: int = Field(
        default=0,
        ge=0,
        description="Total number of distinct corpus documents processed",
    )
    max_levels: int = Field(ge=1, description="Maximum depth of the taxonomy tree")
    root_theme_title: str = Field(
        default="",
        description="LLM-generated theme label for the top-level corpus theme",
    )
    root_children: list[TaxonomyNode] = Field(
        default_factory=list,
        description="Top-level taxonomy nodes (children of virtual root)",
    )
    source_ids: list[str] = Field(
        default_factory=list,
        description="Sorted distinct source IDs across the whole corpus",
    )
    documents: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Flat document membership entries ({doc_id, source, leaf_node_id})",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata (config, timing, etc.)"
    )
