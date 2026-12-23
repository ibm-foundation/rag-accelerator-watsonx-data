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

from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_DOMAIN_DESCRIPTION = "a general knowledge base"


class TaxonomyConfig(BaseModel):
    level: Literal["chunk", "document"] = Field(
        default="document",
        description=(
            "Unit that is clustered. 'document' groups chunks per document_id "
            "and needs a 'document_id' field in the field map, otherwise the run falls "
            "back to chunks. 'chunk' clusters individual chunks. The document_id "
            "is recorded as the source id of the entries in either mode"
        ),
    )

    sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of the corpus to sample for taxonomy generation. In document "
            "level whole documents are sampled after grouping their chunks. "
            "Otherwise individual chunks are sampled"
        ),
    )

    domain_description: str | None = Field(
        default=None,
        description=(
            "Optional short description of the corpus domain injected into LLM "
            "system prompts. When unset it is inferred from the corpus with one extra "
            "LLM call. Examples: 'IBM watsonx.data and Watson Studio documentation', "
            "'AWS re:Invent 2025 conference website'"
        ),
    )

    doc_size_limit: int = Field(
        default=50000,
        ge=1,
        description=(
            "Maximum number of characters to retain. In document level this applies "
            "per document to the concatenated chunk texts. Otherwise it applies per "
            "chunk"
        ),
    )

    min_document_threshold: int = Field(
        default=20,
        ge=2,
        description=(
            "Minimum number of unique documents required to use document-level "
            "taxonomy. If the number of documents is below this threshold, the "
            "pipeline automatically falls back to chunk-based taxonomy."
        ),
    )

    window_size: int = Field(
        default=10000,
        ge=1,
        description="Number of chunks to fetch per pagination window",
    )

    max_levels: int = Field(
        default=4,
        ge=1,
        description="Maximum depth of the taxonomy tree (not counting virtual root)",
    )

    max_branches: int = Field(
        default=6,
        ge=2,
        description="Maximum number of children per node when splitting",
    )

    min_node_size_to_split: int = Field(
        default=40,
        ge=2,
        description="Nodes with fewer chunks than this are never split further",
    )

    min_child_size: int = Field(
        default=10,
        ge=1,
        description=(
            "Minimum chunks per child after a split. Smaller clusters are folded "
            "into the nearest remaining sibling"
        ),
    )

    min_merge_similarity: float = Field(
        default=0.95,
        ge=-1.0,
        le=1.0,
        description=(
            "An undersized group merges into its nearest sibling only if the cosine "
            "similarity between their centroids (on the original embeddings) is at "
            "least this value. Otherwise a recursive split is rejected and the parent "
            "stays a leaf, and an undersized cluster in the hdbscan hierarchy is left "
            "unassigned. -1.0 disables the check"
        ),
    )

    hierarchy_method: Literal["kmeans", "hdbscan"] = Field(
        default="kmeans",
        description=(
            "How the tree is built. 'kmeans' recursively splits all chunks. 'hdbscan' "
            "uses the HDBSCAN clusters as leaves and joins related clusters bottom-up "
            "by agglomerative clustering of their centroids"
        ),
    )

    min_split_silhouette: float = Field(
        default=0.1,
        ge=-1.0,
        le=1.0,
        description=(
            "Minimum silhouette score required to split a node. Below this the node "
            "is considered homogeneous and stays a leaf"
        ),
    )

    reassign_noise: bool = Field(
        default=True,
        description=(
            "Assign HDBSCAN noise chunks to their nearest cluster when they are "
            "about as similar to its centroid as the cluster's own members"
        ),
    )

    noise_reassign_percentile: float = Field(
        default=10.0,
        ge=0.0,
        le=100.0,
        description=(
            "A noise chunk joins its nearest cluster only if its cosine similarity to "
            "that centroid is at least this percentile of the members' own similarities"
        ),
    )

    min_keyword_node_coverage: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "A term must occur in at least this share of a node's distinct source "
            "documents (and in at least two, for nodes with two or more documents) to "
            "be a keyword. Excludes example data confined to a few documents"
        ),
    )

    ubiquitous_prefix_ratio: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description=(
            "A leading word shared by at least this fraction of all non-root labels "
            "(typically the product name) is stripped from them when at least two "
            "words remain. 1.0 disables"
        ),
    )

    max_label_words: int = Field(
        default=6,
        ge=2,
        description="Labels with more words than this are rejected and regenerated once",
    )

    max_label_code_tokens: int = Field(
        default=1,
        ge=0,
        description=(
            "Labels with more than this many all-caps words of five or more letters "
            "(data types, keywords, parameter names) are rejected and regenerated once"
        ),
    )

    generic_label_words: list[str] = Field(
        default_factory=lambda: [
            "overview",
            "introduction",
            "documentation",
            "management",
            "operations",
            "resources",
            "information",
            "content",
            "details",
            "general",
            "miscellaneous",
            "product",
            "products",
            "other",
            "various",
            "configuration",
            "administration",
            "setup",
            "service",
            "services",
            "tools",
            "features",
            "concepts",
            "reference",
            "guide",
            "guides",
            "usage",
            "support",
        ],
        description=(
            "Words too generic to name a topic on their own. A label made only of "
            "these words is rejected and regenerated once"
        ),
    )

    min_chunk_chars: int = Field(
        default=50,
        ge=0,
        description="Chunks shorter than this many characters are excluded from clustering",
    )

    min_alpha_ratio: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum fraction of non-whitespace characters that must be letters. "
            "Chunks below this (numeric tables, markup, code fragments) are excluded"
        ),
    )

    use_genai_labels: bool = Field(
        default=True,
        description="Use LLM to generate human-readable theme labels",
    )

    label_sample_size: int = Field(
        default=20,
        ge=1,
        description="Number of document excerpts to include in each LLM labeling prompt",
    )

    label_excerpt_chars: int = Field(
        default=500,
        ge=50,
        description="Each document excerpt in a leaf labeling prompt is cut to this length",
    )

    umap_n_neighbors: int | None = Field(
        default=None,
        ge=2,
        description="UMAP n_neighbors parameter (None = auto-calculated from data size)",
    )

    umap_n_components: int | None = Field(
        default=None,
        ge=2,
        description="UMAP n_components parameter (None = auto-calculated from feature count)",
    )

    hdbscan_min_cluster_size: int | None = Field(
        default=None,
        ge=2,
        description="HDBSCAN min_cluster_size (None = auto-calculated from data size)",
    )

    cluster_selection_method: Literal["leaf", "eom"] = Field(
        default="leaf",
        description=(
            "HDBSCAN cluster selection. 'leaf' gives many fine-grained clusters, "
            "'eom' fewer, larger and more stable ones"
        ),
    )

    hdbscan_min_samples: int | None = Field(
        default=None,
        ge=1,
        description="HDBSCAN min_samples (None = auto-calculated from min_cluster_size)",
    )
