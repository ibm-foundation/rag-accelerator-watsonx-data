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

import logging
from typing import Any

import numpy as np

from rag_accelerator.spark.taxonomy_pipeline.config import TaxonomyConfig
from rag_accelerator.spark.taxonomy_pipeline.exceptions import TaxonomyBuildError
from rag_accelerator.spark.taxonomy_pipeline.models import TaxonomyNode
from rag_accelerator.spark.utils.analytics.corpus_scan import CorpusChunk
from rag_accelerator.spark.utils.analytics.engine import (
    HDBSCANClusterer,
    UMAPReducer,
)

logger = logging.getLogger(__name__)

_MAX_GROUP_SHARE = 0.5


class _KeywordScorer:
    """Coverage-weighted TF-IDF keyword scorer over the whole clustered corpus.

    A term qualifies as a node keyword only when it occurs in a minimum share of the
    node's distinct source documents, so example data confined to one or two
    documents is excluded. Qualifying terms are ranked by that coverage times the
    corpus-wide inverse document frequency times log(1 + mean term frequency per
    node entry), so terms common everywhere score near zero and a sentence repeated
    once across many pages does not outrank the terms the pages are about. Only
    alphabetic tokens of three or more letters are considered, which excludes
    identifiers, numbers and snake_case names.
    """

    TOKEN_PATTERN = r"(?u)\b[A-Za-z][A-Za-z]{2,}\b"

    def __init__(
        self,
        texts: list[str],
        noise: frozenset[str],
        doc_ids: list[str] | None = None,
        min_coverage: float = 0.15,
    ) -> None:
        from sklearn.feature_extraction.text import CountVectorizer

        vectorizer = CountVectorizer(
            stop_words="english",
            token_pattern=self.TOKEN_PATTERN,
            lowercase=True,
            min_df=2,
            max_features=20000,
        )
        self._counts = vectorizer.fit_transform(texts).tocsr()
        self._terms = vectorizer.get_feature_names_out()
        n_docs = self._counts.shape[0]
        doc_freq = np.asarray((self._counts > 0).sum(axis=0)).ravel()
        self._idf = np.log((n_docs + 1) / (doc_freq + 1))
        self._noise = noise
        self._min_coverage = min_coverage
        self._doc_ids = (
            np.unique(doc_ids, return_inverse=True)[1]
            if doc_ids is not None
            else np.arange(n_docs)
        )

    def _coverage(self, indices: np.ndarray) -> tuple[np.ndarray, int]:
        """Share of the node's distinct documents containing each term, and their count."""
        from scipy.sparse import csr_matrix

        present = (self._counts[indices] > 0).astype(np.float32)
        _, group = np.unique(self._doc_ids[indices], return_inverse=True)
        n_groups = int(group.max()) + 1
        grouping = csr_matrix(
            (np.ones(len(indices), dtype=np.float32), (group, np.arange(len(indices)))),
            shape=(n_groups, len(indices)),
        )
        doc_hits = np.asarray(((grouping @ present) > 0).sum(axis=0)).ravel()
        return doc_hits / n_groups, n_groups

    def top_keywords_with_coverage(
        self, indices: np.ndarray, top_n: int = 5
    ) -> list[tuple[str, float]]:
        """Return the most distinctive terms and their document coverage in the node."""
        coverage, n_groups = self._coverage(indices)
        term_freq = np.asarray(self._counts[indices].sum(axis=0)).ravel()
        required = min(n_groups, max(2, int(np.ceil(self._min_coverage * n_groups))))
        sustained = np.log1p(term_freq / len(indices))
        scores = coverage * self._idf * sustained + 1e-6 * np.log1p(term_freq)
        scores[coverage * n_groups < required - 1e-9] = 0.0

        results: list[tuple[str, float]] = []
        for i in np.argsort(scores)[::-1]:
            if scores[i] <= 0:
                break
            term = str(self._terms[i])
            if term in self._noise:
                continue
            results.append((term, float(coverage[i])))
            if len(results) == top_n:
                break
        return results

    def top_keywords(self, indices: np.ndarray, top_n: int = 5) -> list[str]:
        """Return the most distinctive terms for the chunks at the given indices."""
        return [t for t, _ in self.top_keywords_with_coverage(indices, top_n)]


class TaxonomyBuilder:
    """Builds an unlabeled n-ary taxonomy tree from corpus chunk embeddings.

    Applies UMAP dimensionality reduction followed by HDBSCAN flat clustering,
    then recursively splits clusters into an n-ary hierarchy via silhouette-
    optimised MiniBatchKMeans. Returns the virtual root TaxonomyNode whose
    children are the top-level taxonomy branches.

    After build() the chunk accounting of the last run is available in stats:
    chunks_filtered (dropped as low-information) and chunks_noise (left unassigned
    by clustering). unassigned maps the doc_id of every entry kept out of the tree
    to the reason: filtered_short, filtered_low_alpha, no_embedding, noise or
    small_cluster (an undersized cluster too dissimilar to merge, hdbscan hierarchy).
    """

    REASON_FILTERED_SHORT = "filtered_short"
    REASON_FILTERED_LOW_ALPHA = "filtered_low_alpha"
    REASON_NO_EMBEDDING = "no_embedding"
    REASON_NOISE = "noise"
    REASON_SMALL_CLUSTER = "small_cluster"

    def __init__(self) -> None:
        self.stats: dict[str, int] = {}
        self.unassigned: dict[str, str] = {}

    def build(self, chunks: list[CorpusChunk], config: TaxonomyConfig) -> TaxonomyNode:
        """Build the taxonomy tree.

        Args:
            chunks: Corpus chunks loaded by CorpusTaxonomyLoader.
            config: Taxonomy configuration controlling depth, branching, and
                UMAP / HDBSCAN parameters.

        Returns:
            Virtual root TaxonomyNode (level 0). Actual taxonomy starts at its
            children (level 1).
        """
        self.unassigned = {}
        informative = self._filter_low_information(chunks, config)
        kept_ids = {id(c) for c in informative}
        for c in chunks:
            if id(c) not in kept_ids:
                self.unassigned[c.doc_id] = (
                    self._low_information_reason(c.text, config)
                    or self.REASON_FILTERED_SHORT
                )
        embeddings, valid_chunks = self._prepare_embeddings(informative)
        valid_ids = {id(c) for c in valid_chunks}
        for c in informative:
            if id(c) not in valid_ids:
                self.unassigned[c.doc_id] = self.REASON_NO_EMBEDDING
        n_samples, n_features = embeddings.shape
        logger.info(
            "Building taxonomy from %d chunks (%d features)", n_samples, n_features
        )

        params = self._calculate_scale_params(n_samples, n_features, config)
        reduced = self._reduce_dimensions(embeddings, params)
        flat_labels = self._cluster(reduced, params)

        unique_labels = [lbl for lbl in np.unique(flat_labels) if lbl != -1]
        if not unique_labels:
            raise TaxonomyBuildError(
                "HDBSCAN produced no clusters (all noise). Adjust parameters in "
                "TaxonomyConfig, or ensure the corpus contains enough documents."
            )

        metadata = [{"doc_id": c.doc_id, "text": c.text} for c in valid_chunks]

        noise_before = int(np.sum(flat_labels == -1))
        if config.reassign_noise and noise_before:
            flat_labels = self._reassign_noise(
                embeddings, flat_labels, config.noise_reassign_percentile
            )

        valid_cluster_indices = np.where(flat_labels != -1)[0]
        for i in np.where(flat_labels == -1)[0]:
            self.unassigned[valid_chunks[int(i)].doc_id] = self.REASON_NOISE
        self.stats = {
            "chunks_filtered": len(chunks) - len(informative),
            "chunks_noise": int(np.sum(flat_labels == -1)),
        }

        logger.info(
            "Chunk accounting: loaded=%d, informative=%d, noise=%d, "
            "noise_reassigned=%d, in_taxonomy=%d",
            len(chunks),
            n_samples,
            noise_before,
            noise_before - int(np.sum(flat_labels == -1)),
            len(valid_cluster_indices),
        )

        keyword_scorer = self._build_keyword_scorer(
            [metadata[i]["text"] for i in range(n_samples)],
            [metadata[i]["doc_id"] for i in range(n_samples)],
            config.min_keyword_node_coverage,
        )

        if config.hierarchy_method == "hdbscan":
            root, rejected = self._build_hdbscan_tree(
                embeddings=reduced,
                labels=flat_labels,
                metadata=metadata,
                active_global_indices=valid_cluster_indices,
                max_levels=config.max_levels,
                max_branches=config.max_branches,
                min_node_size=config.min_node_size_to_split,
                min_child_size=config.min_child_size,
                min_silhouette=config.min_split_silhouette,
                keyword_scorer=keyword_scorer,
                grouping_embeddings=embeddings,
                min_merge_similarity=config.min_merge_similarity,
            )
            for i in rejected:
                self.unassigned[metadata[int(i)]["doc_id"]] = self.REASON_SMALL_CLUSTER
            self.stats["chunks_noise"] += len(rejected)
        else:
            root = self._build_tree(
                embeddings=reduced,
                labels=flat_labels,
                metadata=metadata,
                active_global_indices=valid_cluster_indices,
                level=0,
                max_levels=config.max_levels,
                max_branches=config.max_branches,
                node_id="root",
                min_node_size=config.min_node_size_to_split,
                min_child_size=config.min_child_size,
                min_silhouette=config.min_split_silhouette,
                keyword_scorer=keyword_scorer,
                gate_embeddings=embeddings,
                min_merge_similarity=config.min_merge_similarity,
            )

        if root is None:
            raise TaxonomyBuildError(
                "Failed to construct taxonomy tree: tree builder returned None."
            )

        return root

    @classmethod
    def _build_keyword_scorer(
        cls,
        texts: list[str],
        doc_ids: list[str] | None = None,
        min_coverage: float = 0.15,
    ) -> "_KeywordScorer | None":
        """Fit the corpus-wide scorer; None when the corpus is unsuitable."""
        try:
            return _KeywordScorer(texts, cls._KEYWORD_NOISE, doc_ids, min_coverage)
        except ValueError:
            logger.warning(
                "Corpus-wide keyword scoring unavailable; using per-node TF-IDF"
            )
            return None

    @staticmethod
    def _reassign_noise(
        embeddings: np.ndarray, flat_labels: np.ndarray, percentile: float
    ) -> np.ndarray:
        """Assign noise chunks (label -1) to the nearest cluster centroid.

        A noise chunk is accepted only when its cosine similarity to that centroid is
        at least the given percentile of the cluster members' own similarities, so
        outliers stay excluded. Uses the original embeddings, not the UMAP projection.
        """
        from sklearn.metrics.pairwise import cosine_similarity

        cluster_ids = [int(c) for c in np.unique(flat_labels) if c != -1]
        noise_idx = np.where(flat_labels == -1)[0]
        if not cluster_ids or len(noise_idx) == 0:
            return flat_labels

        centroids = []
        thresholds = []
        for cid in cluster_ids:
            members = embeddings[flat_labels == cid]
            centroid = members.mean(axis=0, keepdims=True)
            centroids.append(centroid[0])
            member_sims = cosine_similarity(members, centroid).ravel()
            thresholds.append(np.percentile(member_sims, percentile))

        sims = cosine_similarity(embeddings[noise_idx], np.vstack(centroids))
        best = np.argmax(sims, axis=1)
        best_sim = sims[np.arange(len(noise_idx)), best]
        accepted = best_sim >= np.asarray(thresholds)[best]

        result = flat_labels.copy()
        result[noise_idx[accepted]] = np.asarray(cluster_ids)[best[accepted]]
        return result

    @classmethod
    def _low_information_reason(cls, text: str, config: TaxonomyConfig) -> str | None:
        """Return why the text is too uninformative to cluster, or None if it is fine."""
        stripped = text.strip()
        if len(stripped) < config.min_chunk_chars:
            return cls.REASON_FILTERED_SHORT
        non_space = [c for c in stripped if not c.isspace()]
        if not non_space:
            return cls.REASON_FILTERED_SHORT
        alpha = sum(c.isalpha() for c in non_space)
        if alpha / len(non_space) < config.min_alpha_ratio:
            return cls.REASON_FILTERED_LOW_ALPHA
        return None

    @classmethod
    def _filter_low_information(
        cls, chunks: list[CorpusChunk], config: TaxonomyConfig
    ) -> list[CorpusChunk]:
        """Drop chunks that are too short or have too few letters to carry a topic."""
        kept = [
            c for c in chunks if cls._low_information_reason(c.text, config) is None
        ]
        dropped = len(chunks) - len(kept)
        if dropped:
            logger.info(
                "Low-information filter dropped %d of %d chunks", dropped, len(chunks)
            )
        if not kept:
            logger.warning(
                "Low-information filter removed every chunk; using unfiltered corpus"
            )
            return chunks
        return kept

    @staticmethod
    def _prepare_embeddings(
        chunks: list[CorpusChunk],
    ) -> tuple[np.ndarray, list[CorpusChunk]]:
        valid = [c for c in chunks if c.embedding is not None]
        if not valid:
            raise ValueError(
                "No chunks with valid embeddings found. Ensure embeddings are populated "
                "before building the taxonomy."
            )

        first = valid[0].embedding
        if isinstance(first, dict):
            from sklearn.feature_extraction import DictVectorizer

            vectorizer = DictVectorizer(sparse=True)
            matrix = vectorizer.fit_transform([c.embedding for c in valid])  # type: ignore[arg-type]
            return matrix.toarray().astype(np.float32), valid

        return np.array([c.embedding for c in valid], dtype=np.float32), valid

    @staticmethod
    def _calculate_scale_params(
        n_samples: int, n_features: int, config: TaxonomyConfig
    ) -> dict:
        """Compute UMAP and HDBSCAN parameters, scaling dynamically with data size."""
        if config.umap_n_neighbors is not None:
            n_neighbors = config.umap_n_neighbors
        else:
            n_neighbors = int(np.clip(n_samples // 40, 15, 100))
        n_neighbors = min(n_neighbors, max(2, n_samples - 1))

        if config.umap_n_components is not None:
            n_components = config.umap_n_components
        else:
            n_components = 5
        n_components = min(n_components, max(2, min(n_neighbors - 1, n_samples - 1)))

        if config.hdbscan_min_cluster_size is not None:
            min_cluster_size = config.hdbscan_min_cluster_size
        else:
            min_cluster_size = int(np.clip(n_samples // 80, 5, 150))
        min_cluster_size = min(min_cluster_size, max(2, n_samples))

        if config.hdbscan_min_samples is not None:
            min_samples = config.hdbscan_min_samples
        else:
            min_samples = max(2, min_cluster_size // 4)
        min_samples = min(min_samples, min_cluster_size)

        return {
            "n_neighbors": n_neighbors,
            "n_components": n_components,
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
            "cluster_selection_method": config.cluster_selection_method,
        }

    @staticmethod
    def _reduce_dimensions(embeddings: np.ndarray, params: dict) -> np.ndarray:
        params["min_dist"] = 0.1 if embeddings.shape[0] < 500 else 0.0

        reducer = UMAPReducer()
        reduced = reducer.reduce(embeddings, params)
        logger.info("UMAP reduction: %s → %s", embeddings.shape, reduced.shape)
        return reduced

    @staticmethod
    def _cluster(reduced: np.ndarray, params: dict) -> np.ndarray:
        clusterer = HDBSCANClusterer()
        labels = clusterer.cluster(reduced, params)
        n_clusters = len([lbl for lbl in np.unique(labels) if lbl != -1])
        logger.info("HDBSCAN: %d clusters", n_clusters)
        return labels

    _KEYWORD_NOISE: frozenset[str] = frozenset(
        {
            "html",
            "htm",
            "http",
            "https",
            "www",
            "com",
            "org",
            "net",
            "href",
            "src",
            "img",
            "div",
            "span",
            "nbsp",
            "amp",
            "true",
            "false",
            "null",
            "none",
            "nan",
            "px",
            "css",
            "li",
            "ul",
            "tr",
            "td",
            "th",
            "br",
            "utm",
        }
    )

    @classmethod
    def _extract_keywords(cls, texts: list[str], top_n: int = 5) -> list[str]:
        if not texts:
            return []
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(stop_words="english", max_features=50)
        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return []
        scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
        feature_names = vectorizer.get_feature_names_out()
        top_indices = np.argsort(scores)[::-1]
        results: list[str] = []
        for i in top_indices:
            kw = feature_names[i]
            if not any(ch.isalpha() for ch in kw):
                continue
            if kw.lower() not in cls._KEYWORD_NOISE:
                results.append(kw)
            if len(results) == top_n:
                break
        return results

    @classmethod
    def _find_optimal_splits(
        cls,
        centroids: np.ndarray,
        max_branches: int,
        min_silhouette: float = -1.0,
    ) -> int:
        """Pick the number of children via a down-sampled silhouette pass.

        Returns 1 (no split) when the best raw silhouette is below min_silhouette,
        meaning the node is already homogeneous.
        """
        if len(centroids) <= 2:
            return len(centroids)

        from sklearn.cluster import MiniBatchKMeans
        from sklearn.metrics import silhouette_score

        if len(centroids) > 150:
            np.random.seed(42)
            sample_indices = np.linspace(0, len(centroids) - 1, 150, dtype=int)
            optimized_vecs = centroids[sample_indices]
        else:
            optimized_vecs = centroids

        best_k = 2
        best_score = -np.inf
        limit = min(max_branches + 1, len(optimized_vecs))

        for k in range(2, limit):
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10)
            split_labels = kmeans.fit_predict(optimized_vecs)
            score = silhouette_score(optimized_vecs, split_labels)
            if score > best_score:
                best_score = score
                best_k = k

        if best_score < min_silhouette:
            return 1
        return best_k

    @staticmethod
    def _merge_small_groups(
        node_vecs: np.ndarray,
        split_labels: np.ndarray,
        centers: np.ndarray,
        min_child_size: int,
        gate_vecs: np.ndarray | None = None,
        min_similarity: float = -1.0,
    ) -> tuple[np.ndarray, list[int]]:
        """Reassign points of undersized groups to the nearest remaining group.

        A group is merged only when the cosine similarity between its centroid and
        the nearest remaining group's centroid, both computed on gate_vecs (default
        node_vecs), is at least min_similarity. Returns the new labels and the
        undersized groups that were refused and keep their label.
        """
        from sklearn.metrics.pairwise import cosine_similarity

        counts = np.bincount(split_labels, minlength=len(centers))
        kept = np.where(counts >= min_child_size)[0]
        small = [int(g) for g in np.where((counts > 0) & (counts < min_child_size))[0]]
        if len(kept) == 0 or not small:
            return split_labels, []

        gate = node_vecs if gate_vecs is None else gate_vecs
        kept_centroids = np.vstack([gate[split_labels == k].mean(axis=0) for k in kept])
        merged = split_labels.copy()
        refused: list[int] = []
        for group in small:
            members = split_labels == group
            similarity = float(
                cosine_similarity(
                    gate[members].mean(axis=0, keepdims=True), kept_centroids
                ).max()
            )
            if similarity < min_similarity:
                refused.append(group)
                continue
            sims = cosine_similarity(node_vecs[members], centers[kept])
            merged[members] = kept[np.argmax(sims, axis=1)]
        return merged, refused

    @classmethod
    def _make_node(
        cls,
        embeddings: np.ndarray,
        metadata: list[dict],
        indices: np.ndarray,
        level: int,
        node_id: str,
        keyword_scorer: "_KeywordScorer | None",
    ) -> TaxonomyNode:
        """Create a childless node with representative samples and keywords."""
        from sklearn.metrics.pairwise import cosine_similarity

        node_vecs = embeddings[indices]
        centroid = np.mean(node_vecs, axis=0).reshape(1, -1)
        similarities = cosine_similarity(node_vecs, centroid).flatten()

        sorted_global = indices[np.argsort(similarities)[::-1]]

        sample_doc_ids: list[str] = []
        sample_texts: list[str] = []
        seen: set[str] = set()

        if len(sorted_global) <= 20:
            target_indices = sorted_global
        else:
            step_indices = np.linspace(0, len(sorted_global) - 1, 20, dtype=int)
            target_indices = sorted_global[step_indices]

        for idx in target_indices:
            doc_id = metadata[idx]["doc_id"]
            if doc_id not in seen:
                seen.add(doc_id)
                sample_doc_ids.append(doc_id)
                sample_texts.append(metadata[idx]["text"])

        scored = (
            keyword_scorer.top_keywords_with_coverage(indices) if keyword_scorer else []
        )
        keywords = [t for t, _ in scored] or cls._extract_keywords(sample_texts)
        doc_ids = [metadata[i]["doc_id"] for i in indices]
        return TaxonomyNode(
            node_id=node_id,
            level=level,
            theme_title="",
            size=len(indices),
            keywords=keywords,
            keyword_coverage=dict(scored),
            sample_doc_ids=sample_doc_ids,
            sample_texts=sample_texts,
            document_ids=doc_ids,
            children=[],
        )

    @staticmethod
    def _fold_small_clusters(
        embeddings: np.ndarray,
        indices: np.ndarray,
        assignments: np.ndarray,
        min_size: int,
        gate_embeddings: np.ndarray | None = None,
        min_similarity: float = -1.0,
    ) -> tuple[np.ndarray, list[int]]:
        """Reassign members of clusters below min_size to the nearest remaining cluster.

        Returns the new assignments and the ids of undersized clusters that were
        too dissimilar to any remaining cluster and keep their id.
        """
        ids = np.unique(assignments)
        positions = np.searchsorted(ids, assignments)
        centers = np.vstack(
            [embeddings[indices[assignments == cid]].mean(axis=0) for cid in ids]
        )
        merged, refused = TaxonomyBuilder._merge_small_groups(
            embeddings[indices],
            positions,
            centers,
            min_size,
            None if gate_embeddings is None else gate_embeddings[indices],
            min_similarity,
        )
        return ids[merged], [int(ids[g]) for g in refused]

    @staticmethod
    def _group_clusters(
        embeddings: np.ndarray,
        clusters: list[np.ndarray],
        max_branches: int,
        max_group_share: float = _MAX_GROUP_SHARE,
    ) -> list[list[int]]:
        """Partition clusters into at most max_branches groups of related clusters.

        With few clusters each becomes its own group. Otherwise L2-normalised
        centroids are joined by Ward agglomerative clustering (equivalent to cosine
        geometry, and it avoids peeling off one outlier group). Among the cuts whose
        largest group holds at most max_group_share of the chunks, the one with the
        best silhouette wins; if none qualifies, the most balanced cut is used.
        Groups are ordered by total size, largest first.
        """
        n = len(clusters)
        if n <= max_branches:
            groups = [[i] for i in range(n)]
        else:
            from sklearn.cluster import AgglomerativeClustering
            from sklearn.metrics import silhouette_score

            centroids = np.vstack([embeddings[c].mean(axis=0) for c in clusters])
            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            centroids = centroids / np.where(norms == 0, 1.0, norms)
            sizes = np.array([len(c) for c in clusters], dtype=float)
            total = sizes.sum()

            candidates: list[tuple[float, float, np.ndarray]] = []
            for k in range(2, min(max_branches, n - 1) + 1):
                cut = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
                    centroids
                )
                share = max(sizes[cut == g].sum() for g in np.unique(cut)) / total
                candidates.append((share, silhouette_score(centroids, cut), cut))

            balanced = [c for c in candidates if c[0] <= max_group_share]
            if balanced:
                best = max(balanced, key=lambda c: c[1])
            else:
                best = min(candidates, key=lambda c: c[0])
            best_labels = best[2]
            groups = [
                [i for i in range(n) if best_labels[i] == g]
                for g in np.unique(best_labels)
            ]
        groups.sort(key=lambda g: -sum(len(clusters[i]) for i in g))
        return groups

    @classmethod
    def _build_hdbscan_tree(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        metadata: list[dict],
        active_global_indices: Any,
        max_levels: int,
        max_branches: int,
        min_node_size: int,
        min_child_size: int,
        min_silhouette: float,
        keyword_scorer: "_KeywordScorer | None",
        grouping_embeddings: np.ndarray | None = None,
        min_merge_similarity: float = -1.0,
    ) -> tuple[TaxonomyNode | None, np.ndarray]:
        """Build the hierarchy from HDBSCAN clusters as leaves, joined bottom-up.

        Undersized clusters are folded into the nearest one when similar enough
        (measured on grouping_embeddings); otherwise their indices are returned as
        rejected and stay out of the tree. Related clusters are grouped by
        agglomerative clustering of their centroids; each single-cluster group is
        then refined by the gated recursive splitter. Clusters are grouped using
        grouping_embeddings (default: embeddings).

        Returns the root and the rejected global indices.
        """
        active = np.asarray(active_global_indices, dtype=int)
        no_rejects = np.array([], dtype=int)
        if len(active) == 0:
            return None, no_rejects
        gate = embeddings if grouping_embeddings is None else grouping_embeddings
        assignments, refused = cls._fold_small_clusters(
            embeddings,
            active,
            labels[active],
            min_child_size,
            gate,
            min_merge_similarity,
        )
        rejected_mask = np.isin(assignments, refused)
        rejected = active[rejected_mask]
        if len(rejected):
            logger.info(
                "Rejected %d undersized cluster(s) (%d documents): too dissimilar "
                "to any remaining cluster (min_merge_similarity=%.3f)",
                len(refused),
                len(rejected),
                min_merge_similarity,
            )
        active = active[~rejected_mask]
        assignments = assignments[~rejected_mask]
        if len(active) == 0:
            return None, rejected
        clusters = [active[assignments == cid] for cid in np.unique(assignments)]
        root = cls._build_hierarchy(
            embeddings,
            labels,
            metadata,
            clusters,
            0,
            "root",
            max_levels,
            max_branches,
            min_node_size,
            min_child_size,
            min_silhouette,
            keyword_scorer,
            gate,
            min_merge_similarity,
        )
        return root, rejected

    @classmethod
    def _build_hierarchy(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        metadata: list[dict],
        clusters: list[np.ndarray],
        level: int,
        node_id: str,
        max_levels: int,
        max_branches: int,
        min_node_size: int,
        min_child_size: int,
        min_silhouette: float,
        keyword_scorer: "_KeywordScorer | None",
        grouping_embeddings: np.ndarray,
        min_merge_similarity: float = -1.0,
    ) -> TaxonomyNode | None:
        indices = np.concatenate(clusters)
        if len(clusters) == 1:
            return cls._build_tree(
                embeddings,
                labels,
                metadata,
                indices,
                level,
                max_levels,
                max_branches,
                node_id,
                min_node_size,
                min_child_size,
                min_silhouette,
                keyword_scorer,
                grouping_embeddings,
                min_merge_similarity,
            )
        node = cls._make_node(
            embeddings, metadata, indices, level, node_id, keyword_scorer
        )
        if level >= max_levels:
            return node
        for i, members in enumerate(
            cls._group_clusters(grouping_embeddings, clusters, max_branches)
        ):
            child = cls._build_hierarchy(
                embeddings,
                labels,
                metadata,
                [clusters[m] for m in members],
                level + 1,
                f"{node_id}.{i}",
                max_levels,
                max_branches,
                min_node_size,
                min_child_size,
                min_silhouette,
                keyword_scorer,
                grouping_embeddings,
                min_merge_similarity,
            )
            if child is not None:
                node.children.append(child)
        if node.children:
            node.document_ids = []
        return node

    @classmethod
    def _build_tree(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray,
        metadata: list[dict],
        active_global_indices: Any,
        level: int,
        max_levels: int,
        max_branches: int,
        node_id: str,
        min_node_size: int = 40,
        min_child_size: int = 10,
        min_silhouette: float = 0.1,
        keyword_scorer: "_KeywordScorer | None" = None,
        gate_embeddings: np.ndarray | None = None,
        min_merge_similarity: float = -1.0,
    ) -> TaxonomyNode | None:
        """Recursively builds an n-ary hierarchy by clustering raw data vector sub-spaces.

        A split is rejected, and the node stays a leaf, when an undersized group is
        less similar than min_merge_similarity to every remaining sibling, measured
        on gate_embeddings (default: embeddings).
        """
        active_global_indices = np.asarray(active_global_indices, dtype=int)

        if len(active_global_indices) == 0:
            return None

        from sklearn.cluster import MiniBatchKMeans

        node = cls._make_node(
            embeddings, metadata, active_global_indices, level, node_id, keyword_scorer
        )
        node_vecs = embeddings[active_global_indices]

        if level >= max_levels or len(active_global_indices) < min_node_size:
            return node

        optimal_k = cls._find_optimal_splits(node_vecs, max_branches, min_silhouette)
        if optimal_k < 2:
            return node

        splitter = MiniBatchKMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        split_labels = splitter.fit_predict(node_vecs)
        split_labels, refused = cls._merge_small_groups(
            node_vecs,
            split_labels,
            splitter.cluster_centers_,
            min_child_size,
            None if gate_embeddings is None else gate_embeddings[active_global_indices],
            min_merge_similarity,
        )
        if refused:
            logger.info(
                "Rejected split of %s (%d documents): %d undersized group(s) too "
                "dissimilar to any sibling (min_merge_similarity=%.3f)",
                node_id,
                len(active_global_indices),
                len(refused),
                min_merge_similarity,
            )
            return node

        group_ids = np.unique(split_labels)
        if len(group_ids) < 2:
            return node

        for child_idx, group_id in enumerate(group_ids):
            local_group_locs = np.where(split_labels == group_id)[0]
            child_global_indices = active_global_indices[local_group_locs]

            child_node_id = f"{node_id}.{child_idx}"
            child = cls._build_tree(
                embeddings,
                labels,
                metadata,
                child_global_indices,
                level + 1,
                max_levels,
                max_branches,
                child_node_id,
                min_node_size,
                min_child_size,
                min_silhouette,
                keyword_scorer,
                gate_embeddings,
                min_merge_similarity,
            )
            if child is not None:
                node.children.append(child)

        if node.children:
            node.document_ids = []

        return node
