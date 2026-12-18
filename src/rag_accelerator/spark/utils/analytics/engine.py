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

"""UMAP reducer and HDBSCAN clusterer."""

from typing import Any

import numpy as np


class UMAPReducer:
    def reduce(self, embeddings: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        import umap

        reducer = umap.UMAP(
            n_neighbors=params.get("n_neighbors", 15),
            n_components=params.get("n_components", 5),
            metric=params.get("metric", "cosine"),
            random_state=params.get("random_state", 42),
            n_jobs=params.get("n_jobs", 1),
            min_dist=params.get("min_dist", 0.0),
        )
        return reducer.fit_transform(embeddings)


class HDBSCANClusterer:
    def cluster(
        self, reduced_embeddings: np.ndarray, params: dict[str, Any]
    ) -> np.ndarray:
        import hdbscan

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params.get("min_cluster_size", 15),
            min_samples=params.get("min_samples", 5),
            metric=params.get("metric", "euclidean"),
            cluster_selection_method=params.get("cluster_selection_method", "leaf"),
            gen_min_span_tree=params.get("gen_min_span_tree", True),
        )
        return clusterer.fit_predict(reduced_embeddings)
