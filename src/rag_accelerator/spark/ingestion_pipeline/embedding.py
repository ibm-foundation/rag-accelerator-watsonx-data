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

"""Local fastembed model on the executor, loaded from a cache mirrored from S3."""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from rag_accelerator.spark.common.access import S3Settings, model_slug
from rag_accelerator.spark.common.config import EmbeddingSettings, IngestionConfig
from rag_accelerator.spark.common.s3 import make_s3_client

from .bootstrap import host_lock

MODEL_DIR = "/tmp/fastembed"
MARKER = ".download_complete"

CUDA_PROVIDER = "CUDAExecutionProvider"

_lock = threading.Lock()
_model: Any = None
_providers: list[str] = []


def download_model(
    settings: S3Settings, prefix: str, local_dir: str = MODEL_DIR, workers: int = 4
) -> str:
    """Mirror s3://bucket/prefix into local_dir once per host. Returns local_dir."""
    marker = os.path.join(local_dir, MARKER)
    if os.path.exists(marker):
        return local_dir
    with host_lock(local_dir):
        if os.path.exists(marker):
            return local_dir
        s3 = make_s3_client(settings)
        prefix = prefix.rstrip("/") + "/"
        keys = [
            obj["Key"]
            for page in s3.get_paginator("list_objects_v2").paginate(
                Bucket=settings.bucket, Prefix=prefix
            )
            for obj in page.get("Contents", [])
            if not obj["Key"].endswith("/")
        ]
        if not keys:
            raise FileNotFoundError(f"no objects under s3://{settings.bucket}/{prefix}")

        def fetch(key: str) -> None:
            dest = os.path.join(local_dir, key[len(prefix) :])
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            s3.download_file(settings.bucket, key, dest + ".part")
            os.replace(dest + ".part", dest)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fetch, keys))
        open(marker, "w").close()
    return local_dir


def supported_dimensions() -> dict[str, int]:
    """Output dimension of every model fastembed can load, by model name."""
    from fastembed import TextEmbedding

    return {m["model"]: m["dim"] for m in TextEmbedding.list_supported_models()}


def check_model(
    settings: EmbeddingSettings, supported: dict[str, int] | None = None
) -> None:
    """Fail fast when fastembed does not know the model or its dimension differs from the configured one."""
    if supported is None:
        supported = supported_dimensions()
    if settings.model_name not in supported:
        raise ValueError(f"fastembed does not support model '{settings.model_name}'")
    if supported[settings.model_name] != settings.dimension:
        raise ValueError(
            f"model '{settings.model_name}' produces {supported[settings.model_name]} "
            f"dimensions, the job is configured for {settings.dimension}"
        )


def require_providers(device: str, providers: list[str]) -> None:
    """Raise when a cuda run would silently compute on the CPU because the CUDA provider did not load."""
    if device == "cuda" and CUDA_PROVIDER not in providers:
        raise RuntimeError(
            f"--device cuda requested but {CUDA_PROVIDER} is not active "
            f"(active providers: {providers or 'none'}); check the GPU libs bundle and the CUDA libraries"
        )


def active_providers(model: Any) -> list[str]:
    """ONNX execution providers the fastembed model's session really uses, in priority order."""
    return list(model.model.model.get_providers())


def model_providers() -> str:
    """Providers recorded when the per-process model was built, comma separated; empty before that."""
    return ",".join(_providers)


def log_providers_once(device: str, providers: list[str], directory: str) -> None:
    """Print the active providers on the first call per host (marker file in directory)."""
    marker = os.path.join(directory, f".providers_logged_{device}")
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return
    print(f"[embed] device={device} onnx providers={','.join(providers)}")


def get_model(cfg: IngestionConfig) -> Any:
    """Per-process fastembed TextEmbedding, built on first use from the S3 cache (offline afterwards).

    On device cuda it fails when CUDAExecutionProvider is not active in the session.
    """
    global _model, _providers
    if _model is not None:
        return _model
    with _lock:
        if _model is None:
            from fastembed import TextEmbedding

            emb = cfg.embedding
            local_dir = download_model(
                cfg.app_s3,
                cfg.app_s3.key(cfg.bundles.embedding_model_prefix(emb.model_name)),
                os.path.join(MODEL_DIR, model_slug(emb.model_name)),
            )
            if emb.device == "cuda":
                cuda_options: dict[str, Any] = {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                }
                if emb.gpu_mem_limit_mb:
                    cuda_options["gpu_mem_limit"] = emb.gpu_mem_limit_mb * 2**20
                providers = [
                    ("CUDAExecutionProvider", cuda_options),
                    "CPUExecutionProvider",
                ]
                model = TextEmbedding(
                    emb.model_name,
                    cache_dir=local_dir,
                    local_files_only=True,
                    providers=providers,
                    threads=emb.threads,
                )
            else:
                model = TextEmbedding(
                    emb.model_name,
                    cache_dir=local_dir,
                    local_files_only=True,
                    threads=emb.threads,
                )
            active = active_providers(model)
            require_providers(emb.device, active)
            log_providers_once(emb.device, active, local_dir)
            _providers = active
            _model = model
    return _model


def embed_texts(model: Any, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embeddings scaled to unit length (a zero vector is kept as it is)."""
    vectors = []
    for vec in model.embed(texts, batch_size=batch_size):
        v = np.asarray(vec)
        norm = float(np.linalg.norm(v))
        vectors.append((v / norm if norm else v).tolist())
    return vectors
