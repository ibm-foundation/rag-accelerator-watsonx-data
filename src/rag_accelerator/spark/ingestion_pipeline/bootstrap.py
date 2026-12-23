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

"""Per-host executor bootstrap: native libs, prebuilt dependency bundle and Docling bundle from S3.

Every step is guarded by a file lock and a marker file, so the Python workers of one executor host do the work
once. The bundles are put on sys.path at run time, so anything they provide (fastembed, pymilvus, docling, ...)
must be imported only after the matching prepare_* call.
"""

import contextlib
import ctypes
import fcntl
import glob
import os
import sys
import tarfile
import time
from collections.abc import Generator
from typing import Any

from rag_accelerator.spark.common.access import BundleSettings, S3Settings
from rag_accelerator.spark.common.s3 import make_s3_client

LIBSTDCXX = "/opt/ibm/conda/miniforgePy3.11/lib/libstdc++.so.6"
LIBS_DIR = "/tmp/libs"
TIKTOKEN_CACHE_DIRNAME = "tiktoken_cache"
DOCLING_DIR = "/tmp/docling_local"
TORCH_GPU_DIR = "/tmp/torch_gpu"
LIBS_MARKER = ".ready_{device}"
DOCLING_MARKER = ".ready"
TORCH_GPU_MARKER = ".ready"


def preload_libstdcxx() -> None:
    """The base image's /lib64/libstdc++ is too old for cv2 and onnxruntime; load the conda one first."""
    try:
        ctypes.CDLL(LIBSTDCXX, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass


@contextlib.contextmanager
def host_lock(directory: str) -> Generator[None, None, None]:
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def add_to_path(path: str, first: bool) -> None:
    if path in sys.path:
        return
    if first:
        sys.path.insert(0, path)
    else:
        sys.path.append(path)


def extract_libs(
    s3: Any, settings: S3Settings, bundles: BundleSettings, device: str, target: str
) -> None:
    """Stream-extract the device-matching prebuilt libs bundle (cpu or gpu) into target."""
    bucket = settings.bucket
    key = settings.key(
        bundles.libs_gpu_key if device == "cuda" else bundles.libs_cpu_key
    )
    t0 = time.time()
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    with tarfile.open(fileobj=body, mode="r|gz") as tar:
        tar.extractall(target)
    print(f"[libs] extracted s3://{bucket}/{key} in {time.time() - t0:.1f}s")


def preload_cuda_libs(libdir: str) -> None:
    """Load the bundled CUDA libs globally, except libnvblas.

    libnvblas replaces the process-wide BLAS symbols (sgemm_ ...) and kills the worker when it has no nvblas.conf.
    """
    libs = ":".join(sorted(glob.glob(f"{libdir}/nvidia/*/lib")))
    if libs:
        os.environ["LD_LIBRARY_PATH"] = (
            libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        )
    for path in sorted(glob.glob(f"{libdir}/nvidia/*/lib/lib*.so*")):
        if "nvblas" in os.path.basename(path):
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def prepare_libs(
    settings: S3Settings,
    bundles: BundleSettings,
    device: str,
    libdir: str = LIBS_DIR,
) -> None:
    """Once per host: extract the dependency bundle from S3, add it to sys.path and point tiktoken at its cache.

    Without that cache the executor cannot download the encoding and token counting would only be approximate.
    """
    marker = os.path.join(libdir, LIBS_MARKER.format(device=device))
    with host_lock(libdir):
        if not os.path.exists(marker):
            extract_libs(make_s3_client(settings), settings, bundles, device, libdir)
            open(marker, "w").close()
    add_to_path(libdir, first=True)
    tiktoken_cache = os.path.join(libdir, TIKTOKEN_CACHE_DIRNAME)
    if os.path.isdir(tiktoken_cache):
        os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache
    if device == "cuda":
        preload_cuda_libs(libdir)


def download_prefix(s3: Any, bucket: str, prefix: str, target: str) -> None:
    for page in s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith("/"):
                continue
            dest = os.path.join(target, obj["Key"][len(prefix) :])
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            s3.download_file(bucket, obj["Key"], dest)


def prepare_docling(
    settings: S3Settings, bundles: BundleSettings, local_dir: str = DOCLING_DIR
) -> str:
    """Once per host: download the Docling bundle and models, add the bundle to sys.path.

    Returns the local models directory.
    """
    marker = os.path.join(local_dir, DOCLING_MARKER)
    vendor = os.path.join(local_dir, "vendor")
    models = os.path.join(local_dir, "models")
    bucket = settings.bucket
    with host_lock(local_dir):
        if not os.path.exists(marker):
            s3 = make_s3_client(settings)
            archive = os.path.join(local_dir, "vendor.tgz")
            s3.download_file(bucket, settings.key(bundles.vendor_key), archive)
            os.makedirs(vendor, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(vendor)
            os.remove(archive)
            download_prefix(
                s3,
                bucket,
                settings.key(bundles.docling_models_prefix),
                models,
            )
            open(marker, "w").close()
    add_to_path(vendor, first=True)
    rtree_lib = os.path.join(vendor, "rtree", "lib")
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if rtree_lib not in ld_path:
        os.environ["LD_LIBRARY_PATH"] = (
            f"{rtree_lib}:{ld_path}" if ld_path else rtree_lib
        )
    return models


def extract_torch_gpu(
    s3: Any, settings: S3Settings, bundles: BundleSettings, target: str
) -> None:
    """Stream-extract the CUDA torch bundle into target."""
    bucket = settings.bucket
    key = settings.key(bundles.torch_gpu_key)
    t0 = time.time()
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    with tarfile.open(fileobj=body, mode="r|gz") as tar:
        tar.extractall(target)
    print(f"[torch] extracted s3://{bucket}/{key} in {time.time() - t0:.1f}s")


def prepare_torch_gpu(
    settings: S3Settings, bundles: BundleSettings, local_dir: str = TORCH_GPU_DIR
) -> str:
    """Once per host: extract the CUDA torch bundle, put it first on sys.path and preload its CUDA libs.

    It must run before torch is imported, so this torch wins over the image's and the Docling bundle's torchvision.
    Returns the directory.
    """
    marker = os.path.join(local_dir, TORCH_GPU_MARKER)
    with host_lock(local_dir):
        if not os.path.exists(marker):
            extract_torch_gpu(make_s3_client(settings), settings, bundles, local_dir)
            open(marker, "w").close()
    add_to_path(local_dir, first=True)
    preload_cuda_libs(local_dir)
    return local_dir
