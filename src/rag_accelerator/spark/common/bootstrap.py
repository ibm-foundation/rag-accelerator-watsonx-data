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
LIBS_MARKER = ".ready_{device}"


def preload_libstdcxx() -> None:
    """The base image's /lib64/libstdc++ is too old for onnxruntime; load the conda one first."""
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
    """Once per host: extract the dependency bundle from S3, add it to sys.path and point tiktoken at its cache."""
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
