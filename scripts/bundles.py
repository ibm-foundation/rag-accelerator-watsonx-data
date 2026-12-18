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

"""Build and upload the S3 bundles the executors load at run time.

The executor base image has no internet and lacks most libraries, so everything the job imports comes from S3:
  libs              dependency bundle (cpu or gpu), derived from the dependencies in pyproject.toml, with the tiktoken cache
  docling-vendor    Docling and its own dependencies
  torch-gpu         CUDA torch and torchvision, with the nvidia-* wheels the gpu libs bundle does not ship
  docling-models    layout, tableformer and RapidOCR models
  embedding-model   fastembed model cache

Each command builds into --out. Nothing is uploaded unless --upload is given. The upload goes to the app S3
location: S3_APP_URL (https://<endpoint>/<bucket>/<key prefix>/) with S3_APP_ACCESS_KEY_ID and S3_APP_ACCESS_KEY_SECRET.
"""

import argparse
import gzip
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from rag_accelerator.spark.common.access import (
    BundleSettings,
    S3Settings,
    model_slug,
)
from rag_accelerator.spark.common.config import EmbeddingSettings
from rag_accelerator.spark.common.s3 import make_s3_client
from rag_accelerator.spark.ingestion_pipeline.bootstrap import TIKTOKEN_CACHE_DIRNAME
from rag_accelerator.spark.utils.token_counter import ENCODING

ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = "3.11"
PLATFORM = "x86_64-manylinux_2_28"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

LIBS_PROVIDED_BY_IMAGE = frozenset({"numpy", "pandas", "pillow", "onnxruntime"})
GPU_REQUIREMENT = "onnxruntime-gpu[cuda,cudnn]==1.22.0"

DOCLING_PINS = ("torchvision==0.25.0+cpu", "transformers==5.22.1")
DOCLING_PROVIDED_BY_IMAGE = frozenset(
    {
        "torch",
        "triton",
        "numpy",
        "scipy",
        "pydantic",
        "pydantic-core",
        "pillow",
        "pandas",
        "onnxruntime",
        "onnxruntime-gpu",
    }
)
DOCLING_PROVIDED_PREFIXES = ("opencv", "nvidia-")
DOCLING_MODELS = ("layout", "tableformer", "rapidocr")

TORCH_GPU_CUDA = "cu129"
TORCH_GPU_INDEX = f"https://download.pytorch.org/whl/{TORCH_GPU_CUDA}"
TORCH_GPU_PINS = ("torch==2.10.0", "torchvision==0.25.0")
TORCH_GPU_PROVIDED_BY_IMAGE = frozenset({"numpy", "pillow"})

SKIPPED_DIRS = frozenset({"blobs", ".locks", ".cache"})


def requirement_name(line: str) -> str:
    name = line.split("==")[0].split("[")[0].strip().lower()
    return name.replace("_", "-")


def keep_requirements(
    lines: Iterable[str],
    excluded: frozenset[str],
    excluded_prefixes: tuple[str, ...] = (),
) -> list[str]:
    """Pinned requirement lines without comments, blanks and the packages the base image provides."""
    kept = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = requirement_name(line)
        if name in excluded or name.startswith(excluded_prefixes):
            continue
        kept.append(line)
    return kept


def run(command: Sequence[str], env: dict[str, str] | None = None) -> str:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(
        command, check=True, text=True, capture_output=True, env=env, cwd=ROOT
    )
    return result.stdout


def compile_requirements(source: Path, extra: Sequence[str] = ()) -> list[str]:
    """Pinned closure of a requirements file or pyproject.toml for the executor platform."""
    out = run(
        [
            "uv",
            "pip",
            "compile",
            str(source),
            "--python-version",
            PYTHON_VERSION,
            "--python-platform",
            PLATFORM,
            "--no-header",
            "--no-annotate",
            "-q",
            *extra,
        ]
    )
    return out.splitlines()


def install_requirements(
    lines: Sequence[str], target: Path, extra: Sequence[str] = ()
) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write("\n".join(lines) + "\n")
    try:
        run(
            [
                "uv",
                "pip",
                "install",
                "--target",
                str(target),
                "--no-deps",
                "--python-version",
                PYTHON_VERSION,
                "--python-platform",
                PLATFORM,
                "-r",
                handle.name,
                *extra,
            ]
        )
    finally:
        os.remove(handle.name)


def tarball_filter(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def write_tarball(source: Path, out: Path) -> Path:
    """Reproducible .tgz of the directory contents (sorted, no timestamps), so equal content gives equal bytes."""
    for cache in source.rglob("__pycache__"):
        shutil.rmtree(cache)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for path in sorted(source.rglob("*")):
                tar.add(
                    path,
                    arcname=path.relative_to(source).as_posix(),
                    recursive=False,
                    filter=tarball_filter,
                )
    return out


def cache_tiktoken(target: Path) -> None:
    """Fetch the cl100k_base file into target, so the executors never have to download it."""
    target.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIKTOKEN_CACHE_DIR": str(target)}
    run(
        [
            sys.executable,
            "-c",
            f"import tiktoken; tiktoken.get_encoding('{ENCODING}')",
        ],
        env,
    )
    if not any(target.iterdir()):
        raise RuntimeError(f"tiktoken wrote nothing into {target}")


def libs_requirements(device: str) -> list[str]:
    lines = compile_requirements(ROOT / "pyproject.toml")
    if device == "gpu":
        gpu_in = Path(tempfile.mkstemp(suffix=".in")[1])
        gpu_in.write_text(GPU_REQUIREMENT + "\n")
        try:
            lines += compile_requirements(gpu_in)
        finally:
            gpu_in.unlink()
    unique = dict.fromkeys(keep_requirements(lines, LIBS_PROVIDED_BY_IMAGE))
    return list(unique)


def build_libs(device: str, out_dir: Path) -> Path:
    lines = libs_requirements(device)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "libs"
        install_requirements(lines, stage)
        cache_tiktoken(stage / TIKTOKEN_CACHE_DIRNAME)
        archive = write_tarball(stage, out_dir / f"libs-{device}.tgz")
    (out_dir / f"libs-{device}.txt").write_text("\n".join(lines) + "\n")
    return archive


def docling_requirements() -> list[str]:
    """Docling closure pinned to the libs bundle's versions, so a package in both bundles is identical in both.

    Both bundles are on sys.path and the libs bundle wins, so a version that differs would silently replace the one
    Docling was resolved with.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "docling.in"
        source.write_text("\n".join(("docling", *DOCLING_PINS)) + "\n")
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text("\n".join(libs_requirements("cpu")) + "\n")
        lines = compile_requirements(
            source,
            [
                "--extra-index-url",
                TORCH_CPU_INDEX,
                "--index-strategy",
                "unsafe-best-match",
                "--constraint",
                str(constraints),
            ],
        )
    return keep_requirements(
        lines, DOCLING_PROVIDED_BY_IMAGE, DOCLING_PROVIDED_PREFIXES
    )


def build_docling_vendor(out_dir: Path) -> Path:
    lines = docling_requirements()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "vendor"
        install_requirements(
            lines,
            stage,
            [
                "--extra-index-url",
                TORCH_CPU_INDEX,
                "--index-strategy",
                "unsafe-best-match",
            ],
        )
        archive = write_tarball(stage, out_dir / "docling-vendor.tgz")
    (out_dir / "docling-vendor.txt").write_text("\n".join(lines) + "\n")
    return archive


def filter_torch_gpu_requirements(
    lines: Iterable[str], libs_gpu_lines: Iterable[str]
) -> list[str]:
    """Torch closure without what the image or the gpu libs bundle provides, checked for CUDA builds of torch.

    The nvidia-* wheels in the gpu libs bundle are the ones preloaded for the process, so a second copy here
    would conflict with them.
    """
    shipped = frozenset(
        name
        for name in map(requirement_name, libs_gpu_lines)
        if name.startswith("nvidia-")
    )
    kept = keep_requirements(lines, TORCH_GPU_PROVIDED_BY_IMAGE | shipped)
    local_version = f"+{TORCH_GPU_CUDA}"
    for package in ("torch", "torchvision"):
        pinned = [line for line in kept if requirement_name(line) == package]
        if not pinned or not pinned[0].endswith(local_version):
            raise ValueError(
                f"{package} must be a {TORCH_GPU_CUDA} build ({package}==<version>{local_version}), "
                f"got {pinned or 'nothing'}"
            )
    return kept


def torch_gpu_requirements() -> list[str]:
    """CUDA torch closure pinned to the gpu libs bundle's versions for the packages both bundles ship."""
    libs_gpu = libs_requirements("gpu")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "torch-gpu.in"
        source.write_text("\n".join(TORCH_GPU_PINS) + "\n")
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text(
            "\n".join(
                line
                for line in libs_gpu
                if not requirement_name(line).startswith("nvidia-")
            )
            + "\n"
        )
        lines = compile_requirements(
            source,
            [
                "--extra-index-url",
                TORCH_GPU_INDEX,
                "--index-strategy",
                "unsafe-best-match",
                "--constraint",
                str(constraints),
            ],
        )
    return filter_torch_gpu_requirements(lines, libs_gpu)


def build_torch_gpu(out_dir: Path) -> Path:
    lines = torch_gpu_requirements()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "torch-gpu"
        install_requirements(
            lines,
            stage,
            [
                "--extra-index-url",
                TORCH_GPU_INDEX,
                "--index-strategy",
                "unsafe-best-match",
            ],
        )
        archive = write_tarball(stage, out_dir / "torch-gpu.tgz")
    (out_dir / "torch-gpu.txt").write_text("\n".join(lines) + "\n")
    return archive


def download_docling_models(out_dir: Path) -> Path:
    target = out_dir / "models" / "docling"
    run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            PYTHON_VERSION,
            "--with",
            "docling",
            "docling-tools",
            "models",
            "download",
            *DOCLING_MODELS,
            "-o",
            str(target),
            "-q",
        ]
    )
    return target


def download_embedding_model(out_dir: Path, model_name: str) -> Path:
    from fastembed import TextEmbedding

    supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    if model_name not in supported:
        raise ValueError(f"fastembed does not support model '{model_name}'")
    target = out_dir / "models" / "fastembed" / model_slug(model_name)
    TextEmbedding(model_name, cache_dir=str(target))
    return target


def s3_settings_from_env(env: dict[str, str]) -> S3Settings:
    required = ("S3_APP_URL", "S3_APP_ACCESS_KEY_ID", "S3_APP_ACCESS_KEY_SECRET")
    missing = [n for n in required if not env.get(n)]
    if missing:
        raise ValueError("missing environment variables: " + ", ".join(missing))
    return S3Settings.from_url(
        env["S3_APP_URL"],
        env["S3_APP_ACCESS_KEY_ID"],
        env["S3_APP_ACCESS_KEY_SECRET"],
    )


def upload_file(s3: Any, bucket: str, path: Path, key: str) -> None:
    print(f"upload {path} -> s3://{bucket}/{key}", flush=True)
    s3.upload_file(str(path), bucket, key)


def upload_tree(s3: Any, bucket: str, prefix: str, root: Path) -> list[str]:
    """Upload every file under root to prefix, keeping relative paths.

    Skips download bookkeeping: .cache (Docling's per-file metadata) and, for a Hugging Face hub cache such as
    fastembed's, blobs/ and .locks/, because snapshots/ already holds every file.
    """
    keys = []
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
        for name in sorted(files):
            path = Path(directory) / name
            key = prefix + path.relative_to(root).as_posix()
            upload_file(s3, bucket, path, key)
            keys.append(key)
    return keys


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/bundles.py", description=__doc__.split("\n\n")[0]
    )
    commands = ap.add_subparsers(dest="command", required=True)
    for name in (
        "libs",
        "docling-vendor",
        "torch-gpu",
        "docling-models",
        "embedding-model",
    ):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, default=ROOT / "build" / "bundles")
        command.add_argument("--upload", action="store_true")
        command.add_argument(
            "--key",
            help="override the S3 key (or prefix) to upload to, relative to S3_APP_URL",
        )
    commands.choices["libs"].add_argument(
        "--device", choices=("cpu", "gpu"), default="cpu"
    )
    commands.choices["embedding-model"].add_argument(
        "--model", default=EmbeddingSettings().model_name
    )
    return ap


def main(argv: Sequence[str] | None = None, env: dict[str, str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = dict(os.environ) if env is None else env
    bundles = BundleSettings()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.command == "libs":
        built = build_libs(args.device, args.out)
        default_key = (
            bundles.libs_gpu_key if args.device == "gpu" else bundles.libs_cpu_key
        )
    elif args.command == "docling-vendor":
        built = build_docling_vendor(args.out)
        default_key = bundles.vendor_key
    elif args.command == "torch-gpu":
        built = build_torch_gpu(args.out)
        default_key = bundles.torch_gpu_key
    elif args.command == "docling-models":
        built = download_docling_models(args.out)
        default_key = bundles.docling_models_prefix
    else:
        built = download_embedding_model(args.out, args.model)
        default_key = bundles.embedding_model_prefix(args.model)
    print(f"built: {built}")

    if not args.upload:
        print("not uploaded (use --upload)")
        return 0
    settings = s3_settings_from_env(env)
    s3 = make_s3_client(settings)
    key = settings.key((args.key or default_key).lstrip("/"))
    if built.is_dir():
        upload_tree(s3, settings.bucket, key.rstrip("/") + "/", built)
    else:
        upload_file(s3, settings.bucket, built, key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
