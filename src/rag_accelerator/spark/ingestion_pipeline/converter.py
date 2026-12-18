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

"""Docling conversion on the executor: converter singleton, metadata extraction, payload conversion."""

import json
import os
import sys
import time
import types
from dataclasses import dataclass
from typing import Any

from rag_accelerator.spark.common.config import IngestionConfig

from .bootstrap import (
    DOCLING_DIR,
    preload_libstdcxx,
    prepare_docling,
    prepare_torch_gpu,
)
from .embedding import CUDA_PROVIDER
from .prefetch import Payload, docling_input, remove_path, remove_payload

CPU_PROVIDER = "CPUExecutionProvider"

_converter: Any = None


@dataclass(frozen=True)
class PipelineSettings:
    """Plain values handed to Docling; None means "leave Docling's default"."""

    device: str
    num_threads: int
    providers: list[str] | None
    layout_batch_size: int | None
    ocr_batch_size: int | None


def pipeline_settings(device: str, threads: int, gpu_batch: int) -> PipelineSettings:
    """Docling option values for a convert device; cpu leaves providers and batch sizes at Docling's defaults."""
    if device == "cuda":
        return PipelineSettings(
            device="cuda",
            num_threads=threads,
            providers=[CUDA_PROVIDER, CPU_PROVIDER],
            layout_batch_size=gpu_batch,
            ocr_batch_size=gpu_batch,
        )
    return PipelineSettings(
        device="cpu",
        num_threads=threads,
        providers=None,
        layout_batch_size=None,
        ocr_batch_size=None,
    )


def require_onnx_cuda(providers: list[str]) -> None:
    """Raise when a cuda convert would run layout and OCR on the CPU because ONNX Runtime lacks the CUDA provider."""
    if CUDA_PROVIDER not in providers:
        raise RuntimeError(
            f"--convert-device cuda requested but ONNX Runtime has no {CUDA_PROVIDER} "
            f"(available providers: {providers or 'none'}); check the GPU libs bundle and the CUDA libraries"
        )


def require_cuda_torch(torch_module: Any) -> None:
    """Raise when torch cannot use CUDA; RapidOCR and TableFormer resolve their device through it."""
    built = torch_module.backends.cuda.is_built()
    available = torch_module.cuda.is_available()
    if not (built and available):
        raise RuntimeError(
            f"--convert-device cuda requested but torch {torch_module.__version__} has no usable CUDA "
            f"(built with CUDA: {built}, available: {available}); RapidOCR and TableFormer need a CUDA torch, "
            "check the torch-gpu bundle"
        )


def log_convert_once(
    device: str, providers: list[str], torch_module: Any, directory: str
) -> None:
    """Print device, ONNX providers and torch/CUDA versions on the first call per host (marker file in directory)."""
    marker = os.path.join(directory, f".convert_logged_{device}")
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return
    print(
        f"[convert] device={device} onnx providers={','.join(providers)} "
        f"torch={torch_module.__version__} cuda={torch_module.version.cuda} "
        f"gpu={torch_module.cuda.get_device_name(0)}"
    )


def stub_scipy_transform() -> None:
    """Docling imports scipy.spatial.transform, which the bundle may not ship; an empty module is enough."""
    try:
        import scipy.spatial.transform  # noqa: F401
    except ImportError:
        for name in [k for k in sys.modules if k.startswith("scipy.spatial")]:
            del sys.modules[name]
        sys.modules["scipy.spatial.transform"] = types.ModuleType(
            "scipy.spatial.transform"
        )


def get_converter(cfg: IngestionConfig) -> Any:
    """Per-process Docling DocumentConverter (ONNX layout model, CPU or CUDA), built on first use.

    On convert device cuda it fails before building when ONNX Runtime or torch cannot use CUDA.
    """
    global _converter
    if _converter is not None:
        return _converter
    preload_libstdcxx()
    models = prepare_docling(cfg.app_s3, cfg.bundles)
    stub_scipy_transform()
    if cfg.convert_device == "cuda":
        prepare_torch_gpu(cfg.app_s3, cfg.bundles)
    os.environ["OMP_NUM_THREADS"] = str(cfg.docling_threads)
    import torch

    torch.set_num_threads(cfg.docling_threads)
    settings = pipeline_settings(
        cfg.convert_device, cfg.docling_threads, cfg.convert_gpu_batch
    )
    if settings.device == "cuda":
        import onnxruntime

        available = list(onnxruntime.get_available_providers())
        require_onnx_cuda(available)
        require_cuda_torch(torch)
        log_convert_once(settings.device, available, torch, DOCLING_DIR)
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.object_detection_engine_options import (
        OnnxRuntimeObjectDetectionEngineOptions,
    )
    from docling.datamodel.pipeline_options import (
        LayoutObjectDetectionOptions,
        PdfPipelineOptions,
        RapidOcrOptions,
    )
    from docling.document_converter import (
        DocumentConverter,
        HTMLFormatOption,
        PdfFormatOption,
    )

    engine_kwargs: dict[str, Any] = {}
    if settings.providers is not None:
        engine_kwargs["providers"] = settings.providers
    batch_kwargs: dict[str, Any] = {}
    if settings.layout_batch_size is not None:
        batch_kwargs["layout_batch_size"] = settings.layout_batch_size
    if settings.ocr_batch_size is not None:
        batch_kwargs["ocr_batch_size"] = settings.ocr_batch_size
    options = PdfPipelineOptions(
        artifacts_path=models,
        do_ocr=cfg.ocr,
        ocr_options=RapidOcrOptions(backend="onnxruntime"),
        do_table_structure=True,
        layout_options=LayoutObjectDetectionOptions(
            engine_options=OnnxRuntimeObjectDetectionEngineOptions(**engine_kwargs)
        ),
        **batch_kwargs,
    )
    options.accelerator_options = AcceleratorOptions(
        num_threads=settings.num_threads,
        device=AcceleratorDevice(settings.device),
    )
    _converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
            InputFormat.HTML: HTMLFormatOption(),
        }
    )
    return _converter


def stream_class(prefer_stream: bool = True) -> Any:
    """Docling's DocumentStream for in-memory input, or None to go through a temp file."""
    if not prefer_stream:
        return None
    try:
        from docling.datamodel.base_models import DocumentStream
    except ImportError:
        return None
    return DocumentStream


def extract_metadata(result: Any) -> dict[str, Any]:
    """Flat, best-effort metadata of a Docling ConversionResult."""
    doc = result.document
    title = None
    headers: list[str] = []
    try:
        from docling.datamodel.base_models import DocItemLabel

        for item, _ in doc.iterate_items():
            label = getattr(item, "label", None)
            text = (getattr(item, "text", None) or "").strip()
            if not text:
                continue
            if label == DocItemLabel.TITLE and title is None:
                title = text[:512]
            elif label == DocItemLabel.SECTION_HEADER:
                headers.append(text[:256])
    except Exception:
        pass

    binary_hash = None
    try:
        if doc.origin and doc.origin.binary_hash:
            binary_hash = str(doc.origin.binary_hash)
    except Exception:
        pass

    return {
        "page_count": len(result.pages) or len(getattr(doc, "pages", None) or {}),
        "table_count": len(doc.tables),
        "picture_count": len(doc.pictures),
        "title": title,
        "section_headers_json": json.dumps(headers[:50]) if headers else None,
        "binary_hash": binary_hash,
    }

def check_conversion(result: Any, key: str) -> None:
    """Raise when Docling did not convert the whole document.

    Docling does not raise for a partial result: a page that failed (for example on a CUDA out-of-memory error)
    is dropped and the status becomes PARTIAL_SUCCESS. Indexing that markdown would silently lose content.
    """
    status = getattr(getattr(result, "status", None), "name", None)
    converted = len(getattr(result, "pages", None) or [])
    expected = getattr(getattr(result, "input", None), "page_count", None) or 0
    if status in (None, "SUCCESS") and not (expected and converted < expected):
        return
    errors = [
        str(getattr(e, "error_message", e))
        for e in getattr(result, "errors", None) or []
    ]
    detail = "; ".join(errors[:3]) or "no error reported by Docling"
    raise RuntimeError(
        f"convert: incomplete conversion of {key}: status={status}, "
        f"pages converted={converted} of {expected or 'unknown'} ({detail})"
    )

def convert_payload(
    converter: Any, payload: Payload, key: str, stream_cls: Any
) -> tuple[str, dict[str, Any], float]:
    """(markdown, metadata, seconds) of a fetched document. Temp files are always removed."""
    tmp = None
    try:
        source, tmp = docling_input(payload, key, stream_cls)
        t0 = time.time()
        result = converter.convert(source)
        check_conversion(result, key)
        markdown = result.document.export_to_markdown()
        meta = extract_metadata(result)
        return markdown, meta, time.time() - t0
    finally:
        remove_payload(payload)
        if tmp:
            remove_path(tmp)
