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

"""Executor side of the ingestion job.

Stage all: one Spark partition runs S3 -> Docling (or the markdown cache) -> chunks -> embeddings -> vector store.
Stage convert: one Spark partition runs S3 -> Docling -> markdown and meta objects on S3.
"""

import socket
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from rag_accelerator.spark.common.config import IngestionConfig
from rag_accelerator.spark.common.retry import retry
from rag_accelerator.spark.common.s3 import make_s3_client
from rag_accelerator.spark.utils.ids import generate_document_id
from rag_accelerator.spark.utils.stores.base import ExistingDocument

from .balance import flatten_items
from .bootstrap import preload_libstdcxx, prepare_libs
from .chunking import (
    build_splitter,
    chunk_id_for,
    document_location,
    document_metadata,
    split_markdown,
)
from .document_records import DocumentRecorder, build_document_record
from .markdown_cache import (
    CachedMarkdown,
    build_meta,
    markdown_fetcher,
    markdown_key,
    write_markdown,
)
from .pipelined_embed import new_result, run_pipelined
from .prefetch import (
    Fetched,
    Payload,
    ThreadLocalClient,
    prefetch,
    remove_payload,
    s3_fetcher,
)
from .run_state import Accumulator, BatchedRecorder
from .writer import build_document_index

MarkdownWriter = Callable[[str, str, dict[str, Any]], str]


@dataclass
class Resources:
    """Per-partition callables and the time it took to build them.

    write_markdown stores the markdown and meta of a converted document in the markdown cache and returns the
    markdown key. It is None with from_markdown, where the cache is the input and nothing is written.
    """

    convert: Callable[[Any, str], tuple[str, dict[str, Any], float]]
    split: Callable[[str], list[str]]
    embed: Callable[[list[str]], list[Any]]
    write: Callable[[list[tuple[Any, Any]]], None]
    delete_document: Callable[[str], None]
    lookup_document: Callable[[str], ExistingDocument | None] = lambda *_: None
    write_markdown: MarkdownWriter | None = None
    init_s: float = 0.0
    providers: str = ""


@dataclass
class ConvertResources:
    """Per-partition callables of stage convert."""

    convert: Callable[[Payload, str], tuple[str, dict[str, Any], float]]
    write_markdown: MarkdownWriter
    init_s: float = 0.0


def host_id() -> str:
    boot = "?"
    try:
        with open("/proc/stat") as f:
            boot = next(
                (line.split()[1] for line in f if line.startswith("btime")), "?"
            )
    except OSError:
        pass
    return f"{socket.gethostname()}@{boot}"


def cached_markdown_convert(
    cached: CachedMarkdown, key: str
) -> tuple[str, dict[str, Any], float]:
    """Stands in for Docling when the markdown comes from the cache: (markdown, metadata, 0 seconds)."""
    return cached.text, cached.meta, 0.0


def docling_convert(
    cfg: IngestionConfig,
) -> Callable[[Payload, str], tuple[str, dict[str, Any], float]]:
    """Build the Docling converter of this process and return the function that converts a fetched payload."""
    from .converter import convert_payload, get_converter, stream_class

    converter = get_converter(cfg)
    stream_cls = stream_class(cfg.reader.docling_stream)
    return lambda payload, key: convert_payload(converter, payload, key, stream_cls)


def markdown_writer(cfg: IngestionConfig) -> MarkdownWriter:
    """Writer of the markdown cache under cfg.markdown_prefix: (key, markdown, meta) -> markdown key."""
    s3 = make_s3_client(cfg.output_s3, cfg.reader.pool_size)

    def put(key: str, body: bytes) -> None:
        s3.put_object(Bucket=cfg.output_s3.bucket, Key=key, Body=body)

    return lambda key, markdown, meta: write_markdown(
        put, cfg.markdown_prefix, key, markdown, meta
    )


def init_resources(cfg: IngestionConfig) -> Resources:
    """Bootstrap the host and build converter, splitter, embedding model and store writer. Heavy imports live here.

    With cfg.from_markdown no converter is built: documents arrive as cached markdown, and nothing is written to
    the markdown cache. Otherwise every converted document is written to the cache, as stage convert does.
    """
    from .embedding import embed_texts, get_model, model_providers
    from .writer import StoreWriter

    t0 = time.time()
    preload_libstdcxx()
    prepare_libs(cfg.app_s3, cfg.bundles, cfg.libs_device)
    convert = cached_markdown_convert if cfg.from_markdown else docling_convert(cfg)
    writer = StoreWriter.create(cfg)
    doc_index = build_document_index(cfg)
    splitter = build_splitter(cfg.chunking)

    server_side_es = (
        cfg.store == "elasticsearch"
        and cfg.elasticsearch is not None
        and bool(cfg.elasticsearch.model_id)
    )

    if server_side_es:

        def embed_fn(texts: list[str]) -> list[Any]:
            return [None] * len(texts)

        providers = "elasticsearch_hosted"
    else:
        model = get_model(cfg)

        def embed_fn(texts: list[str]) -> list[Any]:
            return embed_texts(model, texts, cfg.embedding.model_batch)

        providers = model_providers()

    return Resources(
        convert=convert,
        split=lambda markdown: split_markdown(splitter, markdown),
        embed=embed_fn,
        write=writer.write,
        delete_document=writer.delete_document,
        lookup_document=lambda fp: retry(
            lambda: doc_index.lookup(fp), cfg.write_tries, cfg.retry_pause_s
        ),
        init_s=round(time.time() - t0, 1),
        providers=providers,
        write_markdown=(
            markdown_writer(cfg)
            if cfg.upload_markdown and not cfg.from_markdown
            else None
        ),
    )


def init_convert_resources(cfg: IngestionConfig) -> ConvertResources:
    """Docling converter and markdown writer for stage convert. No libs bundle on CPU, no embedding model, no store."""
    t0 = time.time()
    preload_libstdcxx()
    if cfg.libs_device == "cuda":
        prepare_libs(cfg.app_s3, cfg.bundles, "cuda")
    convert = docling_convert(cfg)
    return ConvertResources(
        convert=convert,
        write_markdown=markdown_writer(cfg),
        init_s=round(time.time() - t0, 1),
    )


def stamped_convert(
    convert: Callable[[Any, str], tuple[str, dict[str, Any], float]],
    payload: Any,
    key: str,
) -> tuple[str, dict[str, Any], float, dict[str, float]]:
    """Run convert and add the wall-clock start and end of the conversion (timestamps, not durations)."""
    start = time.time()
    markdown, meta, convert_s = convert(payload, key)
    end = time.time()
    return (
        markdown,
        meta,
        convert_s,
        {"convert_start_ts": round(start, 3), "convert_end_ts": round(end, 3)},
    )


def make_load_doc(
    cfg: IngestionConfig, res: Resources
) -> Callable[[Fetched], tuple[list[str], dict[str, Any], dict[str, Any]]]:
    error_label = "markdown" if cfg.from_markdown else "download"

    def load_doc(doc: Fetched) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
        if doc.error:
            raise RuntimeError(f"{error_label}: {doc.error}")
        payload: Payload = doc.value
        markdown, docling_meta, convert_s, stamps = stamped_convert(
            res.convert, payload, doc.key
        )
        uploaded_key = None
        if res.write_markdown:
            try:
                uploaded_key = res.write_markdown(
                    doc.key,
                    markdown,
                    build_meta(doc.key, doc.etag, doc.size, docling_meta),
                )
            except Exception as e:
                raise RuntimeError(f"markdown upload: {type(e).__name__}: {e}") from e
        t = time.time()
        chunks = res.split(markdown)
        chunk_s = time.time() - t
        filepath = document_location(cfg.input_s3, doc.key)
        existing = res.lookup_document(filepath)
        document_id = existing.document_id if existing else generate_document_id()
        created_at = existing.created_at if existing else None
        meta = document_metadata(
            doc.key, docling_meta.get("title"), document_id, filepath
        )
        markdown_path = cfg.output_s3.object_url(
            uploaded_key or markdown_key(cfg.markdown_prefix, doc.key)
        )
        res.delete_document(document_id)
        info = {
            "document": {
                "meta": meta,
                "chunk_ids": [chunk_id_for(text, meta) for text in chunks],
                "created_at": created_at,
                "markdownfilepath": markdown_path,
            },
            "etag": doc.etag,
            "size": doc.size,
            "bytes": payload.size,
            "pages": docling_meta.get("page_count") or 0,
            "download_s": doc.download_s,
            "wait_s": doc.wait_s,
            "convert_s": convert_s,
            "chunk_s": chunk_s,
            **stamps,
        }
        if uploaded_key:
            info["markdown"] = uploaded_key
        return chunks, meta, info

    return load_doc


def s3_documents(items: list[tuple], cfg: IngestionConfig) -> Iterator[Fetched]:
    """Items downloaded ahead of the consumer by prefetch threads.

    With cfg.from_markdown the fetched value is the cached markdown of the item (CachedMarkdown), read from the
    output location, and a missing or stale cache entry becomes Fetched.error.
    """
    from boto3.s3.transfer import TransferConfig

    if cfg.from_markdown:
        output_clients = ThreadLocalClient(
            lambda: make_s3_client(cfg.output_s3, cfg.reader.pool_size)
        )
        return prefetch(
            items,
            markdown_fetcher(
                output_clients.get, cfg.output_s3.bucket, cfg.markdown_prefix
            ),
            readers=cfg.reader.readers,
            max_docs=cfg.reader.prefetch_docs,
            max_bytes=cfg.reader.prefetch_bytes,
        )
    clients = ThreadLocalClient(
        lambda: make_s3_client(cfg.input_s3, cfg.reader.pool_size)
    )
    fetch = s3_fetcher(
        clients.get,
        cfg.input_s3.bucket,
        mem_threshold=cfg.reader.mem_threshold,
        transfer_config=TransferConfig(
            multipart_threshold=64 * 2**20,
            multipart_chunksize=16 * 2**20,
            max_concurrency=4,
        ),
    )
    return prefetch(
        items,
        fetch,
        readers=cfg.reader.readers,
        max_docs=cfg.reader.prefetch_docs,
        max_bytes=cfg.reader.prefetch_bytes,
        release=remove_payload,
    )


def process_documents(
    docs: Iterable[Fetched],
    total: int,
    cfg: IngestionConfig,
    res: Resources,
    part: int,
    host: str,
) -> Iterator[dict[str, Any]]:
    """One result per document. Docling runs in a single thread, embedding and store writes in their own."""
    emb = cfg.embedding
    for result in run_pipelined(
        docs,
        total,
        make_load_doc(cfg, res),
        res.embed,
        res.write,
        key_of=lambda d: d.key,
        embed_batch=emb.embed_batch,
        write_batch=cfg.write_batch,
        readers=cfg.pipeline_readers,
        queue_size=emb.queue_size,
        sort_by_length=emb.sort_chunks,
        prefix=emb.passage_prefix,
    ):
        result.update(
            host=host, part=part, init_s=res.init_s, embed_providers=res.providers
        )
        yield result


def init_failure(host: str, error: Exception) -> dict[str, Any]:
    import traceback

    return {
        "source": "init_failed",
        "status": "failed",
        "host": host,
        "error": f"init: {type(error).__name__}: {error}\n{traceback.format_exc()}"[
            :4000
        ],
    }


def e2e_partition(
    rows: Iterable[Any],
    cfg: IngestionConfig,
    part: int,
    resources_factory: Callable[[IngestionConfig], Resources] = init_resources,
    documents_factory: Callable[
        [list[tuple], IngestionConfig], Iterable[Fetched]
    ] = s3_documents,
) -> Iterator[dict[str, Any]]:
    """Yield one result per document of the partition, or a single init_failed result when setup fails."""
    host = host_id()
    try:
        res = resources_factory(cfg)
    except Exception as e:
        yield init_failure(host, e)
        return
    items = list(flatten_items(rows))
    if not items:
        return
    yield from process_documents(
        documents_factory(items, cfg), len(items), cfg, res, part, host
    )


def convert_documents(
    docs: Iterable[Fetched], cfg: IngestionConfig, res: ConvertResources
) -> Iterator[dict[str, Any]]:
    """One result per document: Docling markdown and meta written to S3, or the failure."""
    for doc in docs:
        result = new_result(doc.key)
        result.update(
            etag=doc.etag,
            size=doc.size,
            download_s=round(doc.download_s, 3),
            wait_s=round(doc.wait_s, 3),
        )
        try:
            if doc.error:
                raise RuntimeError(f"download: {doc.error}")
            payload: Payload = doc.value
            markdown, docling_meta, convert_s, stamps = stamped_convert(
                res.convert, payload, doc.key
            )
            result.update(
                bytes=payload.size,
                pages=docling_meta.get("page_count") or 0,
                convert_s=round(convert_s, 3),
                **stamps,
            )
            t = time.time()
            result["markdown"] = res.write_markdown(
                doc.key, markdown, build_meta(doc.key, doc.etag, doc.size, docling_meta)
            )
            result["write_s"] = round(time.time() - t, 3)
        except Exception as e:
            result["status"], result["error"] = (
                "failed",
                f"{type(e).__name__}: {e}"[:500],
            )
        yield result


def convert_partition(
    rows: Iterable[Any],
    cfg: IngestionConfig,
    part: int,
    resources_factory: Callable[
        [IngestionConfig], ConvertResources
    ] = init_convert_resources,
    documents_factory: Callable[
        [list[tuple], IngestionConfig], Iterable[Fetched]
    ] = s3_documents,
) -> Iterator[dict[str, Any]]:
    """Stage convert of one partition: one result per document, or a single init_failed result when setup fails."""
    host = host_id()
    try:
        res = resources_factory(cfg)
    except Exception as e:
        yield init_failure(host, e)
        return
    items = list(flatten_items(rows))
    if not items:
        return
    for result in convert_documents(documents_factory(items, cfg), cfg, res):
        result.update(host=host, part=part, init_s=res.init_s)
        yield result


def task_cpus(ctx: Any) -> int | None:
    """spark.task.cpus as seen by the task (TaskContext.cpus(), Spark 3.3+), None when unavailable."""
    getter = getattr(ctx, "cpus", None)
    if getter is None:
        return None
    try:
        return int(getter())
    except Exception:
        return None


def recorded_partition(
    rows: Iterable[Any], cfg: IngestionConfig
) -> Iterator[dict[str, Any]]:
    """Spark partition function.

    Per-document results go to S3 in batches and into counters; the partition yields only one small summary, so
    the driver never collects one dict per document.
    """
    from pyspark import TaskContext

    ctx = TaskContext.get()
    if ctx is None:
        raise RuntimeError("recorded_partition must run inside a Spark task")
    part = ctx.partitionId()
    s3 = make_s3_client(cfg.output_s3, cfg.reader.pool_size)
    settings = {
        "threads": cfg.docling_threads,
        "executor_cores": cfg.executor_cores,
        "task_cpus": task_cpus(ctx),
    }
    recorder = BatchedRecorder(
        lambda key, body: s3.put_object(
            Bucket=cfg.output_s3.bucket, Key=key, Body=body
        ),
        cfg.progress_prefix,
        part,
        attempt=ctx.attemptNumber(),
        flush_docs=cfg.record_batch,
        flush_s=cfg.record_flush_s,
        context={"target": cfg.target, **settings},
    )
    documents = (
        None
        if cfg.stage == "convert"
        else DocumentRecorder(
            lambda: build_document_index(cfg),
            flush_docs=cfg.record_batch,
            flush_s=cfg.record_flush_s,
            tries=cfg.write_tries,
            pause_s=cfg.retry_pause_s,
        )
    )
    acc = Accumulator()
    t0 = time.time()
    run_partition = convert_partition if cfg.stage == "convert" else e2e_partition
    try:
        for result in run_partition(rows, cfg, part):
            detail = result.pop("document", None)
            acc.add(result)
            if result.get("source") != "init_failed":
                recorder.add(result)
                if documents is not None:
                    documents.add(build_document_record(cfg, result, detail))
    finally:
        recorder.close()
        if documents is not None:
            documents.close()
    acc.n["record_errors"] = recorder.errors
    acc.n["document_errors"] = documents.errors if documents is not None else 0
    yield {**acc.summary(part, time.time() - t0), **settings}
