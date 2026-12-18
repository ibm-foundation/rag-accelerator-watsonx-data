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

"""Driver side of the ingestion job: build the config, list S3, skip known documents, run partitions, write the report."""

import argparse
import json
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from typing import Any

from rag_accelerator.spark.common.config import (
    ChunkingSettings,
    ElasticsearchSettings,
    EmbeddingSettings,
    IngestionConfig,
    MilvusSettings,
    ReaderSettings,
    decode_pem,
    s3_settings,
)
from rag_accelerator.spark.common.devices import resolve_devices
from rag_accelerator.spark.common.s3 import make_s3_client

from .balance import balance_by_size
from .bootstrap import prepare_libs
from .embedding import check_model, supported_dimensions
from .report_metrics import build_report
from .run_state import load_manifest, unchanged

CONF_PREFIX = "spark.ingest."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Ingest documents from S3 into a vector store"
    )
    ap.add_argument("--index", default=None, help="required for --stage all")
    ap.add_argument(
        "--stage",
        choices=["convert", "all"],
        default="all",
        help="convert: Docling only, markdown goes to S3; all: convert, chunk, embed, write",
    )
    ap.add_argument(
        "--from-markdown",
        action="store_true",
        help="stage all: read the markdown written by --stage convert instead of converting",
    )
    ap.add_argument(
        "--markdown-prefix",
        default="",
        help="key prefix in the output bucket where markdown and meta objects are written (and read with --from-markdown); default: <output key prefix>markdown/",
    )
    ap.add_argument(
        "--no-upload-markdown",
        action="store_true",
        help="stage all: do not store the Docling markdown on S3",
    )
    ap.add_argument("--store", choices=["milvus", "elasticsearch"], default="milvus")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--suffix", default=".pdf")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--partitions", type=int, default=4)
    ap.add_argument("--balance", choices=["size", "none"], default="size")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip documents an earlier run recorded as done with the same etag and size; not change detection",
    )
    ap.add_argument(
        "--run-id",
        type=int,
        default=None,
        help="id of the run (names the progress and report prefixes); default: driver time",
    )
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="device of both steps; wins over --convert-device and --embedding-device",
    )
    ap.add_argument(
        "--convert-device",
        choices=["cpu", "cuda"],
        default=None,
        help="device of the Docling conversion (default cpu)",
    )
    ap.add_argument(
        "--embedding-device",
        choices=["cpu", "cuda"],
        default=None,
        help="device of the embedding (default cpu)",
    )
    ap.add_argument(
        "--convert-gpu-batch",
        type=int,
        default=64,
        help="Docling layout and OCR batch size when the conversion runs on cuda",
    )
    ap.add_argument("--embed-batch", type=int, default=512)
    ap.add_argument("--model-batch", type=int, default=None)
    ap.add_argument(
        "--gpu-model-batch",
        type=int,
        default=128,
        help="model forward batch size when embedding device is cuda (default 128); overridden by --model-batch",
    )
    ap.add_argument("--gpu-mem-limit-mb", type=int, default=None)
    ap.add_argument("--queue-size", type=int, default=None)
    ap.add_argument("--no-sort-chunks", action="store_true")
    ap.add_argument("--passage-prefix", default="passage: ")
    ap.add_argument(
        "--embedding-model",
        default=EmbeddingSettings().model_name,
        help="fastembed model name; its bundle must be uploaded with scripts/bundles.py embedding-model --model",
    )
    ap.add_argument(
        "--embedding-dimension",
        type=int,
        default=None,
        help="expected vector dimension; default: the dimension fastembed reports for the model",
    )
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument(
        "--pipeline-readers",
        type=int,
        default=None,
        help="reader threads inside the pipelined embed loop (Docling workers per partition); default 2 for cuda embedding, 1 for cpu",
    )
    ap.add_argument("--prefetch-docs", type=int, default=4)
    ap.add_argument("--prefetch-mb", type=int, default=512)
    ap.add_argument("--mem-threshold-mb", type=int, default=64)
    ap.add_argument("--docling-input", choices=["stream", "file"], default="stream")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--chunk-overlap", type=int, default=128)
    ap.add_argument("--write-batch", type=int, default=100)
    ap.add_argument("--record-batch", type=int, default=25)
    ap.add_argument(
        "--no-replace-existing",
        action="store_true",
        help="stage all: do not delete the earlier rows of a document before writing it again",
    )
    ap.add_argument(
        "--shard", default="", help="i/N: process keys[i::N] of the sorted list"
    )
    ap.add_argument(
        "--es-model-id",
        dest="es_model_id",
        default=None,
        help="Elasticsearch hosted model ID or inference endpoint ID for server-side embedding generation",
    )
    args = ap.parse_args(argv)
    if args.stage == "all" and not args.index:
        ap.error("--index is required for --stage all")
    if args.stage == "convert" and args.from_markdown:
        ap.error("--from-markdown applies to --stage all only")
    if args.stage == "convert" and args.no_upload_markdown:
        ap.error("--no-upload-markdown applies to --stage all only")
    if args.store != "elasticsearch" and args.es_model_id:
        ap.error("--es-model-id is only supported with --store elasticsearch")
    return args


def require_conf(conf: Callable[[str], str | None], keys: Sequence[str]) -> None:
    missing = [f"{CONF_PREFIX}{k}" for k in keys if not conf(f"{CONF_PREFIX}{k}")]
    if missing:
        raise ValueError("missing Spark conf: " + ", ".join(missing))


def milvus_settings(conf: Callable[[str], str | None]) -> MilvusSettings:
    require_conf(conf, ("milvus_host", "milvus_port", "milvus_user", "milvus_password"))
    return MilvusSettings(
        host=conf(f"{CONF_PREFIX}milvus_host") or "",
        port=int(conf(f"{CONF_PREFIX}milvus_port") or 0),
        username=conf(f"{CONF_PREFIX}milvus_user") or "",
        password=conf(f"{CONF_PREFIX}milvus_password") or "",
        database=conf(f"{CONF_PREFIX}milvus_database") or "default",
        ca_certificate=decode_pem(conf(f"{CONF_PREFIX}milvus_ca_certificate")),
    )


def elasticsearch_settings(
    conf: Callable[[str], str | None],
    es_model_id: str | None = None,
) -> ElasticsearchSettings:
    require_conf(conf, ("es_url",))
    if not conf(f"{CONF_PREFIX}es_api_key"):
        require_conf(conf, ("es_user", "es_password"))
    model_id = es_model_id or conf(f"{CONF_PREFIX}es_model_id")
    return ElasticsearchSettings(
        url=conf(f"{CONF_PREFIX}es_url") or "",
        username=conf(f"{CONF_PREFIX}es_user"),
        password=conf(f"{CONF_PREFIX}es_password"),
        api_key=conf(f"{CONF_PREFIX}es_api_key"),
        ca_certificate=decode_pem(conf(f"{CONF_PREFIX}es_ca_certificate")),
        model_id=model_id or None,
    )


def resolve_args_devices(
    args: argparse.Namespace,
) -> tuple[str, str, list[str]]:
    return resolve_devices(
        args.device, args.convert_device, args.embedding_device, args.stage
    )


def build_config(
    args: argparse.Namespace,
    conf: Callable[[str], str | None],
    hadoop: Callable[[str], str | None],
    run_id: int | None = None,
) -> IngestionConfig:
    """Config from CLI args plus spark.ingest.* conf and the Hadoop s3a settings of each S3 bucket.

    The run id is args.run_id when given, else run_id, else the current time.
    """
    convert_device, embedding_device, _ = resolve_args_devices(args)
    if args.run_id is not None:
        run_id = args.run_id
    elif run_id is None:
        run_id = int(time.time())
    executor_cores = conf("spark.executor.cores")
    needs_store = args.stage == "all"
    return IngestionConfig(
        input_s3=s3_settings(conf, hadoop, "input"),
        output_s3=s3_settings(conf, hadoop, "output"),
        app_s3=s3_settings(conf, hadoop, "app"),
        stage=args.stage,
        from_markdown=args.from_markdown,
        upload_markdown=not args.no_upload_markdown,
        markdown_location=args.markdown_prefix,
        index=args.index or "",
        store=args.store,
        milvus=(
            milvus_settings(conf) if needs_store and args.store == "milvus" else None
        ),
        elasticsearch=(
            elasticsearch_settings(conf, getattr(args, "es_model_id", None))
            if needs_store and args.store == "elasticsearch"
            else None
        ),
        replace_existing=not args.no_replace_existing,
        embedding=EmbeddingSettings(
            **(
                {"dimension": args.embedding_dimension}
                if args.embedding_dimension is not None
                else {}
            ),
            model_name=args.embedding_model,
            device=embedding_device,
            threads=args.threads,
            embed_batch=args.embed_batch,
            model_batch=(
                args.model_batch
                if args.model_batch is not None
                else (args.gpu_model_batch if embedding_device == "cuda" else 8)
            ),
            gpu_mem_limit_mb=args.gpu_mem_limit_mb,
            queue_size=args.queue_size,
            sort_chunks=not args.no_sort_chunks,
            passage_prefix=args.passage_prefix,
        ),
        chunking=ChunkingSettings(
            chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
        ),
        reader=ReaderSettings(
            readers=args.readers,
            prefetch_docs=args.prefetch_docs,
            prefetch_mb=args.prefetch_mb,
            mem_threshold_mb=args.mem_threshold_mb,
            docling_stream=args.docling_input == "stream",
        ),
        prefix=args.prefix,
        suffix=args.suffix,
        limit=args.limit,
        partitions=args.partitions,
        balance=args.balance,
        skip_existing=args.skip_existing,
        ocr=not args.no_ocr,
        docling_threads=args.threads,
        convert_device=convert_device,
        convert_gpu_batch=args.convert_gpu_batch,
        pipeline_readers=(
            args.pipeline_readers
            if args.pipeline_readers is not None
            else (2 if embedding_device == "cuda" else 1)
        ),
        write_batch=args.write_batch,
        record_batch=args.record_batch,
        executor_cores=int(executor_cores) if executor_cores else None,
        run_id=run_id,
    )


def list_items(s3: Any, cfg: IngestionConfig) -> list[tuple[str, int, str]]:
    """Sorted (key, size, etag) of the objects under the input prefix + cfg.prefix whose key ends with cfg.suffix."""
    items = sorted(
        (o["Key"], o["Size"], o["ETag"])
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=cfg.input_s3.bucket, Prefix=cfg.source_prefix
        )
        for o in page.get("Contents", [])
        if o["Key"].lower().endswith(cfg.suffix)
    )
    return items[: cfg.limit] if cfg.limit else items


def skip_known(
    s3: Any, cfg: IngestionConfig, items: list[tuple]
) -> tuple[list[tuple], int]:
    """(items to process, number skipped): documents already recorded as ok for this target."""

    def list_keys(prefix: str) -> list[str]:
        return [
            o["Key"]
            for page in s3.get_paginator("list_objects_v2").paginate(
                Bucket=cfg.output_s3.bucket, Prefix=prefix
            )
            for o in page.get("Contents", [])
        ]

    def get_body(key: str) -> bytes:
        return s3.get_object(Bucket=cfg.output_s3.bucket, Key=key)["Body"].read()

    manifest = load_manifest(list_keys, get_body, cfg.state_prefix, cfg.target)
    return unchanged(items, manifest)


def shard_items(items: list[tuple], shard: str) -> list[tuple]:
    if not shard:
        return items
    index, count = (int(x) for x in shard.split("/"))
    return items[index::count]


def make_groups(items: list[tuple], partitions: int, balance: str) -> list[list[tuple]]:
    n = max(1, min(partitions, len(items)))
    if balance == "size":
        return balance_by_size(items, n)
    return [items[i::n] for i in range(n)]


def ensure_index(cfg: IngestionConfig) -> None:
    """Create or check the chunk index and the document index once on the driver, so partitions do not race."""
    from .writer import build_document_index, build_store

    build_store(cfg).ensure_index()
    build_document_index(cfg).ensure_index()


def count_index_rows(cfg: IngestionConfig) -> dict[str, Any]:
    """Rows in the target index as report fields. Best effort: a failed count is reported and never raises."""
    from .writer import build_store

    try:
        return {"index_rows": build_store(cfg).count()}
    except Exception as e:
        return {
            "index_rows": None,
            "index_rows_error": f"{type(e).__name__}: {e}"[:300],
        }


def count_document_rows(cfg: IngestionConfig) -> dict[str, Any]:
    """Records in the document index as report fields. Best effort: a failed count is reported and never raises."""
    from .writer import build_document_index

    try:
        return {"document_rows": build_document_index(cfg).count()}
    except Exception as e:
        return {
            "document_rows": None,
            "document_rows_error": f"{type(e).__name__}: {e}"[:300],
        }


def run_groups(sc: Any, cfg: IngestionConfig, groups: list[list[tuple]]) -> list[dict]:
    from .job import recorded_partition

    return (
        sc.parallelize(groups, len(groups))
        .mapPartitions(lambda rows: recorded_partition(rows, cfg))
        .collect()
    )


def write_report(sc: Any, cfg: IngestionConfig, report: dict[str, Any]) -> str:
    out = f"s3a://{cfg.output_s3.bucket}/{cfg.report_prefix}"
    sc.parallelize([json.dumps(report, indent=2)], 1).saveAsTextFile(out)
    return out


def describe_run(cfg: IngestionConfig) -> str:
    if cfg.stage == "convert":
        return (
            f"stage=convert | markdown=s3://{cfg.output_s3.bucket}/{cfg.markdown_prefix} | "
            f"convert_device={cfg.convert_device} | progress=s3://{cfg.output_s3.bucket}/{cfg.progress_prefix}/"
        )
    source = "markdown cache" if cfg.from_markdown else "docling"
    markdown = (
        f"markdown=s3://{cfg.output_s3.bucket}/{cfg.markdown_prefix}"
        if cfg.from_markdown or cfg.upload_markdown
        else "markdown=not stored"
    )
    return (
        f"stage=all | source={source} | {markdown} | index={cfg.index_name} | "
        f"convert_device={cfg.convert_device} | embedding_device={cfg.embedding.device} | "
        f"progress=s3://{cfg.output_s3.bucket}/{cfg.progress_prefix}/"
    )


def resolve_dimension(
    cfg: IngestionConfig, explicit: int | None, supported: dict[str, int]
) -> IngestionConfig:
    """Config whose embedding dimension is the one fastembed reports for the model, unless one was given explicitly."""
    model = cfg.embedding.model_name
    if explicit is not None or model not in supported:
        return cfg
    embedding = cfg.embedding.model_copy(update={"dimension": supported[model]})
    return cfg.model_copy(update={"embedding": embedding})


def run(spark: Any, args: argparse.Namespace) -> dict[str, Any]:
    sc = spark.sparkContext
    for warning in resolve_args_devices(args)[2]:
        print(warning, file=sys.stderr)
    spark_conf = sc.getConf()
    hadoop_conf = sc._jsc.hadoopConfiguration()
    cfg = build_config(args, spark_conf.get, hadoop_conf.get)
    if cfg.stage == "all":
        prepare_libs(cfg.app_s3, cfg.bundles, "cpu")
        if not (
            cfg.store == "elasticsearch"
            and cfg.elasticsearch
            and cfg.elasticsearch.model_id
        ):
            supported = supported_dimensions()
            cfg = resolve_dimension(cfg, args.embedding_dimension, supported)
            check_model(cfg.embedding, supported)
        ensure_index(cfg)

    input_client = make_s3_client(cfg.input_s3, cfg.reader.pool_size)
    items = list_items(input_client, cfg)
    skipped = 0
    if cfg.skip_existing:
        items, skipped = skip_known(
            make_s3_client(cfg.output_s3, cfg.reader.pool_size), cfg, items
        )
    items = shard_items(items, args.shard)
    print(
        f"[ingest] {len(items)} {cfg.suffix} files (skipped {skipped}, "
        f"{sum(it[1] for it in items) / 1e6:.0f} MB) | {describe_run(cfg)}"
    )
    t0 = time.time()
    raw: list[dict] = []
    if items:
        raw = run_groups(sc, cfg, make_groups(items, cfg.partitions, cfg.balance))
    report = build_report(
        len(items),
        skipped,
        round(time.time() - t0, 1),
        raw,
        records_prefix=cfg.progress_prefix,
    )
    report["stage"] = cfg.stage
    if cfg.stage == "all":
        report["index"] = cfg.index_name
        report["from_markdown"] = cfg.from_markdown
        report["markdown"] = (
            f"s3://{cfg.output_s3.bucket}/{cfg.markdown_prefix}"
            if cfg.from_markdown or cfg.upload_markdown
            else None
        )
        if items:
            report.update(count_index_rows(cfg))
            report.update(count_document_rows(cfg))
    else:
        report["markdown"] = f"s3://{cfg.output_s3.bucket}/{cfg.markdown_prefix}"
    report["report"] = write_report(sc, cfg, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    try:
        report = run(spark, args)
    except Exception:
        print("=== DRIVER CRASH ===", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    finally:
        spark.stop()
    summary = {
        k: v for k, v in report.items() if k not in ("partition_summaries", "errors")
    }
    print(json.dumps(summary), "report:", report["report"])
    for e in report.get("errors") or []:
        print(f"[ingest] failed: {e['source']}: {e['error']}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
