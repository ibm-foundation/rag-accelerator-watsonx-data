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

"""Command line to submit an ingestion_pipeline or taxonomy_pipeline run to the watsonx.data Spark engine, print its parameters, follow it and cancel it."""

import argparse
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rag_accelerator.spark.common.s3 import make_s3_client

from .cpd import CpdClient
from .package import build_package, upload_app
from .parameters import format_parameters
from .payload import (
    RunOptions,
    TaxonomyOptions,
    build_payload,
    build_taxonomy_payload,
    gpu_concurrency_warning,
    package_uri,
    progress_prefix,
    redact,
    report_prefix,
    taxonomy_report_dir,
)
from .progress import count_recorded
from .settings import ClusterSettings

STOP_ACCEPTED = (200, 202, 204)


def add_submit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", help="required for --stage all")
    parser.add_argument("--stage", choices=("convert", "all"))
    parser.add_argument("--from-markdown", dest="from_markdown", action="store_true")
    parser.add_argument(
        "--markdown-prefix",
        dest="markdown_prefix",
        help="key prefix in the output bucket for the markdown and meta objects; default <S3_OUTPUT_URL key prefix>markdown/",
    )
    parser.add_argument(
        "--no-upload-markdown",
        dest="upload_markdown",
        action="store_false",
        help="stage all: do not store the Docling markdown on S3",
    )
    parser.add_argument("--app-name", dest="app_name")
    parser.add_argument("--prefix")
    parser.add_argument("--suffix")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="device of both steps; wins over --convert-device and --embedding-device",
    )
    parser.add_argument(
        "--convert-device",
        dest="convert_device",
        choices=("cpu", "cuda"),
        help="device of the Docling conversion (default cpu)",
    )
    parser.add_argument(
        "--embedding-device",
        dest="embedding_device",
        choices=("cpu", "cuda"),
        help="device of the embedding (default cpu)",
    )
    parser.add_argument(
        "--convert-gpu-batch",
        dest="convert_gpu_batch",
        type=int,
        help="Docling layout and OCR batch size when the conversion runs on cuda (default 64)",
    )
    parser.add_argument(
        "--gpu-model-batch",
        dest="gpu_model_batch",
        type=int,
        help="model forward batch size when embedding device is cuda (default 128); overridden by --app-args --model-batch",
    )
    parser.add_argument(
        "--embedding-model",
        dest="embedding_model",
        help="fastembed model name (default intfloat/multilingual-e5-large); its bundle must be uploaded with scripts/bundles.py embedding-model --model",
    )
    parser.add_argument(
        "--embedding-dimension",
        dest="embedding_dimension",
        type=int,
        help="expected vector dimension; default: the dimension fastembed reports for the model",
    )
    parser.add_argument(
        "--pipeline-readers",
        dest="pipeline_readers",
        type=int,
        help="reader threads inside the pipelined embed loop per partition; default 2 for cuda embedding, 1 for cpu",
    )
    parser.add_argument("--threads", type=int)
    parser.add_argument("--executors", type=int)
    parser.add_argument("--executor-cores", dest="executor_cores", type=int)
    parser.add_argument("--executor-memory", dest="executor_memory")
    parser.add_argument("--driver-cores", dest="driver_cores", type=int)
    parser.add_argument("--driver-memory", dest="driver_memory")
    parser.add_argument(
        "--partitions-per-executor", dest="partitions_per_executor", type=int
    )
    parser.add_argument("--task-cpus", dest="task_cpus", type=int)
    parser.add_argument("--no-ocr", dest="no_ocr", action="store_true")
    parser.add_argument(
        "--skip-existing",
        dest="skip_existing",
        action="store_true",
        help="skip documents an earlier run recorded as done with the same etag and size; not change detection",
    )
    parser.add_argument(
        "--es-model-id",
        dest="es_model_id",
        help="Elasticsearch hosted model ID or inference endpoint ID for server-side embedding inference",
    )
    parser.add_argument(
        "--no-pin-gpu-nodes", dest="pin_gpu_nodes", action="store_false"
    )
    parser.add_argument(
        "--conf",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra Spark conf, repeatable",
    )
    parser.add_argument(
        "--app-args",
        dest="app_args",
        nargs=argparse.REMAINDER,
        help="driver flags passed through as they are; must be the last option",
    )


def add_taxonomy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", required=True, help="corpus collection or index")
    parser.add_argument(
        "--analytics-index",
        dest="analytics_index",
        help="also save the report into this analytics collection or index",
    )
    parser.add_argument("--slices", type=int, help="parallel scan slices of the corpus")
    parser.add_argument("--app-name", dest="app_name")
    parser.add_argument("--executors", type=int)
    parser.add_argument("--executor-cores", dest="executor_cores", type=int)
    parser.add_argument("--executor-memory", dest="executor_memory")
    parser.add_argument("--driver-cores", dest="driver_cores", type=int)
    parser.add_argument("--driver-memory", dest="driver_memory")
    parser.add_argument(
        "--conf",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra Spark conf, repeatable",
    )
    parser.add_argument(
        "--app-args",
        dest="app_args",
        nargs=argparse.REMAINDER,
        help="driver flags (--level, --max-levels, --no-llm, ...) passed through as they are; must be the last option",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m rag_accelerator.spark.spark_submit",
        description="Submit, follow and cancel ingestion_pipeline and taxonomy_pipeline runs, and print their parameters. Cluster access comes from environment variables (see docs/operator-guide.md).",
    )
    commands = ap.add_subparsers(dest="command", required=True)
    polling = argparse.ArgumentParser(add_help=False)
    polling.add_argument("--poll", type=float, default=10.0)
    polling.add_argument("--timeout", type=float)

    ingestion = commands.add_parser(
        "ingestion_pipeline",
        parents=[polling],
        help="upload the application and start an ingestion pipeline run",
    )
    add_submit_arguments(ingestion)
    ingestion.add_argument(
        "--dry-run",
        action="store_true",
        help="print the payload without uploading or submitting",
    )
    ingestion.add_argument(
        "--wait", action="store_true", help="follow the run until it ends"
    )

    taxonomy = commands.add_parser(
        "taxonomy_pipeline",
        parents=[polling],
        help="upload the application and start a taxonomy pipeline run over an ingested corpus",
    )
    add_taxonomy_arguments(taxonomy)
    taxonomy.add_argument(
        "--dry-run",
        action="store_true",
        help="print the payload without uploading or submitting",
    )
    taxonomy.add_argument(
        "--wait", action="store_true", help="follow the run until it ends"
    )

    gen_params = commands.add_parser(
        "generate_parameters",
        help="format and print application parameters and Spark config of a pipeline for manual job submission",
    )
    pipelines = gen_params.add_subparsers(dest="pipeline", required=True)
    for name, add_arguments in (
        ("ingestion_pipeline", add_submit_arguments),
        ("taxonomy_pipeline", add_taxonomy_arguments),
    ):
        pipeline = pipelines.add_parser(
            name, help=f"print the parameters of the {name} application"
        )
        add_arguments(pipeline)
        pipeline.add_argument(
            "--show-secrets",
            dest="show_secrets",
            action="store_true",
            help="print unredacted secrets in Spark conf",
        )

    for name, text, parents in (
        ("status", "print the application details", []),
        ("wait", "follow an application until it ends", [polling]),
        ("cancel", "stop an application", []),
    ):
        command = commands.add_parser(name, parents=parents, help=text)
        command.add_argument("app_id")
    return ap


def parse_conf(pairs: Sequence[str]) -> dict[str, str]:
    conf = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--conf expects KEY=VALUE, got '{pair}'")
        conf[key] = value
    return conf


def run_options(args: argparse.Namespace) -> RunOptions:
    values = {
        name: getattr(args, name)
        for name in RunOptions.model_fields
        if getattr(args, name, None) is not None
    }
    values["extra_conf"] = parse_conf(args.conf)
    return RunOptions(**values)


def taxonomy_options(args: argparse.Namespace) -> TaxonomyOptions:
    values = {
        name: getattr(args, name)
        for name in TaxonomyOptions.model_fields
        if getattr(args, name, None) is not None
    }
    values["extra_conf"] = parse_conf(args.conf)
    return TaxonomyOptions(**values)


def succeeded(details: Mapping[str, Any]) -> bool:
    """A run is good when it finished and the driver returned 0 (a missing return code counts as 0)."""
    return str(details.get("state", "")).lower() == "finished" and str(
        details.get("return_code", 0)
    ) in ("0", "None")


def follow(
    client: CpdClient,
    app_id: str,
    poll: float,
    timeout: float | None,
    recorded: Callable[[], int] | None = None,
) -> int:
    """Wait for the run and print its state; recorded, when given, returns the documents recorded so far."""

    def on_poll(state: str, elapsed: float) -> None:
        if recorded:
            print(
                f"[{app_id}] {state}, {recorded()} documents recorded ({elapsed:.0f}s)"
            )

    details = client.wait(
        app_id,
        poll_s=poll,
        timeout_s=timeout,
        on_state=lambda state, elapsed: print(
            f"[{app_id}] {state} after {elapsed:.0f}s"
        ),
        on_poll=on_poll,
    )
    print(json.dumps(details, indent=2, default=str))
    if succeeded(details):
        return 0
    print(f"[{app_id}] did not finish cleanly", file=sys.stderr)
    return 1


def submit(
    args: argparse.Namespace,
    settings: ClusterSettings,
    client: CpdClient,
    s3: Any,
    out_dir: Path,
) -> int:
    options = run_options(args)
    run_id = options.run_id or int(time.time())
    options = options.model_copy(update={"run_id": run_id})
    warnings = options.resolved_devices[2]
    warning = gpu_concurrency_warning(options)
    for text in [*warnings, *([warning] if warning else [])]:
        print(text, file=sys.stderr)
    package = build_package(out_dir)
    payload = build_payload(settings, options, package_uri(settings, package.name))
    print(json.dumps(redact(payload), indent=2))
    if args.dry_run:
        return 0
    upload_app(s3 or make_s3_client(settings.app_s3), settings, package)
    s3 = s3 or make_s3_client(settings.output_s3)
    app_id = client.submit(payload)
    bucket = settings.output_s3.bucket
    progress = progress_prefix(settings, run_id)
    print(f"application: {app_id}")
    print(f"run id: {run_id}")
    print(f"progress: s3://{bucket}/{progress}")
    print(f"report: s3://{bucket}/{report_prefix(settings, run_id)}")
    if not args.wait:
        return 0
    return follow(
        client,
        app_id,
        args.poll,
        args.timeout,
        lambda: count_recorded(s3, bucket, progress),
    )


def submit_taxonomy(
    args: argparse.Namespace,
    settings: ClusterSettings,
    client: CpdClient,
    s3: Any,
    out_dir: Path,
) -> int:
    options = taxonomy_options(args)
    run_id = options.run_id or int(time.time())
    options = options.model_copy(update={"run_id": run_id})
    package = build_package(out_dir)
    payload = build_taxonomy_payload(
        settings, options, package_uri(settings, package.name)
    )
    print(json.dumps(redact(payload), indent=2))
    if args.dry_run:
        return 0
    upload_app(
        s3 or make_s3_client(settings.app_s3),
        settings,
        package,
        "taxonomy_pipeline_app.py",
    )
    app_id = client.submit(payload)
    print(f"application: {app_id}")
    print(f"run id: {run_id}")
    reports = taxonomy_report_dir(settings, options.index)
    print(f"reports: s3://{settings.output_s3.bucket}/{reports}")
    if not args.wait:
        return 0
    return follow(client, app_id, args.poll, args.timeout)


def generate_parameters_command(
    args: argparse.Namespace,
    settings: ClusterSettings,
) -> int:
    if args.pipeline == "taxonomy_pipeline":
        options = taxonomy_options(args)
    else:
        options = run_options(args)
        warnings = options.resolved_devices[2]
        warning = gpu_concurrency_warning(options)
        for text in [*warnings, *([warning] if warning else [])]:
            print(text, file=sys.stderr)
    print(format_parameters(settings, options, show_secrets=args.show_secrets))
    return 0


def main(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    session: Any = None,
    s3: Any = None,
) -> int:
    args = build_parser().parse_args(argv)
    try:
        is_gen_params = args.command == "generate_parameters"
        is_ingestion = (
            args.pipeline if is_gen_params else args.command
        ) == "ingestion_pipeline"
        require_store = not (is_ingestion and getattr(args, "stage", None) == "convert")
        settings = ClusterSettings.from_env(
            os.environ if env is None else env,
            require_store=require_store,
            require_cpd=not is_gen_params,
        )
        if getattr(args, "es_model_id", None) and settings.store != "elasticsearch":
            raise ValueError("--es-model-id is only supported with STORE=elasticsearch")
        if is_gen_params:
            return generate_parameters_command(args, settings)
        client = CpdClient(settings, session)
        if args.command == "ingestion_pipeline":
            with tempfile.TemporaryDirectory() as tmp:
                return submit(args, settings, client, s3, Path(tmp))
        if args.command == "taxonomy_pipeline":
            with tempfile.TemporaryDirectory() as tmp:
                return submit_taxonomy(args, settings, client, s3, Path(tmp))
        if args.command == "status":
            print(json.dumps(client.details(args.app_id), indent=2, default=str))
            return 0
        if args.command == "wait":
            return follow(client, args.app_id, args.poll, args.timeout)
        status = client.cancel(args.app_id)
        print(f"stop request answered {status}")
        return 0 if status in STOP_ACCEPTED else 1
    except (ValueError, TimeoutError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
