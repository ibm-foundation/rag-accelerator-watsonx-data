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

"""Driver side of the taxonomy job: scan the corpus on the executors, build and label the tree, save the report."""

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from rag_accelerator.spark.common.llm.client import create_llm
from rag_accelerator.spark.common.s3 import make_s3_client
from rag_accelerator.spark.utils.analytics.driver import (
    prepare_driver,
    run_job,
    spark_confs,
)
from rag_accelerator.spark.utils.analytics.job_args import (
    add_common_args,
    common_values,
)
from rag_accelerator.spark.utils.analytics.report import report_version_timestamp
from rag_accelerator.spark.utils.analytics.sinks import (
    promote_latest,
    save_description_object,
    save_report_object,
    save_to_store,
)

from .config import TaxonomyConfig
from .corpus_loader import load_corpus
from .job_config import TaxonomyJobConfig
from .pipeline import run_pipeline
from .report import (
    flat_nodes,
    format_taxonomy_for_description,
    index_record,
    report_document,
)

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build a taxonomy of a vector store corpus on Spark"
    )
    add_common_args(ap)
    ap.add_argument("--level", choices=["chunk", "document"], default="document")
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--domain-description")
    ap.add_argument(
        "--hierarchy-method", choices=["kmeans", "hdbscan"], default="kmeans"
    )
    ap.add_argument("--cluster-selection", choices=["leaf", "eom"], default="leaf")
    ap.add_argument("--max-levels", type=int, default=4)
    ap.add_argument("--max-branches", type=int, default=6)
    ap.add_argument("--min-cluster-size", type=int)
    ap.add_argument("--min-samples", type=int)
    ap.add_argument("--doc-size-limit", type=int, default=50000)
    ap.add_argument("--min-document-threshold", type=int, default=20)
    ap.add_argument(
        "--no-llm", action="store_true", help="label with keywords, make no LLM calls"
    )
    return ap.parse_args(argv)


def taxonomy_config(args: argparse.Namespace) -> TaxonomyConfig:
    values: dict[str, Any] = {
        "level": args.level,
        "sample_rate": args.sample_rate,
        "domain_description": args.domain_description,
        "hierarchy_method": args.hierarchy_method,
        "cluster_selection_method": args.cluster_selection,
        "max_levels": args.max_levels,
        "max_branches": args.max_branches,
        "doc_size_limit": args.doc_size_limit,
        "min_document_threshold": args.min_document_threshold,
        "use_genai_labels": not args.no_llm,
    }
    if args.min_cluster_size is not None:
        values["hdbscan_min_cluster_size"] = args.min_cluster_size
    if args.min_samples is not None:
        values["hdbscan_min_samples"] = args.min_samples
    return TaxonomyConfig(**values)


def build_config(
    args: argparse.Namespace,
    conf: Callable[[str], str | None],
    hadoop: Callable[[str], str | None],
    run_id: int | None = None,
) -> TaxonomyJobConfig:
    """Config from CLI args plus spark.ingest.* / spark.taxonomy.* conf and the Hadoop s3a settings of the bucket."""
    tax = taxonomy_config(args)
    return TaxonomyJobConfig(
        **common_values(args, conf, hadoop, run_id, tax.use_genai_labels),
        taxonomy=tax,
    )


def summarize(cfg: TaxonomyJobConfig, report: Any, seconds: float) -> dict[str, Any]:
    nodes = flat_nodes(report)
    parents = {n["parent_id"] for n in nodes}
    accounting = report.metadata.get("accounting", {})
    return {
        "index": cfg.index_name,
        "unit": report.metadata.get("unit", "chunks"),
        "total_chunks": report.total_chunks,
        "total_documents": report.total_documents,
        "nodes": len(nodes),
        "leaves": sum(n["node_id"] not in parents for n in nodes),
        "unassigned": accounting.get("unassigned", 0),
        "reconciled": accounting.get("reconciled"),
        "root_theme": report.root_theme_title,
        "seconds": seconds,
    }


def run(spark: Any, args: argparse.Namespace) -> dict[str, Any]:
    cfg = build_config(args, *spark_confs(spark))
    total = prepare_driver(cfg, "a taxonomy")
    s3 = make_s3_client(cfg.output_s3)
    generated_at = datetime.now(timezone.utc)
    report_version = report_version_timestamp(generated_at)
    print(
        f"[taxonomy] {total} chunks in {cfg.store}:{cfg.index_name} | level={cfg.taxonomy.level} | "
        f"slices={cfg.slices} | llm={'on' if cfg.taxonomy.use_genai_labels else 'off'} | "
        f"report=s3://{cfg.output_s3.bucket}/{cfg.report_key(report_version)}"
    )
    t0 = time.time()
    entries, unit, stats = load_corpus(spark.sparkContext, cfg)
    print(f"[taxonomy] loaded {len(entries)} {unit} in {time.time() - t0:.0f}s")
    llm = create_llm(cfg.llm) if cfg.llm else None
    report = asyncio.run(
        run_pipeline(entries, cfg.taxonomy, unit, stats, llm, report_version)
    )
    document = report_document(report, cfg.index_name, report_version, generated_at)
    description = format_taxonomy_for_description(report)
    summary = summarize(cfg, report, round(time.time() - t0, 1))

    summary["report"] = save_report_object(s3, cfg, report_version, document)
    summary["description"] = save_description_object(
        s3, cfg, report_version, description
    )
    summary["latest"] = promote_latest(s3, cfg, report_version)
    if cfg.report.to_store:
        record = index_record(
            summary["report"],
            report_version,
            generated_at,
            description=description,
        )
        summary["stored"] = save_to_store(cfg, record["id"], record)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    return run_job(run, args, lambda summary: summary["reconciled"] is not False)


if __name__ == "__main__":
    sys.exit(main())
