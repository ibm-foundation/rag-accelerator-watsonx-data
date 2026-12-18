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

"""Command line and Spark conf handling every analytics job shares.

A job's driver adds its own arguments to the parser from add_common_args, then turns the parsed arguments and the
Spark conf into the config of the job: common_values gives the AnalyticsJobConfig fields, the job adds its own.
"""

import argparse
import time
from collections.abc import Callable
from typing import Any

from rag_accelerator.spark.common.config import (
    CorpusFields,
    elasticsearch_settings,
    milvus_settings,
    s3_settings,
)
from rag_accelerator.spark.common.llm.client import PROVIDERS
from rag_accelerator.spark.common.llm.models import DEFAULT_PROVIDER, LLMSettings

from .config import ReportSettings

LLM_PREFIX = "spark.taxonomy.llm_"
LLM_CONF_NAMES = (
    "provider",
    "model_id",
    "region",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "watsonx_url",
    "watsonx_api_key",
    "watsonx_project_id",
    "watsonx_space_id",
)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--index", required=True, help="corpus collection or index")
    ap.add_argument("--store", choices=["milvus", "elasticsearch"], default="milvus")
    ap.add_argument(
        "--analytics-index",
        default="",
        help="also save the report into this analytics collection or index",
    )
    ap.add_argument(
        "--slices",
        type=int,
        default=8,
        help="number of parallel scan slices of the corpus",
    )
    ap.add_argument("--run-id", type=int, default=None)
    ap.add_argument("--text-field")
    ap.add_argument("--vector-field")
    ap.add_argument("--document-id-field")
    ap.add_argument("--chunk-seq-field")
    ap.add_argument(
        "--llm-provider",
        choices=sorted(PROVIDERS),
        help=f"labeling model provider; default is spark.taxonomy.llm_provider, else {DEFAULT_PROVIDER}",
    )
    ap.add_argument("--llm-max-tokens", type=int, default=512)


def llm_settings(
    conf: Callable[[str], str | None], max_tokens: int, provider: str | None = None
) -> LLMSettings:
    values: dict[str, Any] = {"max_tokens": max_tokens}
    for name in LLM_CONF_NAMES:
        value = conf(f"{LLM_PREFIX}{name}")
        if value:
            values[name] = value
    if provider:
        values["provider"] = provider
    settings = LLMSettings(**values)
    if settings.provider not in PROVIDERS:
        raise ValueError(
            f"unknown LLM provider '{settings.provider}'; supported: {', '.join(sorted(PROVIDERS))}"
        )
    return settings


def corpus_fields(args: argparse.Namespace) -> CorpusFields:
    fields = CorpusFields.for_store(args.store)
    overrides = {
        "text": args.text_field,
        "vector": args.vector_field,
        "document_id": args.document_id_field,
        "chunk_seq": args.chunk_seq_field,
    }
    return fields.model_copy(
        update={k: v for k, v in overrides.items() if v is not None}
    )


def common_values(
    args: argparse.Namespace,
    conf: Callable[[str], str | None],
    hadoop: Callable[[str], str | None],
    run_id: int | None,
    use_llm: bool,
) -> dict[str, Any]:
    if args.run_id is not None:
        run_id = args.run_id
    elif run_id is None:
        run_id = int(time.time())
    analytics_index = args.analytics_index
    if analytics_index and args.store == "milvus":
        analytics_index = analytics_index.replace("-", "_")
    return {
        "output_s3": s3_settings(conf, hadoop, "output"),
        "app_s3": s3_settings(conf, hadoop, "app"),
        "store": args.store,
        "index": args.index,
        "milvus": milvus_settings(conf) if args.store == "milvus" else None,
        "elasticsearch": (
            elasticsearch_settings(conf) if args.store == "elasticsearch" else None
        ),
        "fields": corpus_fields(args),
        "llm": llm_settings(conf, args.llm_max_tokens, args.llm_provider)
        if use_llm
        else None,
        "report": ReportSettings(analytics_index=analytics_index),
        "slices": args.slices,
        "run_id": run_id,
    }
