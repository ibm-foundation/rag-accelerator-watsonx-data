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

"""The driver skeleton every analytics job shares: read the Spark conf, prepare the driver host, check the corpus, and
run the job inside a Spark session with one crash report. The job's own driver supplies parse_args, build_config and the
run body."""

import json
import sys
import traceback
from collections.abc import Callable
from typing import Any

from rag_accelerator.spark.common.bootstrap import preload_libstdcxx, prepare_libs

from .config import AnalyticsJobConfig
from .corpus_scan import count_rows


def spark_confs(
    spark: Any,
) -> tuple[Callable[[str], str | None], Callable[[str], str | None]]:
    """The Spark conf getter and the Hadoop conf getter of the running application."""
    sc = spark.sparkContext
    return sc.getConf().get, sc._jsc.hadoopConfiguration().get


def prepare_driver(cfg: AnalyticsJobConfig, product: str) -> int:
    preload_libstdcxx()
    prepare_libs(cfg.app_s3, cfg.bundles, "cpu")
    total = count_rows(cfg)
    if total == 0:
        raise ValueError(
            f"corpus '{cfg.index_name}' is empty; ingest documents before building {product}"
        )
    return total


def run_job(
    run: Callable[[Any, Any], dict[str, Any]],
    args: Any,
    succeeded: Callable[[dict[str, Any]], bool],
) -> int:
    """Run the job body in a Spark session. A crash prints one report and returns 1; a finished run prints its summary
    as JSON and returns 0 when succeeded(summary) holds, else 1."""
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    try:
        summary = run(spark, args)
    except Exception:
        print("=== DRIVER CRASH ===", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    finally:
        spark.stop()
    print(json.dumps(summary))
    return 0 if succeeded(summary) else 1
