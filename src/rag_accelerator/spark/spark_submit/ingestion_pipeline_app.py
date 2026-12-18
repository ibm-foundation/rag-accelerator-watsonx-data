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

"""Spark application entrypoint for the ingestion job.

Uploaded to S3 as it is. It ships the application package to the driver and executors, then runs the driver.
"""

import sys


def run() -> int:
    from pyspark.sql import SparkSession

    sc = SparkSession.builder.getOrCreate().sparkContext
    package = sc.getConf().get("spark.ingest.package")
    if not package:
        print("spark.ingest.package is not set", file=sys.stderr)
        return 2
    sc.addPyFile(package)

    from rag_accelerator.spark.ingestion_pipeline.driver import main

    return main()


if __name__ == "__main__":
    sys.exit(run())
