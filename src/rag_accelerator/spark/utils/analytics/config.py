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

"""Settings every analytics job shares: where the corpus is, the labeling LLM and where the report goes. A job
subclasses AnalyticsJobConfig and adds its own algorithm settings."""

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from rag_accelerator.spark.common.access import BundleSettings, S3Settings
from rag_accelerator.spark.common.config import (
    CorpusFields,
    ElasticsearchSettings,
    MilvusSettings,
)
from rag_accelerator.spark.common.llm.models import LLMSettings


class ReportSettings(BaseModel):
    analytics_index: str = ""

    @property
    def to_store(self) -> bool:
        return bool(self.analytics_index)


class AnalyticsJobConfig(BaseModel):
    # names the report object on S3: <output key prefix>reports/<index>/<REPORT_NAME>/<REPORT_NAME>_<timestamp>.json
    REPORT_NAME: ClassVar[str] = "analytics"

    output_s3: S3Settings
    app_s3: S3Settings
    store: Literal["milvus", "elasticsearch"] = "milvus"
    index: str
    milvus: MilvusSettings | None = None
    elasticsearch: ElasticsearchSettings | None = None
    fields: CorpusFields = Field(default_factory=CorpusFields)
    llm: LLMSettings | None = None
    report: ReportSettings = Field(default_factory=ReportSettings)
    bundles: BundleSettings = Field(default_factory=BundleSettings)
    slices: int = Field(8, ge=1)
    write_tries: int = Field(3, ge=1)
    retry_pause_s: float = Field(2.0, ge=0)
    run_id: int = 0

    @model_validator(mode="after")
    def has_what_it_needs(self) -> "AnalyticsJobConfig":
        if getattr(self, self.store) is None:
            raise ValueError(f"store is {self.store} but its settings are missing")
        return self

    @property
    def index_name(self) -> str:
        return self.index.replace("-", "_") if self.store == "milvus" else self.index

    @property
    def report_dir(self) -> str:
        return f"{self.output_s3.prefix}reports/{self.index}/{self.REPORT_NAME}/"

    @property
    def report_name_prefix(self) -> str:
        return f"{self.REPORT_NAME}_"

    def report_key(self, timestamp: str) -> str:
        return f"{self.report_dir}{self.report_name_prefix}{timestamp}.json"

    def description_key(self, timestamp: str) -> str:
        return f"{self.report_dir}{self.report_name_prefix}description_{timestamp}.txt"

    @property
    def latest_report_key(self) -> str:
        return f"{self.report_dir}latest_{self.REPORT_NAME}.json"

    @property
    def latest_description_key(self) -> str:
        return f"{self.report_dir}latest_{self.REPORT_NAME}.txt"
