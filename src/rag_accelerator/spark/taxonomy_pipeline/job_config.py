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

"""Settings of the taxonomy job: the shared analytics settings plus the taxonomy algorithm."""

from typing import ClassVar

from pydantic import Field, model_validator

from rag_accelerator.spark.utils.analytics.config import AnalyticsJobConfig

from .config import TaxonomyConfig


class TaxonomyJobConfig(AnalyticsJobConfig):
    REPORT_NAME: ClassVar[str] = "taxonomy"

    taxonomy: TaxonomyConfig = Field(default_factory=TaxonomyConfig)

    @model_validator(mode="after")
    def labels_need_an_llm(self) -> "TaxonomyJobConfig":
        if self.taxonomy.use_genai_labels and self.llm is None:
            raise ValueError(
                "use_genai_labels needs the llm settings; "
                "pass --no-llm to label with keywords only"
            )
        return self
