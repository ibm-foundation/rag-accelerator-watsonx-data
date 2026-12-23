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

import ssl
from typing import Any

from rag_accelerator.spark.common.config import ElasticsearchSettings, MilvusSettings


def milvus_client(settings: MilvusSettings) -> Any:
    from pymilvus import MilvusClient

    options: dict[str, Any] = {}
    ca_file = settings.existing_ca_file()
    if ca_file:
        options["server_pem_path"] = ca_file
    return MilvusClient(
        uri=settings.url,
        user=settings.username,
        password=settings.password,
        db_name=settings.database,
        secure=True,
        **options,
    )


def elasticsearch_client(settings: ElasticsearchSettings) -> Any:
    from elasticsearch import Elasticsearch

    options: dict[str, Any] = {
        "hosts": [settings.url],
        "request_timeout": 300,
        "max_retries": 3,
        "retry_on_timeout": True,
    }
    if settings.api_key:
        options["api_key"] = settings.api_key
    else:
        options["basic_auth"] = (settings.username, settings.password)
    if settings.ca_certificate:
        context = ssl.create_default_context()
        context.load_verify_locations(cadata=settings.ca_certificate)
        options["ssl_context"] = context
    return Elasticsearch(**options)
