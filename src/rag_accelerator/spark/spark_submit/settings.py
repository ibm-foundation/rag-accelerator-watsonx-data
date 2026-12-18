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

import json
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from rag_accelerator.spark.common.access import S3Settings

CPD_ENV = (
    "CPD_URL",
    "CPD_USER",
    "WXD_INSTANCE_ID",
    "SPARK_APP_ENDPOINT",
)
S3_ROLES = ("INPUT", "OUTPUT", "APP")
S3_ENV = tuple(
    name
    for role in S3_ROLES
    for name in (
        f"S3_{role}_URL",
        f"S3_{role}_ACCESS_KEY_ID",
        f"S3_{role}_ACCESS_KEY_SECRET",
    )
)
COMMON_ENV = (*CPD_ENV, *S3_ENV)
STORE_ENV = {
    "milvus": ("MILVUS_HOST", "MILVUS_PORT", "MILVUS_USER", "MILVUS_PASSWORD"),
    "elasticsearch": ("ES_URL",),
}


def s3_from_env(get: Callable[[str], str | None], role: str) -> S3Settings:
    """S3 location of a role (INPUT, OUTPUT or APP) from S3_<role>_URL (an https URL of endpoint, bucket and
    key prefix) and S3_<role>_ACCESS_KEY_ID / S3_<role>_ACCESS_KEY_SECRET."""
    return S3Settings.from_url(
        get(f"S3_{role}_URL") or "",
        get(f"S3_{role}_ACCESS_KEY_ID") or "",
        get(f"S3_{role}_ACCESS_KEY_SECRET") or "",
    )


def read_pem(value: str | None) -> str | None:
    """PEM text from a PEM string or from a local file path.

    The submit command runs on this machine but the Spark job runs on a cluster pod where a local path does not exist,
    so a path is read here and the certificate content is what gets sent.
    """
    if not value or "-----BEGIN" in value:
        return value
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(f"CA certificate file not found: {value}")
    return path.read_text(encoding="utf-8")


class ClusterSettings(BaseModel):
    """Where to submit, which S3 locations and store the job uses. Built from environment variables."""

    cpd_url: str
    cpd_user: str
    cpd_api_key: str | None = Field(None, repr=False)
    cpd_password: str | None = Field(None, repr=False)
    instance_id: str
    app_endpoint: str
    ca_bundle: str | None = None
    verify_tls: bool = True
    input_s3: S3Settings
    output_s3: S3Settings
    app_s3: S3Settings
    store: str = "milvus"
    milvus_host: str = ""
    milvus_port: int = 0
    milvus_user: str = ""
    milvus_password: str = Field("", repr=False)
    milvus_database: str = "default"
    milvus_ca_certificate: str | None = Field(None, repr=False)
    es_url: str = ""
    es_user: str | None = None
    es_password: str | None = Field(None, repr=False)
    es_api_key: str | None = Field(None, repr=False)
    es_ca_certificate: str | None = Field(None, repr=False)
    es_model_id: str | None = None
    llm_provider: str = ""
    llm_model_id: str = ""
    llm_region: str = ""
    llm_aws_access_key_id: str = Field("", repr=False)
    llm_aws_secret_access_key: str = Field("", repr=False)
    llm_aws_session_token: str = Field("", repr=False)
    llm_watsonx_url: str = ""
    llm_watsonx_api_key: str = Field("", repr=False)
    llm_watsonx_project_id: str = ""
    llm_watsonx_space_id: str = ""
    tolerations: list[dict[str, str]] | None = None
    node_selector: dict[str, str] | None = None

    @property
    def verify(self) -> bool | str:
        """Value for requests' verify argument."""
        return self.ca_bundle or self.verify_tls

    @model_validator(mode="after")
    def one_credential_set_per_bucket(self) -> "ClusterSettings":
        """The Hadoop s3a conf holds one endpoint and key pair per bucket, so roles sharing a bucket must share them."""
        seen: dict[str, tuple[str, str, str]] = {}
        for s3 in (self.input_s3, self.output_s3, self.app_s3):
            access = (s3.endpoint, s3.access_key, s3.secret_key)
            if seen.setdefault(s3.bucket, access) != access:
                raise ValueError(
                    f"bucket '{s3.bucket}' is used by more than one S3 location with different endpoint or "
                    "credentials; use one credential set per bucket"
                )
        return self

    @property
    def unique_s3(self) -> tuple[S3Settings, ...]:
        """One S3 location per distinct bucket, the ones that need Hadoop s3a credentials."""
        return tuple(
            {
                s3.bucket: s3 for s3 in (self.input_s3, self.output_s3, self.app_s3)
            }.values()
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str],
        require_store: bool = True,
        require_cpd: bool = True,
    ) -> "ClusterSettings":
        """Settings from environment variables. require_store=False skips the Milvus/Elasticsearch variables; require_cpd=False skips CPD variables."""

        def get(name: str) -> str | None:
            return env.get(name) or None

        store = (get("STORE") or "milvus").lower()
        if store not in STORE_ENV:
            raise ValueError(f"STORE must be milvus or elasticsearch, got '{store}'")
        required = (
            *(CPD_ENV if require_cpd else ()),
            *S3_ENV,
            *(STORE_ENV[store] if require_store else ()),
        )
        missing = [n for n in required if not get(n)]
        if require_cpd and not (get("CPD_API_KEY") or get("CPD_PASSWORD")):
            missing.append("CPD_API_KEY or CPD_PASSWORD")
        if (
            require_store
            and store == "elasticsearch"
            and not (get("ES_API_KEY") or (get("ES_USER") and get("ES_PASSWORD")))
        ):
            missing.append("ES_API_KEY or ES_USER and ES_PASSWORD")
        if missing:
            raise ValueError("missing environment variables: " + ", ".join(missing))
        tolerations = get("TOLERATIONS")
        node_selector = get("NODE_SELECTOR")
        return cls(
            cpd_url=get("CPD_URL") or "",
            cpd_user=get("CPD_USER") or "",
            cpd_api_key=get("CPD_API_KEY"),
            cpd_password=get("CPD_PASSWORD"),
            instance_id=get("WXD_INSTANCE_ID") or "",
            app_endpoint=(get("SPARK_APP_ENDPOINT") or "").rstrip("/"),
            ca_bundle=get("CPD_CA_BUNDLE"),
            verify_tls=(get("CPD_VERIFY_TLS") or "true").lower() != "false",
            input_s3=s3_from_env(get, "INPUT"),
            output_s3=s3_from_env(get, "OUTPUT"),
            app_s3=s3_from_env(get, "APP"),
            store=store,
            milvus_host=get("MILVUS_HOST") or "",
            milvus_port=int(get("MILVUS_PORT") or 0),
            milvus_user=get("MILVUS_USER") or "",
            milvus_password=get("MILVUS_PASSWORD") or "",
            milvus_database=get("MILVUS_DATABASE") or "default",
            milvus_ca_certificate=read_pem(
                get("MILVUS_CA_CERTIFICATE") or get("MILVUS_CA_FILE")
            ),
            es_url=get("ES_URL") or "",
            es_user=get("ES_USER"),
            es_password=get("ES_PASSWORD"),
            es_api_key=get("ES_API_KEY"),
            es_ca_certificate=get("ES_CA_CERTIFICATE"),
            es_model_id=get("ES_MODEL_ID"),
            llm_provider=(get("LLM_PROVIDER") or "").lower(),
            llm_model_id=get("LLM_MODEL_ID") or "",
            llm_region=get("LLM_REGION") or "",
            llm_aws_access_key_id=get("LLM_AWS_ACCESS_KEY_ID") or "",
            llm_aws_secret_access_key=get("LLM_AWS_SECRET_ACCESS_KEY") or "",
            llm_aws_session_token=get("LLM_AWS_SESSION_TOKEN") or "",
            llm_watsonx_url=get("LLM_WATSONX_URL") or "",
            llm_watsonx_api_key=get("LLM_WATSONX_API_KEY") or "",
            llm_watsonx_project_id=get("LLM_WATSONX_PROJECT_ID") or "",
            llm_watsonx_space_id=get("LLM_WATSONX_SPACE_ID") or "",
            tolerations=json.loads(tolerations) if tolerations else None,
            node_selector=json.loads(node_selector) if node_selector else None,
        )
