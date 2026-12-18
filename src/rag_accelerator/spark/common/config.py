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

import base64
import os
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .access import BundleSettings, S3Settings
from .devices import needs_cuda

K8S_CA_FILE = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"
MB = 2**20


class MilvusSettings(BaseModel):
    host: str
    port: int
    username: str
    password: str = Field(repr=False)
    database: str = "default"
    ca_file: str = K8S_CA_FILE
    ca_certificate: str | None = None
    hybrid_search: bool = True
    metric_type: Literal["L2", "IP", "COSINE"] = "COSINE"
    index_type: Literal["IVF_FLAT", "IVF_SQ8", "IVF_PQ", "HNSW", "AUTOINDEX"] = (
        "IVF_FLAT"
    )

    @property
    def url(self) -> str:
        return f"https://{self.host}:{self.port}"

    def existing_ca_file(self) -> str | None:
        """The CA file path when configured or existing on this host, otherwise None."""
        if self.ca_certificate:
            if os.path.exists(self.ca_certificate):
                return self.ca_certificate
            import hashlib
            import tempfile
            from pathlib import Path

            pem = self.ca_certificate.strip().strip("'\"")
            digest = hashlib.sha256(pem.encode()).hexdigest()[:16]
            file_path = Path(tempfile.gettempdir()) / f"milvus_ca_{digest}.pem"
            if not file_path.exists():
                file_path.write_text(pem + "\n", encoding="utf-8")
            return str(file_path)
        return self.ca_file if os.path.exists(self.ca_file) else None


def decode_pem(value: str | None) -> str | None:
    """PEM text from a PEM string or from its single-line base64 form.

    The Spark service cuts a conf value at its first newline, so the submit command sends the certificate as base64.
    """
    if not value or "-----BEGIN" in value:
        return value
    return base64.b64decode(value).decode()


class ElasticsearchSettings(BaseModel):
    url: str
    username: str | None = None
    password: str | None = Field(None, repr=False)
    api_key: str | None = Field(None, repr=False)
    ca_certificate: str | None = None
    model_id: str | None = None

    @model_validator(mode="after")
    def has_credentials(self) -> "ElasticsearchSettings":
        if not self.api_key and not (self.username and self.password):
            raise ValueError(
                "elasticsearch needs an api_key or a username and password"
            )
        return self


class EmbeddingSettings(BaseModel):
    model_name: str = "intfloat/multilingual-e5-large"
    dimension: int = Field(1024, ge=1)
    passage_prefix: str = ""
    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = Field(5, ge=1)
    embed_batch: int = Field(512, ge=1)
    model_batch: int = Field(8, ge=1)
    gpu_mem_limit_mb: int | None = Field(None, ge=1)
    queue_size: int | None = Field(None, ge=1)
    sort_chunks: bool = True


class ChunkingSettings(BaseModel):
    chunk_size: int = Field(512, ge=1)
    chunk_overlap: int = Field(128, ge=0)

    @model_validator(mode="after")
    def overlap_below_size(self) -> "ChunkingSettings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ReaderSettings(BaseModel):
    readers: int = Field(4, ge=1)
    prefetch_docs: int = Field(4, ge=0)
    prefetch_mb: int = Field(512, ge=1)
    mem_threshold_mb: int = Field(64, ge=0)
    docling_stream: bool = True

    @property
    def prefetch_bytes(self) -> int:
        return self.prefetch_mb * MB

    @property
    def mem_threshold(self) -> int:
        return self.mem_threshold_mb * MB

    @property
    def pool_size(self) -> int:
        return max(32, self.readers * 4 + 8)


class IngestionConfig(BaseModel):
    input_s3: S3Settings
    output_s3: S3Settings
    app_s3: S3Settings
    stage: Literal["convert", "all"] = "all"
    from_markdown: bool = False
    upload_markdown: bool = True
    markdown_location: str = ""
    store: Literal["milvus", "elasticsearch"] = "milvus"
    index: str = ""
    milvus: MilvusSettings | None = None
    elasticsearch: ElasticsearchSettings | None = None
    replace_existing: bool = True
    write_tries: int = Field(3, ge=1)
    retry_pause_s: float = Field(2.0, ge=0)
    bundles: BundleSettings = Field(default_factory=BundleSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    reader: ReaderSettings = Field(default_factory=ReaderSettings)
    prefix: str = ""
    suffix: str = ".pdf"
    limit: int = Field(0, ge=0)
    partitions: int = Field(4, ge=1)
    balance: Literal["size", "none"] = "size"
    skip_existing: bool = False
    ocr: bool = True
    docling_threads: int = Field(5, ge=1)
    convert_device: Literal["cpu", "cuda"] = "cpu"
    convert_gpu_batch: int = Field(64, ge=1)
    pipeline_readers: int = Field(1, ge=1)
    write_batch: int = Field(100, ge=1)
    record_batch: int = Field(25, ge=1)
    record_flush_s: float = Field(60.0, gt=0)
    executor_cores: int | None = None
    run_id: int = 0

    @field_validator("suffix")
    @classmethod
    def suffix_has_dot(cls, value: str) -> str:
        if not value.startswith("."):
            raise ValueError("suffix must start with a dot, for example .pdf")
        return value.lower()

    @field_validator("markdown_location")
    @classmethod
    def markdown_location_is_a_folder(cls, value: str) -> str:
        if not value:
            return value
        folder = value.strip("/")
        if not folder:
            raise ValueError("markdown prefix must name a folder, not the bucket root")
        return f"{folder}/"

    @model_validator(mode="after")
    def stage_has_what_it_needs(self) -> "IngestionConfig":
        if self.stage == "convert":
            if self.from_markdown:
                raise ValueError("from_markdown applies to stage all only")
            return self
        if not self.index:
            raise ValueError("index is required for stage all")
        if getattr(self, self.store) is None:
            raise ValueError(f"store is {self.store} but its settings are missing")
        return self

    @property
    def libs_device(self) -> Literal["cpu", "cuda"]:
        """cuda when a step that runs in this run uses cuda, else cpu: the device the executor needs libs for."""
        embedding_device = (
            "cpu"
            if self.store == "elasticsearch" and self.elasticsearch and self.elasticsearch.model_id
            else self.embedding.device
        )
        cuda = needs_cuda(
            self.stage, self.from_markdown, self.convert_device, embedding_device
        )
        return "cuda" if cuda else "cpu"

    @property
    def index_name(self) -> str:
        """Index or collection name."""
        return self.index.replace("-", "_") if self.store == "milvus" else self.index

    @property
    def document_index_name(self) -> str:
        """Document index name as the Portal API derives it: the index name plus -doc (Milvus: no hyphens)."""
        name = f"{self.index}-doc"
        return name.replace("-", "_") if self.store == "milvus" else name

    @property
    def target(self) -> str:
        """Identity of what a run produces; records of runs with another target never count as done.

        Stage convert produces markdown objects, stage all produces store rows, so their targets never match.
        """
        if self.stage == "convert":
            return f"markdown|ocr={self.ocr}"
        model = (
            self.elasticsearch.model_id
            if self.store == "elasticsearch" and self.elasticsearch and self.elasticsearch.model_id
            else self.embedding.model_name
        )
        return (
            f"{self.store}:{self.index_name}|model={model}|ocr={self.ocr}"
            f"|chunks={self.chunking.chunk_size}/{self.chunking.chunk_overlap}"
        )

    @property
    def source_prefix(self) -> str:
        """Key prefix of the source listing: the input prefix followed by the --prefix filter."""
        return f"{self.input_s3.prefix}{self.prefix}"

    @property
    def markdown_prefix(self) -> str:
        """Key prefix of the markdown objects: markdown_location when set, else <output prefix>markdown/."""
        return self.markdown_location or f"{self.output_s3.prefix}markdown/"

    @property
    def progress_prefix(self) -> str:
        return f"{self.state_prefix}{self.run_id}"

    @property
    def state_prefix(self) -> str:
        return f"{self.output_s3.prefix}logs/ingestion_pipeline/progress-"

    @property
    def report_prefix(self) -> str:
        return f"{self.output_s3.prefix}logs/ingestion_pipeline/report-{self.run_id}"


class CorpusFields(BaseModel):
    """Names of the fields a job reads from a corpus, in the layout the ingestion job writes (Milvus and Elasticsearch)."""

    text: str = "text"
    vector: str = "dense"
    document_id: str = "document_id"
    chunk_seq: str = 'metadata["chunk_seq"]'

    @classmethod
    def for_store(cls, store: str) -> "CorpusFields":
        """Ingestion layout: chunk_seq sits in the metadata, as a JSON subpath in Milvus and a dotted path in Elasticsearch."""
        if store == "milvus":
            return cls(vector="dense")
        return cls(vector="content_vector", chunk_seq="metadata.chunk_seq")


CONF_PREFIX = "spark.ingest."


def require_conf(conf: Callable[[str], str | None], keys: Sequence[str]) -> None:
    missing = [f"{CONF_PREFIX}{k}" for k in keys if not conf(f"{CONF_PREFIX}{k}")]
    if missing:
        raise ValueError("missing Spark conf: " + ", ".join(missing))


def s3_conf(role: str, settings: S3Settings) -> dict[str, str]:
    """Spark conf of one S3 role (input, output or app): its bucket and key prefix.

    Endpoint and credentials travel as spark.hadoop.fs.s3a.bucket.<bucket>.* conf instead.
    """
    return {
        f"{CONF_PREFIX}{role}_bucket": settings.bucket,
        f"{CONF_PREFIX}{role}_prefix": settings.prefix,
    }


def s3_settings(
    conf: Callable[[str], str | None],
    hadoop: Callable[[str], str | None],
    role: str,
) -> S3Settings:
    """S3 settings of one role: bucket and prefix from spark.ingest.<role>_*, endpoint and keys from Hadoop s3a conf."""
    require_conf(conf, (f"{role}_bucket",))
    bucket = conf(f"{CONF_PREFIX}{role}_bucket") or ""
    endpoint = hadoop(f"fs.s3a.bucket.{bucket}.endpoint")
    access_key = hadoop(f"fs.s3a.bucket.{bucket}.access.key")
    secret_key = hadoop(f"fs.s3a.bucket.{bucket}.secret.key")
    if not (endpoint and access_key and secret_key):
        raise ValueError(f"fs.s3a.bucket.{bucket}.* credentials are not set")
    return S3Settings(
        bucket=bucket,
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        prefix=conf(f"{CONF_PREFIX}{role}_prefix") or "",
    )


def milvus_settings(conf: Callable[[str], str | None]) -> MilvusSettings:
    """Milvus settings from the spark.ingest.milvus_* conf keys."""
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
) -> ElasticsearchSettings:
    """Elasticsearch settings from the spark.ingest.es_* conf keys."""
    require_conf(conf, ("es_url",))
    if not conf(f"{CONF_PREFIX}es_api_key"):
        require_conf(conf, ("es_user", "es_password"))
    return ElasticsearchSettings(
        url=conf(f"{CONF_PREFIX}es_url") or "",
        username=conf(f"{CONF_PREFIX}es_user"),
        password=conf(f"{CONF_PREFIX}es_password"),
        api_key=conf(f"{CONF_PREFIX}es_api_key"),
        ca_certificate=decode_pem(conf(f"{CONF_PREFIX}es_ca_certificate")),
        model_id=conf(f"{CONF_PREFIX}es_model_id") or None,
    )
