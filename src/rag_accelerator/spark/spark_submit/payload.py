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
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from rag_accelerator.spark.common.config import s3_conf
from rag_accelerator.spark.common.devices import needs_cuda, resolve_devices

from .settings import ClusterSettings

DEFAULT_GPU_TOLERATION = {
    "key": "spark-ml-workload",
    "operator": "Equal",
    "value": "true",
    "effect": "NoSchedule",
}

GPU_CONF = {
    "spark.executor.resource.gpu.amount": "1",
    "spark.executor.resource.gpu.vendor": "nvidia.com",
    "spark.task.resource.gpu.amount": "1",
    "spark.rapids.memory.gpu.allocFraction": "0.1",
    "spark.rapids.memory.gpu.maxAllocFraction": "0.1",
    "spark.rapids.memory.gpu.minAllocFraction": "0.01",
    "spark.rapids.sql.enabled": "false",
}

SECRET_MARKERS = (
    "secret",
    "password",
    "access.key",
    "access_key",
    "api_key",
    "session_token",
)


def cpu_allocation(
    threads: int, executor_cores: int, task_cpus: int | None = None
) -> tuple[int, int]:
    """(spark.task.cpus, converters per executor).

    Spark runs executor_cores // task_cpus tasks at once and each task runs one Docling converter with `threads`
    threads, so task_cpus follows threads unless it is overridden for an experiment.
    """
    task_cpus = threads if task_cpus is None else task_cpus
    for name, value in (
        ("threads", threads),
        ("executor_cores", executor_cores),
        ("task_cpus", task_cpus),
    ):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if task_cpus > executor_cores:
        raise ValueError(
            f"task_cpus {task_cpus} exceeds executor_cores {executor_cores}: no task could be scheduled"
        )
    return task_cpus, executor_cores // task_cpus


def gpu_concurrency_warning(options: "RunOptions") -> str | None:
    """Warning text when a run with a cuda step has more task slots per executor than the single GPU allows, else None."""
    if not options.uses_gpu:
        return None
    task_cpus, tasks = cpu_allocation(
        options.threads, options.executor_cores, options.task_cpus
    )
    if tasks <= 1:
        return None
    return (
        f"warning: a cuda step with executor_cores {options.executor_cores} and task_cpus {task_cpus} "
        f"allows {tasks} tasks per executor, but spark.task.resource.gpu.amount=1 and one GPU per executor "
        f"run only 1; the other {options.executor_cores - task_cpus} cores stay idle. "
        f"Use --executor-cores {task_cpus} or more executors"
    )


class RunOptions(BaseModel):
    index: str | None = None
    stage: Literal["convert", "all"] = "all"
    from_markdown: bool = False
    markdown_prefix: str = ""
    upload_markdown: bool = True
    prefix: str = ""
    suffix: str = ".pdf"
    limit: int = Field(0, ge=0)
    device: Literal["cpu", "cuda"] | None = None
    convert_device: Literal["cpu", "cuda"] | None = None
    embedding_device: Literal["cpu", "cuda"] | None = None
    convert_gpu_batch: int = Field(64, ge=1)
    gpu_model_batch: int = Field(128, ge=1)
    embedding_model: str | None = None
    embedding_dimension: int | None = Field(None, ge=1)
    pipeline_readers: int | None = None
    threads: int = Field(5, ge=1)
    executors: int = Field(1, ge=1)
    executor_cores: int = Field(10, ge=1)
    executor_memory: str = "20g"
    driver_cores: int = Field(2, ge=1)
    driver_memory: str = "8g"
    partitions_per_executor: int = Field(8, ge=1)
    task_cpus: int | None = None
    run_id: int | None = None
    app_name: str | None = None
    no_ocr: bool = False
    skip_existing: bool = False
    pin_gpu_nodes: bool = True
    es_model_id: str | None = None
    app_args: list[str] = Field(default_factory=list)
    extra_conf: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def stage_has_what_it_needs(self) -> "RunOptions":
        if self.stage == "all" and not self.index:
            raise ValueError("index is required for stage all")
        if self.stage == "convert" and self.from_markdown:
            raise ValueError("from_markdown applies to stage all only")
        if self.stage == "convert" and not self.upload_markdown:
            raise ValueError("upload_markdown applies to stage all only")
        return self

    @property
    def resolved_devices(self) -> tuple[str, str, list[str]]:
        """(convert device, embedding device, warnings) after the --device override rule."""
        return resolve_devices(
            self.device, self.convert_device, self.embedding_device, self.stage
        )

    @property
    def uses_gpu(self) -> bool:
        """True when the embedding runs on cuda in stage all, or the conversion runs on cuda and the run converts."""
        convert, embedding, _ = self.resolved_devices
        return needs_cuda(self.stage, self.from_markdown, convert, embedding)

    @property
    def default_app_name(self) -> str:
        return f"rag-ingest-{self.index}" if self.index else f"rag-{self.stage}"


class TaxonomyOptions(BaseModel):
    """What the submit command needs to start a taxonomy run. Executors only scan, so they stay small."""

    index: str
    analytics_index: str = ""
    slices: int = Field(8, ge=1)
    executors: int = Field(2, ge=1)
    executor_cores: int = Field(2, ge=1)
    executor_memory: str = "8g"
    driver_cores: int = Field(4, ge=1)
    driver_memory: str = "16g"
    run_id: int | None = None
    app_name: str | None = None
    app_args: list[str] = Field(default_factory=list)
    extra_conf: dict[str, str] = Field(default_factory=dict)

    @property
    def default_app_name(self) -> str:
        return f"rag-taxonomy-{self.index}"


def b64_json(value: Any) -> str:
    """The format the Spark service wants for ae.kubernetes.spec.* settings."""
    return base64.b64encode(json.dumps(value).encode()).decode()


def app_prefix(settings: ClusterSettings) -> str:
    return f"{settings.app_s3.prefix}apps/"


def application_uri(
    settings: ClusterSettings, entrypoint: str = "ingestion_pipeline_app.py"
) -> str:
    return f"s3a://{settings.app_s3.bucket}/{app_prefix(settings)}{entrypoint}"


def package_uri(settings: ClusterSettings, package_name: str) -> str:
    return f"s3a://{settings.app_s3.bucket}/{app_prefix(settings)}{package_name}"


def progress_prefix(settings: ClusterSettings, run_id: int) -> str:
    """Key prefix of the progress records of one run, the same the driver uses (IngestionConfig.progress_prefix)."""
    return f"{settings.output_s3.prefix}logs/ingestion_pipeline/progress-{run_id}/"


def report_prefix(settings: ClusterSettings, run_id: int) -> str:
    """Key prefix of the report of one run, the same the driver uses (IngestionConfig.report_prefix)."""
    return f"{settings.output_s3.prefix}logs/ingestion_pipeline/report-{run_id}/"


def taxonomy_report_dir(settings: ClusterSettings, index: str) -> str:
    """Key prefix of the taxonomy reports of one index, the same the driver uses (TaxonomyJobConfig.report_dir)."""
    return f"{settings.output_s3.prefix}reports/{index}/taxonomy/"


def hadoop_conf(settings: ClusterSettings) -> dict[str, str]:
    """Hadoop S3A endpoint and credentials of every bucket the job accesses (one entry per distinct bucket)."""
    conf = {}
    for s3 in settings.unique_s3:
        prefix = f"spark.hadoop.fs.s3a.bucket.{s3.bucket}"
        conf[f"{prefix}.endpoint"] = s3.endpoint.removeprefix("https://")
        conf[f"{prefix}.access.key"] = s3.access_key
        conf[f"{prefix}.secret.key"] = s3.secret_key
        if s3.is_ibm_cos:
            conf[f"{prefix}.path.style.access"] = "true"
    return conf


def s3_roles_conf(settings: ClusterSettings, *roles: str) -> dict[str, str]:
    """spark.ingest bucket and key prefix of the given S3 roles (input, output, app); credentials are in hadoop_conf."""
    conf: dict[str, str] = {}
    for role in roles:
        conf.update(s3_conf(role, getattr(settings, f"{role}_s3")))
    return conf


def job_arguments(settings: ClusterSettings, options: RunOptions) -> list[str]:
    """Command line of the driver. A flag repeated in app_args wins, because argparse keeps the last value."""
    if "--threads" in options.app_args:
        raise ValueError(
            "pass threads with --threads, so spark.task.cpus follows it, not with --app-args"
        )
    for flag in ("--device", "--convert-device", "--embedding-device"):
        if flag in options.app_args:
            raise ValueError(
                f"pass {flag} as a submit option, so the Spark GPU conf follows it, not with --app-args"
            )
    if "--run-id" in options.app_args:
        raise ValueError(
            "--run-id is set by the submit command, so the printed prefixes match the run"
        )
    for flag in ("--stage", "--from-markdown"):
        if flag in options.app_args:
            raise ValueError(
                f"pass {flag} as a submit option, so the cluster conf follows it, not with --app-args"
            )
    convert_device, embedding_device, _ = options.resolved_devices
    args = ["--index", options.index] if options.index else []
    args += ["--stage", options.stage]
    if options.stage == "all":
        args += ["--store", settings.store]
    if options.from_markdown:
        args.append("--from-markdown")
    if options.markdown_prefix:
        args += ["--markdown-prefix", options.markdown_prefix]
    if not options.upload_markdown:
        args.append("--no-upload-markdown")
    args += [
        "--prefix",
        options.prefix,
        "--suffix",
        options.suffix,
        "--limit",
        str(options.limit),
        "--partitions",
        str(options.executors * options.partitions_per_executor),
        "--threads",
        str(options.threads),
        "--convert-device",
        convert_device,
        "--embedding-device",
        embedding_device,
        "--convert-gpu-batch",
        str(options.convert_gpu_batch),
        "--gpu-model-batch",
        str(options.gpu_model_batch),
    ]
    if options.embedding_model is not None:
        args += ["--embedding-model", options.embedding_model]
    if options.embedding_dimension is not None:
        args += ["--embedding-dimension", str(options.embedding_dimension)]
    if options.pipeline_readers is not None:
        args += ["--pipeline-readers", str(options.pipeline_readers)]
    if options.run_id is not None:
        args += ["--run-id", str(options.run_id)]
    if options.no_ocr:
        args.append("--no-ocr")
    if options.skip_existing:
        args.append("--skip-existing")
    if options.es_model_id:
        args += ["--es-model-id", options.es_model_id]
    return args + options.app_args


def placement_conf(settings: ClusterSettings, options: RunOptions) -> dict[str, str]:
    """Toleration (and optional node selector) so GPU pods can land on tainted GPU nodes."""
    if not options.uses_gpu or not options.pin_gpu_nodes:
        return {}
    conf = {
        "ae.kubernetes.spec.tolerations": b64_json(
            settings.tolerations or [DEFAULT_GPU_TOLERATION]
        )
    }
    if settings.node_selector:
        conf["ae.kubernetes.spec.nodeSelector"] = b64_json(settings.node_selector)
    return conf


def store_conf(
    settings: ClusterSettings, options: RunOptions | None = None
) -> dict[str, str]:
    """Spark conf of the selected store only, so the other backend's secrets never leave the machine."""
    if settings.store == "milvus":
        conf = {
            "spark.ingest.milvus_host": settings.milvus_host,
            "spark.ingest.milvus_port": str(settings.milvus_port),
            "spark.ingest.milvus_user": settings.milvus_user,
            "spark.ingest.milvus_password": settings.milvus_password,
            "spark.ingest.milvus_database": settings.milvus_database,
        }
        if settings.milvus_ca_certificate:
            conf["spark.ingest.milvus_ca_certificate"] = base64.b64encode(
                settings.milvus_ca_certificate.encode()
            ).decode()
        return conf
    es_model_id = (
        options.es_model_id
        if options and options.es_model_id
        else settings.es_model_id
    )
    values = {
        "es_url": settings.es_url,
        "es_user": settings.es_user,
        "es_password": settings.es_password,
        "es_api_key": settings.es_api_key,
        "es_ca_certificate": (
            base64.b64encode(settings.es_ca_certificate.encode()).decode()
            if settings.es_ca_certificate
            else None
        ),
        "es_model_id": es_model_id,
    }
    return {f"spark.ingest.{k}": v for k, v in values.items() if v}


def build_conf(
    settings: ClusterSettings, options: RunOptions, package: str
) -> dict[str, str]:
    """Spark conf of the application. The result contains secrets, so it must never be written to a file."""
    task_cpus, _ = cpu_allocation(
        options.threads, options.executor_cores, options.task_cpus
    )
    conf = {
        "spark.app.name": options.app_name or options.default_app_name,
        **s3_roles_conf(settings, "input", "output", "app"),
        "spark.ingest.package": package,
        **(store_conf(settings, options) if options.stage == "all" else {}),
        **hadoop_conf(settings),
        "ae.spark.executor.count": str(options.executors),
        "spark.executor.instances": str(options.executors),
        "spark.executor.cores": str(options.executor_cores),
        "spark.task.cpus": str(task_cpus),
        "spark.executor.memory": options.executor_memory,
        "spark.driver.cores": str(options.driver_cores),
        "spark.driver.memory": options.driver_memory,
    }
    if options.uses_gpu:
        conf.update(GPU_CONF)
    conf.update(placement_conf(settings, options))
    conf.update(options.extra_conf)
    return conf


def build_payload(
    settings: ClusterSettings, options: RunOptions, package: str
) -> dict[str, Any]:
    return {
        "application_details": {
            "application": application_uri(settings),
            "arguments": job_arguments(settings, options),
            "conf": build_conf(settings, options, package),
        }
    }


def taxonomy_arguments(
    settings: ClusterSettings, options: TaxonomyOptions
) -> list[str]:
    """Command line of the taxonomy driver. A flag repeated in app_args wins, because argparse keeps the last value."""
    for flag in ("--run-id", "--slices"):
        if flag in options.app_args:
            raise ValueError(
                f"{flag} is set by the submit command, so the printed report location matches the run"
            )
    args = [
        "--index",
        options.index,
        "--store",
        settings.store,
        "--slices",
        str(options.slices),
    ]
    if options.analytics_index:
        args += ["--analytics-index", options.analytics_index]
    if options.run_id is not None:
        args += ["--run-id", str(options.run_id)]
    return args + options.app_args


def llm_conf(settings: ClusterSettings) -> dict[str, str]:
    """Spark conf of the labeling LLM; empty values are left out so the driver's own defaults apply."""
    values = {
        "provider": settings.llm_provider,
        "model_id": settings.llm_model_id,
        "region": settings.llm_region,
        "aws_access_key_id": settings.llm_aws_access_key_id,
        "aws_secret_access_key": settings.llm_aws_secret_access_key,
        "aws_session_token": settings.llm_aws_session_token,
        "watsonx_url": settings.llm_watsonx_url,
        "watsonx_api_key": settings.llm_watsonx_api_key,
        "watsonx_project_id": settings.llm_watsonx_project_id,
        "watsonx_space_id": settings.llm_watsonx_space_id,
    }
    return {f"spark.taxonomy.llm_{k}": v for k, v in values.items() if v}


def taxonomy_conf(
    settings: ClusterSettings, options: TaxonomyOptions, package: str
) -> dict[str, str]:
    """Spark conf of the taxonomy application. The result contains secrets, so it must never be written to a file."""
    conf = {
        "spark.app.name": options.app_name or options.default_app_name,
        **s3_roles_conf(settings, "output", "app"),
        "spark.ingest.package": package,
        **store_conf(settings),
        **llm_conf(settings),
        **hadoop_conf(settings),
        "ae.spark.executor.count": str(options.executors),
        "spark.executor.instances": str(options.executors),
        "spark.executor.cores": str(options.executor_cores),
        "spark.executor.memory": options.executor_memory,
        "spark.driver.cores": str(options.driver_cores),
        "spark.driver.memory": options.driver_memory,
        "spark.driver.maxResultSize": "4g",
    }
    conf.update(options.extra_conf)
    return conf


def build_taxonomy_payload(
    settings: ClusterSettings, options: TaxonomyOptions, package: str
) -> dict[str, Any]:
    return {
        "application_details": {
            "application": application_uri(settings, "taxonomy_pipeline_app.py"),
            "arguments": taxonomy_arguments(settings, options),
            "conf": taxonomy_conf(settings, options, package),
        }
    }


def redact_conf(conf: dict[str, str]) -> dict[str, str]:
    """Copy of the Spark conf with secret values hidden."""
    return {
        k: "***" if any(m in k.lower() for m in SECRET_MARKERS) else v
        for k, v in conf.items()
    }


def redact(payload: dict[str, Any]) -> dict[str, Any]:
    """Copy of the payload with secret conf values hidden, safe to print."""
    details = payload["application_details"]
    return {
        "application_details": {
            **details,
            "conf": redact_conf(details["conf"]),
        }
    }
