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

"""Verification script for post-ingestion and post-taxonomy pipeline runs.

Quickly verifies that vector store collections, document indexes, S3 artifacts,
and analytics reports exist, follow the expected schema, and contain valid data.

Usage examples:
    # Verify post ingestion pipeline run:
    uv run python scripts/verify_pipeline.py ingestion --index my-index --run-id 1700000000

    # Verify post taxonomy pipeline run:
    uv run python scripts/verify_pipeline.py taxonomy --index my-index --analytics-index my_analytics

    # Verify both ingestion and taxonomy:
    uv run python scripts/verify_pipeline.py all --index my-index --analytics-index my_analytics --run-id 1700000000
"""

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_accelerator.spark.common.access import S3Settings
from rag_accelerator.spark.common.config import (
    ElasticsearchSettings,
    MilvusSettings,
    decode_pem,
)
from rag_accelerator.spark.common.s3 import make_s3_client
from rag_accelerator.spark.utils.stores.clients import (
    elasticsearch_client,
    milvus_client,
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS", "FAIL", "WARN", "INFO"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class VerificationReport:
    """Accumulates check results and formats a readable summary report."""

    def __init__(self, title: str):
        self.title = title
        self.checks: list[CheckResult] = []

    def add(
        self,
        name: str,
        status: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> CheckResult:
        res = CheckResult(
            name=name, status=status, message=message, details=details or {}
        )
        self.checks.append(res)
        return res

    def pass_check(
        self, name: str, message: str, details: dict[str, Any] | None = None
    ) -> CheckResult:
        return self.add(name, "PASS", message, details)

    def fail_check(
        self, name: str, message: str, details: dict[str, Any] | None = None
    ) -> CheckResult:
        return self.add(name, "FAIL", message, details)

    def warn_check(
        self, name: str, message: str, details: dict[str, Any] | None = None
    ) -> CheckResult:
        return self.add(name, "WARN", message, details)

    def info(
        self, name: str, message: str, details: dict[str, Any] | None = None
    ) -> CheckResult:
        return self.add(name, "INFO", message, details)

    @property
    def has_failures(self) -> bool:
        return any(c.status == "FAIL" for c in self.checks)

    def print_summary(self, verbose: bool = False) -> None:
        print("\n" + "=" * 70)
        print(f" VERIFICATION REPORT: {self.title}")
        print("=" * 70)
        for check in self.checks:
            tag = f"[{check.status}]"
            color_tag = f"{tag:<8}"
            print(f"{color_tag} {check.name}: {check.message}")
            if check.details and (verbose or check.status in ("FAIL", "WARN")):
                for k, v in check.details.items():
                    print(f"         * {k}: {v}")

        print("-" * 70)
        passed = sum(1 for c in self.checks if c.status == "PASS")
        failed = sum(1 for c in self.checks if c.status == "FAIL")
        warns = sum(1 for c in self.checks if c.status == "WARN")
        infos = sum(1 for c in self.checks if c.status == "INFO")

        verdict = "FAILED" if failed > 0 else "PASSED"
        print(
            f"Verdict: {verdict} ({passed} passed, {failed} failed, {warns} warnings, {infos} info)"
        )
        print("=" * 70 + "\n")

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "verdict": "FAILED" if self.has_failures else "PASSED",
            "passed": sum(1 for c in self.checks if c.status == "PASS"),
            "failed": sum(1 for c in self.checks if c.status == "FAIL"),
            "warnings": sum(1 for c in self.checks if c.status == "WARN"),
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "message": c.message,
                    "details": c.details,
                }
                for c in self.checks
            ],
        }


def parse_env_value(raw: str) -> str:
    """Cleans an environment variable value by stripping inline comments and quotes."""
    raw = raw.strip()
    if not raw:
        return ""
    # If quoted, extract quoted part
    if (raw.startswith('"') and '"' in raw[1:]) or (raw.startswith("'") and "'" in raw[1:]):
        quote_char = raw[0]
        end_idx = raw.find(quote_char, 1)
        if end_idx != -1:
            return raw[1:end_idx].strip()
    # If unquoted and contains inline comments
    for sep in (" #", "\t#"):
        if sep in raw:
            raw = raw.split(sep, 1)[0]
    return raw.strip().strip("'\"").strip()


def clean_val(v: Any) -> str | None:
    if v is None:
        return None
    cleaned = parse_env_value(str(v))
    return cleaned if cleaned else None


def is_valid_pem(text: str | None) -> bool:
    """Checks whether text contains a valid, complete PEM certificate."""
    if not text:
        return False
    t = text.strip()
    return "-----BEGIN CERTIFICATE-----" in t and "-----END CERTIFICATE-----" in t and len(t) > 100


def resolve_ca_pem(value: str | None = None) -> str | None:
    """Resolves CA certificate from inline PEM, file path, base64 encoded string, or local candidate cert files."""
    if value:
        val = value.strip().strip("'\"")
        if is_valid_pem(val):
            return val
        # Check if path exists directly or relative
        for candidate in (Path(val).expanduser(), ROOT / val, Path.cwd() / val):
            if candidate.is_file() and candidate.stat().st_size > 100:
                text = candidate.read_text(encoding="utf-8")
                if is_valid_pem(text):
                    return text
        decoded = decode_pem(val)
        if decoded and is_valid_pem(decoded):
            return decoded

    # Search standard fallback certificate paths in repository and workspace
    fallback_candidates = [
        ROOT / "milvus_conn_default.cert",
        Path.cwd() / "milvus_conn_default.cert",
        ROOT / "ca.pem",
        ROOT / "certs" / "milvus_conn_default.cert",
        ROOT / "certs" / "ca.pem",
        ROOT.parent / "wx-data-info-portal-api" / "milvus_conn_default.cert",
        ROOT.parent / "wx-data-info-portal-api" / "ca.pem",
        ROOT.parent / "wx-data-information-portal-insights" / "src" / "insights" / "milvus_conn_default.cert",
        ROOT.parent / "rag-accelerator-core" / "milvus_conn_default.cert",
        ROOT.parent / "wx-data-info-portal-api" / "ca-es.pem",
    ]
    for p in fallback_candidates:
        if p.is_file() and p.stat().st_size > 100:
            text = p.read_text(encoding="utf-8")
            if is_valid_pem(text):
                return text

    return None


def load_env_file(path: Path | None = None) -> None:
    """Best effort load of key=value pairs from .env without external dependencies."""
    candidates = [path] if path else [ROOT / ".env", Path.cwd() / ".env"]
    for env_file in candidates:
        if env_file and env_file.is_file():
            try:
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    val = parse_env_value(v)
                    if k:
                        os.environ[k] = val
                break
            except Exception:
                pass


def s3_settings_from_env(
    env: Mapping[str, str], role: str = "OUTPUT"
) -> S3Settings | None:
    url = clean_val(env.get(f"S3_{role}_URL"))
    ak = clean_val(env.get(f"S3_{role}_ACCESS_KEY_ID"))
    sk = clean_val(env.get(f"S3_{role}_ACCESS_KEY_SECRET"))
    if not (url and ak and sk):
        return None
    try:
        return S3Settings.from_url(url, ak, sk)
    except Exception:
        return None


def milvus_settings_from_env(env: Mapping[str, str]) -> MilvusSettings | None:
    host = clean_val(env.get("MILVUS_HOST"))
    port = clean_val(env.get("MILVUS_PORT"))
    user = clean_val(env.get("MILVUS_USER"))
    pw = clean_val(env.get("MILVUS_PASSWORD"))
    if not (host and port and user and pw):
        return None
    ca_cert = clean_val(env.get("MILVUS_CA_CERTIFICATE")) or clean_val(env.get("MILVUS_CA_FILE"))
    database = clean_val(env.get("MILVUS_DATABASE")) or "default"
    try:
        port_num = int(port)
    except ValueError:
        return None
    return MilvusSettings(
        host=host,
        port=port_num,
        username=user,
        password=pw,
        database=database,
        ca_certificate=resolve_ca_pem(ca_cert),
    )


def elasticsearch_settings_from_env(
    env: Mapping[str, str],
) -> ElasticsearchSettings | None:
    url = clean_val(env.get("ES_URL"))
    if not url:
        return None
    ca_cert = clean_val(env.get("ES_CA_CERTIFICATE"))
    return ElasticsearchSettings(
        url=url,
        username=clean_val(env.get("ES_USER")),
        password=clean_val(env.get("ES_PASSWORD")),
        api_key=clean_val(env.get("ES_API_KEY")),
        ca_certificate=resolve_ca_pem(ca_cert),
        model_id=clean_val(env.get("ES_MODEL_ID")),
    )


def normalize_collection_name(name: str, store: str) -> str:
    return name.replace("-", "_") if store == "milvus" else name


def normalize_doc_collection_name(name: str, store: str) -> str:
    doc_name = f"{name}-doc"
    return doc_name.replace("-", "_") if store == "milvus" else doc_name


def detect_store(env: Mapping[str, str], explicit_store: str | None = None) -> str:
    """Detects store type (milvus or elasticsearch) from CLI flag, STORE env var, or available connection variables."""
    if explicit_store:
        return explicit_store.lower()
    store_env = env.get("STORE")
    if store_env:
        return store_env.lower()
    has_es = bool(env.get("ES_URL"))
    has_milvus = bool(env.get("MILVUS_HOST"))
    if has_es and not has_milvus:
        return "elasticsearch"
    return "milvus"


# ---------------------------------------------------------------------------
# POST-INGESTION VERIFICATION
# ---------------------------------------------------------------------------


def verify_ingestion_store_milvus(
    report: VerificationReport,
    settings: MilvusSettings,
    index: str,
    expected_dim: int | None = None,
    sample_limit: int = 2,
    check_search: bool = False,
    client: Any = None,
) -> None:
    """Verifies chunk and document collections in Milvus."""
    coll_name = normalize_collection_name(index, "milvus")
    doc_coll_name = normalize_doc_collection_name(index, "milvus")

    if client is None:
        try:
            client = milvus_client(settings)
            report.pass_check(
                "Milvus Connection", f"Connected to {settings.url} db={settings.database}"
            )
        except Exception as e:
            report.fail_check(
                "Milvus Connection", f"Failed to connect: {e}", {"url": settings.url}
            )
            return

    # Check Chunk Collection
    try:
        collections = client.list_collections()
        if coll_name not in collections:
            report.fail_check(
                "Chunk Collection Existence",
                f"Collection '{coll_name}' does not exist in Milvus",
                {"available_collections": collections[:10]},
            )
            return
        report.pass_check(
            "Chunk Collection Existence", f"Collection '{coll_name}' exists"
        )
    except Exception as e:
        report.fail_check(
            "Chunk Collection Listing", f"Error querying collections: {e}"
        )
        return

    # Describe schema and check fields
    try:
        desc = client.describe_collection(coll_name)
        fields = {f["name"]: f for f in desc.get("fields", [])}
        required_fields = {
            "id",
            "document_id",
            "title",
            "document_url",
            "dense",
            "text",
            "metadata",
        }
        missing = required_fields - set(fields.keys())
        if missing:
            report.fail_check(
                "Chunk Collection Schema",
                f"Missing required fields: {sorted(missing)}",
                {"fields_present": sorted(fields.keys())},
            )
        else:
            is_hybrid = "sparse" in fields
            dense_dim = (
                fields.get("dense", {}).get("params", {}).get("dim")
            )
            dim_msg = f"dim={dense_dim}" if dense_dim else "dim=unknown"
            if expected_dim is not None and dense_dim and int(dense_dim) != expected_dim:
                report.fail_check(
                    "Vector Dimension",
                    f"Dimension mismatch: expected {expected_dim}, got {dense_dim}",
                )
            else:
                report.pass_check(
                    "Chunk Collection Schema",
                    f"Valid schema ({dim_msg}, hybrid={'yes' if is_hybrid else 'no'})",
                    {"fields": sorted(fields.keys())},
                )
    except Exception as e:
        report.warn_check(
            "Chunk Collection Schema",
            f"Could not describe collection schema (user might lack permissions): {e}",
        )

    # Check Chunk Row Count
    try:
        res = client.query(
            collection_name=coll_name, filter="", output_fields=["count(*)"]
        )
        count = int(res[0]["count(*)"]) if res else 0
        if count == 0:
            report.warn_check(
                "Chunk Row Count",
                f"Collection '{coll_name}' is empty (0 chunks)",
            )
        else:
            report.pass_check(
                "Chunk Row Count", f"Collection '{coll_name}' contains {count:,} chunks"
            )
    except Exception as e:
        report.fail_check(
            "Chunk Row Count", f"Failed to count rows in '{coll_name}': {e}"
        )

    # Sample Chunk Record
    try:
        samples = client.query(
            collection_name=coll_name,
            filter="",
            limit=sample_limit,
            output_fields=["id", "document_id", "title", "document_url", "metadata", "text"],
        )
        if samples:
            sample = samples[0]
            meta = sample.get("metadata", {})
            text_snip = (sample.get("text") or "")[:120].replace("\n", " ")
            report.pass_check(
                "Chunk Sample Data",
                f"Sample chunk ID '{sample.get('id')}' verified",
                {
                    "document_id": sample.get("document_id"),
                    "title": sample.get("title") or meta.get("title"),
                    "chunk_seq": meta.get("chunk_seq"),
                    "text_snippet": f"{text_snip}...",
                },
            )
        else:
            report.info("Chunk Sample Data", "No sample records retrieved")
    except Exception as e:
        report.warn_check(
            "Chunk Sample Data", f"Failed to query sample chunk: {e}"
        )

    # Test Search / Query Execution
    if check_search:
        try:
            # Query by document_id or dummy search
            test_query = client.query(
                collection_name=coll_name,
                filter='id != ""',
                limit=1,
            )
            report.pass_check(
                "Chunk Query Test", "Query execution succeeded" if test_query else "Query returned empty"
            )
        except Exception as e:
            report.fail_check("Chunk Query Test", f"Query failed: {e}")

    # Check Document Index Collection
    try:
        if doc_coll_name not in client.list_collections():
            report.fail_check(
                "Document Collection Existence",
                f"Document collection '{doc_coll_name}' does not exist in Milvus",
            )
            return
        report.pass_check(
            "Document Collection Existence", f"Collection '{doc_coll_name}' exists"
        )
    except Exception as e:
        report.fail_check(
            "Document Collection Listing", f"Error checking document collection: {e}"
        )
        return

    # Check Document Index Schema & Count
    try:
        doc_count_res = client.query(
            collection_name=doc_coll_name, filter="", output_fields=["count(*)"]
        )
        doc_count = int(doc_count_res[0]["count(*)"]) if doc_count_res else 0
        if doc_count == 0:
            report.warn_check(
                "Document Count",
                f"Document collection '{doc_coll_name}' is empty (0 documents)",
            )
        else:
            report.pass_check(
                "Document Count", f"Found {doc_count:,} documents recorded"
            )

        # Status breakdown
        try:
            completed_docs = client.query(
                collection_name=doc_coll_name,
                filter='status == "completed"',
                output_fields=["count(*)"],
            )
            failed_docs = client.query(
                collection_name=doc_coll_name,
                filter='status == "failed"',
                output_fields=["count(*)"],
            )
            n_completed = int(completed_docs[0]["count(*)"]) if completed_docs else 0
            n_failed = int(failed_docs[0]["count(*)"]) if failed_docs else 0
            if n_failed > 0:
                report.warn_check(
                    "Document Status Breakdown",
                    f"{n_completed} completed, {n_failed} failed",
                    {"completed": n_completed, "failed": n_failed},
                )
            else:
                report.pass_check(
                    "Document Status Breakdown",
                    f"All {n_completed} documents completed successfully",
                )
        except Exception:
            pass

        # Sample Document Record
        sample_docs = client.query(
            collection_name=doc_coll_name,
            filter="",
            limit=sample_limit,
            output_fields=[
                "document_id",
                "chunk_count",
                "status",
                "created_at",
                "metadata",
            ],
        )
        if sample_docs:
            d = sample_docs[0]
            dmeta = d.get("metadata", {})
            report.pass_check(
                "Document Sample Data",
                f"Doc ID '{d.get('document_id')}' (status: {d.get('status')})",
                {
                    "filepath": dmeta.get("filepath"),
                    "title": dmeta.get("title"),
                    "chunks": d.get("chunk_count"),
                    "created_at": d.get("created_at"),
                    "markdownfilepath": dmeta.get("markdownfilepath") or "(not set)",
                },
            )
    except Exception as e:
        report.fail_check(
            "Document Verification", f"Error verifying document collection: {e}"
        )


def verify_ingestion_store_elasticsearch(
    report: VerificationReport,
    settings: ElasticsearchSettings,
    index: str,
    expected_dim: int | None = None,
    sample_limit: int = 2,
    check_search: bool = False,
    client: Any = None,
) -> None:
    """Verifies chunk and document indexes in Elasticsearch."""
    coll_name = normalize_collection_name(index, "elasticsearch")
    doc_coll_name = normalize_doc_collection_name(index, "elasticsearch")

    if client is None:
        try:
            client = elasticsearch_client(settings)
            report.pass_check("Elasticsearch Connection", f"Connected to {settings.url}")
        except Exception as e:
            report.fail_check(
                "Elasticsearch Connection", f"Failed to connect: {e}", {"url": settings.url}
            )
            return

    # Check Chunk Index Existence
    try:
        if not client.indices.exists(index=coll_name):
            report.fail_check(
                "Chunk Index Existence", f"Index '{coll_name}' does not exist in Elasticsearch"
            )
            return
        report.pass_check("Chunk Index Existence", f"Index '{coll_name}' exists")
    except Exception as e:
        report.fail_check("Chunk Index Check", f"Error querying index: {e}")
        return

    # Check Mappings
    try:
        mapping = client.indices.get_mapping(index=coll_name)
        props = mapping.get(coll_name, {}).get("mappings", {}).get("properties", {})
        if "document_id" not in props:
            report.fail_check(
                "Chunk Index Schema", "Missing required field 'document_id'"
            )
        elif "content_vector" not in props:
            report.fail_check(
                "Chunk Index Schema", "Missing vector field 'content_vector'"
            )
        else:
            dims = props.get("content_vector", {}).get("dims")
            if expected_dim is not None and dims and int(dims) != expected_dim:
                report.fail_check(
                    "Vector Dimension",
                    f"Dimension mismatch: expected {expected_dim}, got {dims}",
                )
            else:
                report.pass_check(
                    "Chunk Index Schema",
                    f"Valid schema (dims={dims})",
                    {"fields": sorted(props.keys())},
                )
    except Exception as e:
        report.warn_check("Chunk Index Schema", f"Could not verify mapping: {e}")

    # Check Row Count
    try:
        client.indices.refresh(index=coll_name)
        count = int(client.count(index=coll_name)["count"])
        if count == 0:
            report.warn_check("Chunk Row Count", f"Index '{coll_name}' is empty (0 chunks)")
        else:
            report.pass_check(
                "Chunk Row Count", f"Index '{coll_name}' contains {count:,} chunks"
            )
    except Exception as e:
        report.fail_check("Chunk Row Count", f"Failed to count chunks: {e}")

    # Sample Chunk Record
    try:
        search_res = client.search(index=coll_name, size=sample_limit)
        hits = search_res.get("hits", {}).get("hits", [])
        if hits:
            h = hits[0]
            src = h.get("_source", {})
            meta = src.get("metadata", {})
            text_snip = (src.get("text") or "")[:120].replace("\n", " ")
            report.pass_check(
                "Chunk Sample Data",
                f"Sample chunk ID '{h.get('_id')}' verified",
                {
                    "document_id": src.get("document_id"),
                    "title": src.get("title") or meta.get("title"),
                    "chunk_seq": meta.get("chunk_seq"),
                    "text_snippet": f"{text_snip}...",
                },
            )
        else:
            report.info("Chunk Sample Data", "No sample records retrieved")
    except Exception as e:
        report.warn_check("Chunk Sample Data", f"Failed to query sample: {e}")

    # Check Document Index
    try:
        if not client.indices.exists(index=doc_coll_name):
            report.fail_check(
                "Document Index Existence",
                f"Document index '{doc_coll_name}' does not exist in Elasticsearch",
            )
            return
        report.pass_check("Document Index Existence", f"Index '{doc_coll_name}' exists")

        client.indices.refresh(index=doc_coll_name)
        doc_count = int(client.count(index=doc_coll_name)["count"])
        if doc_count == 0:
            report.warn_check(
                "Document Count", f"Document index '{doc_coll_name}' is empty (0 documents)"
            )
        else:
            report.pass_check("Document Count", f"Found {doc_count:,} documents recorded")

        # Sample Document
        doc_hits = client.search(index=doc_coll_name, size=sample_limit).get("hits", {}).get("hits", [])
        if doc_hits:
            dh = doc_hits[0]
            dsrc = dh.get("_source", {})
            dmeta = dsrc.get("metadata", {})
            report.pass_check(
                "Document Sample Data",
                f"Doc ID '{dh.get('_id')}' (status: {dsrc.get('status')})",
                {
                    "filepath": dmeta.get("filepath"),
                    "title": dmeta.get("title"),
                    "chunks": dsrc.get("chunk_count"),
                    "created_at": dsrc.get("created_at"),
                },
            )
    except Exception as e:
        report.fail_check("Document Verification", f"Error verifying document index: {e}")


def verify_ingestion_s3_artifacts(
    report: VerificationReport,
    s3_settings: S3Settings,
    run_id: int | None = None,
    s3_client: Any = None,
) -> None:
    """Verifies S3 progress records, reports, and markdown cache."""
    s3 = s3_client or make_s3_client(s3_settings)
    bucket = s3_settings.bucket

    report.pass_check("S3 Configuration", f"Output bucket 's3://{bucket}/{s3_settings.prefix}'")

    if run_id is not None:
        # Check report
        report_prefix = s3_settings.key(f"logs/ingestion_pipeline/report-{run_id}")
        try:
            objs = s3.list_objects_v2(Bucket=bucket, Prefix=report_prefix).get("Contents", [])
            report_objs = [o for o in objs if not o["Key"].endswith("/_SUCCESS")]
            if report_objs:
                body = s3.get_object(Bucket=bucket, Key=report_objs[0]["Key"])["Body"].read()
                report_data = json.loads(body.decode("utf-8"))
                report.pass_check(
                    "Ingestion Run Report",
                    f"Report for run {run_id} found",
                    {
                        "total_documents": report_data.get("total_documents"),
                        "successful": report_data.get("successful_documents"),
                        "failed": report_data.get("failed_documents"),
                        "total_chunks": report_data.get("total_chunks"),
                        "duration_s": report_data.get("duration_s"),
                        "errors": len(report_data.get("errors", [])),
                    },
                )
            else:
                report.warn_check(
                    "Ingestion Run Report",
                    f"No report file found under s3://{bucket}/{report_prefix}",
                )
        except Exception as e:
            report.warn_check("Ingestion Run Report", f"Failed to read report: {e}")

        # Check progress logs
        prog_prefix = s3_settings.key(f"logs/ingestion_pipeline/progress-{run_id}/")
        try:
            prog_objs = s3.list_objects_v2(Bucket=bucket, Prefix=prog_prefix).get("Contents", [])
            jsonl_files = [o for o in prog_objs if o["Key"].endswith(".jsonl")]
            if jsonl_files:
                report.pass_check(
                    "Ingestion Progress Logs",
                    f"Found {len(jsonl_files)} progress batch file(s) for run {run_id}",
                )
            else:
                report.warn_check(
                    "Ingestion Progress Logs",
                    f"No .jsonl progress logs found under s3://{bucket}/{prog_prefix}",
                )
        except Exception as e:
            report.warn_check("Ingestion Progress Logs", f"Failed checking progress logs: {e}")

    # Check markdown cache
    md_prefix = s3_settings.key("markdown/")
    try:
        md_objs = s3.list_objects_v2(Bucket=bucket, Prefix=md_prefix, MaxKeys=5).get("Contents", [])
        if md_objs:
            report.pass_check(
                "Markdown Cache", f"Markdown objects present under s3://{bucket}/{md_prefix}"
            )
        else:
            report.info(
                "Markdown Cache", f"No markdown files found under s3://{bucket}/{md_prefix} (may be using convert-once or upload_markdown=false)"
            )
    except Exception as e:
        report.warn_check("Markdown Cache", f"Could not list markdown cache: {e}")


# ---------------------------------------------------------------------------
# POST-TAXONOMY VERIFICATION
# ---------------------------------------------------------------------------


def verify_taxonomy_s3_artifacts(
    report: VerificationReport,
    s3_settings: S3Settings,
    index: str,
    version: str | None = None,
    max_nodes_preview: int = 5,
    s3_client: Any = None,
) -> dict[str, Any] | None:
    """Verifies taxonomy report JSON and description TXT in S3."""
    s3 = s3_client or make_s3_client(s3_settings)
    bucket = s3_settings.bucket
    reports_dir = s3_settings.key(f"reports/{index}/taxonomy/")

    # Determine report key
    if version:
        report_key = f"{reports_dir}taxonomy_{version}.json"
        desc_key = f"{reports_dir}taxonomy_description_{version}.txt"
    else:
        report_key = f"{reports_dir}latest_taxonomy.json"
        desc_key = f"{reports_dir}latest_taxonomy.txt"

    parsed_report: dict[str, Any] | None = None

    # Check Report JSON
    try:
        resp = s3.get_object(Bucket=bucket, Key=report_key)
        raw = resp["Body"].read().decode("utf-8")
        parsed_report = json.loads(raw)
        meta = parsed_report.get("metadata", {})
        data = parsed_report.get("data", {})
        nodes = data.get("taxonomy_nodes", [])

        # Validate schema
        if meta.get("report_type") != "taxonomy":
            report.fail_check(
                "Taxonomy Report Schema",
                f"report_type is '{meta.get('report_type')}', expected 'taxonomy'",
            )
        elif not nodes:
            report.warn_check(
                "Taxonomy Report Content",
                f"Report exists at s3://{bucket}/{report_key} but taxonomy_nodes is empty",
            )
        else:
            # Check accounting reconciliation if present
            reconciled = meta.get("accounting", {}).get("reconciled")
            rec_msg = f", reconciled={reconciled}" if reconciled is not None else ""
            report.pass_check(
                "Taxonomy Report JSON",
                f"Valid report at s3://{bucket}/{report_key} (version={meta.get('report_version')}{rec_msg})",
                {
                    "total_chunks": data.get("taxonomy_total_chunks"),
                    "max_levels": data.get("taxonomy_max_levels"),
                    "node_count": len(nodes),
                    "generated_at": meta.get("generated_at"),
                },
            )

            # Preview tree nodes
            root_node = next((n for n in nodes if not n.get("parent_id")), nodes[0] if nodes else {})
            top_branches = [n for n in nodes if n.get("parent_id") == root_node.get("node_id")]
            branch_titles = [f"'{b.get('theme_title')}' (size: {b.get('size')})" for b in top_branches[:max_nodes_preview]]
            report.pass_check(
                "Taxonomy Tree Structure",
                f"Root: '{root_node.get('theme_title')}', {len(top_branches)} top-level branches",
                {
                    "root_theme": root_node.get("theme_title"),
                    "branches_sample": ", ".join(branch_titles) if branch_titles else "(none)",
                },
            )
    except s3.exceptions.NoSuchKey:
        report.fail_check(
            "Taxonomy Report JSON", f"Report object not found at s3://{bucket}/{report_key}"
        )
    except Exception as e:
        report.fail_check(
            "Taxonomy Report JSON", f"Failed to retrieve/parse report: {e}"
        )

    # Check Description TXT
    try:
        d_resp = s3.get_object(Bucket=bucket, Key=desc_key)
        desc_text = d_resp["Body"].read().decode("utf-8")
        if not desc_text.strip():
            report.warn_check(
                "Taxonomy Description File",
                f"Description file at s3://{bucket}/{desc_key} is empty",
            )
        else:
            first_lines = [line for line in desc_text.splitlines() if line.strip()][:3]
            report.pass_check(
                "Taxonomy Description File",
                f"Description file exists ({len(desc_text)} chars) at s3://{bucket}/{desc_key}",
                {"preview": " | ".join(first_lines)},
            )
    except s3.exceptions.NoSuchKey:
        report.warn_check(
            "Taxonomy Description File",
            f"Description object not found at s3://{bucket}/{desc_key}",
        )
    except Exception as e:
        report.warn_check(
            "Taxonomy Description File", f"Failed reading description: {e}"
        )

    return parsed_report


def verify_taxonomy_store_record(
    report: VerificationReport,
    store_type: str,
    analytics_index: str,
    env: Mapping[str, str],
    expected_s3_prefix: str = "",
    client: Any = None,
) -> None:
    """Verifies that the taxonomy report record was indexed into the analytics collection/index."""
    if store_type == "milvus":
        coll_name = normalize_collection_name(analytics_index, "milvus")
        if client is None:
            settings = milvus_settings_from_env(env)
            if not settings:
                report.warn_check(
                    "Analytics Store Verification",
                    "Milvus environment variables not configured; skipping analytics record check",
                )
                return
            try:
                client = milvus_client(settings)
            except Exception as e:
                report.fail_check(
                    "Analytics Store Connection", f"Failed connecting to Milvus: {e}"
                )
                return

        try:
            if coll_name not in client.list_collections():
                report.fail_check(
                    "Analytics Collection Existence",
                    f"Analytics collection '{coll_name}' not found in Milvus",
                )
                return
            report.pass_check(
                "Analytics Collection Existence", f"Collection '{coll_name}' exists"
            )

            records = client.query(
                collection_name=coll_name,
                filter='report_type == "taxonomy"',
                limit=3,
                output_fields=[
                    "id",
                    "report_type",
                    "report_version",
                    "generated_at",
                    "status",
                    "data_path",
                    "description",
                ],
            )
            if not records:
                report.warn_check(
                    "Analytics Record",
                    f"No records with report_type='taxonomy' in collection '{coll_name}'",
                )
            else:
                rec = records[-1]  # Latest
                report.pass_check(
                    "Analytics Record",
                    f"Taxonomy record found (ID: {rec.get('id')}, status: {rec.get('status')})",
                    {
                        "report_version": rec.get("report_version"),
                        "data_path": rec.get("data_path"),
                        "generated_at": rec.get("generated_at"),
                    },
                )
        except Exception as e:
            report.fail_check(
                "Analytics Record Query", f"Failed to query analytics collection: {e}"
            )
    else:
        # Elasticsearch
        if client is None:
            es_settings = elasticsearch_settings_from_env(env)
            if not es_settings:
                report.warn_check(
                    "Analytics Store Verification",
                    "Elasticsearch environment variables not configured; skipping analytics record check",
                )
                return
            try:
                client = elasticsearch_client(es_settings)
            except Exception as e:
                report.fail_check(
                    "Analytics Store Connection", f"Failed connecting to Elasticsearch: {e}"
                )
                return

        try:
            if not client.indices.exists(index=analytics_index):
                report.fail_check(
                    "Analytics Index Existence",
                    f"Analytics index '{analytics_index}' not found in Elasticsearch",
                )
                return
            report.pass_check(
                "Analytics Index Existence", f"Index '{analytics_index}' exists"
            )

            res = client.search(
                index=analytics_index,
                query={"term": {"report_type": "taxonomy"}},
                size=3,
            )
            hits = res.get("hits", {}).get("hits", [])
            if not hits:
                report.warn_check(
                    "Analytics Record",
                    f"No records with report_type='taxonomy' in index '{analytics_index}'",
                )
            else:
                h = hits[-1]
                src = h.get("_source", {})
                report.pass_check(
                    "Analytics Record",
                    f"Taxonomy record found (ID: {h.get('_id')}, status: {src.get('status')})",
                    {
                        "report_version": src.get("report_version"),
                        "data_path": src.get("data_path"),
                        "generated_at": src.get("generated_at"),
                    },
                )
        except Exception as e:
            report.fail_check(
                "Analytics Record Query", f"Failed to query analytics index: {e}"
            )


# ---------------------------------------------------------------------------
# CLI & RUNNERS
# ---------------------------------------------------------------------------


def run_ingestion_verification(
    index: str,
    store_type: str,
    run_id: int | None = None,
    expected_dim: int | None = None,
    sample_limit: int = 2,
    check_search: bool = False,
    env: Mapping[str, str] | None = None,
    verbose: bool = False,
) -> VerificationReport:
    """Runs all post-ingestion verification checks."""
    curr_env = os.environ if env is None else env
    report = VerificationReport(title=f"Post-Ingestion Pipeline Verification ({index})")

    # Store verification
    if store_type == "milvus":
        milvus_cfg = milvus_settings_from_env(curr_env)
        if not milvus_cfg:
            report.fail_check(
                "Store Configuration",
                "MILVUS_HOST, MILVUS_PORT, MILVUS_USER, MILVUS_PASSWORD must be set in environment",
            )
        else:
            verify_ingestion_store_milvus(
                report=report,
                settings=milvus_cfg,
                index=index,
                expected_dim=expected_dim,
                sample_limit=sample_limit,
                check_search=check_search,
            )
    else:
        es_cfg = elasticsearch_settings_from_env(curr_env)
        if not es_cfg:
            report.fail_check(
                "Store Configuration",
                "ES_URL and credentials (ES_API_KEY or ES_USER/ES_PASSWORD) must be set in environment",
            )
        else:
            verify_ingestion_store_elasticsearch(
                report=report,
                settings=es_cfg,
                index=index,
                expected_dim=expected_dim,
                sample_limit=sample_limit,
                check_search=check_search,
            )

    # S3 verification (optional / best-effort)
    s3_cfg = s3_settings_from_env(curr_env, role="OUTPUT")
    if s3_cfg:
        verify_ingestion_s3_artifacts(
            report=report, s3_settings=s3_cfg, run_id=run_id
        )
    else:
        report.info(
            "S3 Artifacts",
            "S3_OUTPUT_URL credentials not set; skipping S3 logs verification",
        )

    return report


def run_taxonomy_verification(
    index: str,
    analytics_index: str | None = None,
    version: str | None = None,
    store_type: str = "milvus",
    max_nodes_preview: int = 5,
    env: Mapping[str, str] | None = None,
    verbose: bool = False,
) -> VerificationReport:
    """Runs all post-taxonomy verification checks."""
    curr_env = os.environ if env is None else env
    report = VerificationReport(title=f"Post-Taxonomy Pipeline Verification ({index})")

    # S3 Artifacts Check
    s3_cfg = s3_settings_from_env(curr_env, role="OUTPUT")
    if not s3_cfg:
        report.fail_check(
            "S3 Configuration",
            "S3_OUTPUT_URL, S3_OUTPUT_ACCESS_KEY_ID, and S3_OUTPUT_ACCESS_KEY_SECRET must be set",
        )
    else:
        verify_taxonomy_s3_artifacts(
            report=report,
            s3_settings=s3_cfg,
            index=index,
            version=version,
            max_nodes_preview=max_nodes_preview,
        )

    # Analytics Store Record Check
    if analytics_index:
        verify_taxonomy_store_record(
            report=report,
            store_type=store_type,
            analytics_index=analytics_index,
            env=curr_env,
        )
    else:
        report.info(
            "Analytics Store",
            "No --analytics-index provided; skipping analytics collection record check",
        )

    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scripts/verify_pipeline.py",
        description="Verify post-ingestion and post-taxonomy pipeline runs on Milvus/Elasticsearch and S3.",
    )
    ap.add_argument("--env-file", type=Path, help="path to custom .env file")
    ap.add_argument("--json", dest="json_output", action="store_true", help="print JSON output")
    ap.add_argument("-v", "--verbose", action="store_true", help="print verbose check details")

    subparsers = ap.add_subparsers(dest="command", required=True)

    # Ingestion subcommand
    ing_p = subparsers.add_parser("ingestion", help="verify post-ingestion pipeline outputs")
    ing_p.add_argument("--index", required=True, help="corpus collection or index name")
    ing_p.add_argument(
        "--store",
        choices=("milvus", "elasticsearch"),
        default=None,
        help="vector store type (auto-detected from environment if omitted)",
    )
    ing_p.add_argument("--run-id", type=int, help="Spark ingestion run ID to verify logs/reports for")
    ing_p.add_argument("--dimension", type=int, help="expected embedding vector dimension")
    ing_p.add_argument("--sample-limit", type=int, default=2, help="number of sample records to inspect")
    ing_p.add_argument("--check-search", action="store_true", help="execute a test search query")

    # Taxonomy subcommand
    tax_p = subparsers.add_parser("taxonomy", help="verify post-taxonomy pipeline outputs")
    tax_p.add_argument("--index", required=True, help="corpus collection or index name")
    tax_p.add_argument("--analytics-index", help="analytics collection or index name")
    tax_p.add_argument("--version", help="specific taxonomy report version (YYYYMMDD_HHMMSS)")
    tax_p.add_argument(
        "--store",
        choices=("milvus", "elasticsearch"),
        default=None,
        help="store type for analytics index (auto-detected from environment if omitted)",
    )
    tax_p.add_argument("--max-nodes", type=int, default=5, help="max branch nodes to preview")

    # All subcommand
    all_p = subparsers.add_parser("all", help="verify both ingestion and taxonomy pipeline outputs")
    all_p.add_argument("--index", required=True, help="corpus collection or index name")
    all_p.add_argument("--analytics-index", help="analytics collection or index name")
    all_p.add_argument("--run-id", type=int, help="Spark ingestion run ID")
    all_p.add_argument("--version", help="specific taxonomy report version")
    all_p.add_argument(
        "--store",
        choices=("milvus", "elasticsearch"),
        default=None,
        help="store type (auto-detected from environment if omitted)",
    )
    all_p.add_argument("--dimension", type=int, help="expected embedding vector dimension")
    all_p.add_argument("--check-search", action="store_true", help="execute a test search query")

    return ap


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    load_env_file(args.env_file)
    curr_env = os.environ if env is None else env
    store_type = detect_store(curr_env, args.store)

    reports: list[VerificationReport] = []

    if args.command in ("ingestion", "all"):
        dim = getattr(args, "dimension", None)
        run_id = getattr(args, "run_id", None)
        sample_limit = getattr(args, "sample_limit", 2)
        check_search = getattr(args, "check_search", False)
        reports.append(
            run_ingestion_verification(
                index=args.index,
                store_type=store_type,
                run_id=run_id,
                expected_dim=dim,
                sample_limit=sample_limit,
                check_search=check_search,
                env=curr_env,
                verbose=args.verbose,
            )
        )

    if args.command in ("taxonomy", "all"):
        analytics_index = getattr(args, "analytics_index", None)
        version = getattr(args, "version", None)
        max_nodes = getattr(args, "max_nodes", 5)
        reports.append(
            run_taxonomy_verification(
                index=args.index,
                analytics_index=analytics_index,
                version=version,
                store_type=store_type,
                max_nodes_preview=max_nodes,
                env=curr_env,
                verbose=args.verbose,
            )
        )

    if args.json_output:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for r in reports:
            r.print_summary(verbose=args.verbose)

    has_failures = any(r.has_failures for r in reports)
    return 1 if has_failures else 0


if __name__ == "__main__":
    sys.exit(main())
