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

"""Shared analytics reporting: standard metadata envelope, S3 document packaging and DB index records for all analytics jobs."""

import uuid
from datetime import datetime
from typing import Any

TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def iso_timestamp(generated_at: datetime) -> str:
    """Format timestamp as yyyy-mm-ddThh:mm:ss.nnnnnn+00:00."""
    return generated_at.isoformat(timespec="microseconds")


def report_version_timestamp(generated_at: datetime) -> str:
    """Format timestamp for report version string and filename: YYYYMMDD_HHMMSS."""
    return generated_at.strftime(TIMESTAMP_FORMAT)


def build_report_metadata(
    index_name: str,
    report_type: str,
    report_version: str,
    generated_at: datetime,
) -> dict[str, Any]:
    """Standard metadata envelope for any analytics S3 report."""
    return {
        "index_name": index_name,
        "report_type": report_type,
        "report_version": report_version,
        "generated_at": iso_timestamp(generated_at),
    }


def build_report_document(
    metadata: dict[str, Any],
    data: dict[str, Any],
) -> dict[str, Any]:
    """Standard S3 report document consisting of metadata and data envelopes."""
    return {
        "metadata": metadata,
        "data": data,
    }


def build_index_record(
    report_type: str,
    data_path: str,
    report_version: str,
    generated_at: datetime,
    status: str = "success",
    description: str = "",
) -> dict[str, Any]:
    """Standard row saved in the analytics collection or index; data_path points to S3."""
    return {
        "id": str(uuid.uuid4()),
        "report_type": report_type,
        "report_version": report_version,
        "generated_at": iso_timestamp(generated_at),
        "status": status,
        "description": description,
        "data_path": data_path,
    }
