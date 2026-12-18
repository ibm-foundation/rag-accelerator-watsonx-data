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

"""Report assembled by the driver from the per-partition summaries."""

from collections.abc import Iterable
from typing import Any

from .run_state import PARTITION_FLAG, SUM_FIELDS, merge_summaries


def split_results(
    results: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(document results, partition summaries) from a mixed list."""
    results = list(results)
    return (
        [r for r in results if not r.get(PARTITION_FLAG)],
        [r for r in results if r.get(PARTITION_FLAG)],
    )


def rates(total_bytes: float, total_pages: float, wall_s: float) -> tuple[float, float]:
    """(MB/s, pages/s) from totals; MB = 1e6 bytes."""
    if not wall_s:
        return 0, 0
    return round(total_bytes / 1e6 / wall_s, 3), round(total_pages / wall_s, 3)


def peak_overlap(intervals: Iterable[tuple[float, float]]) -> int:
    """Largest number of (start, end) intervals open at the same time; an end at the instant of a start closes first."""
    events = sorted(
        event for start, end in intervals for event in ((start, 1), (end, -1))
    )
    open_now = peak = 0
    for _, step in events:
        open_now += step
        peak = max(peak, open_now)
    return peak


def concurrency(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Converter concurrency per host from document records with convert_start_ts and convert_end_ts.

    average = summed conversion time / the host's conversion span (first start to last end), so time a partition
    spends outside conversion does not dilute it; peak = most conversions open at once. Records without both
    timestamps are ignored, and so are hosts whose span is zero. task_cpus and executor_cores list the distinct
    values the records of the host carry.
    """
    by_host: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        start, end = r.get("convert_start_ts"), r.get("convert_end_ts")
        if start is None or end is None or end < start:
            continue
        by_host.setdefault(r.get("host") or "?", []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for host, docs in sorted(by_host.items()):
        intervals = [(d["convert_start_ts"], d["convert_end_ts"]) for d in docs]
        span = max(e for _, e in intervals) - min(s for s, _ in intervals)
        if span <= 0:
            continue
        out[host] = {
            "docs": len(docs),
            "span_s": round(span, 1),
            "average": round(sum(e - s for s, e in intervals) / span, 2),
            "peak": peak_overlap(intervals),
            "task_cpus": sorted({d["task_cpus"] for d in docs if d.get("task_cpus")}),
            "executor_cores": sorted(
                {d["executor_cores"] for d in docs if d.get("executor_cores")}
            ),
        }
    return out


def partition_skew(summaries: Iterable[dict[str, Any]]) -> float | None:
    """max / mean partition wall time; 1.0 is perfectly balanced, None when there is nothing to compare."""
    walls = [s["wall_s"] for s in summaries if s.get("wall_s")]
    if not walls:
        return None
    return round(max(walls) / (sum(walls) / len(walls)), 2)


def build_report(
    documents: int,
    skipped: int,
    wall_s: float,
    raw: Iterable[dict[str, Any]],
    records_prefix: str,
) -> dict[str, Any]:
    """Report dict with totals from the partition summaries and records_prefix, where per-document records live."""
    _, summaries = split_results(raw)
    total = merge_summaries(summaries)
    mb_per_s, pages_per_s = rates(total["bytes"], total["pages"], wall_s)
    return {
        "embed_providers": sorted(
            {s["embed_providers"] for s in summaries if s.get("embed_providers")}
        ),
        "documents": documents,
        "skipped": skipped,
        "ok": total["ok"],
        "failed": total["failed"],
        "chunks": total["chunks"],
        "wall_s": wall_s,
        "partitions": len(summaries),
        "docs_per_min": round(total["ok"] * 60 / wall_s, 2) if wall_s else 0,
        "partition_skew": partition_skew(summaries),
        "mb_per_s": mb_per_s,
        "pages_per_s": pages_per_s,
        **{f"sum_{f}_s": total[f"sum_{f}_s"] for f in SUM_FIELDS},
        "partition_summaries": summaries,
        "errors": total["errors"],
        "record_errors": total["record_errors"],
        "document_errors": total["document_errors"],
        "records_prefix": records_prefix,
    }
