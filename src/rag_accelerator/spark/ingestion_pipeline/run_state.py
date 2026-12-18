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

"""Scale-safe run bookkeeping.

Executor side
    BatchedRecorder   buffers one record per document and writes them as JSON lines objects
                      <prefix>/batch-p<part>-a<attempt>-s<seq>-n<docs>.jsonl, instead of one S3 object per document.
    Accumulator       keeps only counters and sums per partition; the partition yields one small summary record,
                      so the driver never collects one dict per document.
Driver side
    merge_summaries   totals over the partition summaries.
    load_manifest     reads the batches of earlier runs into {source key: (etag, size, ts)} for skip-existing.
    unchanged         splits listed objects into (to process, number skipped) using that manifest.

The module does not import boto3: callers pass put / list / get functions.
"""

import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

PARTITION_FLAG = "partition_summary"
SUM_FIELDS = ("download", "wait", "convert", "chunk", "embed", "write", "insert")
COUNT_FIELDS = (
    "docs",
    "ok",
    "failed",
    "skipped",
    "bytes",
    "pages",
    "chunks",
    "record_errors",
    "document_errors",
    "init_failures",
)

Put = Callable[[str, bytes], None]


class BatchedRecorder:
    """Write per-document result records in batches.

    A batch goes out when it holds flush_docs records or when flush_s seconds passed since the last write (checked
    on add), and on close(). Writes are best effort: a failed write is counted in .errors and never stops the run
    (a lost record only means the document is processed again on the next skip-existing run).
    """

    def __init__(
        self,
        put: Put,
        prefix: str,
        part: int,
        *,
        attempt: int = 0,
        flush_docs: int = 25,
        flush_s: float = 60.0,
        context: dict[str, Any] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.put = put
        self.prefix = prefix.rstrip("/")
        self.part = part
        self.attempt = attempt
        self.flush_docs = max(1, flush_docs)
        self.flush_s = flush_s
        self.context = context or {}
        self.clock = clock
        self.buf: list[dict[str, Any]] = []
        self.seq = 0
        self.errors = 0
        self.written = 0
        self.last_flush = clock()

    def add(self, res: dict[str, Any]) -> None:
        self.buf.append({**self.context, **res, "ts": int(self.clock())})
        if (
            len(self.buf) >= self.flush_docs
            or self.clock() - self.last_flush >= self.flush_s
        ):
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        key = (
            f"{self.prefix}/batch-p{self.part:05d}-a{self.attempt:02d}"
            f"-s{self.seq:04d}-n{len(self.buf):05d}.jsonl"
        )
        body = ("\n".join(json.dumps(r, default=str) for r in self.buf) + "\n").encode(
            "utf-8"
        )
        try:
            self.put(key, body)
            self.written += len(self.buf)
        except Exception:
            self.errors += len(self.buf)
        self.seq += 1
        self.buf = []
        self.last_flush = self.clock()

    def close(self) -> None:
        self.flush()


class Accumulator:
    """Counters and sums over the documents of one partition."""

    def __init__(self, max_errors: int = 5):
        self.n = dict.fromkeys(COUNT_FIELDS, 0)
        self.sums = dict.fromkeys(SUM_FIELDS, 0.0)
        self.errors: list[dict[str, Any]] = []
        self.max_errors = max_errors
        self.host: str | None = None
        self.providers: str | None = None

    def add(self, res: dict[str, Any]) -> None:
        if res.get("source") == "init_failed":
            self.n["init_failures"] += 1
            if len(self.errors) < self.max_errors:
                self.errors.append(
                    {"source": "init_failed", "error": (res.get("error") or "")[:300]}
                )
            return
        status = res.get("status")
        self.n["docs"] += 1
        self.n[
            "ok" if status == "ok" else "failed" if status == "failed" else "skipped"
        ] += 1
        self.host = self.host or res.get("host")
        self.providers = self.providers or res.get("embed_providers")
        for f in SUM_FIELDS:
            self.sums[f] += res.get(f"{f}_s") or 0
        if status == "ok":
            for f in ("bytes", "pages", "chunks"):
                self.n[f] += res.get(f) or 0
        if status == "failed" and len(self.errors) < self.max_errors:
            self.errors.append({"source": res.get("source"), "error": res.get("error")})

    def summary(self, part: int, wall_s: float) -> dict[str, Any]:
        return {
            PARTITION_FLAG: True,
            "part": part,
            "host": self.host,
            "embed_providers": self.providers,
            "wall_s": round(wall_s, 1),
            **self.n,
            **{f"sum_{f}_s": round(v, 1) for f, v in self.sums.items()},
            "errors": self.errors,
        }


def merge_summaries(
    summaries: Iterable[dict[str, Any]], max_errors: int = 20
) -> dict[str, Any]:
    """Totals over partition summaries: counters and sum_*_s fields added up, plus a sample of errors."""
    total: dict[str, Any] = dict.fromkeys(COUNT_FIELDS, 0)
    total.update({f"sum_{f}_s": 0.0 for f in SUM_FIELDS})
    errors: list[dict[str, Any]] = []
    for s in summaries:
        for k in total:
            total[k] += s.get(k) or 0
        errors += s.get("errors") or []
    return {
        **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in total.items()},
        "errors": errors[:max_errors],
    }


def load_manifest(
    list_keys: Callable[[str], list[str]],
    get_body: Callable[[str], bytes],
    prefix: str,
    target: str,
    workers: int = 16,
) -> dict[str, tuple[str, int | None, int]]:
    """{source key: (etag, size, ts)} of documents that finished ok for this target in earlier runs.

    list_keys(prefix) -> object keys; get_body(key) -> bytes. The newest record of a key wins.
    """
    keys = [k for k in list_keys(prefix) if k.endswith(".jsonl")]

    def read(k: str) -> list[dict[str, Any]]:
        out = []
        for line in get_body(k).decode("utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    manifest: dict[str, tuple[str, int | None, int]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for records in pool.map(read, keys):
            for r in records:
                if r.get("status") != "ok" or r.get("target") != target:
                    continue
                if not r.get("source") or not r.get("etag"):
                    continue
                old = manifest.get(r["source"])
                if old is None or (r.get("ts") or 0) >= old[2]:
                    manifest[r["source"]] = (r["etag"], r.get("size"), r.get("ts") or 0)
    return manifest


def unchanged(
    items: Iterable[tuple],
    manifest: dict[str, tuple[str, int | None, int]],
) -> tuple[list[tuple], int]:
    """(items still to process, number skipped).

    An item is skipped when the manifest has its key with the same etag and size; items listed without an etag are
    always processed.
    """
    todo: list[tuple] = []
    skipped = 0
    for it in items:
        key, size, etag = it[0], it[1], (it[2] if len(it) > 2 else None)
        hit = manifest.get(key)
        if hit and etag and hit[0] == etag and hit[1] == size:
            skipped += 1
        else:
            todo.append(it)
    return todo, skipped
