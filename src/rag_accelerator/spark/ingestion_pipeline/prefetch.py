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

"""Background fetching of source documents so downloads overlap with conversion.

prefetch() runs fetch(item) on reader threads and yields the results in item order. At most max_docs documents are
downloaded or waiting beyond the one the caller is processing, and their sizes add up to at most max_bytes (a single
larger document is still fetched, alone). max_docs=0 turns prefetching off: every document is fetched inline.

Items are tuples (key, size, etag); size and etag may be None, and etag may be left out. fetch returns an opaque
value (see s3_fetcher) and release(value) frees it, for example by deleting a temp file.
"""

import hashlib
import io
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

MB = 2**20
POLL_S = 0.1


class Fetched(NamedTuple):
    key: str
    size: int | None
    etag: str | None
    value: Any
    download_s: float
    wait_s: float
    error: str | None


class Payload(NamedTuple):
    data: bytes | None
    path: str | None
    size: int


Item = tuple
Fetch = Callable[[Item], Any]
Release = Callable[[Any], None]


def item_etag(item: Item) -> str | None:
    return item[2] if len(item) > 2 else None


def fetch_inline(items: list[Item], fetch: Fetch) -> Iterator[Fetched]:
    for item in items:
        t = time.time()
        try:
            value, error = fetch(item), None
        except Exception as e:
            value, error = None, f"{type(e).__name__}: {e}"[:500]
        dt = time.time() - t
        yield Fetched(item[0], item[1], item_etag(item), value, dt, dt, error)


def prefetch(
    items: Iterable[Item],
    fetch: Fetch,
    *,
    readers: int = 4,
    max_docs: int = 4,
    max_bytes: int = 512 * MB,
    release: Release | None = None,
) -> Iterator[Fetched]:
    """Yield one Fetched per item, in order.

    download_s is the time spent in fetch(); wait_s is how long the caller blocked for this item. A fetch error
    becomes Fetched.error (value None) instead of an exception.
    """
    items = list(items)
    n = len(items)
    if not n:
        return
    if max_docs <= 0:
        yield from fetch_inline(items, fetch)
        return
    cv = threading.Condition()
    ready: dict[int, tuple[Any, float, str | None]] = {}
    st = {"next": 0, "consumed": 0, "reserved": 0, "stop": False}

    def size_of(item: Item) -> int:
        return item[1] or 0

    def can_start() -> bool:
        nxt = items[st["next"]]
        in_window = st["next"] - st["consumed"] < max_docs
        fits = st["reserved"] == 0 or st["reserved"] + size_of(nxt) <= max_bytes
        return in_window and fits

    def worker() -> None:
        while True:
            with cv:
                while not st["stop"] and st["next"] < n and not can_start():
                    cv.wait(POLL_S)
                if st["stop"] or st["next"] >= n:
                    return
                i = st["next"]
                st["next"] += 1
                st["reserved"] += size_of(items[i])
            t = time.time()
            try:
                value, error = fetch(items[i]), None
            except Exception as e:
                value, error = None, f"{type(e).__name__}: {e}"[:500]
            dt = time.time() - t
            with cv:
                if st["stop"]:
                    if value is not None and release:
                        release(value)
                    return
                ready[i] = (value, dt, error)
                cv.notify_all()

    threads = [
        threading.Thread(target=worker, name=f"prefetch-{i}", daemon=True)
        for i in range(max(1, min(readers, n)))
    ]
    for th in threads:
        th.start()
    try:
        for i in range(n):
            t = time.time()
            with cv:
                while i not in ready:
                    if not any(th.is_alive() for th in threads):
                        raise RuntimeError(
                            "prefetch: reader threads ended before every document was fetched"
                        )
                    cv.wait(POLL_S)
                value, dt, error = ready.pop(i)
                st["consumed"] = i + 1
                st["reserved"] -= size_of(items[i])
                cv.notify_all()
            yield Fetched(
                items[i][0],
                items[i][1],
                item_etag(items[i]),
                value,
                dt,
                time.time() - t,
                error,
            )
    finally:
        with cv:
            st["stop"] = True
            cv.notify_all()
        for th in threads:
            th.join(timeout=5)
        with cv:
            leftovers = [v for v, _, _ in ready.values() if v is not None]
            ready.clear()
        if release:
            for v in leftovers:
                release(v)


class ThreadLocalClient:
    """One client per thread, created on first use by calling factory()."""

    def __init__(self, factory: Callable[[], Any]):
        self._factory = factory
        self._local = threading.local()

    def get(self) -> Any:
        client = getattr(self._local, "client", None)
        if client is None:
            client = self._local.client = self._factory()
        return client


def local_path(key: str, tmpdir: str = "/tmp") -> str:
    """Hashed temp path that keeps the extension (Docling picks its backend from it)."""
    return os.path.join(
        tmpdir,
        hashlib.sha1(key.encode()).hexdigest()[:16] + os.path.splitext(key)[1],
    )


def remove_path(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def remove_payload(payload: Payload | None) -> None:
    """Delete the temp file of a spilled Payload; in-memory payloads need nothing."""
    if payload is not None and payload.path:
        remove_path(payload.path)


def s3_fetcher(
    get_client: Callable[[], Any],
    bucket: str,
    *,
    mem_threshold: int,
    tmpdir: str = "/tmp",
    transfer_config: Any = None,
) -> Fetch:
    """fetch(item) for prefetch().

    Documents up to mem_threshold bytes are returned as bytes, larger ones (or all of them when
    mem_threshold <= 0) are downloaded to a temp file. Returns a Payload.
    """

    def fetch(item: Item) -> Payload:
        key, size = item[0], item[1]
        cos = get_client()
        if size is None:
            size = cos.head_object(Bucket=bucket, Key=key)["ContentLength"]
        if size <= mem_threshold:
            buf = io.BytesIO()
            cos.download_fileobj(bucket, key, buf, Config=transfer_config)
            data = buf.getvalue()
            return Payload(data, None, len(data))
        path = local_path(key, tmpdir)
        try:
            cos.download_file(bucket, key, path, Config=transfer_config)
        except BaseException:
            remove_payload(Payload(None, path, 0))
            raise
        return Payload(None, path, os.path.getsize(path))

    return fetch


def docling_input(
    payload: Payload,
    key: str,
    stream_cls: Callable[..., Any] | None = None,
    tmpdir: str = "/tmp",
) -> tuple[Any, str | None]:
    """(source for DocumentConverter.convert, temp path to delete afterwards or None).

    A spilled payload is passed as its path. An in-memory one becomes
    stream_cls(name=<basename>, stream=BytesIO) (Docling's DocumentStream); without stream_cls it is written to a
    temp file.
    """
    if payload.path:
        return payload.path, None
    if payload.data is None:
        raise ValueError("payload has neither data nor path")
    if stream_cls is not None:
        return stream_cls(
            name=os.path.basename(key), stream=io.BytesIO(payload.data)
        ), None
    path = local_path(key, tmpdir)
    with open(path, "wb") as f:
        f.write(payload.data)
    return path, path
