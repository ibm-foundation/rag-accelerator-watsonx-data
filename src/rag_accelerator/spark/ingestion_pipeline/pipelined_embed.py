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

"""Pipelined embedding inside one Spark partition.

Three stages joined by bounded queues, so document loading, embedding and Milvus writes overlap:

    reader threads --chunk queue--> embed thread --write queue--> writer thread
    (load_doc)                      (embed_fn)                    (write_fn)

The module knows nothing about S3, Docling, fastembed or Milvus: they are passed in as functions.

    docs             iterable of documents; readers pull from it one at a time (a prefetch generator is fine)
    key_of(doc)      -> str, the key reported in the result of the document
    load_doc(doc)    -> (chunks: list[str], meta: dict, info: dict)
    embed_fn(texts)  -> list of vectors, same order as texts
    write_fn(pairs)  -> None; pairs is a list of (Item, vector); raises on failure

info goes into the result of the document: the values of the *_s fields in TIME_FIELDS are added up, any other
value is stored as is (so the *_ts timestamps such as convert_start_ts are never summed).

run_pipelined() yields one result dict per document in completion order. embed_s and write_s of a document are
its share of each batch's time (by chunk count). The other *_s fields are reader busy time summed over reader
threads, so they can exceed the wall time.
"""

import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

POLL_S = 0.1
TIME_FIELDS = (
    "download_s",
    "wait_s",
    "convert_s",
    "chunk_s",
    "embed_s",
    "write_s",
    "insert_s",
)


class Item(NamedTuple):
    key: str
    idx: int
    text: str
    meta: dict[str, Any]


LoadDoc = Callable[[Any], tuple[list[str], dict[str, Any], dict[str, Any]]]
EmbedFn = Callable[[list[str]], list[Any]]
WriteFn = Callable[[list[tuple[Item, Any]]], None]


def put_until_stopped(q: queue.Queue, obj: Any, stop: threading.Event) -> bool:
    """Blocking put that gives up (returns False) when the pipeline is stopping."""
    while not stop.is_set():
        try:
            q.put(obj, timeout=POLL_S)
            return True
        except queue.Full:
            pass
    return False


def new_result(key: str) -> dict[str, Any]:
    return {
        "source": key,
        "status": "ok",
        "chunks": 0,
        "bytes": 0,
        "pages": 0,
        **dict.fromkeys(TIME_FIELDS, 0),
        "error": None,
    }


def run_pipelined(
    docs: Iterable[Any],
    total: int,
    load_doc: LoadDoc,
    embed_fn: EmbedFn,
    write_fn: WriteFn,
    *,
    key_of: Callable[[Any], str] = str,
    embed_batch: int = 1000,
    write_batch: int = 100,
    readers: int = 4,
    queue_size: int | None = None,
    flush_wait: float = 0.3,
    sort_by_length: bool = True,
    prefix: str = "",
) -> Iterator[dict[str, Any]]:
    """Yield one result dict per document, total in all.

    Raises if a pipeline thread dies from an unexpected error.
    """
    if total <= 0:
        return
    chunk_q: queue.Queue = queue.Queue(maxsize=queue_size or embed_batch * 2)
    write_q: queue.Queue = queue.Queue(maxsize=2)
    done_q: queue.Queue = queue.Queue()
    stop = threading.Event()
    fatal: list[BaseException] = []
    lock = threading.Lock()
    pull_lock = threading.Lock()
    state: dict[str, dict[str, Any]] = {}
    doc_iter = iter(docs)
    readers_left = [max(1, readers)]

    def close(key: str, error: str | None = None) -> None:
        st = state[key]
        if st["closed"]:
            return
        res = st["res"]
        if error is not None:
            res["status"], res["error"] = "failed", error[:500]
        res["insert_s"] = res["write_s"]
        for f in TIME_FIELDS:
            res[f] = round(res[f], 3)
        st["closed"] = True
        done_q.put(res)

    def fail_items(items: list[Item], error: str) -> None:
        with lock:
            for key in {it.key for it in items}:
                close(key, error)

    def guard(fn: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                fn()
            except BaseException as e:
                fatal.append(e)
                stop.set()

        return run

    def reader() -> None:
        while not stop.is_set():
            with pull_lock:
                doc = next(doc_iter, None)
            if doc is None:
                break
            key = key_of(doc)
            with lock:
                state[key] = {
                    "expected": 0,
                    "written": 0,
                    "res": new_result(key),
                    "closed": False,
                }
            try:
                chunks, meta, info = load_doc(doc)
            except Exception as e:
                with lock:
                    close(key, f"{type(e).__name__}: {e}")
                continue
            with lock:
                res = state[key]["res"]
                res["chunks"] = len(chunks)
                for name, value in info.items():
                    res[name] = res[name] + value if name in TIME_FIELDS else value
                state[key]["expected"] = len(chunks)
                if not chunks:
                    close(key)
                    continue
            for i, c in enumerate(chunks):
                if not put_until_stopped(chunk_q, Item(key, i, c, meta), stop):
                    return
        with lock:
            readers_left[0] -= 1

    def embedder() -> None:
        while not stop.is_set():
            batch: list[Item] = []
            try:
                batch.append(chunk_q.get(timeout=POLL_S))
            except queue.Empty:
                if readers_left[0] == 0 and chunk_q.empty():
                    break
                continue
            while len(batch) < embed_batch:
                try:
                    batch.append(chunk_q.get(timeout=flush_wait))
                except queue.Empty:
                    break
            if sort_by_length:
                batch.sort(key=lambda it: len(it.text))
            t = time.time()
            try:
                vecs = embed_fn([prefix + it.text for it in batch])
                if len(vecs) != len(batch):
                    raise RuntimeError(
                        f"embed returned {len(vecs)} vectors for {len(batch)} texts"
                    )
            except Exception as e:
                fail_items(batch, f"embed: {type(e).__name__}: {e}")
                continue
            dt = time.time() - t
            with lock:
                for it in batch:
                    if not state[it.key]["closed"]:
                        state[it.key]["res"]["embed_s"] += dt / len(batch)
            if not put_until_stopped(write_q, (batch, vecs), stop):
                return
        put_until_stopped(write_q, None, stop)

    def writer() -> None:
        while not stop.is_set():
            try:
                job = write_q.get(timeout=POLL_S)
            except queue.Empty:
                continue
            if job is None:
                break
            items, vecs = job
            for i in range(0, len(items), write_batch):
                part_items = items[i : i + write_batch]
                part_vecs = vecs[i : i + write_batch]
                t = time.time()
                try:
                    write_fn(list(zip(part_items, part_vecs)))
                except Exception as e:
                    fail_items(part_items, f"write: {type(e).__name__}: {e}")
                    continue
                dt = time.time() - t
                with lock:
                    for it in part_items:
                        st = state[it.key]
                        if st["closed"]:
                            continue
                        st["res"]["write_s"] += dt / len(part_items)
                        st["written"] += 1
                        if st["written"] == st["expected"]:
                            close(it.key)

    threads = [
        threading.Thread(target=guard(reader), name=f"reader-{i}", daemon=True)
        for i in range(max(1, readers))
    ]
    threads += [
        threading.Thread(target=guard(embedder), name="embedder", daemon=True),
        threading.Thread(target=guard(writer), name="writer", daemon=True),
    ]
    for th in threads:
        th.start()
    try:
        for _ in range(total):
            while True:
                try:
                    yield done_q.get(timeout=POLL_S)
                    break
                except queue.Empty:
                    if fatal:
                        raise fatal[0]
                    if not any(th.is_alive() for th in threads) and done_q.empty():
                        raise RuntimeError(
                            "pipelined embed: threads ended before every document finished"
                        )
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=5)
        close_docs = getattr(doc_iter, "close", None)
        if close_docs:
            try:
                close_docs()
            except ValueError:
                pass
