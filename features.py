"""Build time splits in parallel across markets. Persist reusable training matrices."""

import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import i2i
import numpy as np

from dataset import DAY, Index

K = 100
NAMES = i2i.features


def batches(index, day, threads, k=K, graph=False, buyers=None, boost=False):
    cats = {c: i for i, c in enumerate(sorted({m[0] for m in index.markets}))}
    order = list(range(len(index.markets)))
    if day == 0:
        order = [j for j in order if len(index.get("req", j))]

    # Keep at most one pending market per worker, including results waiting to be scored.
    def generate(j):
        return i2i.generate(
            index.get("hist", j),
            index.get("cat", j),
            index.get("req", j),
            round(-day * DAY),
            cats[index.markets[j][0]],
            k, graph, buyers, boost,
        )

    with ThreadPoolExecutor(threads) as pool:
        queue = deque()
        for j in order:
            queue.append(pool.submit(generate, j))
            if len(queue) >= threads:
                yield queue.popleft().result()
        for future in queue:
            yield future.result()


def fold(index, work, day, threads, k=K):
    if day < 1:
        raise ValueError("Training days start at 1")
    start = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    base = work / (f"day_{day}" if k == K else f"day_{day}_k{k}")
    signature = hashlib.sha256(
        Path(i2i.__file__).with_name("engine.cpp").read_bytes()
        + Path(__file__).read_bytes()
        + index.meta["signature"].encode()
        + str(k).encode()
    ).hexdigest()
    meta = base.with_suffix(".json")
    if not meta.exists() or json.loads(meta.read_text())["signature"] != signature:
        meta.unlink(missing_ok=True)
        nq = nhit = nrel = 0
        print(f"Building day -{day}", flush=True)
        with (
            base.with_suffix(".x").open("wb") as xfile,
            base.with_suffix(".y").open("wb") as yfile,
            base.with_suffix(".groups").open("wb") as mfile,
        ):
            for x, _, y, m in batches(index, day, threads, k):
                if not len(m):
                    continue
                x.tofile(xfile)
                y.tofile(yfile)
                m.tofile(mfile)
                nq += len(m)
                nhit += int(y.sum())
                nrel += int(m[:, 1].sum())
        if not nq:
            raise ValueError("No eligible labels in this time window")
        print(
            f"Day -{day}: {nq:,} queries, {nhit:,}/{nrel:,} contacts retrieved "
            f"({time.monotonic() - start:.1f}s)",
            flush=True,
        )
        meta.write_text(json.dumps({"signature": signature, "queries": nq}))
    x = np.memmap(base.with_suffix(".x"), mode="r", dtype="f4").reshape(-1, len(NAMES))
    y = np.memmap(base.with_suffix(".y"), mode="r", dtype="u1")
    m = np.fromfile(base.with_suffix(".groups"), dtype="i4").reshape(-1, 3)
    if not len(x) == len(y) == m[:, 2].sum():
        raise ValueError(f"Incomplete cache: remove {meta} and retry")
    return x, y, m


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    idx = Index(args.data, args.work / "cache")
    for age in range(1, args.days + 1):
        fold(idx, args.work, age, args.threads)
