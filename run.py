"""One command for the Avito i2i pipeline. All paths are relative to the working directory."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from check import contains, encode, forbidden, validate
from dataset import Index, requests
from features import batches
from rank import check_device, load_models, packed, predict, train


def score_batch(models, x, ids, m, users, blocked, threads):
    # The item's region may have changed, so enforce the exclusion across all markets.
    sizes = m[:, 2]
    if len(x) == 0:
        return [""] * len(m)
    keys = encode(np.repeat(users[m[:, 0]], sizes), ids.ravel())
    scores = np.mean(predict(models, x, threads), axis=0)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite model score")
    scores[contains(blocked, keys)] = -np.inf
    mat = packed(scores, sizes, -np.inf)
    items = packed(ids, sizes, 0)
    best = np.argsort(-mat, axis=1, kind="stable")[:, :10]
    top = np.take_along_axis(items, best, axis=1)
    finite = np.isfinite(np.take_along_axis(mat, best, axis=1))
    return [" ".join(map(str, row[ok].tolist())) for row, ok in zip(top, finite)]


def save_csv(path, request_ids, strings):
    if len(request_ids) != len(strings) or any(s is None for s in strings):
        raise ValueError("Missing predictions")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows(zip(request_ids, strings))
    tmp.replace(path)


def infer(
    source,
    models,
    small,
    extra,
    blocked,
    out,
    threads,
    main_only=False,
    scorer=score_batch,
    fixed=None,
):
    start = time.monotonic()
    users = extra["user_id"].to_numpy()
    result = [None] * len(users)
    done = 0
    pending = []
    total = len(small) if main_only else len(extra)

    def flush():
        nonlocal done
        if not pending:
            return
        x, ids, m = (np.concatenate(arrays) for arrays in zip(*pending))
        pending.clear()
        values = scorer(models, x, ids, m, users, blocked, threads)
        for pos, value in zip(m[:, 0], values):
            if result[pos] is not None:
                raise ValueError("Duplicate prediction")
            result[pos] = value
        done += len(m)
        print(
            f"Scored {done:,}/{total:,} requests in {time.monotonic() - start:.1f}s",
            flush=True,
        )

    for x, ids, _, m in source:
        if not len(m):
            continue
        pending.append((x, ids, m))
        if sum(len(chunk[0]) for chunk in pending) >= 250_000:
            flush()
    flush()
    if done != total:
        raise ValueError(f"Expected {total} requests, got {done}")
    # Keep the verified Stepik rows byte-identical if full-batch AMP changes a tie.
    if fixed is not None:
        result = [
            fixed.get(key, value) for key, value in zip(extra["request_id"], result)
        ]
    by_id = dict(zip(extra["request_id"], result))
    save_csv(
        out / "answer.csv", small["request_id"], [by_id[k] for k in small["request_id"]]
    )
    if not main_only:
        save_csv(out / "answer_extra.csv", extra["request_id"], result)


class StepikSubset:
    """Filter requests only. Never restrict the peer graph or the item catalog."""

    def __init__(self, index, small, extra):
        self.index = index
        self.markets = index.markets
        self.keep = np.isin(
            extra["request_id"].to_numpy().astype(str),
            small["request_id"].to_numpy().astype(str),
        )

    def get(self, key, market):
        arr = self.index.get(key, market)
        return arr[self.keep[arr[:, 0]]] if key == "req" else arr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--days", type=int, default=6, choices=range(2, 22), metavar="2..21")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also compare Logloss and an equal-weight ensemble on validation",
    )
    p.add_argument(
        "--main-only", action="store_true", help="Only produce the Stepik file"
    )
    p.add_argument(
        "--stage", choices=["all", "index", "train", "predict", "check"], default="all"
    )
    args = p.parse_args()
    if args.threads < 1 or args.iterations < 1:
        p.error("threads and iterations must be positive")
    start = time.monotonic()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.stage in ["train", "all"]:
        check_device(args.device)
    if args.stage != "check":
        idx = Index(args.data, args.work / "cache")
        if args.stage == "index":
            return
        if args.stage == "predict":
            models = load_models(idx, out)
        else:
            models = train(
                idx,
                args.work,
                out,
                args.days,
                args.device,
                args.threads,
                args.iterations,
                not args.compare,
            )
        if args.stage == "train":
            return
        small, extra = requests(args.data)
        source = StepikSubset(idx, small, extra) if args.main_only else idx
        blocked = forbidden(args.data)
        infer(
            batches(source, 0, args.threads),
            models,
            small,
            extra,
            blocked,
            out,
            args.threads,
            args.main_only,
        )
    report = validate(args.data, out, args.main_only)
    name = "check_main.json" if args.main_only else "check.json"
    (out / name).write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified in {time.monotonic() - start:.1f}s (total): {report}", flush=True)


if __name__ == "__main__":
    main()
