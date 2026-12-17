"""Train chronological ensembles. Only verified, complete predictions become current."""

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from check import forbidden, read_answer, validate
from dataset import Index, requests
from features import NAMES, batches
from neural_model import NeuralRanker, normalization
from neural_run import (
    Groups,
    device_for,
    report_metrics,
    retrieval_metrics,
    score_matrix,
    scorer_for,
    train_epoch,
)
from rank import packed
from run import StepikSubset, infer
from session_model import Blend, SessionRanker

TOP = 280
ARCH = {"mlp": NeuralRanker, "session": SessionRanker}
START = time.monotonic()


class BudgetReached(Exception):
    pass


def guard(args, reserve=0):
    if time.monotonic() + reserve >= args.deadline:
        raise BudgetReached


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def restrict(data, width, positive_only):
    """Keep whole queries on validation. Omit constant-label lists only on train."""
    x, y, m = data
    sizes = m[:, 2].clip(max=width)
    start = np.r_[0, m[:, 2].cumsum()[:-1]].astype(np.int64)
    if positive_only:
        sums = np.r_[0, y.cumsum(dtype=np.int32)]
        n = sums[start + sizes] - sums[start]
        keep = (n > 0) & (n < sizes)
    else:
        keep = np.ones(len(m), dtype=bool)
    meta = m[keep].copy()
    meta[:, 2] = sizes[keep]
    valid = np.arange(width) < meta[:, 2, None]
    rows = (start[keep, None] + np.arange(width))[valid]
    return x[rows], y[rows], meta


def snapshot(index, hours, args):
    t0 = time.monotonic()
    parts = []
    for x, _, y, m in batches(index, hours / 24, args.threads, TOP):
        if not len(m):
            continue
        part = (x, y.ravel(), m)
        if hours > 48:
            part = restrict(part, TOP, True)
        if len(part[2]):
            parts.append(part)
    if not parts:
        raise ValueError(f"No usable queries at -{hours}h")
    data = tuple(np.concatenate(col) for col in zip(*parts))
    print(
        f"-{hours}h  {len(data[2]):,} lists, {len(data[0]):,} rows, {time.monotonic() - t0:.1f}s"
    )
    return data


def dcg(group, pred):
    labels = packed(group.labels, group.meta[:, 2], 0, TOP)
    rank = np.argsort(-pred, axis=1, kind="stable")[:, :10]
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal = discounts.cumsum()[np.minimum(group.meta[:, 1], 10) - 1]
    return (np.take_along_axis(labels, rank, axis=1) @ discounts) / ideal


def predict(models, specs, weights, group, args):
    mix = Blend(models, [s["width"] for s in specs], weights).eval()
    probs = np.zeros((len(group.meta), TOP), np.float32)
    for lo in range(0, len(probs), args.batch_size):
        rows = np.arange(lo, min(len(probs), lo + args.batch_size))
        vals, mask = score_matrix(mix, group, rows, TOP, args.dev)
        probs[rows, : vals.shape[1]] = np.where(mask, vals, 0)
    return probs


def fit(spec, folds, valid, args, epochs):
    seed, width = spec["seed"], spec["width"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    center, scale = normalization(folds, seed)
    model = ARCH[spec["kind"]](center, scale, args.categories, spec["hidden"]).to(
        args.dev
    )
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=args.dev.type == "cuda")
    groups = []
    for f in folds:
        if width < TOP or f is args.valid_data or f is args.audit_data:
            f = restrict(f, width, True)
        groups.append(Groups(f))
    best, best_pred, history, best_epoch = -1, None, [], 0
    for ep in range(1, epochs + 1):
        guard(args, args.reserve)
        t0 = time.monotonic()
        opt.param_groups[0]["lr"] = spec["lr"] * (
            0.6 + 0.4 * np.cos(np.pi * (ep - 1) / args.epochs)
        )
        loss = train_epoch(
            model, opt, scaler, groups, width, args.batch_size, rng, args.dev
        )
        rec = {"epoch": ep, "loss": loss}
        if valid is not None:
            pred = predict([model], [spec], [1.0], valid, args)
            metric = float(dcg(valid, pred).mean())
            rec["ndcg@10"] = metric
            if metric > best:
                best, best_pred, best_epoch = metric, pred, ep
                best_state = copy.deepcopy(model.state_dict())
        history.append(rec)
        print(
            f"{spec['kind']} k={width} seed={seed} {rec} {time.monotonic() - t0:.1f}s"
        )
        if valid is not None and ep - best_epoch >= 3:
            break
    if valid is not None:
        model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_pred, history


def select(preds, group):
    # A small, fixed grid includes each singleton and a uniform mixture.
    eye = np.eye(len(preds))
    uniform = eye.mean(0)
    grid = [uniform, *eye, *((w + uniform) * 0.5 for w in eye)]
    results = []
    for w in grid:
        scores = sum(a * b for a, b in zip(w, preds))
        results.append((float(dcg(group, scores).mean()), w))
    best = max(x[0] for x in results)
    # Prefer the full ensemble for near ties on the tuning day.
    return next((s, w.tolist()) for s, w in results if s >= best - 0.00025)


def comparison(before, after):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return {r["request_id"]: r["item_ids"].split() for r in csv.DictReader(f)}

    old, new = read(before), read(after)
    if old.keys() != new.keys():
        return {"error": "different request IDs"}
    return {
        "identical_lists": sum(v == old[k] for k, v in new.items()),
        "changed_top1": sum(v[:1] != old[k][:1] for k, v in new.items()),
        "mean_common_items": float(
            np.mean([len(set(v) & set(old[k])) for k, v in new.items()])
        ),
        "queries": len(new),
    }


def model_specs():
    return [
        {"kind": kind, "width": width, "seed": seed, "hidden": hidden, "lr": lr}
        for kind, width, seed, hidden, lr in [
            ("mlp", 100, 2026, 128, 0.0015),
            ("session", 220, 131, 160, 0.0009),
            ("session", 100, 572, 160, 0.001),
            ("mlp", 220, 809, 192, 0.0012),
            ("session", TOP, 404, 128, 0.0012),
            ("mlp", 100, 5571, 192, 0.001),
        ]
    ]


def produce(index, mix, args, folder, full):
    small, extra = requests(args.data)
    subset = index if full else StepikSubset(index, small, extra)
    candidates = batches(subset, 0, args.threads, TOP)
    infer(
        candidates,
        [],
        small,
        extra,
        forbidden(args.data),
        folder,
        args.threads,
        main_only=not full,
        scorer=scorer_for(args, mix, TOP, args.dev),
        fixed=read_answer(args.out / "current" / "answer.csv", small) if full else None,
    )
    checks = validate(args.data, folder, main_only=not full)
    path = folder / "answer.csv"
    checks["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for old in args.previous:
        if old.is_file():
            try:
                checks[str(old)] = comparison(old, path)
            except (ValueError, KeyError, OSError, csv.Error) as exc:
                checks[str(old)] = str(exc)
    if len(args.previous) == 2 and all(path.is_file() for path in args.previous):
        try:
            checks["previous_catboost_vs_neural"] = comparison(*args.previous)
        except (ValueError, KeyError, OSError, csv.Error) as exc:
            checks["previous_catboost_vs_neural"] = str(exc)
    print("Verified", checks)
    return checks


def publish(args, folder, report):
    report["elapsed_hours"] = (time.monotonic() - START) / 3600
    write_json(folder / "metrics.json", report)
    link = args.out / ".next"
    link.unlink(missing_ok=True)
    link.symlink_to(folder.name, target_is_directory=True)
    link.replace(args.out / "current")
    print("READY", folder, "NDCG@10 on -24h", report["audit_ndcg@10"])


def run_stage(args, index, bank, hours, specs, name):
    root = args.out / (name + "_" + args.run_id)
    root.mkdir()
    tune, audit = Groups(args.valid_data), Groups(args.audit_data)
    report = {
        "stage": name,
        "features": NAMES,
        "tune_hours": -48,
        "audit_hours": -24,
        "tune_train_hours": [-h for h in hours],
        "refit_hours": [48 - h for h in hours],
        "audit_queries": len(audit.meta),
        "retrieval": retrieval_metrics(audit, TOP),
        "models": [],
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "device": str(args.dev),
        "torch": str(torch.__version__),
    }
    labels = packed(audit.labels, audit.meta[:, 2], 0, TOP)[:, :220]
    report["retrieval"]["top220"] = report_metrics(
        audit.meta[:, 1], labels, np.broadcast_to(-np.arange(220), labels.shape)
    )
    print(name, report["retrieval"])
    preds, audit_preds = [], []
    refit_seconds = 0.0
    longest = 0.0
    for spec in specs:
        if (
            preds
            and args.deadline - time.monotonic()
            < args.reserve + refit_seconds + 2.5 * longest
        ):
            print("Reserving time for refit and inference")
            break
        began = time.monotonic()
        # The two-day gap from training to audit is deliberate. The audit labels
        # are never used for stopping, mixture weights, or stage selection.
        fitted, epoch, prob, hist = fit(
            spec, [bank[h] for h in hours], tune, args, args.epochs
        )
        seconds = time.monotonic() - began
        longest = max(longest, seconds)
        refit_seconds += seconds * epoch / len(hist) * 1.3
        preds.append(prob)
        audit_preds.append(predict([fitted], [spec], [1.0], audit, args))
        report["models"].append({**spec, "best_epoch": epoch, "trajectory": hist})
        write_json(root / "progress.json", report)
    score, weights = select(preds, tune)
    val = dcg(audit, sum(w * p for w, p in zip(weights, audit_preds)))
    report.update(
        {"tune_ndcg@10": score, "weights": weights, "audit_ndcg@10": float(val.mean())}
    )
    print("Selected", weights, "tune", score, "audit", report["audit_ndcg@10"])
    baseline = args.out / "current" / "metrics.json"
    if name != "early" and baseline.exists():
        ref = json.loads(baseline.read_text())
        if ref.get("run_id") == args.run_id and score < ref["tune_ndcg@10"]:
            print("Keeping early model on tuning score")
            write_json(root / "metrics.json", report)
            ref["long_experiment"] = report
            write_json(baseline.resolve(), ref)
            return
    report["run_id"] = args.run_id
    write_json(root / "progress.json", report)
    final, widths, recipe = [], [], []
    for spec, info, w in zip(specs, report["models"], weights):
        if w <= 0:
            continue
        model, _, _, _ = fit(
            spec, [bank[h - 48] for h in hours], None, args, info["best_epoch"]
        )
        final.append(model)
        widths.append(spec["width"])
        recipe.append({"spec": spec, "weight": w, "state": model.state_dict()})
    mix = Blend(final, widths, [r["weight"] for r in recipe]).eval()
    torch.save(
        {
            "models": recipe,
            "features": NAMES,
            "signature": index.meta["signature"],
            "categories": args.categories,
        },
        root / "ensemble.pt",
    )
    guard(args)
    report["checks"] = produce(index, mix, args, root, False)
    publish(args, root, report)


def full_output(index, args):
    current = (args.out / "current").resolve(strict=True)
    state = torch.load(current / "ensemble.pt", map_location="cpu", weights_only=True)
    if state["features"] != NAMES or state["signature"] != index.meta["signature"]:
        raise ValueError("Dataset or feature mismatch")
    models, widths, weights = [], [], []
    for desc in state["models"]:
        spec, sd = desc["spec"], desc["state"]
        net = ARCH[spec["kind"]](
            sd["center"], sd["scale"], state["categories"], spec["hidden"]
        )
        net.load_state_dict(sd)
        models.append(net.to(args.dev))
        widths.append(spec["width"])
        weights.append(desc["weight"])
    folder = args.out / ("full_" + args.run_id)
    folder.mkdir()
    report = json.loads((current / "metrics.json").read_text())
    report["checks"] = produce(
        index, Blend(models, widths, weights).eval(), args, folder, True
    )
    os.link(current / "ensemble.pt", folder / "ensemble.pt")
    report["main_elapsed_hours"] = report["elapsed_hours"]
    publish(args, folder, report)


def load_index(data, cache):
    # Never overwrite a previous project's index when parquet files have changed.
    meta_path = cache / "meta.json"
    if meta_path.is_file():
        expected = hashlib.sha256(
            Path(__file__).with_name("dataset.py").read_bytes()
        ).hexdigest()
        for name in ("history", "catalog", "requests", "requests_extra"):
            st = (data / f"{name}.parquet").stat()
            expected += f"-{st.st_size}-{st.st_mtime_ns}"
        meta = json.loads(meta_path.read_text())
        sizes = (("cat", 2), ("req", 4), ("hist", 5))
        if meta.get("signature") == expected and all(
            (cache / f"{key}.bin").is_file()
            and (cache / f"{key}.bin").stat().st_size == meta[key][-1] * width * 4
            for key, width in sizes
        ):
            return Index(data, cache)
        cache = Path("work") / (
            "cache_" + hashlib.sha256(expected.encode()).hexdigest()[:12]
        )
        print("Original cache has a different signature. Local index:", cache)
    cache.mkdir(parents=True, exist_ok=True)
    if (
        shutil.disk_usage(cache).free < 4 * (1 << 30)
        and (data / "history.parquet").stat().st_size > 100_000_000
    ):
        raise SystemExit("Free 4 GiB or specify a matching AVITO_CACHE.")
    return Index(data, cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--index-cache", type=Path, default=Path("work/cache"))
    parser.add_argument("--out", type=Path, default=Path("out_day"))
    parser.add_argument("--previous", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hours", type=float, default=23)
    parser.add_argument("--days", type=int, default=16, choices=range(7, 22))
    parser.add_argument("--stride", type=int, default=8, choices=[6, 8, 12, 24])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--members", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if (
        not (0 < args.hours <= 23)
        or min(args.threads, args.batch_size, args.epochs) < 1
    ):
        parser.error("Bad training budget")
    args.deadline = START + args.hours * 3600
    args.reserve = min(1800, args.hours * 180)
    args.run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid())
    args.out.mkdir(parents=True, exist_ok=True)
    args.dev = device_for(args.device)
    torch.set_num_threads(min(6, args.threads))
    index = load_index(args.data, args.index_cache)
    args.categories = len({m[0] for m in index.markets})
    if not args.predict_only:
        bank = {}
        try:
            for phase in ("early", "long"):
                step = 24 if phase == "early" else args.stride
                end = 168 if phase == "early" else args.days * 24
                for h in range(24, end + 1, step):
                    if h not in bank:
                        guard(args, args.reserve)
                        bank[h] = snapshot(index, h, args)
                args.valid_data = bank[48]
                args.audit_data = bank[24]
                specs = model_specs()[: 1 if phase == "early" else args.members]
                run_stage(
                    args, index, bank, list(range(72, end + 1, step)), specs, phase
                )
                if args.members == 1 and args.stride == 24 and args.days == 7:
                    break
        except BudgetReached:
            print("Time reserve reached. Keeping the most recent verified result.")
            current = args.out / "current" / "metrics.json"
            if (
                not current.exists()
                or json.loads(current.read_text())["run_id"] != args.run_id
            ):
                raise SystemExit("No verified result from this run")
            return
        bank.clear()
        del args.audit_data, args.valid_data
    if not args.main_only and time.monotonic() + args.reserve < args.deadline:
        full_output(index, args)
    print("DONE", (args.out / "current").resolve())


if __name__ == "__main__":
    main()
