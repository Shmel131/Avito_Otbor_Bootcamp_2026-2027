"""Bounded multi-stage training, checkpointing and inference for Avito i2i."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import i2i
import numpy as np
import torch

from check import contains, encode, forbidden, read_answer, validate
from dataset import requests
from experiment import BudgetReached, comparison, guard, load_index, write_json
from features import batches
from final_data import Panel, drop_cache, half, make_panel, retrieval, warm_cache
from final_model import FEATURES, WIDTH, RankNet
from final_train import Metric, choose, combine, fit, predict, probability, recipes
from neural_run import device_for
from run import StepikSubset, save_csv

START = time.monotonic()
PRIOR = 0.17547558966161655


def configure(args):
    args.dev = device_for(args.device)
    torch.set_num_threads(min(args.threads, 6))
    args.amp = args.dev.type == "cuda"
    args.cache_bytes = 0
    if args.amp:
        free, total = torch.cuda.mem_get_info()
        gib = free / 2**30
        args.cache_bytes = max(0, int(min(free * 0.57, free - 12 * 2**30)))
        if not args.batch_size:
            args.batch_size = (
                256 if gib > 26 else 160 if gib > 15 else 80 if gib > 8 else 32
            )
        print(
            f"Memory free {gib:.1f}/{total / 2**30:.1f} GiB; CUDA FP16, batch={args.batch_size}"
        )
        torch.backends.cudnn.enabled = True
    elif not args.batch_size:
        args.batch_size = 48
    args.infer_batch = min(64, max(4, args.batch_size // 3))
    args.deadline = START + args.hours * 3600
    args.reserve = min(args.hours * 360, 1800)
    args.out.mkdir(exist_ok=True, parents=True)
    args.run = time.strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns())
    args.work = args.out / ("run_" + args.run)
    args.work.mkdir()
    index = load_index(args.data, args.index_cache)
    args.categories = len({m[0] for m in index.markets})
    args.signature = index.meta["signature"]
    print("Index ready. Building shared buyer histories in RAM.", flush=True)
    args.buyers = i2i.BuyerIndex(index.files["hist"])
    args.blocked = forbidden(args.data)
    return index


def load_models(state, args):
    if state["features"] != FEATURES or state["signature"] != args.signature:
        raise ValueError("Source data or feature mismatch")
    result = []
    for model, w in zip(state["models"], state["weights"]):
        if not w:
            continue
        net = RankNet(model["spec"], args.categories)
        net.load_state_dict(model["state"])
        result.append((net.to(args.dev).eval(), w))
    return result


def answers(index, state, args, folder, full=False):
    models = load_models(state, args)
    main, extra = requests(args.data)
    users = extra["user_id"].to_numpy()
    subset = index if full else StepikSubset(index, main, extra)
    result = [None] * len(extra)
    expected = len(extra) if full else len(main)
    start = time.monotonic()
    done = 0
    update = 0
    # The largest full market has >10K requests. Score a slice at a time,
    # avoiding an additional copy of the market-wide feature matrix.
    for x, ids, y, m in batches(
        subset,
        0,
        min(3, args.threads) if full else args.threads,
        WIDTH,
        True,
        args.buyers,
    ):
        if not len(m):
            continue
        offset = 0
        for lo in range(0, len(m), 384):
            guard(args)
            group = m[lo : lo + 384]
            n = int(group[:, 2].sum())
            sl = slice(offset, offset + n)
            part = Panel(half(x[sl]), y[sl], group)
            for xb, valid, meta in part.chunks(args.infer_batch, args.dev):
                scores = torch.zeros_like(valid, dtype=torch.float32)
                for model, weight in models:
                    scores.add_(probability(model, xb, valid, args), alpha=weight)
                scores = scores.cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ArithmeticError("Nonfinite inference score")
                mask = valid.cpu().numpy()
                count = int(mask.sum())
                options = np.zeros(mask.shape, np.int32)
                options[mask] = ids[offset : offset + count, 0]
                keys = encode(np.repeat(users[meta[:, 0]], meta[:, 2]), options[mask])
                mask[mask] = ~contains(args.blocked, keys)
                scores[~mask] = -np.inf
                rank = np.argsort(-scores, axis=1, kind="stable")[:, :10]
                values = np.take_along_axis(options, rank, 1)
                keep = np.take_along_axis(mask, rank, 1)
                for pos, row, ok in zip(meta[:, 0], values, keep):
                    if result[pos] is not None:
                        raise ValueError("Duplicate request")
                    result[pos] = " ".join(map(str, row[ok].tolist()))
                offset += count
                done += len(meta)
        if done >= update or done == expected:
            print(f"Predicted {done:,}/{expected:,} in {time.monotonic() - start:.0f}s")
            update = done + max(2000, expected // 25)
    if done != expected:
        raise ValueError(f"Expected {expected}, got {done}")
    if full:
        fixed = read_answer(args.out / "current" / "answer.csv", main)
        result = [fixed.get(i, v) for i, v in zip(extra["request_id"], result)]
        save_csv(folder / "answer_extra.csv", extra["request_id"], result)
    byid = dict(zip(extra["request_id"], result))
    path = folder / "answer.csv"
    save_csv(path, main["request_id"], [byid[i] for i in main["request_id"]])
    check = validate(args.data, folder, main_only=not full)
    check["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.previous and args.previous.is_file():
        try:
            check["vs_previous"] = comparison(args.previous, path)
        except (OSError, KeyError, ValueError) as exc:
            check["comparison_error"] = str(exc)
    print("Verified", check)
    return check


def publish(folder, report, args):
    report["elapsed_hours"] = (time.monotonic() - START) / 3600
    write_json(folder / "metrics.json", report)
    link = args.out / ".next"
    link.unlink(missing_ok=True)
    link.symlink_to(folder.name, target_is_directory=True)
    link.replace(args.out / "current")
    print("READY", folder, "audit NDCG@10", report["audit_ndcg@10"], flush=True)


def build_ensemble(index, results, held, args, stage, prior_score):
    valid = [held[h] for h in (72, 48)]
    specs = [r["info"]["spec"] for r in results]
    score, days, weights = choose([r["tune"] for r in results], specs, valid)
    audit = Metric(held[24]).report(combine([r["audit"] for r in results], weights))
    report = {
        "stage": stage,
        "run": args.run,
        "tune_days": [-3, -2],
        "audit_day": -1,
        "tune_by_day": days,
        "tune_ndcg@10": score,
        "audit_ndcg@10": audit["ndcg@10"],
        "audit": audit,
        "previous_audit": PRIOR,
        "gain_vs_previous": audit["ndcg@10"] - PRIOR,
        "retrieval": retrieval(held[24]),
        "weights": weights,
        "features": len(FEATURES),
        "members": [r["info"] for r in results],
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.dev.type == "cuda" else "CPU",
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30 if args.amp else 0,
    }
    write_json(args.work / (stage + ".json"), report)
    print("Stage", stage, "tune", days, "audit", audit, "weights", weights)
    # A scored CSV is replaced only on tuning improvement. The audit is for reporting.
    if score <= prior_score:
        print("No tuning improvement. Keeping the last verified answer.")
        return prior_score
    state = {
        "features": FEATURES,
        "signature": args.signature,
        "models": [r["model"] for r in results],
        "weights": weights,
    }
    folder = args.out / (stage + "_" + args.run)
    folder.mkdir(exist_ok=True)
    torch.save(state, folder / "ensemble.pt")
    report["checks"] = answers(index, state, args, folder)
    publish(folder, report, args)
    return score


def run_member(spec, hours, bank, held, args):
    start = time.monotonic()
    tune = [held[h] for h in (72, 48)]
    model, epoch, preds, trajectory = fit(spec, bank, hours, tune, args, args.epochs)
    audit = predict(model, held[24], args)
    del model
    refit = [h - 72 for h in hours]
    model, _, _, refit_hist = fit(spec, bank, refit, [], args, epoch)
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    info = {
        "spec": spec,
        "epochs": epoch,
        "tune_train_hours": [-h for h in hours],
        "refit_hours": [-h for h in refit],
        "trajectory": trajectory,
        "refit_seconds": sum(x["seconds"] for x in refit_hist),
        "time_seconds": time.monotonic() - start,
        "amp": args.amp,
        "batch": args.batch_size,
    }
    return {
        "model": {"spec": spec, "state": weights},
        "info": info,
        "tune": preds,
        "audit": audit,
    }


def save_member(data, args):
    # A completed pair of tuned predictions + refit state survives interruptions.
    name = "member_" + str(data["info"]["spec"]["seed"])
    state = {
        "model": data["model"],
        "info": data["info"],
        "signature": args.signature,
        "features": FEATURES,
        "tune": [torch.from_numpy(a) for a in data["tune"]],
        "audit": torch.from_numpy(data["audit"]),
    }
    tmp = args.work / (name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(args.work / (name + ".pt"))
    write_json(args.work / (name + ".json"), data["info"])


def resume_member(spec, hours, args):
    if not args.resume:
        return
    path = args.resume / ("member_" + str(spec["seed"]) + ".pt")
    if not path.exists():
        return
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["signature"] != args.signature
        or saved["features"] != FEATURES
        or saved["info"]["spec"] != spec
        or saved["info"]["tune_train_hours"] != [-h for h in hours]
    ):
        return
    print("Restored", path)
    return {
        "model": saved["model"],
        "info": saved["info"],
        "tune": [p.numpy() for p in saved["tune"]],
        "audit": saved["audit"].numpy(),
    }


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return float("inf")


def train(index, args):
    bank = {}
    held = {}
    completed = []
    best = -1
    last_time = 0
    phases = [("first", 0, 2), ("graph", 2, 5), ("deep", 5, 8), ("final", 8, 12)]
    limits = args.ram_gib * 2**30
    for stage, lo, hi in phases:
        if lo >= args.members:
            break
        # Add complete daily blocks first. A shift of 72 hours is needed for refit.
        if lo < 5:
            end = 240 if lo == 0 else args.days * 24
            step = 24 if lo == 0 else args.stride
            for h in range(24, end + 1, step):
                if h in bank:
                    continue
                guard(args, args.reserve)
                used = sum(p.nbytes for p in list(bank.values()) + list(held.values()))
                if used > limits or (args.dev.type == "cuda" and available_gib() < 18):
                    print("RAM reserve reached. Keeping complete snapshots only.")
                    break
                b, v = make_panel(index, h, args)
                bank[h] = b
                if v is not None:
                    held[h] = v
                if h == 24:
                    print("Retrieval", retrieval(v))
        if args.cache_bytes and lo < 5 and all(h in held for h in (24, 48, 72)):
            try:
                warm_cache(bank, held, args.dev, args.cache_bytes)
            except torch.cuda.OutOfMemoryError:
                drop_cache(bank, held)
                args.cache_bytes = 0
                torch.cuda.empty_cache()
        hours = sorted(h for h in bank if h >= 96 and h - 72 in bank)
        if not hours:
            raise MemoryError("Not enough memory for the first phase")
        print("PHASE", stage, len(hours), "training cutoffs", hours, flush=True)
        start_count = len(completed)
        for j in range(lo, min(hi, args.members)):
            guard(args, args.reserve)
            if (
                completed
                and args.deadline - time.monotonic() < args.reserve + 1.35 * last_time
            ):
                print("No time for another training pair.")
                break
            spec = recipes()[j]
            used_hours = hours
            if j in (6, 10):
                used_hours = [h for h in hours if h <= 312]
            if j == 9:
                used_hours = [h for h in hours if h % 12 == 0]
            result = resume_member(spec, used_hours, args)
            if result is None:
                for attempt in range(4):
                    try:
                        result = run_member(spec, used_hours, bank, held, args)
                        break
                    except torch.cuda.OutOfMemoryError:
                        drop_cache(bank, held)
                        args.cache_bytes = 0
                        if args.batch_size <= 32:
                            raise
                        args.batch_size = max(32, args.batch_size // 2)
                        args.infer_batch = max(4, args.infer_batch // 2)
                        print("CUDA OOM, retry with batch", args.batch_size)
                    except ArithmeticError:
                        if not args.amp:
                            raise
                        print("Retry in FP32")
                        args.amp = False
                    gc.collect()
                    if args.dev.type == "cuda":
                        torch.cuda.empty_cache()
                if result is None:
                    raise RuntimeError("No successful training attempt")
                save_member(result, args)
            completed.append(result)
            last_time = result["info"]["time_seconds"]
            print(
                "Finished",
                len(completed),
                "models. Last fit + refit",
                round(last_time),
                "s",
            )
        if len(completed) > start_count:
            best = build_ensemble(index, completed, held, args, stage, best)
        else:
            break
    if best < 0:
        raise BudgetReached


def extra(index, args):
    prior = (args.out / "current").resolve(strict=True)
    report = json.loads((prior / "metrics.json").read_text())
    state = torch.load(prior / "ensemble.pt", map_location="cpu", weights_only=True)
    folder = args.out / ("full_" + args.run)
    folder.mkdir()
    report["checks"] = answers(index, state, args, folder, True)
    os.link(prior / "ensemble.pt", folder / "ensemble.pt")
    report["training_elapsed_hours"] = report["elapsed_hours"]
    publish(folder, report, args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--index-cache", type=Path, default=Path("work/cache"))
    p.add_argument("--out", type=Path, default=Path("out_final"))
    p.add_argument("--previous", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--stride", type=int, choices=[6, 8, 12, 24], default=6)
    p.add_argument("--days", type=int, choices=range(10, 23), default=19)
    p.add_argument("--members", type=int, choices=range(1, 13), default=12)
    p.add_argument("--hours", type=float, default=19.5)
    p.add_argument("--ram-gib", type=float, default=75)
    p.add_argument("--extra-only", action="store_true")
    args = p.parse_args()
    if (
        not 0 < args.hours <= 20
        or min(args.threads, args.epochs, args.ram_gib) <= 0
        or args.batch_size < 0
    ):
        p.error("Invalid time, thread, batch or memory budget")
    index = configure(args)
    print("Started", args.work)
    try:
        if args.extra_only:
            extra(index, args)
        else:
            train(index, args)
    except BudgetReached:
        print("Time reserve reached")
        path = args.out / "current" / "metrics.json"
        if not path.exists() or json.loads(path.read_text())["run"] != args.run:
            raise SystemExit("No new verified answer. Previous files unchanged.")
    print("DONE", (args.out / "current").resolve(), flush=True)


if __name__ == "__main__":
    main()
