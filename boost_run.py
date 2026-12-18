"""Run the V100 experiment. Retain the latest verified and tuned submission."""

import argparse
import gc
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostError

from boost_data import release, snapshot, warm, whole_batches
from boost_infer import answers, calibrate, load, previous, revisit_mask, select
from boost_model import COLUMNS, InterestNet, loss_fn, recipes, stats
from boost_tree import tree_member
from experiment import BudgetReached, guard, write_json
from final_data import retrieval
from final_model import WIDTH
from final_run import PRIOR, available_gib, configure, publish
from final_train import Metric, combine, fit, predict


def neural_member(spec, hours, bank, args):
    params = {
        "network": InterestNet,
        "statistics": stats,
        "batcher": whole_batches,
        "loss_fn": loss_fn,
    }
    valid = [bank[72], bank[48]]
    net, ep, tune, hist = fit(spec, bank, hours, valid, args, args.epochs, **params)
    audit = predict(net, bank[24], args)
    del net
    refit = [h - 72 for h in hours]
    net, _, _, log = fit(spec, bank, refit, [], args, ep, **params)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    return {
        "info": {
            "spec": spec,
            "epochs": ep,
            "trajectory": hist,
            "refit_seconds": sum(r["seconds"] for r in log),
            "batch": args.batch_size,
            "amp": args.amp,
            "tune_train_hours": [-h for h in hours],
            "refit_hours": [-h for h in refit],
        },
        "tune": tune,
        "audit": audit,
        "model": {"state": state, "spec": spec},
    }


def safe_member(spec, hours, bank, args):
    if spec["kind"] == "tree":
        release(bank)
        return tree_member(spec, hours, bank, args)
    warm(bank, args)
    for _ in range(6):
        try:
            return neural_member(spec, hours, bank, args)
        except torch.cuda.OutOfMemoryError:
            if args.cache_bytes:
                release(bank)
                args.cache_bytes = 0
            elif args.batch_size > 16:
                args.batch_size = max(16, args.batch_size // 2)
                args.infer_batch = max(4, args.infer_batch // 2)
            else:
                raise
            print(
                "After CUDA OOM, retrying with cache",
                args.cache_bytes,
                "batch",
                args.batch_size,
            )
        except ArithmeticError:
            if not args.amp:
                raise
            args.amp = False
            print("Numerical issue, retrying FP32")
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("out of retries")


def checkpoint(spec, hours, args, bank):
    path = args.work / f"pair_{spec['seed']}.pt"
    identity = (
        args.signature,
        COLUMNS,
        spec,
        hours,
        args.epochs,
        args.tree_rows,
        args.tree_steps,
        args.source,
    )
    if args.resume and (args.resume / path.name).exists():
        src = args.resume / path.name
        saved = load(src)
        if saved["identity"] == identity:
            print("Restored", src)
            os.link(src, path)
            row = saved["result"]
            row["tune"] = [p.numpy() for p in row["tune"]]
            row["audit"] = row["audit"].numpy()
            return row
    result = safe_member(spec, hours, bank, args)
    saved = {
        **result,
        "tune": [torch.from_numpy(p) for p in result["tune"]],
        "audit": torch.from_numpy(result["audit"]),
    }
    tmp = path.with_suffix(".tmp")
    torch.save({"identity": identity, "result": saved}, tmp)
    tmp.replace(path)
    return result


def stage(index, results, old, bank, args, best):
    score, days, weights = select(results, old, bank)
    all_rows = results + ([old] if old else [])
    before = days
    score, days, multiplier = calibrate(all_rows, weights, bank, days)
    name = f"stage{len(results):02d}"
    metric = Metric(bank[24])
    pred = combine([r["audit"] for r in all_rows], weights)
    pred[revisit_mask(bank[24])] *= np.float32(multiplier)
    audit = metric.report(pred)
    report = {
        "run": args.run,
        "stage": name,
        "source": args.source,
        "audit": audit,
        "audit_ndcg@10": audit["ndcg@10"],
        "audit_day": -1,
        "tune_days": [-3, -2],
        "tune_ndcg@10": score,
        "tune_by_day": days,
        "tune_before_calibration": before,
        "features": len(COLUMNS),
        "pool": WIDTH,
        "retrieval": retrieval(bank[24]),
        "members": [r["info"] for r in all_rows],
        "weights": weights,
        "revisit_multiplier": multiplier,
        "previous_day_model_audit": PRIOR,
        "gain_vs_day": audit["ndcg@10"] - PRIOR,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.dev.type == "cuda" else "CPU",
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30
        if args.dev.type == "cuda"
        else 0,
    }
    if old:
        delta = metric.values(pred) - metric.values(old["audit"])
        report["vs_final"] = {
            "tune_change": score - float(np.mean(old["info"]["scores"][:2])),
            "audit_change": float(delta.mean()),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    write_json(args.work / (name + ".json"), report)
    print(
        name,
        "tune",
        score,
        "audit",
        audit,
        "weights",
        weights,
        "vs Final",
        report.get("vs_final"),
    )
    if score <= best:
        print("No tuning improvement. Preserving verified CSV.")
        return best
    folder = args.out / (name + "_" + args.run)
    folder.mkdir()
    state = {
        "features": COLUMNS,
        "signature": args.signature,
        "weights": weights,
        "revisit_multiplier": multiplier,
        "models": [r["model"] for r in all_rows],
    }
    torch.save(state, folder / "ensemble.pt")
    release(bank)
    report["checks"] = answers(index, state, args, folder)
    if any(
        x.get("identical_lists") == x.get("queries", -1)
        for x in report["checks"]["previous"].values()
    ):
        print(
            "WARNING: all lists identical to a previous answer. Skip this submission."
        )
    publish(folder, report, args)
    return score


def train(index, args):
    bank = {}
    members = []
    best = -1
    old = None
    last_duration = 0
    for j, spec in enumerate(recipes()[: args.members]):
        if spec["kind"] == "tree" and not args.tree_steps:
            continue
        guard(args, args.reserve)
        if j == 0 or j == 2:
            release(bank)
            # Fit the first model early. Expand to more daily, then half-day cuts.
            end = min(240, 24 * args.days) if j == 0 else args.days * 24
            cuts = list(range(24, end + 1, 24))
            if j == 2:
                cuts.extend(range(24, end + 1, args.stride))
            for h in cuts:
                if h in bank:
                    continue
                guard(args, args.reserve)
                if sum(v.nbytes for v in bank.values()) > args.ram_gib * 2**30 or (
                    args.dev.type == "cuda" and available_gib() < 20
                ):
                    print("RAM reserve reached, keeping complete snapshots")
                    break
                bank[h] = snapshot(index, h, args)
                if h == 24:
                    print("Retrieval", retrieval(bank[24]))
        hours = sorted(h for h in bank if h >= 96 and h - 72 in bank)
        if not hours:
            raise MemoryError("Insufficient RAM for initial folds")
        if j == 0 and args.prior:
            try:
                old = previous(args.prior, bank, args)
            except (
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                TypeError,
                EOFError,
                pickle.UnpicklingError,
            ) as exc:
                print(
                    "Previous ensemble unavailable. Proceeding independently.",
                    str(exc)[:220],
                )
        if j == 4:
            hours = [h for h in hours if h <= 288]
        if j == 5:
            hours = [h for h in hours if h % 24 == 0]
        if (
            j >= 3
            and time.monotonic() + 1.25 * last_duration + args.reserve >= args.deadline
        ):
            print("Keeping time reserve")
            break
        print("TRAIN", spec, "hours", hours, flush=True)
        started = time.monotonic()
        try:
            result = checkpoint(spec, hours, args, bank)
        except (
            CatBoostError,
            ValueError,
            MemoryError,
            RuntimeError,
            ArithmeticError,
        ) as exc:
            if spec["kind"] != "tree":
                raise
            print("Tree skipped:", repr(exc)[:320])
            continue
        last_duration = time.monotonic() - started
        members.append(result)
        best = stage(index, members, old, bank, args, best)
    if best < 0:
        raise BudgetReached


def extra(index, args):
    folder = (args.out / "current").resolve(strict=True)
    report = json.loads((folder / "metrics.json").read_text())
    state = load(folder / "ensemble.pt")
    output = args.out / ("full_" + args.run)
    output.mkdir()
    report["checks"] = answers(index, state, args, output, True)
    os.link(folder / "ensemble.pt", output / "ensemble.pt")
    report["training_elapsed_hours"] = report["elapsed_hours"]
    publish(output, report, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--index-cache", type=Path, default=Path("work/cache"))
    parser.add_argument("--out", type=Path, default=Path("out_boost"))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--compare", action="append", type=Path, default=[])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--extra-only", action="store_true")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--hours", type=float, default=7.5)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ram-gib", type=float, default=74.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--days", type=int, choices=range(6, 23), default=19)
    parser.add_argument("--stride", type=int, choices=[6, 12, 24], default=12)
    parser.add_argument(
        "--members",
        type=int,
        choices=range(1, len(recipes()) + 1),
        default=len(recipes()),
    )
    parser.add_argument("--tree-steps", type=int, default=420)
    parser.add_argument("--tree-rows", type=int, default=3800000)
    args = parser.parse_args()
    if (
        not 0 < args.hours <= 8
        or min(args.threads, args.epochs, args.ram_gib, args.tree_rows) <= 0
        or min(args.batch_size, args.tree_steps) < 0
    ):
        parser.error("invalid time, memory or training settings")
    args.source = hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in sorted(
                p
                for p in Path(__file__).parent.iterdir()
                if p.suffix in (".py", ".cpp", ".hpp")
            )
        )
    ).hexdigest()
    auto = not args.batch_size
    index = configure(args)
    if auto and args.amp:
        args.batch_size = min(args.batch_size, 160)
    args.reserve = min(1200, args.hours * 300)
    print(
        "Started",
        args.work,
        "columns",
        len(COLUMNS),
        "actual batch",
        args.batch_size,
        "hours",
        args.hours,
        flush=True,
    )
    try:
        if args.extra_only:
            extra(index, args)
        else:
            train(index, args)
    except BudgetReached:
        print("Time reserve reached")
        path = args.out / "current" / "metrics.json"
        if (
            args.extra_only
            or not path.exists()
            or json.loads(path.read_text())["run"] != args.run
        ):
            raise SystemExit(
                "No new verified output for this job. Previous files unchanged."
            )
    print("DONE", (args.out / "current").resolve(), flush=True)


if __name__ == "__main__":
    main()
