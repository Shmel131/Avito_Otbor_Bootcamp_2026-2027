"""Combine held-out predictions, then generate and verify a new CSV."""

import hashlib
import json
import time

import numpy as np
import torch
from catboost import CatBoostRanker

from boost_model import COLUMNS, SEEN, InterestNet
from boost_tree import tree_probs
from check import contains, encode, read_answer, validate
from dataset import requests
from experiment import comparison, guard
from features import batches
from final_data import Panel, half
from final_model import DIM, FEATURES, WIDTH
from final_run import load_models
from final_train import Metric, choose, combine, probability
from rank import packed
from run import StepikSubset, save_csv


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def previous(root, bank, args):
    # Never score validation with refitted models. Read out-of-time vectors
    # only, and reproduce all three reported metrics before using this source.
    folder = (root / "current").resolve(strict=True)
    report = json.loads((folder / "metrics.json").read_text())
    if sha(folder / "answer.csv") != report["checks"]["sha256"]:
        raise ValueError("previous CSV has changed")
    work = root / ("run_" + report["run"])
    predictions = [np.zeros((len(bank[h].m), WIDTH), np.float32) for h in (72, 48, 24)]
    models = []
    weights = []
    for info, weight in zip(report["members"], report["weights"], strict=True):
        if not weight:
            continue
        seed = info["spec"]["seed"]
        # v100-final --continue may have read a member from a previous run
        # without copying the checkpoint. Match the complete training record.
        name = f"member_{seed}.pt"
        paths = [work / name, *sorted(root.glob("run_*/" + name), reverse=True)]
        for path in dict.fromkeys(paths):
            if not path.is_file():
                continue
            checkpoint = load(path)
            if (
                checkpoint["signature"] == args.signature
                and checkpoint["features"] == FEATURES
                and checkpoint["info"] == info
                and max(info["tune_train_hours"]) <= -96
            ):
                break
        else:
            raise ValueError(f"no matching previous checkpoint {name}")
        for out, pred in zip(
            predictions, [*checkpoint["tune"], checkpoint["audit"]], strict=True
        ):
            if tuple(pred.shape) != out.shape:
                raise ValueError("query mismatch")
            out += pred.numpy() * np.float32(weight)
        weights.append(weight)
        models.append(checkpoint["model"])
    scores = [Metric(bank[h]).score(p) for h, p in zip((72, 48, 24), predictions)]
    expected = report["tune_by_day"] + [report["audit_ndcg@10"]]
    if (
        not np.allclose(scores, expected, rtol=0, atol=1e-7)
        or abs(sum(weights) - 1) > 1e-6
    ):
        raise ValueError("could not reproduce prior metrics")
    print("Verified old out-of-time scores", scores)
    return {
        "info": {"spec": {"kind": "previous"}, "run": report["run"], "scores": scores},
        "model": {
            "spec": {"kind": "previous"},
            "models": models,
            "weights": weights,
            "features": FEATURES,
            "signature": args.signature,
        },
        "tune": predictions[:2],
        "audit": predictions[-1],
    }


def select(results, prior, bank):
    valid = [bank[72], bank[48]]
    specs = [r["info"]["spec"] for r in results]
    base, days, w = choose([r["tune"] for r in results], specs, valid)
    if prior is None:
        return base, days, w
    # Require at least 25% new signal. Keep old files separately.
    weights = w + [0.0]
    metrics = [Metric(v) for v in valid]
    merged = [combine([p["tune"][i] for p in results], w) for i in range(2)]
    for a in (0.25, 0.50, 0.75):
        pair = [
            m.score(combine([p, q], [1 - a, a]))
            for m, p, q in zip(metrics, merged, prior["tune"])
        ]
        if np.mean(pair) > base + 0.00005:
            base, days, weights = (
                float(np.mean(pair)),
                pair,
                [u * (1 - a) for u in w] + [a],
            )
    return base, days, weights


def revisit_mask(panel):
    return packed(panel.x[:, SEEN] > 0, panel.m[:, 2], False, WIDTH)


def calibrate(rows, weights, bank, days):
    """A single odds adjustment. Accept only improvements on both tuning days."""
    metrics = [Metric(bank[h]) for h in (72, 48)]
    seen = [revisit_mask(bank[h]) for h in (72, 48)]
    probs = [combine([row["tune"][i] for row in rows], weights) for i in range(2)]
    best = (float(np.mean(days)), days, 1.0)
    for factor in (1.12, 1 / 1.12, 1.25, 0.8, 1.5, 2 / 3):
        adjusted = []
        for metric, mask, prob in zip(metrics, seen, probs):
            tmp = prob.copy()
            tmp[mask] *= np.float32(factor)
            adjusted.append(metric.score(tmp))
        mean = float(np.mean(adjusted))
        if min(a - b for a, b in zip(adjusted, days)) > 0 and mean > best[0] + 0.0001:
            best = (mean, adjusted, factor)
    return best


def restore(state, args):
    if state["features"] != COLUMNS or state["signature"] != args.signature:
        raise ValueError("data/feature mismatch")
    nets = []
    trees = []
    for model, w in zip(state["models"], state["weights"], strict=True):
        if not w:
            continue
        if model["spec"]["kind"] == "previous":
            nets.extend((m, p * w, DIM) for m, p in load_models(model, args))
        elif model["spec"]["kind"] == "tree":
            tree = CatBoostRanker()
            tree.load_model(blob=model["cbm"])
            trees.append((tree, w))
        else:
            net = InterestNet(model["spec"], args.categories)
            net.load_state_dict(model["state"])
            nets.append((net.to(args.dev).eval(), w, len(COLUMNS)))
    return nets, trees


@torch.inference_mode()
def score(panel, nets, trees, args):
    scores = np.zeros((len(panel.m), WIDTH), np.float32)
    for tree, w in trees:
        scores += tree_probs(tree, panel.x, panel.m, args) * np.float32(w)
    if nets:
        lo = 0
        for x, mask, meta in panel.chunks(args.infer_batch, args.dev):
            logits = torch.zeros_like(mask, dtype=torch.float32)
            for model, w, dim in nets:
                logits.add_(probability(model, x[:, :, :dim], mask, args), alpha=w)
            scores[lo : lo + len(meta), : x.shape[1]] += logits.cpu().numpy()
            lo += len(meta)
    if not np.isfinite(scores).all():
        raise ArithmeticError("nonfinite predictions")
    return scores


def checks(path, report, args):
    report["sha256"] = sha(path)
    report["previous"] = {}
    for p in args.compare:
        if p.is_file():
            try:
                report["previous"][str(p)] = {"sha256": sha(p), **comparison(p, path)}
            except (ValueError, OSError, KeyError) as exc:
                report["previous"][str(p)] = {"error": str(exc)}
    print("Verified", report, flush=True)
    return report


def answers(index, state, args, folder, full=False):
    nets, trees = restore(state, args)
    main, extra = requests(args.data)
    users = extra["user_id"].to_numpy()
    subset = index if full else StepikSubset(index, main, extra)
    result = [None] * len(extra)
    expected = len(extra) if full else len(main)
    start = time.monotonic()
    done = update = 0
    for x, ids, y, m in batches(
        subset, 0, min(2 if full else 5, args.threads), WIDTH, True, args.buyers, True
    ):
        if not len(m):
            continue
        offset = 0
        for lo in range(0, len(m), 512):
            guard(args)
            meta = m[lo : lo + 512]
            sizes = meta[:, 2]
            n = int(sizes.sum())
            sl = slice(offset, offset + n)
            panel = Panel(half(x[sl]), y[sl], meta)
            scores = score(panel, nets, trees, args)
            scores[revisit_mask(panel)] *= np.float32(state["revisit_multiplier"])
            flat = ids[sl, 0]
            options = packed(flat, sizes, 0, WIDTH)
            key = encode(np.repeat(users[meta[:, 0]], sizes), flat)
            ok = packed(~contains(args.blocked, key), sizes, False, WIDTH)
            scores[~ok] = -np.inf
            rank = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            keep = np.take_along_axis(ok, rank, 1)
            for i, row, good in zip(
                meta[:, 0], np.take_along_axis(options, rank, 1), keep
            ):
                if result[i] is not None:
                    raise ValueError("duplicate request")
                result[i] = " ".join(map(str, row[good].tolist()))
            done += len(meta)
            offset += n
        if done >= update or done == expected:
            print(
                f"Scored {done:,}/{expected:,} in {time.monotonic() - start:.0f}s",
                flush=True,
            )
            update = done + max(2000, expected // 25)
    if done != expected:
        raise ValueError(f"expected {expected} got {done}")
    if full:
        fixed = read_answer(args.out / "current" / "answer.csv", main)
        result = [fixed.get(i, v) for i, v in zip(extra["request_id"], result)]
        save_csv(folder / "answer_extra.csv", extra["request_id"], result)
    byid = dict(zip(extra["request_id"], result))
    path = folder / "answer.csv"
    save_csv(path, main["request_id"], [byid[i] for i in main["request_id"]])
    return checks(path, validate(args.data, folder, main_only=not full), args)
