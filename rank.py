"""Fit one listwise model and one pointwise model with a common validation split."""

import gc
import json
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from catboost.utils import get_gpu_device_count

from features import NAMES, K, fold

LOSSES = ["QuerySoftMax", "Logloss"]


def check_device(device):
    if device == "GPU" and not get_gpu_device_count():
        raise SystemExit("CatBoost cannot see a GPU. Check nvidia-smi or pass --device CPU.")


def packed(values, sizes, pad, width=K):
    """A rectangular view with explicit padding, including rows with zero candidates."""
    a = np.full((len(sizes), width), pad, dtype=values.dtype)
    valid = np.arange(width)[None, :] < sizes[:, None]
    a[valid] = values.reshape(-1)
    return a


def metrics(m, y, score):
    # IDCG and Recall use ALL labels, even when the generator misses every target.
    relevant, sizes = m[:, 1], m[:, 2]
    if np.any(relevant < 1):
        raise ValueError("Evaluation requires nonempty relevant sets")
    labels = packed(y, sizes, 0)
    pred = packed(score, sizes, -np.inf)
    top = np.argsort(-pred, kind="stable", axis=1)[:, :10]
    discounts = 1 / np.log2(np.arange(2, 12))
    dcg = np.take_along_axis(labels, top, axis=1) @ discounts
    ideal = discounts.cumsum()[np.minimum(10, relevant) - 1]
    return {
        "queries": len(m),
        "ndcg@10": float(np.mean(dcg / ideal)),
        "recall@100": float(np.mean(labels.sum(axis=1) / relevant)),
        "hit_rate@100": float(np.mean(labels.any(axis=1))),
    }


def train_pool(folds, threads):
    # A ranking query needs a positive AND a negative example. Never append a
    # missed positive to its candidates, and never drop such queries in evaluation.
    xs, ys, groups = [], [], []
    for x, y, m in folds:
        sizes = m[:, 2]
        ends = np.cumsum(sizes)
        cumulative = np.r_[0, np.cumsum(y, dtype=np.int32)]
        positives = np.diff(cumulative[np.r_[0, ends]])
        use = (positives > 0) & (positives < sizes)
        keep = np.repeat(use, sizes)
        xs.append(x[keep])
        ys.append(y[keep])
        groups.append(sizes[use])
    sizes = np.concatenate(groups)
    if not len(sizes):
        raise ValueError("No trainable query groups")
    group_id = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    xx = np.concatenate(xs)
    del xs
    print(f"Training on {len(sizes):,} groups, {len(xx):,} candidates", flush=True)
    return Pool(
        xx, np.concatenate(ys), group_id=group_id, feature_names=NAMES, thread_count=threads
    )


def fit(folds, device, threads, iterations, single=False):
    pool = train_pool(folds, threads)
    params = {
        "task_type": device,
        "iterations": iterations,
        "learning_rate": 0.085,
        "border_count": 64,
        "thread_count": threads,
        "allow_writing_files": False,
        "verbose": 25,
        "random_strength": 0.5,
        "l2_leaf_reg": 5,
    }
    if device == "GPU":
        params.update(devices="0", gpu_ram_part=0.75)
    else:
        params.update(leaf_estimation_method="Newton", leaf_estimation_iterations=1)
    models = []
    for j, loss in enumerate(LOSSES[:1] if single else LOSSES):
        print(f"{loss} on {device}", flush=True)
        cls = CatBoostRanker if j == 0 else CatBoostClassifier
        model = cls(**params, loss_function=loss, random_seed=2026 + j, depth=7 - j)
        model.fit(pool)
        models.append(model)
    return models


def predict(models, x, threads):
    result = []
    pool = Pool(x, feature_names=NAMES, thread_count=threads)
    for model in models:
        kw = {} if isinstance(model, CatBoostRanker) else {"prediction_type": "RawFormulaVal"}
        result.append(model.predict(pool, thread_count=threads, **kw))
    return result


def train(index, work, out, days, device, threads, iterations, single):
    check_device(device)
    start = time.monotonic()
    folds = [fold(index, work, day, threads) for day in range(1, days + 1)]
    x, y, m = folds[0]
    valid_models = fit(folds[1:], device, threads, iterations, single)
    scores = predict(valid_models, x, threads)
    report = {
        "validation_day": -1,
        "train_days": [-d for d in range(2, days + 1)],
        "device": device,
        "iterations": iterations,
        "retrieval": metrics(m, y, x[:, 0]),
        "rankers": {},
    }
    for loss, s in zip(LOSSES, scores):
        report["rankers"][loss] = metrics(m, y, s)["ndcg@10"]
    if not single:
        report["ensemble"] = metrics(m, y, np.mean(scores, axis=0))
    report["final_model"] = LOSSES[0]
    print(json.dumps(report, indent=2), flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    del valid_models, scores
    gc.collect()
    print("Refitting on all completed windows", flush=True)
    models = fit(folds, device, threads, iterations, True)
    for loss, model in zip(LOSSES, models):
        model.save_model(str(out / f"{loss}.tmp"))
        (out / f"{loss}.tmp").replace(out / f"{loss}.cbm")
    cfg = {
        "names": LOSSES[: len(models)],
        "features": NAMES,
        "index": index.meta["signature"],
        "days": days,
    }
    (out / "models.json").write_text(json.dumps(cfg, indent=2))
    print(f"Training and validation complete in {time.monotonic() - start:.1f}s", flush=True)
    return models


def load_models(index, out):
    cfg = json.loads((out / "models.json").read_text())
    if cfg["features"] != NAMES or cfg["index"] != index.meta["signature"]:
        raise ValueError("Cached models are incompatible. Run training again.")
    models = []
    for name in cfg["names"]:
        cls = CatBoostRanker if name == LOSSES[0] else CatBoostClassifier
        model = cls()
        model.load_model(str(out / f"{name}.cbm"))
        models.append(model)
    return models
