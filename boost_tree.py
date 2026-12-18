"""An independent ranker on unnormalized graph and behaviour features."""

import time

import numpy as np
from catboost import CatBoostRanker, Pool

from boost_model import TREE_COLUMNS
from experiment import guard
from final_model import WIDTH
from rank import packed


def fit_tree(bank, hours, args, spec):
    rng = np.random.default_rng(spec["seed"])
    # Sample whole queries, never individual items within them.
    selected = []
    limit = args.tree_rows // len(hours)
    for h in hours:
        p = bank[h]
        off = np.r_[0, p.m[:, 2].cumsum(dtype=np.int64)]
        pos = np.diff(np.r_[0, (p.events & 1).cumsum(dtype=np.int32)][off])
        perm = rng.permutation(np.flatnonzero((pos > 0) & (pos < p.m[:, 2])))
        rows = np.sort(perm[p.m[perm, 2].cumsum() <= limit])
        if len(rows):
            selected.append((p, rows))
    if not selected:
        raise ValueError("No complete training lists fit the tree budget")
    sizes = np.concatenate([p.m[rows, 2] for p, rows in selected])
    n = int(sizes.sum())
    X = np.empty((n, len(TREE_COLUMNS)), dtype=np.float32, order="F")
    y = np.empty(n, dtype=np.float32)
    j = 0
    for p, rows in selected:
        guard(args, args.reserve)
        keep = np.zeros(len(p.m), bool)
        keep[rows] = True
        take = np.flatnonzero(np.repeat(keep, p.m[:, 2]))
        for a in range(0, len(take), 65536):
            idx = take[a : a + 65536]
            X[j : j + len(idx)] = p.x[np.ix_(idx, TREE_COLUMNS)]
            y[j : j + len(idx)] = p.events[idx] & 1
            j += len(idx)
    groups = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    pool = Pool(X, y, group_id=groups, thread_count=args.threads)
    print(f"QuerySoftMax {len(sizes):,} complete lists {n:,} candidates", flush=True)
    params = {
        "task_type": args.device,
        "loss_function": "QuerySoftMax",
        "iterations": args.tree_steps,
        "depth": 7,
        "learning_rate": 0.067,
        "l2_leaf_reg": 5,
        "border_count": 64,
        "thread_count": args.threads,
        "random_seed": spec["seed"],
        "random_strength": 0.4,
        "allow_writing_files": False,
        "verbose": 50,
    }
    if args.device == "GPU":
        params.update(devices="0", gpu_ram_part=0.72)
    model = CatBoostRanker(**params)
    guard(args, args.reserve)
    model.fit(pool)
    return model


def tree_probs(model, x, m, args):
    flat = np.empty(len(x), dtype=np.float32)
    for lo in range(0, len(x), 131072):
        guard(args)
        block = x[lo : lo + 131072]
        values = np.asarray(block[:, TREE_COLUMNS], dtype=np.float32, order="F")
        flat[lo : lo + len(block)] = model.predict(values, thread_count=args.threads)
    raw = packed(flat, m[:, 2], -1e4, WIDTH)
    prob = np.exp(raw - raw.max(1, keepdims=True))
    prob[np.arange(WIDTH) >= m[:, 2, None]] = 0
    return prob / np.maximum(1e-12, prob.sum(1, keepdims=True))


def tree_member(spec, hours, bank, args):
    start = time.monotonic()
    tree = fit_tree(bank, hours, args, spec)
    saved = [tree_probs(tree, bank[h].x, bank[h].m, args) for h in (72, 48, 24)]
    del tree
    refit = [h - 72 for h in hours]
    tree = fit_tree(bank, refit, args, spec)
    model_path = args.work / "refit.cbm"
    tree.save_model(str(model_path))
    data = model_path.read_bytes()
    model_path.unlink()
    return {
        "info": {
            "spec": spec,
            "tune_train_hours": [-h for h in hours],
            "refit_hours": [-h for h in refit],
            "iterations": args.tree_steps,
            "row_cap": args.tree_rows,
            "seconds": time.monotonic() - start,
        },
        "tune": saved[:2],
        "audit": saved[-1],
        "model": {"spec": spec, "cbm": data},
    }
