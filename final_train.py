"""Training and selection use two rolling validation panels, never the audit day."""

import copy
import time

import numpy as np
import torch

from experiment import guard
from final_data import device_batches, targets
from final_model import WIDTH, RankNet, norm_stats, objective


def recipes():
    # (family, seed, hidden width, LR, auxiliary weight, pairwise weight, dropout)
    options = [
        ("pool", 131, 160, 0.0011, 0.16, 0.35, 0.14),
        ("gru", 2026, 160, 0.001, 0.12, 0.45, 0.16),
        ("transformer", 858, 192, 0.0009, 0.10, 0.45, 0.14),
        ("pool", 911, 192, 0.0011, 0.05, 0.65, 0.16),
        ("gru", 42, 192, 0.0009, 0.20, 0.30, 0.15),
        ("dense", 107, 160, 0.0012, 0, 0.50, 0.12),
        ("transformer", 404, 160, 0.001, 0.18, 0.25, 0.18),
        ("gru", 819, 224, 0.0008, 0, 0.55, 0.16),
        ("pool", 92, 224, 0.0009, 0.12, 0.15, 0.17),
        ("transformer", 4101, 224, 0.0009, 0, 0.55, 0.18),
        ("gru", 173, 192, 0.0008, 0.10, 0.70, 0.12),
        ("dense", 551, 192, 0.001, 0.20, 0.40, 0.15),
    ]
    return [
        {
            "kind": a,
            "seed": b,
            "hidden": c,
            "lr": d,
            "aux": e,
            "pair": f,
            "drop": g,
            "norm": "mean" if i % 3 == 0 else "idcg",
        }
        for i, (a, b, c, d, e, f, g) in enumerate(options)
    ]


class Metric:
    def __init__(self, panel):
        self.y, self.rel = targets(panel)
        self.discount = 1 / np.log2(np.arange(2, 12))
        self.ideal = self.discount.cumsum()[np.minimum(self.rel, 10) - 1]

    def values(self, pred):
        top = np.argsort(-pred, axis=1, kind="stable")[:, :10]
        return (np.take_along_axis(self.y, top, axis=1) @ self.discount) / self.ideal

    def score(self, pred):
        return float(self.values(pred).mean())

    def report(self, pred):
        order = np.argsort(-pred, axis=1, kind="stable")[:, :100]
        hits = np.take_along_axis(self.y, order, axis=1)
        val = (hits[:, :10] @ self.discount) / self.ideal
        return {
            "queries": len(val),
            "ndcg@10": float(val.mean()),
            "recall@100": float((hits.sum(1) / self.rel).mean()),
            "hit_rate@10": float(hits[:, :10].any(1).mean()),
        }


@torch.inference_mode()
def probability(model, x, mask, args):
    with torch.autocast(args.dev.type, dtype=torch.float16, enabled=args.amp):
        score, _ = model(x, mask)
    return score.float().softmax(1) * mask


def predict(model, panel, args):
    model.eval()
    out = np.zeros((len(panel.m), WIDTH), np.float32)
    start = 0
    for x, mask, m in panel.chunks(args.infer_batch, args.dev):
        val = probability(model, x, mask, args).cpu().numpy()
        out[start : start + len(m), : val.shape[1]] = val
        start += len(m)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite validation values")
    return out


def fit(
    spec,
    bank,
    hours,
    valid,
    args,
    epochs,
    *,
    network=RankNet,
    statistics=norm_stats,
    batcher=device_batches,
    loss_fn=objective,
):
    seed = spec["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stats = statistics([bank[h] for h in hours], seed)
    model = network(spec, args.categories, stats).to(args.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    history = []
    best = -1
    best_epoch = 0
    best_pred = None
    metrics = [Metric(v) for v in valid]
    for ep in range(1, epochs + 1):
        guard(args, args.reserve)
        start = time.monotonic()
        rate = spec["lr"] * (0.56 + 0.44 * np.cos((ep - 1) * np.pi / args.epochs))
        opt.param_groups[0]["lr"] = rate
        model.train()
        running = torch.zeros((), device=args.dev)
        count = 0
        for x, mask, events, rel, corr in batcher(bank, hours, args, rng):
            if count % 64 == 0:
                guard(args, args.reserve)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.dev.type, dtype=torch.float16, enabled=args.amp):
                scores, aux = model(x, mask)
            loss = loss_fn(scores, aux, events, mask, rel, corr, spec)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            running += loss.detach()
            count += 1
        mean = float(running.item() / count)
        if not np.isfinite(mean):
            raise ArithmeticError("Nonfinite training loss")
        row = {"epoch": ep, "loss": mean}
        if valid:
            pred = [predict(model, v, args) for v in valid]
            scores = [m.score(p) for m, p in zip(metrics, pred)]
            score = float(np.mean(scores))
            row.update({"scores": scores, "mean_ndcg": score})
            if score > best:
                best = score
                best_epoch = ep
                best_pred = pred
                best_state = copy.deepcopy(model.state_dict())
        row["seconds"] = round(time.monotonic() - start, 2)
        history.append(row)
        label = "tune" if valid else "refit"
        print(label, spec["kind"], seed, row, flush=True)
        if valid and ep - best_epoch >= 3:
            break
    if valid:
        model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_pred, history


def combine(preds, weights):
    out = np.zeros_like(preds[0])
    for w, p in zip(weights, preds):
        if w:
            out += p * np.float32(w)
    return out


def choose(preds, models, valid):
    # Low-dimensional grid. Prefer the uniform ensemble within 0.00015.
    n = len(preds)
    basis = np.eye(n)
    uniform = basis.mean(0)
    groups = [uniform]
    for family in sorted({s["kind"] for s in models}):
        group = np.array([s["kind"] == family for s in models], dtype=float)
        groups.append(group / group.sum())
    groups.extend(basis)
    weights = [uniform] + [(uniform + w) * 0.5 for w in groups[1:]] + groups[1:]
    metrics = [Metric(v) for v in valid]
    results = []
    for w in weights:
        days = [m.score(combine(p, w)) for m, p in zip(metrics, zip(*preds))]
        results.append((float(np.mean(days)), days, w.tolist()))
    top = max(r[0] for r in results)
    return next(r for r in results if r[0] >= top - 0.00015)
