"""Train a PyTorch ranker on temporal folds and produce the two Avito CSV files."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

from check import contains, encode, forbidden, validate
from dataset import Index, requests
from features import NAMES, batches, fold
from neural_model import NeuralRanker, listwise_loss, new_model
from rank import packed
from run import StepikSubset, infer

CPU_REFERENCE = 0.16235909857782488
V100_REFERENCE = 0.1664398895545066
STEPIK_REFERENCE = 0.17593


class Groups:
    def __init__(self, data):
        self.features, self.labels, self.meta = data
        self.offset = np.r_[0, np.cumsum(self.meta[:, 2], dtype=np.int64)]
        label_prefix = np.r_[0, np.cumsum(self.labels, dtype=np.int32)]
        positive = np.diff(label_prefix[self.offset])
        self.train_rows = np.flatnonzero((positive > 0) & (positive < self.meta[:, 2]))

    def make_batch(self, rows, width, device, label=True):
        sizes = np.minimum(self.meta[rows, 2], width)
        col = np.arange(max(1, int(sizes.max())))
        valid = col[None, :] < sizes[:, None]
        flat = (self.offset[rows, None] + col)[valid]
        x = np.zeros((*valid.shape, len(NAMES)), dtype=np.float32)
        x[valid] = self.features[flat]
        y = None
        if label:
            target = np.zeros(valid.shape, dtype=np.float32)
            target[valid] = self.labels[flat]
            y = torch.from_numpy(target).to(device)
        return torch.from_numpy(x).to(device), torch.from_numpy(valid).to(device), y


def device_for(name):
    if name == "CPU":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit(
            "PyTorch не видит CUDA. Проверь nvidia-smi и установку через start_neural.sh."
        )
    device = torch.device("cuda")
    # Check the actual wheel by executing a kernel on Volta before building the cache.
    a = torch.ones((16, 16), device=device)
    assert (a @ a)[0, 0].item() == 16
    print(f"Torch {torch.__version__}, {torch.cuda.get_device_name(device)}", flush=True)
    return device


def score_matrix(model, groups, rows, width, device):
    x, valid, _ = groups.make_batch(rows, width, device, label=False)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
    ):
        values = model(x, valid).masked_fill(~valid, -torch.inf)
    scores = values.cpu().numpy()
    mask = valid.cpu().numpy()
    if not np.isfinite(scores[mask]).all():
        raise ArithmeticError("Non-finite neural ranker scores")
    return scores, mask


def evaluate(model, groups, width, device, batch_size):
    model.eval()
    labels, scores = [], []
    for lo in range(0, len(groups.meta), batch_size):
        rows = np.arange(lo, min(len(groups.meta), lo + batch_size))
        pred, valid = score_matrix(model, groups, rows, width, device)
        size = np.minimum(groups.meta[rows, 2], width)
        flat = (groups.offset[rows, None] + np.arange(pred.shape[1]))[valid]
        labels.append(packed(groups.labels[flat], size, 0, width))
        scores.append(packed(pred[valid], size, -np.inf, width))
    return report_metrics(groups.meta[:, 1], np.concatenate(labels), np.concatenate(scores))


def report_metrics(relevant, labels, scores):
    ranks = np.argsort(-scores, kind="stable", axis=1)[:, :10]
    discounts = 1.0 / np.log2(np.arange(2, 12))
    dcg = np.take_along_axis(labels, ranks, axis=1) @ discounts[: ranks.shape[1]]
    ideal = discounts.cumsum()[np.minimum(10, relevant) - 1]
    hits = labels.sum(1)
    return {
        "ndcg@10": float(np.mean(dcg / ideal)),
        "recall": float(np.mean(hits / relevant)),
        "hit_rate": float(np.mean(hits > 0)),
    }


def retrieval_metrics(groups, width):
    labels = packed(groups.labels, groups.meta[:, 2], 0, width)
    scores = np.broadcast_to(-np.arange(width), labels.shape)
    first = min(100, width)
    return {
        "top100": report_metrics(groups.meta[:, 1], labels[:, :first], scores[:, :first]),
        f"top{width}": report_metrics(groups.meta[:, 1], labels, scores),
    }


def train_epoch(model, optimizer, scaler, groups, width, batch_size, rng, device):
    model.train()
    shuffled_batches = []
    for group in groups:
        rows = rng.permutation(group.train_rows)
        shuffled_batches.extend(
            (group, rows[lo : lo + batch_size]) for lo in range(0, len(rows), batch_size)
        )
    if not shuffled_batches:
        raise ValueError("No training queries have both a positive and a negative")
    loss_total = torch.zeros((), device=device)
    for index in rng.permutation(len(shuffled_batches)):
        group, rows = shuffled_batches[index]
        rows = np.sort(rows)
        x, valid, target = group.make_batch(rows, width, device)
        relevant = torch.from_numpy(group.meta[rows, 1]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            scores = model(x, valid)
        loss = listwise_loss(scores, target, valid, relevant)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        loss_total += loss.detach()
    result = (loss_total / len(shuffled_batches)).item()
    if not np.isfinite(result):
        raise ArithmeticError("Non-finite training loss")
    return result


def fit(folds, valid, categories, width, args, device, epochs):
    model = new_model(folds, args.seed, categories, device, args.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = np.random.default_rng(args.seed)
    groups = [Groups(f) for f in folds]
    steps = max(2, args.epochs)
    trajectory = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        # Use the same schedule for validation and the final refit.
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr * (
                0.25 + 0.75 * (1 + np.cos(np.pi * (epoch - 1) / steps)) / 2
            )
        loss = train_epoch(model, optimizer, scaler, groups, width, args.batch_size, rng, device)
        metrics = {}
        if valid is not None:
            metrics = evaluate(model, valid, width, device, args.batch_size)
        trajectory.append({"epoch": epoch, "loss": loss, **metrics})
        ndcg = f", NDCG@10={metrics['ndcg@10']:.6f}" if metrics else ""
        print(
            f"top{width} epoch {epoch}/{epochs}: loss={loss:.5f}{ndcg} ({time.monotonic() - start:.1f}s)",
            flush=True,
        )
    return model, trajectory


def train(index, args, device):
    # The validation fold is generated once. An optional second experiment
    # trains a separate model on the first 100 candidates from those same folds.
    folds = [
        fold(index, args.work, day, args.threads, args.candidates)
        for day in range(1, args.days + 1)
    ]
    valid = Groups(folds[0])
    categories = len({m[0] for m in index.markets})
    report = {
        "validation_day": -1,
        "train_days": [-d for d in range(2, args.days + 1)],
        "queries": len(valid.meta),
        "device": args.device,
        "seed": args.seed,
        "hidden": args.hidden,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "retrieval": retrieval_metrics(valid, args.candidates),
        "rankers": {},
    }
    if (
        len(valid.meta) == 9975
        and abs(report["retrieval"]["top100"]["ndcg@10"] - 0.15049886039737684) < 1e-10
    ):
        report["previous_runs"] = {
            "cpu_local_ndcg@10": CPU_REFERENCE,
            "v100_local_ndcg@10": V100_REFERENCE,
            "stepik_ndcg@10": STEPIK_REFERENCE,
        }
    configurations = [args.candidates]
    if args.compare_100 and args.candidates > 100:
        configurations.insert(0, 100)
    choices = []
    for width in configurations:
        _, history = fit(folds[1:], valid, categories, width, args, device, args.epochs)
        best = max(history, key=lambda epoch: epoch["ndcg@10"])
        report["rankers"][str(width)] = {"best": best, "epochs": history}
        choices.append((best["ndcg@10"], width, best["epoch"]))
    best_ndcg, width, epoch = max(choices, key=lambda result: (result[0], -result[1]))
    report["selected"] = {"candidates": width, "epoch": epoch, "ndcg@10": best_ndcg}
    print(json.dumps(report, indent=2), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.stage == "validate":
        return None
    model, _ = fit(folds, None, categories, width, args, device, epoch)
    checkpoint = {
        "model": model.state_dict(),
        "features": NAMES,
        "index": index.meta["signature"],
        "generated_width": args.candidates,
        "model_width": width,
        "hidden": args.hidden,
        "categories": categories,
    }
    file = args.out / "neural.pt"
    tmp = file.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(file)
    return model, args.candidates, width


def load_checkpoint(index, args, device):
    saved = torch.load(args.out / "neural.pt", map_location=device, weights_only=True)
    if saved["features"] != NAMES or saved["index"] != index.meta["signature"]:
        raise ValueError("Model and input data are incompatible. Train on this dataset first.")
    model = NeuralRanker(
        np.zeros(len(NAMES) - 1), np.ones(len(NAMES) - 1), saved["categories"], saved["hidden"]
    )
    model.load_state_dict(saved["model"])
    return model.to(device), saved["generated_width"], saved["model_width"]


def scorer_for(args, model, width, device):
    model.eval()

    def score_batch(_models, x, ids, meta, users, blocked, _threads):
        group = Groups((x, np.zeros(len(x), dtype=np.uint8), meta))
        results = []
        for lo in range(0, len(meta), args.batch_size):
            rows = np.arange(lo, min(len(meta), lo + args.batch_size))
            scores, valid = score_matrix(model, group, rows, width, device)
            flat = (group.offset[rows, None] + np.arange(scores.shape[1]))[valid]
            options = np.zeros(scores.shape, dtype=np.int32)
            options[valid] = ids[flat].ravel()
            keys = encode(np.repeat(users[meta[rows, 0]], valid.sum(1)), options[valid])
            blocked_mask = np.zeros(valid.shape, dtype=bool)
            blocked_mask[valid] = contains(blocked, keys)
            scores[blocked_mask] = -np.inf
            top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
            for values, present in zip(
                np.take_along_axis(options, top, 1), np.isfinite(np.take_along_axis(scores, top, 1))
            ):
                results.append(" ".join(map(str, values[present])))
        return results

    return score_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--work", type=Path, default=Path("work_neural"))
    p.add_argument("--index-cache", type=Path)
    p.add_argument("--out", type=Path, default=Path("out_neural"))
    p.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    p.add_argument("--device", choices=["CPU", "GPU"], default="GPU")
    p.add_argument("--days", type=int, default=6, choices=range(2, 22), metavar="2..21")
    p.add_argument("--candidates", type=int, default=220)
    p.add_argument("--compare-100", action="store_true")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0015)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--full", action="store_true", help="Produce answer_extra.csv as well as the Stepik file"
    )
    p.add_argument(
        "--stage", choices=["all", "validate", "train", "predict", "check"], default="all"
    )
    args = p.parse_args()
    if not (
        100 <= args.candidates <= 400
        and min(args.epochs, args.batch_size, args.threads, args.hidden) > 0
        and args.lr > 0
    ):
        p.error("Use 100–400 candidates and positive training parameters")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage != "check":
        torch.set_num_threads(args.threads)
        device = device_for(args.device)
        idx = Index(args.data, args.index_cache or args.work / "cache")
        trained = (
            load_checkpoint(idx, args, device)
            if args.stage == "predict"
            else train(idx, args, device)
        )
        if args.stage in ("train", "validate"):
            return
        model, generated_width, width = trained
        small, extra = requests(args.data)
        source = idx if args.full else StepikSubset(idx, small, extra)
        infer(
            batches(source, 0, args.threads, generated_width),
            [],
            small,
            extra,
            forbidden(args.data),
            args.out,
            args.threads,
            not args.full,
            scorer=scorer_for(args, model, width, device),
        )
    checked = validate(args.data, args.out, main_only=not args.full)
    (args.out / ("check.json" if args.full else "check_main.json")).write_text(
        json.dumps(checked, indent=2) + "\n"
    )
    print(f"Verified: {checked}", flush=True)


if __name__ == "__main__":
    main()
