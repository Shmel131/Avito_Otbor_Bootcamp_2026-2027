"""In-memory training panels. No fold matrices are saved to disk."""

import time
from dataclasses import dataclass

import numpy as np
import torch

from features import batches
from final_model import DIM, HEAD, SAMPLE, WIDTH
from rank import packed


def half(x):
    # Clip the unbounded raw counters and second offsets before FP16 storage.
    return np.clip(x, -65000, 65000).astype(np.float16)


@dataclass
class Panel:
    x: np.ndarray
    events: np.ndarray
    m: np.ndarray
    correction: np.ndarray | None = None
    cached: torch.Tensor | None = None

    @property
    def nbytes(self):
        return self.x.nbytes + self.events.nbytes + self.m.nbytes

    def chunks(self, batch, device):
        offset = 0
        for lo in range(0, len(self.m), batch):
            m = self.m[lo : lo + batch]
            n = int(m[:, 2].sum())
            k = max(1, int(m[:, 2].max()))
            mask = np.arange(k) < m[:, 2, None]
            if self.cached is not None:
                yield (
                    self.cached[lo : lo + len(m), :k],
                    torch.from_numpy(mask).to(device),
                    m,
                )
                continue
            values = np.zeros((*mask.shape, self.x.shape[-1]), np.float16)
            values[mask] = self.x[offset : offset + n]
            offset += n
            yield (
                torch.from_numpy(values).to(device),
                torch.from_numpy(mask).to(device),
                m,
            )


def sample(x, events, m, rng):
    """Fixed head plus a random tail. Always retain message positives."""
    if not len(m):
        return None
    events = events.reshape(-1)
    starts = np.r_[0, np.cumsum(m[:, 2], dtype=np.int64)]
    hits = np.diff(np.r_[0, (events & 1).cumsum(dtype=np.int32)][starts])
    rows = (hits > 0) & (hits < m[:, 2]) & (hits <= SAMPLE - HEAD)
    if not rows.any():
        return None
    meta = m[rows].copy()
    starts = starts[:-1][rows]
    sizes = meta[:, 2].copy()
    k = min(WIDTH, max(SAMPLE, int(sizes.max())))
    col = np.arange(k)
    valid = col < sizes[:, None]
    flat = (starts[:, None] + col).clip(max=len(events) - 1)
    positive = ((events[flat] & 1) > 0) & valid
    head = col < HEAD
    # No positive is labelled by its position: order is restored after sampling.
    priority = rng.random(flat.shape, dtype=np.float32)
    priority[head[None, :] | positive] = -1
    priority[~valid] = 2
    idx = np.argpartition(priority, SAMPLE - 1, axis=1)[:, :SAMPLE]
    idx.sort(axis=1)
    keep = idx < sizes[:, None]
    take = (starts[:, None] + idx)[keep]
    X = np.zeros((*idx.shape, DIM), np.float16)
    Y = np.zeros(idx.shape, np.uint8)
    X[keep] = half(x[take])
    Y[keep] = events[take]
    tail_hits = positive[:, HEAD:].sum(1)
    ratio = np.maximum(
        1, (sizes - HEAD - tail_hits) / np.maximum(1, SAMPLE - HEAD - tail_hits)
    )
    meta[:, 2] = np.minimum(sizes, SAMPLE)
    return Panel(X, Y, meta, np.log(ratio).astype("f4"))


def make_panel(index, h, args):
    start = time.monotonic()
    training = []
    held = []
    rng = np.random.default_rng(9000 + h)
    for x, _, events, m in batches(
        index, h / 24, args.threads, WIDTH, True, args.buyers
    ):
        if not len(m):
            continue
        if h <= 72:
            held.append((half(x), events.ravel(), m))
        # Bound temporary arrays even for the largest markets.
        start_row = 0
        for lo in range(0, len(m), 512):
            part = m[lo : lo + 512]
            n = int(part[:, 2].sum())
            cut = slice(start_row, start_row + n)
            block = sample(x[cut], events[cut], part, rng)
            if block is not None:
                training.append(block)
            start_row += n
    if not training:
        raise ValueError(f"No training positives for cutoff -{h}h")
    train = Panel(
        *(
            np.concatenate([getattr(p, key) for p in training])
            for key in ("x", "events", "m", "correction")
        )
    )
    full = Panel(*(np.concatenate(a) for a in zip(*held))) if held else None
    print(
        f"-{h}h {len(train.m):,} training lists {train.nbytes / 2**30:.2f} GiB {time.monotonic() - start:.1f}s"
    )
    return train, full


def targets(panel):
    return packed(panel.events & 1, panel.m[:, 2], 0, WIDTH), panel.m[:, 1]


def retrieval(panel):
    labels, rel = targets(panel)
    report = {}
    for k in (100, 220, 280, WIDTH):
        hit = labels[:, :k].sum(1)
        report[str(k)] = {
            "recall": float((hit / rel).mean()),
            "hit_rate": float((hit > 0).mean()),
        }
    return report


def device_batches(bank, hours, args, rng):
    """Reuse GPU-resident arrays for shuffled mini-batches within each time block."""
    for h in rng.permutation(hours):
        block = bank[h]
        size = len(block.m)
        # Slice large snapshots to keep space for recurrent states and optimizer.
        limit = 8192 if args.dev.type == "cuda" else size
        for lo in rng.permutation(np.arange(0, size, limit)):
            sl = slice(lo, min(lo + limit, size))
            x = (
                block.cached[sl]
                if block.cached is not None
                else torch.from_numpy(block.x[sl]).to(args.dev)
            )
            y, m, c = (
                torch.from_numpy(arr[sl]).to(args.dev)
                for arr in (block.events, block.m, block.correction)
            )
            perm = torch.as_tensor(rng.permutation(len(m)), device=args.dev)
            col = torch.arange(SAMPLE, device=args.dev)
            for rows in perm.split(args.batch_size):
                yield x[rows], col < m[rows, 2, None], y[rows], m[rows, 1], c[rows]
            del x, y, m, c


def warm_cache(bank, held, device, budget):
    # Fit the repeated full validation passes in VRAM first, then the most
    # recent training panels. A cache miss always has a CPU equivalent.
    remaining = budget
    for p in [held[h] for h in (72, 48, 24)] + list(bank.values()):
        dense = p.correction is not None
        size = p.x.nbytes if dense else len(p.m) * WIDTH * DIM * 2
        if p.cached is not None:
            remaining -= size
            continue
        if size > remaining:
            continue
        if dense:
            p.cached = torch.from_numpy(p.x).to(device)
        else:
            values = torch.zeros(
                (len(p.m), WIDTH, DIM), dtype=torch.float16, device=device
            )
            offset = 0
            for x, _, m in p.chunks(128, device):
                values[offset : offset + len(m), : x.shape[1]] = x
                offset += len(m)
            p.cached = values
        remaining -= size
    print(f"Panel cache {(budget - remaining) / 2**30:.2f} GiB on {device}")


def drop_cache(bank, held):
    for p in list(bank.values()) + list(held.values()):
        p.cached = None
