"""Keep ragged slates in host RAM. Stage entire snapshots on the GPU."""

import time
from dataclasses import dataclass

import numpy as np
import torch

from boost_model import COLUMNS
from experiment import guard
from features import batches
from final_data import Panel, half
from final_model import WIDTH


@dataclass
class Slate(Panel):
    def chunks(self, batch, device):
        for x, mask, _, m in self.groups(batch, device):
            yield x, mask, m

    def groups(self, batch, device, rng=None):
        offset = np.r_[0, self.m[:, 2].cumsum(dtype=np.int64)]
        rows = np.arange(len(self.m))
        if rng is not None:
            # Training excludes constant lists. Evaluation retains every user.
            hits = np.diff(np.r_[0, (self.events & 1).cumsum(dtype=np.int32)][offset])
            rows = rng.permutation(rows[(hits > 0) & (hits < self.m[:, 2])])
        if not len(rows):
            return
        x = (
            self.cached
            if self.cached is not None
            else torch.from_numpy(self.x).to(device)
        )
        y = torch.from_numpy(self.events).to(device)
        if not x.shape[0]:
            x = torch.zeros((1, len(COLUMNS)), device=device, dtype=torch.float16)
            y = torch.zeros(1, device=device, dtype=torch.uint8)
        start = torch.from_numpy(offset[:-1][rows]).to(device)
        sizes = torch.from_numpy(self.m[rows, 2]).to(device)
        k = max(1, int(self.m[:, 2].max()))
        col = torch.arange(k, device=device)
        for lo in range(0, len(rows), batch):
            sl = slice(lo, lo + batch)
            pos = (start[sl, None] + col).clamp_max_(len(x) - 1)
            mask = col < sizes[sl, None]
            yield (
                x[pos].masked_fill_(~mask[:, :, None], 0),
                mask,
                y[pos].masked_fill_(~mask, 0),
                self.m[rows[sl]],
            )


def whole_batches(bank, hours, args, rng):
    for h in rng.permutation(hours):
        for x, mask, y, m in bank[h].groups(args.batch_size, args.dev, rng):
            yield (
                x,
                mask,
                y,
                torch.from_numpy(m[:, 1]).to(args.dev),
                torch.zeros(len(m), device=args.dev),
            )


def snapshot(index, h, args):
    t = time.monotonic()
    pieces = []
    for x, _, y, m in batches(
        index, h / 24, args.threads, WIDTH, True, args.buyers, True
    ):
        if not len(m):
            continue
        guard(args, args.reserve)
        y = y.ravel()
        if h > 72:
            offset = np.r_[0, m[:, 2].cumsum(dtype=np.int64)]
            hit = np.diff(np.r_[0, (y & 1).cumsum(dtype=np.int32)][offset])
            keep = (hit > 0) & (hit < m[:, 2])
            if not keep.any():
                continue
            pick = np.repeat(keep, m[:, 2])
            x, y, m = x[pick], y[pick], m[keep]
        pieces.append((half(x), y, m))
    if not pieces:
        raise ValueError(f"no lists at -{h}h")
    v = Slate(*(np.concatenate(col) for col in zip(*pieces)))
    if not np.isfinite(v.x).all():
        raise ArithmeticError("nonfinite features")
    print(
        f"-{h}h {len(v.m):,} lists | {len(v.x):,} rows | {v.nbytes / 2**30:.2f} GiB | {time.monotonic() - t:.1f}s",
        flush=True,
    )
    return v


def warm(bank, args):
    if not args.cache_bytes:
        return
    room = args.cache_bytes - sum(
        p.x.nbytes for p in bank.values() if p.cached is not None
    )
    try:
        for p in bank.values():
            if p.cached is None and p.x.nbytes <= room:
                p.cached = torch.from_numpy(p.x).to(args.dev)
                room -= p.x.nbytes
        print(f"GPU snapshot cache {(args.cache_bytes - room) / 2**30:.2f} GiB")
    except torch.cuda.OutOfMemoryError:
        release(bank)
        args.cache_bytes = 0


def release(bank):
    for p in bank.values():
        p.cached = None
    torch.cuda.empty_cache()
