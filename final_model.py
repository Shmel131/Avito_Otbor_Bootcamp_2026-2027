"""Graph path encoders and a multi-task listwise ranker."""

import math

import i2i
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = i2i.graph_features
DIM = len(FEATURES)
N_STATIC = FEATURES.index("step_0_exists")
WINDOW, STEP_DIM = 10, 16
assert DIM == N_STATIC + WINDOW * STEP_DIM + 1
HEAD = 72
SAMPLE = 144
WIDTH = 448


def norm_stats(blocks, seed):
    rng = np.random.default_rng(seed)
    sample = np.concatenate(
        [
            b.x.reshape(-1, DIM)[
                rng.integers(b.x.size // DIM, size=min(4096, b.x.size // DIM)), :-1
            ]
            for b in blocks
            if len(b.x)
        ]
    ).astype("f4")
    sample = np.sign(sample) * np.log1p(np.abs(sample))
    return torch.from_numpy(sample.mean(0)), torch.from_numpy(sample.std(0).clip(0.07))


class History(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(STEP_DIM, 32), nn.SiLU(), nn.LayerNorm(32))
        if kind == "gru":
            self.gru = nn.GRU(32, 32, batch_first=True)
        elif kind == "transformer":
            self.pos = nn.Parameter(0.04 * torch.randn(1, WINDOW, 32))
            self.qkv = nn.Linear(32, 96)
            self.out = nn.LayerNorm(32)
        else:
            self.gate = nn.Linear(32, 1)

    def forward(self, z, mask):
        # The first step is the latest distinct item. Padding precedes the
        # first valid event when read in chronological order by the GRU.
        z = self.embed(z) * mask.unsqueeze(-1)
        if self.kind == "gru":
            # Limit the cuDNN mini-batch dimension on large inference batches.
            with torch.autocast(z.device.type, enabled=False):
                h = torch.cat(
                    [self.gru(t.flip(1).float())[1][0] for t in z.split(24576)]
                )
        elif self.kind == "transformer":
            q, k, v = (
                self.qkv(z + self.pos)
                .view(-1, WINDOW, 3, 4, 8)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            weights = (q[:, :, :1] @ k.transpose(-1, -2)).float() / math.sqrt(8)
            weights = weights.masked_fill(~mask[:, None, None, :], -1e4).softmax(-1)
            h = self.out((weights @ v).reshape(-1, 32) + z[:, 0])
        else:
            w = self.gate(z).squeeze(-1).float().masked_fill(~mask, -1e4).softmax(1)
            h = (w.unsqueeze(-1) * z).sum(1)
        return h * mask.any(1, keepdim=True)


class RankNet(nn.Module):
    def __init__(self, spec, categories, stats=None):
        super().__init__()
        self.kind = spec["kind"]
        width = spec["hidden"]
        drop = spec["drop"]
        center, scale = (
            stats if stats is not None else (torch.zeros(DIM - 1), torch.ones(DIM - 1))
        )
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.cat = nn.Embedding(categories, 16)
        d = N_STATIC + 16
        if self.kind != "dense":
            self.encode = History(self.kind)
            d += 32
        self.input = nn.Linear(d, width)
        self.trunk = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(2 * width, width),
        )
        self.gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))
        self.value = nn.Linear(width, width)
        self.cross = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU()
        )
        self.scorer = nn.Sequential(
            nn.LayerNorm(width * 3),
            nn.Linear(width * 3, width),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 3),
        )
        self.prior = nn.Parameter(torch.tensor(0.3))

    def forward(self, x, valid):
        b, k, _ = x.shape
        z = x[:, :, :-1].float()
        z = ((z.sign() * z.abs().log1p() - self.center) / self.scale).clamp(-10, 10)
        cat = self.cat(x[:, 0, -1].long())[:, None].expand(-1, k, -1)
        parts = [z[:, :, :N_STATIC], cat]
        if self.kind != "dense":
            seq = z[:, :, N_STATIC:].reshape(b * k, WINDOW, STEP_DIM)
            known = x[:, :, N_STATIC:-1:STEP_DIM].reshape(b * k, WINDOW) > 0
            parts.append(self.encode(seq, known).reshape(b, k, 32))
        h = self.input(torch.cat(parts, -1))
        h = h + self.trunk(h)
        # Context depends only on a deterministic prefix, identical under
        # training-time negative sampling and complete-list inference.
        trunk = h[:, :HEAD]
        valid_head = valid[:, :HEAD, None]
        weights = (
            self.gate(trunk).float().masked_fill(~valid_head, -1e4).softmax(1)
            * valid_head
        )
        values = self.value(trunk).reshape(*weights.shape, -1)
        context = (weights.unsqueeze(-1) * values).sum(1).flatten(1)[:, None]
        joint = torch.cat([h, h - context, self.cross(h) * context], -1)
        raw = self.scorer(joint).float()
        scores = raw[:, :, 0] - self.prior * x[:, :, 1].float().log1p()
        return scores.masked_fill(~valid, -1e4), raw[:, :, 1:]


def objective(scores, aux, events, valid, relevant, correction, spec):
    target = (events & 1).float()
    n = target.sum(1).clamp(min=1)
    ideal = (1 / torch.arange(2, 12, device=scores.device).float().log2()).cumsum(0)
    idcg = ideal[relevant.long().clamp(1, 10) - 1]
    adjustment = correction[:, None] * (
        torch.arange(scores.size(1), device=scores.device) >= HEAD
    )
    main = -(target * F.log_softmax(scores + adjustment, 1)).sum(1)
    main = main / (n if spec["norm"] == "mean" else idcg)
    # Hard negatives are taken from the model's current top, using true
    # scores, not sampling-adjusted logits, for the discount differences.
    with torch.no_grad():
        best = scores.topk(min(10, scores.shape[1]), 1).indices
        discount = torch.zeros_like(scores)
        v = 1 / torch.arange(2, 2 + best.shape[1], device=scores.device).float().log2()
        discount.scatter_(1, best, v.expand_as(best))
        neg_mask = valid & (target == 0)
        neg = (
            scores.masked_fill(~neg_mask, -1e4)
            .topk(min(16, scores.shape[1]), 1)
            .indices
        )
        d = (discount[:, :, None] - discount.gather(1, neg)[:, None, :]).abs()
        w = d * target[:, :, None] * neg_mask.gather(1, neg)[:, None, :]
    gap = scores.gather(1, neg)[:, None, :] - scores[:, :, None]
    pair = (w * F.softplus(gap)).sum((1, 2)) / (w.sum((1, 2)).clamp_min(1))
    loss = main + spec["pair"] * pair
    if spec["aux"]:
        y = torch.stack([(events & 2) > 0, (events & 4) > 0], dim=2).float()
        lp = F.log_softmax(
            (aux + adjustment[:, :, None]).masked_fill(~valid[:, :, None], -1e4), 1
        )
        extra = -(y * lp).sum(1) / y.sum(1).clamp(min=1)
        loss = loss + spec["aux"] * (extra[:, 0] + 0.7 * extra[:, 1])
    return loss.mean()
