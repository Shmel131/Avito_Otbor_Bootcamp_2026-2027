"""Full slates, conditional revisit/discovery experts and a list context network."""

import i2i
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from final_model import DIM, FEATURES, N_STATIC, STEP_DIM, WINDOW, History, objective

COLUMNS = FEATURES + i2i.boost_features
SEEN = FEATURES.index("seen")
WIDE = N_STATIC + len(i2i.boost_features)
TREE_COLUMNS = np.r_[0:N_STATIC, DIM - 1 : len(COLUMNS)]


def recipes():
    # All members learn on complete, unsampled lists.
    designs = [
        # routing, seed, hidden units, history, dropout, pair, auxiliary, norm, lr
        ("cross", 8081, 256, "none", 0.18, 0.65, 0, "idcg", 0.00085),
        ("tree", 731, 0, "none", 0, 0, 0, "mean", 0),
        ("experts", 3701, 192, "none", 0.14, 0.45, 0.13, "idcg", 0.0011),
        ("nested", 1337, 224, "pool", 0.17, 0.24, 0.22, "mean", 0.0009),
        ("experts", 855, 192, "pool", 0.19, 0.35, 0.15, "mean", 0.0009),
        ("nested", 842, 192, "none", 0.13, 0.65, 0.06, "idcg", 0.001),
        ("cross", 1453, 224, "pool", 0.16, 0.15, 0.19, "mean", 0.00095),
        ("cross", 9134, 256, "none", 0.16, 0.5, 0.06, "idcg", 0.0009),
    ]
    keys = ["kind", "seed", "hidden", "history", "drop", "pair", "aux", "norm", "lr"]
    return [dict(zip(keys, row)) for row in designs]


def stats(blocks, seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [p.x[rng.integers(len(p.x), size=min(8192, len(p.x)))] for p in blocks]
    ).astype("f4")
    x = np.sign(x) * np.log1p(abs(x))
    return torch.tensor(x.mean(0)), torch.tensor(x.std(0).clip(0.035))


class InterestNet(nn.Module):
    def __init__(self, spec, categories, norm=None):
        super().__init__()
        self.kind = spec["kind"]
        self.history = spec["history"]
        mu, sd = (
            norm
            if norm is not None
            else (torch.zeros(len(COLUMNS)), torch.ones(len(COLUMNS)))
        )
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        h = spec["hidden"]
        d = spec["drop"]
        self.cat = nn.Embedding(categories, 16)
        if self.history != "none":
            self.encode = History(self.history)
        # Padding keeps GEMM dimensions divisible by 8 on Volta.
        inputs = WIDE + 16 + 32 * (self.history != "none")
        self.pad = (-inputs) % 8
        self.project = nn.Linear(inputs + self.pad, h)
        self.stack = nn.Sequential(
            nn.LayerNorm(h),
            nn.Linear(h, 2 * h),
            nn.SiLU(),
            nn.Dropout(d),
            nn.Linear(2 * h, h),
        )
        self.normal = nn.LayerNorm(h)
        self.cross = nn.Sequential(
            nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, h)
        )
        self.priority = nn.Linear(h, 8)
        self.value = nn.Linear(h, h)
        self.route = nn.Sequential(
            nn.Linear(2 * h + 2, h), nn.SiLU(), nn.Dropout(d), nn.Linear(h, 2)
        )
        self.match = nn.Linear(2 * h, h)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * h),
            nn.Linear(3 * h, h),
            nn.SiLU(),
            nn.Dropout(d),
            nn.Linear(h, h // 2),
            nn.SiLU(),
            nn.Linear(h // 2, 4),
        )
        self.prior = nn.Parameter(torch.tensor(0.30))

    def forward(self, x, valid):
        b, k, _ = x.shape
        z = x.float()
        z = ((z.sign() * z.abs().log1p() - self.mu) / self.sd).clamp(-10, 10)
        cat = self.cat(x[:, 0, DIM - 1].long())[:, None].expand(-1, k, -1)
        parts = [z[:, :, :N_STATIC], z[:, :, DIM:], cat]
        if self.history != "none":
            seq = z[:, :, N_STATIC : DIM - 1].reshape(b * k, WINDOW, STEP_DIM)
            known = x[:, :, N_STATIC : DIM - 1 : STEP_DIM].reshape(b * k, WINDOW) > 0
            parts.append(self.encode(seq, known).reshape(b, k, -1))
        base = self.project(F.pad(torch.cat(parts, -1), (0, self.pad)))
        h = self.normal(base + self.stack(base))
        h = h + self.cross(h) * h
        seen = x[:, :, SEEN] > 0
        groups = torch.stack((~seen & valid, seen & valid), 2)
        # Separate summary for each type. Mask again after softmax for empty types.
        logit = self.priority(h).float()[:, :, None, :]
        member = groups[:, :, :, None]
        alpha = logit.masked_fill(~member, -1e4).softmax(1) * member
        value = self.value(h).reshape(b, k, 8, -1)
        ctx = torch.einsum("bkgh,bkhd->bghd", alpha, value).flatten(1)
        mix = self.match(ctx)[:, None, :]
        raw = self.head(torch.cat((h, h - mix, h * mix), -1)).float()
        penalty = self.prior * x[:, :, 1].float().log1p()
        both = raw[:, :, :2] - penalty[:, :, None]
        if self.kind == "nested":
            counts = groups.sum(1).float()
            gate = self.route(torch.cat((ctx, counts.log1p()), -1)).float()
            gate = gate.masked_fill(counts == 0, -1e4).log_softmax(1)
            both = both.masked_fill(~groups, -1e4).log_softmax(1) + gate[:, None, :]
        if self.kind == "cross":
            y = both[:, :, 0]
        else:
            y = torch.where(seen, both[:, :, 1], both[:, :, 0])
        return y.masked_fill(~valid, -1e4), raw[:, :, 2:]


def loss_fn(scores, aux, events, valid, rel, correction, spec):
    # No importance correction needed because we retain every retrieved item.
    loss = objective(scores, aux, events, valid, rel, correction, spec)
    if spec["kind"] == "cross":
        # Encourage early precision by contrasting each target with the
        # negative partition, without making multiple positives compete.
        pos = (events & 1).bool() & valid
        neg_lse = torch.logsumexp(scores.masked_fill(pos, -1e4), 1)
        term = (F.softplus(neg_lse[:, None] - scores) * pos).sum(1) / pos.sum(
            1
        ).clamp_min(1)
        loss = 0.65 * loss + 0.35 * term.mean()
    return loss
