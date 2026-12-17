"""Listwise recommendation ranker with within-query context."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import NAMES


class NeuralRanker(nn.Module):
    def __init__(self, center, scale, categories, hidden=128):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.category = nn.Embedding(categories, 16)
        self.input = nn.Linear(len(NAMES) - 1 + 16, hidden)
        self.block = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden * 2),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden * 2, hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, 1),
        )
        self.prior = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, valid):
        # Only valid candidates contribute to the pooled context. The last
        # feature is a compact category index, shared by the whole query.
        category = self.category(x[:, 0, -1].long())
        numeric = x[:, :, :-1]
        numeric = numeric.sign() * numeric.abs().log1p()
        numeric = ((numeric - self.center) / self.scale).clamp(-12, 12)
        h = self.input(torch.cat((numeric, category[:, None, :].expand(-1, x.size(1), -1)), -1))
        h = h + self.block(h)
        mask = valid.unsqueeze(-1)
        average = h.masked_fill(~mask, 0).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        peak = h.masked_fill(~mask, -1e4).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, 0)
        context = torch.cat((average, peak), -1).unsqueeze(1).expand(-1, x.size(1), -1)
        score = self.head(torch.cat((h, context), -1)).squeeze(-1).float()
        # A learnable residual for the first-stage order. Its input is finite
        # for both real and padded rows.
        return score - self.prior * x[:, :, 1].log1p()


def listwise_loss(scores, target, valid, relevant):
    scores = scores.float().masked_fill(~valid, -1e4)
    log_prob = F.log_softmax(scores, dim=-1)
    total = target.sum(1).clamp(min=1)
    cross_entropy = -(log_prob * target).sum(1) / total

    # Focus pairwise updates on the hardest negatives. Changes in NDCG@10
    # are the difference in position discounts divided by the full IDCG.
    with torch.no_grad():
        order = scores.argsort(dim=1, descending=True)
        ranks = order.argsort(dim=1)
        discounts = torch.where(ranks < 10, 1 / (ranks + 2).float().log2(), 0)
        top_discount = 1 / torch.arange(2, 12, device=scores.device).float().log2()
        ideal = top_discount.cumsum(0)[relevant.long().clamp(1, 10) - 1]
        hard = (
            scores.masked_fill((target > 0) | ~valid, -1e4)
            .topk(min(24, scores.shape[1]), dim=1)
            .indices
        )
        hard_valid = valid.gather(1, hard) & (target.gather(1, hard) == 0)
        delta = (discounts.unsqueeze(2) - discounts.gather(1, hard).unsqueeze(1)).abs()
        weights = delta * target.unsqueeze(2) * hard_valid.unsqueeze(1) / ideal[:, None, None]
    gaps = scores.gather(1, hard).unsqueeze(1) - scores.unsqueeze(2)
    lambdas = (weights * F.softplus(gaps)).sum((1, 2)) / weights.ne(0).sum((1, 2)).clamp(min=1)
    return (0.65 * cross_entropy + 1.5 * lambdas).mean()


def normalization(folds, seed):
    rng = np.random.default_rng(seed)
    sample = np.concatenate(
        [x[rng.integers(len(x), size=min(len(x), 15_000)), :-1] for x, _, _ in folds if len(x)]
    )
    sample = np.sign(sample) * np.log1p(np.abs(sample))
    return sample.mean(0), sample.std(0).clip(0.08)


def new_model(folds, seed, categories, device, hidden):
    torch.manual_seed(seed)
    center, scale = normalization(folds, seed)
    return NeuralRanker(center, scale, categories, hidden).to(device)
