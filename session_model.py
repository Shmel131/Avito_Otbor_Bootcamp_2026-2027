"""Contextual ranking with four learned summaries of the candidate set."""

import torch
from torch import nn

from neural_model import NeuralRanker


class SessionRanker(NeuralRanker):
    """Each head pools its own competitors, then crosses them with each listing."""

    def __init__(self, center, scale, categories, hidden=160):
        super().__init__(center, scale, categories, hidden)
        self.gates = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4))
        self.value = nn.Linear(hidden, hidden)
        self.cross = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x, valid):
        cat = self.category(x[:, 0, -1].long())[:, None].expand(-1, x.size(1), -1)
        z = x[:, :, :-1]
        z = ((z.sign() * z.abs().log1p() - self.center) / self.scale).clamp(-12, 12)
        h = self.input(torch.cat((z, cat), -1))
        h = h + self.block(h)
        mask = valid[:, :, None]
        a = self.gates(h).float().masked_fill(~mask, -1e4).softmax(1) * mask
        v = self.value(h).reshape(*a.shape, -1)
        context = (a.unsqueeze(-1) * v).sum(1).flatten(1)[:, None].expand_as(h)
        joint = torch.cat((h, h - context, self.cross(h) * context), -1)
        return self.head(joint).squeeze(-1).float() - self.prior * x[:, :, 1].log1p()


class Blend(nn.Module):
    """A mixture of probabilities. A narrow model has zero mass outside its list."""

    def __init__(self, models, widths, weights):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.widths, self.weights = widths, weights

    def forward(self, x, valid):
        out = torch.zeros_like(x[:, :, 0], dtype=torch.float32)
        for model, k, weight in zip(self.models, self.widths, self.weights):
            mask = valid[:, :k]
            logits = model(x[:, :k], mask).float().masked_fill(~mask, -1e4)
            out[:, :k] += weight * logits.softmax(1) * mask
        return out
