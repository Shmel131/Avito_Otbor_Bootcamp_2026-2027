"""Reproduce the two-epoch CPU pilot without touching the production run."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import i2i
import numpy as np
import torch

from boost_data import snapshot, whole_batches
from boost_model import InterestNet, loss_fn, recipes, stats
from experiment import load_index
from final_train import Metric, fit


class Sample:
    def __init__(self, index):
        self.index = index
        self.keys = [
            i
            for i, n in enumerate(np.diff(index.meta["hist"]))
            if i % 13 == 0 and n < 350000
        ]
        self.markets = [index.markets[i] for i in self.keys]

    def get(self, kind, j):
        return self.index.get(kind, self.keys[j])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--index-cache", type=Path, default=Path("work/cache"))
    inputs = p.parse_args()
    torch.set_num_threads(4)
    sub = Sample(load_index(inputs.data, inputs.index_cache))
    events = np.concatenate([sub.get("hist", i) for i in range(len(sub.keys))])
    print("Pilot markets", len(sub.keys), "history", len(events))
    # Keep the original CPU pilot's embedding size and seed-dependent initialization.
    args = SimpleNamespace(
        threads=2,
        deadline=time.monotonic() + 3600,
        reserve=0,
        dev=torch.device("cpu"),
        batch_size=64,
        amp=False,
        epochs=2,
        categories=50,
        infer_batch=32,
        buyers=i2i.BuyerIndex(events),
    )
    valid = [snapshot(sub, 48, args)]
    bank = {h: snapshot(sub, h, args) for h in (96, 120, 144, 168)}
    for seed in (3701, 1337, 8081):
        spec = next(s for s in recipes() if s["seed"] == seed)
        _, ep, pred, _ = fit(
            spec,
            bank,
            list(bank),
            valid,
            args,
            2,
            network=InterestNet,
            statistics=stats,
            batcher=whole_batches,
            loss_fn=loss_fn,
        )
        print(spec["kind"], ep, Metric(valid[0]).report(pred[0]))


if __name__ == "__main__":
    main()
