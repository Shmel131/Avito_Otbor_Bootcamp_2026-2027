"""Small end-to-end tests using real C++ generation and both neural networks."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import i2i
import numpy as np
import polars as pl
import torch

import experiment as e
from check import validate
from session_model import SessionRanker


def dataset(folder):
    n = 60
    cat = pl.DataFrame(
        {
            "item_id": list(range(n)),
            "location_id": [i % 4 for i in range(n)],
            "microcat_id": [1] * n,
            "region_id": [2] * n,
        }
    )
    cat.write_parquet(folder / "catalog.parquet")
    rows = []
    for h in range(24, 169, 12):
        t = -3600 * h
        for j in range(n):
            u = j + 1000 * h
            rows.extend(
                [
                    (u, j, (t - 125) * 10**6, "view"),
                    (u, (j + 1) % n, (t - 10) * 10**6, "view"),
                    (u, j, (t + 30) * 10**6, "first_text_message"),
                ]
            )
    rows.extend([(1, 1, -1000000, "view"), (2, 2, -2000000, "view")])
    history = pl.DataFrame(
        rows,
        schema=["user_id", "item_id", "event_time_offset_us", "event_type"],
        orient="row",
    )
    history.join(cat, on="item_id").write_parquet(folder / "history.parquet")
    req = pl.DataFrame(
        {
            "request_id": ["a", "b"],
            "user_id": [1, 2],
            "anchor_item_id": [1, 2],
            "anchor_view_offset_us": [-1000000, -2000000],
        }
    )
    req.head(1).write_parquet(folder / "requests.parquet")
    req.write_parquet(folder / "requests_extra.parquet")


class TestExperiment(unittest.TestCase):
    def test_prefix_and_edge(self):
        catalog = np.array([[i, 1] for i in range(401)], dtype="i4")
        history = np.array(
            [[i, i, 1, -400, 0] for i in range(401)]
            + [[500, 0, 1, -102, 0], [500, 1, 1, -100, 0], [500, 1, 1, -90, 2]]
            + [[600 + i, 0, 1, -350, 0] for i in range(180)]
            + [[600 + i, 2 + i, 1, -340, 0] for i in range(180)]
            + [[600 + i, 200 + i, 1, -335, 0] for i in range(180)],
            dtype="i4",
        )
        requests = np.array([[0, 999, 0, -1], [1, 998, 0, -1]], dtype="i4")
        _, narrow, _, n = i2i.generate(history, catalog, requests, 0, 0, 220)
        x, wide, _, m = i2i.generate(history, catalog, requests, 0, 0, 280)
        self.assertEqual(n[0, 2], 220)
        self.assertGreater(m[0, 2], 220)
        for j in range(2):
            row = wide.reshape(2, -1)[j]
            np.testing.assert_array_equal(narrow.reshape(2, -1)[j], row[:220])
            self.assertEqual(len(set(row)), len(row))
        self.assertTrue(
            (x[wide.ravel() == 1, i2i.features.index("edge_msg")] > 0).all()
        )
        self.assertEqual((wide.ravel() == 1).sum(), 2)

    def test_padding(self):
        dim = len(e.NAMES) - 1
        model = SessionRanker(np.zeros(dim), np.ones(dim), 1, 32).eval()
        x = torch.zeros((2, 5, dim + 1))
        valid = torch.tensor([[True, True, False, False, False], [False] * 5])
        y = model(x, valid)
        x[~valid] = 100
        x[:, :, -1] = 0
        out = model(x, valid)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(y[valid], out[valid])

    def test_width(self):
        a = (
            np.arange(8),
            np.array([0, 0, 1, 0, 1, 0, 0, 0]),
            np.array([[0, 1, 4], [1, 1, 4]]),
        )
        x, _, m = e.restrict(a, 2, True)
        self.assertEqual(x.tolist(), [4, 5])
        self.assertEqual(m.tolist(), [[1, 1, 2]])

    def test_both_stages(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            dataset(d)
            argv = [
                "experiment.py",
                "--data",
                root,
                "--index-cache",
                str(d / "cache"),
                "--out",
                str(d / "out"),
                "--device",
                "CPU",
                "--threads",
                "2",
                "--days",
                "7",
                "--stride",
                "12",
                "--members",
                "2",
                "--epochs",
                "1",
            ]
            with patch.object(sys, "argv", argv):
                e.main()
            out = d / "out" / "current"
            self.assertEqual(validate(d, out)["extra_rows"], 2)
            self.assertTrue((out / "ensemble.pt").is_file())
            report = json.loads((out / "metrics.json").read_text())
            self.assertLessEqual(max(report["tune_train_hours"]), -72)
            self.assertEqual(max(report["refit_hours"]), -24)
            self.assertEqual(report["checks"]["stepik_rows"], 1)
