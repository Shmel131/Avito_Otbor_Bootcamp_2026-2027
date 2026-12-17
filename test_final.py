"""CPU regression tests for graph lookup, sampling, training and restart."""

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

import final_run
from check import validate
from final_data import Panel, drop_cache, sample, warm_cache
from final_model import DIM, FEATURES, HEAD, SAMPLE, WIDTH, RankNet
from final_train import recipes


def demo(root):
    n = 15
    cat = pl.DataFrame(
        {
            "item_id": list(range(n)),
            "microcat_id": [1] * n,
            "region_id": [2] * n,
            "location_id": [j % 2 for j in range(n)],
        }
    )
    cat.write_parquet(root / "catalog.parquet")
    records = []
    for h in range(24, 241, 24):
        for j in range(n):
            t = -h * 3600
            u = h * 1000 + j
            records.extend(
                [
                    (u, j, (t - 90) * 10**6, "view"),
                    (u, (j + 1) % n, (t - 30) * 10**6, "view"),
                    (u, j, (t + 45) * 10**6, "favorite"),
                    (u, j, (t + 90) * 10**6, "first_text_message"),
                ]
            )
    records.extend([(1, 1, -1000000, "view"), (2, 2, -2000000, "view")])
    pl.DataFrame(
        records,
        schema=["user_id", "item_id", "event_time_offset_us", "event_type"],
        orient="row",
    ).join(cat, on="item_id").write_parquet(root / "history.parquet")
    q = pl.DataFrame(
        {
            "user_id": [1, 2],
            "request_id": ["a", "b"],
            "anchor_item_id": [1, 2],
            "anchor_view_offset_us": [-1000000, -2000000],
        }
    )
    q.head(1).write_parquet(root / "requests.parquet")
    q.write_parquet(root / "requests_extra.parquet")


class FinalTests(unittest.TestCase):
    def test_no_future(self):
        cut = -86400
        prefix = [
            [1, 7, 1, cut - 35, 0],
            [1, 10, 1, cut - 10, 0],
            [2, 10, 1, cut - 30, 0],
            [2, 15, 1, cut - 5, 0],
            [3, 20, 1, cut - 50, 0],
        ]

        def snap(target):
            a = np.array(
                prefix
                + [
                    [1, target, 1, cut, 0],
                    [1, target, 1, cut + 5, 1],
                    [1, target, 1, cut + 6, 2],
                    [1, 200, 2, cut + 100, 2],
                ],
                "i4",
            )
            return i2i.generate(
                a,
                np.array([[200, 2]], "i4"),
                np.empty((0, 4), "i4"),
                cut,
                0,
                WIDTH,
                True,
                i2i.BuyerIndex(a),
            )

        x, ids, y, m = snap(7)
        z, ids2, y2, m2 = snap(15)
        np.testing.assert_equal(x, z)
        np.testing.assert_equal(ids, ids2)
        np.testing.assert_equal(m, m2)
        self.assertTrue((x[:, FEATURES.index("all_items")] == 2).all())
        self.assertFalse(np.array_equal(y, y2))
        self.assertEqual(y[ids == 7][0], 7)
        self.assertNotIn(200, ids.ravel())

    def test_two_hops(self):
        # Buyer 2 connects 1 to 2. Buyer 3 connects 2 to 3.
        h = np.array(
            [
                [1, 1, 1, -3, 0],
                [2, 1, 1, -62, 0],
                [2, 2, 1, -60, 0],
                [3, 2, 1, -40, 0],
                [3, 3, 1, -35, 2],
                [1, 4, 1, -12, 2],
            ],
            "i4",
        )
        c = np.array([[i, 1] for i in range(1, 21)], "i4")
        q = np.array([[0, 1, 1, -3], [1, 9, 1, -3]], "i4")
        x, ids, _, m = i2i.generate(h, c, q, 0, 0, WIDTH, True, i2i.BuyerIndex(h))
        self.assertNotIn(4, ids[: m[0, 2], 0])
        self.assertTrue(
            (x[ids[:, 0] == 3, FEATURES.index("graph_second_msg")] > 0).all()
        )
        self.assertEqual(len(set(ids[: m[0, 2], 0])), m[0, 2])

    def test_sampler(self):
        x = np.zeros((WIDTH + 2, DIM), "f4")
        x[:, 0] = np.arange(len(x))
        y = np.zeros(len(x), "u1")
        y[[WIDTH - 1, WIDTH]] = 1
        y[25] = 4
        m = np.array([[0, 1, 0], [1, 1, WIDTH], [2, 1, 2]], "i4")
        p = sample(x, y, m, np.random.default_rng(9))
        self.assertEqual(p.x.shape, (2, SAMPLE, DIM))
        np.testing.assert_equal(p.x[0, :HEAD, 0], np.arange(HEAD))
        self.assertEqual(p.x[0, -1, 0], WIDTH - 1)
        self.assertEqual(p.m[1, 2], 2)
        self.assertTrue((p.events & 1).sum() == 2)

    def test_device_cache(self):
        val = Panel(
            np.arange(5 * DIM, dtype=np.float16).reshape(5, DIM),
            np.zeros(5, "u1"),
            np.array([[0, 1, 0], [1, 1, 3], [2, 1, 2]], "i4"),
        )
        refs = list(val.chunks(2, "cpu"))
        held = {72: val, 48: val, 24: val}
        warm_cache({}, held, "cpu", 2**28)
        for (x, m, _), (a, b, _) in zip(refs, val.chunks(2, "cpu")):
            torch.testing.assert_close(x, a)
            torch.testing.assert_close(m, b)
        drop_cache({}, held)
        self.assertIsNone(val.cached)

    def test_padding(self):
        for s in recipes()[:4] + [recipes()[5]]:
            net = RankNet(s, 1).eval()
            v = torch.tensor([[True, True, False], [False] * 3])
            x = torch.zeros(2, 3, DIM)
            x[0, 0, FEATURES.index("step_0_exists")] = 1
            y = net(x, v)[0]
            x[~v] = 55
            x[:, :, -1] = 0
            z = net(x, v)[0]
            self.assertTrue(torch.isfinite(z).all())
            torch.testing.assert_close(z[v], y[v])

    def test_train_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            demo(d)
            out = d / "out"
            cmd = [
                "final_run.py",
                "--device",
                "CPU",
                "--threads",
                "2",
                "--epochs",
                "1",
                "--days",
                "10",
                "--stride",
                "24",
                "--members",
                "3",
                "--index-cache",
                str(d / "cache"),
                "--data",
                tmp,
                "--out",
                str(out),
            ]
            with patch.object(sys, "argv", cmd):
                final_run.main()
            cur = out / "current"
            before = (cur / "answer.csv").read_bytes()
            info = json.loads((cur / "metrics.json").read_text())
            self.assertEqual(
                min([-h for h in info["members"][0]["tune_train_hours"]]), 96
            )
            run = next(out.glob("run_*"))
            with (
                patch.object(sys, "argv", cmd + ["--resume", str(run)]),
                patch.object(
                    final_run, "fit", side_effect=AssertionError("no retraining")
                ),
            ):
                final_run.main()
            with patch.object(sys, "argv", cmd + ["--extra-only"]):
                final_run.main()
            self.assertEqual(validate(d, cur)["extra_rows"], 2)
            self.assertEqual((cur / "answer.csv").read_bytes(), before)
