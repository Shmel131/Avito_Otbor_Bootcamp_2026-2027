"""Regression checks for the full-slate experiment, including prior transfer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import i2i
import numpy as np
import torch

import boost_run
import final_run
from boost_data import Slate
from boost_infer import calibrate, load, restore
from boost_model import COLUMNS, InterestNet, recipes
from check import validate
from final_model import DIM, WIDTH
from test_final import demo


class BoostTests(unittest.TestCase):
    def test_future_and_feature_compatibility(self):
        def sample(future, boost):
            h = np.array(
                [
                    [1, 7, 1, -86495, 0],
                    [1, 7, 1, -86493, 1],
                    [1, 9, 1, -86455, 0],
                    [2, 9, 1, -86500, 0],
                    [2, 15, 1, -86406, 0],
                    [2, 15, 1, -86403, 2],
                    [1, future, 1, -86400, 0],
                    [1, future, 1, -86000, 2],
                ],
                "i4",
            )
            return i2i.generate(
                h,
                np.array([[200, 1]], "i4"),
                np.empty((0, 4), "i4"),
                -86400,
                0,
                WIDTH,
                True,
                i2i.BuyerIndex(h),
                boost,
            )

        x, ids, y, m = sample(7, True)
        z, zids, zy, zm = sample(15, True)
        old, oldids, _, _ = sample(7, False)
        self.assertEqual(x.shape[1], len(COLUMNS))
        self.assertEqual(len(COLUMNS), len(set(COLUMNS)))
        for a, b in [(x, z), (ids, zids), (m, zm), (old, x[:, :DIM]), (ids, oldids)]:
            np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(np.array_equal(y, zy))
        self.assertGreater(x[ids[:, 0] == 15, COLUMNS.index("kernel_count")][0], 0)

    def test_padding_and_routes(self):
        torch.set_num_threads(2)
        x = np.zeros((4, len(COLUMNS)), np.float16)
        x[:2, COLUMNS.index("seen")] = 1
        p = Slate(
            x,
            np.array([0, 1, 1, 0], np.uint8),
            np.array([[0, 1, 2], [1, 1, 0], [2, 1, 2]], "i4"),
        )
        xb, mask, y, _ = next(p.groups(3, torch.device("cpu")))
        self.assertEqual(int(y[1].sum()), 0)
        for spec in recipes()[:4]:
            if spec["kind"] == "tree":
                continue
            net = InterestNet(spec, 1)
            raw, _ = net(xb, mask)
            self.assertTrue(torch.isfinite(raw).all())
            self.assertTrue((raw[1] == -10000).all())

    def test_calibration_uses_both_tuning_days(self):
        x = np.zeros((2, len(COLUMNS)), np.float16)
        x[0, COLUMNS.index("seen")] = 1
        meta = np.array([[1, 1, 2]], "i4")
        a = Slate(x, np.array([1, 0], np.uint8), meta)
        b = Slate(x, np.array([0, 1], np.uint8), meta)
        pred = np.zeros((1, WIDTH), np.float32)
        pred[0, :2] = (0.48, 0.52)
        models = [{"tune": [pred, pred]}]
        self.assertGreater(
            calibrate(models, [1], {72: a, 48: a}, [0.63093, 0.63093])[2], 1
        )
        self.assertEqual(calibrate(models, [1], {72: a, 48: b}, [0.63093, 1])[2], 1)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            demo(d)
            common = [
                "test",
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
                "--index-cache",
                str(d / "cache"),
                "--data",
                t,
            ]
            old = d / "old"
            with patch.object(
                sys, "argv", common + ["--out", str(old), "--members", "1"]
            ):
                final_run.main()
            out = d / "out"
            cmd = common + [
                "--out",
                str(out),
                "--members",
                "4",
                "--tree-steps",
                "3",
                "--prior",
                str(old),
                "--compare",
                str(old / "current" / "answer.csv"),
            ]
            with patch.object(sys, "argv", cmd):
                boost_run.main()
            cur = out / "current"
            before = (cur / "answer.csv").read_bytes()
            summary = json.loads((cur / "metrics.json").read_text())
            self.assertIn("vs_final", summary)
            self.assertEqual(len(summary["checks"]["previous"]), 1)
            run = next(out.glob("run_*"))
            self.assertEqual(len(list(run.glob("pair*.pt"))), 4)
            last = json.loads((run / "stage04.json").read_text())
            self.assertLessEqual(last["weights"][-1], 0.75)
            for m in last["members"][:-1]:
                self.assertLessEqual(max(m["tune_train_hours"]), -96)
                self.assertLessEqual(max(m["refit_hours"]), -24)
            tree = load(run / "pair_731.pt")["result"]["model"]
            args = type("Test", (), {"signature": "x", "dev": torch.device("cpu")})()
            self.assertTrue(
                restore(
                    {
                        "features": COLUMNS,
                        "signature": "x",
                        "models": [tree],
                        "weights": [1.0],
                    },
                    args,
                )[1]
            )
            with (
                patch.object(sys, "argv", cmd + ["--resume", str(run)]),
                patch.object(
                    boost_run,
                    "safe_member",
                    side_effect=AssertionError("no refits expected"),
                ),
            ):
                boost_run.main()
            with patch.object(sys, "argv", cmd + ["--extra-only"]):
                boost_run.main()
            self.assertEqual(validate(d, cur)["extra_rows"], 2)
            self.assertEqual(before, (cur / "answer.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
