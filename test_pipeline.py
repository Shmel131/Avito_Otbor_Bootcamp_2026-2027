"""Run CPU tests with python -m unittest -v after bash build.sh."""

import tempfile
import unittest
from pathlib import Path

import i2i
import numpy as np
import polars as pl

from check import contains, encode, validate
from dataset import DAY, Index
from features import batches
from rank import metrics
from run import save_csv


def array(data):
    return np.array(data, dtype="i4")


class Pipeline(unittest.TestCase):
    def test_only_active_and_uncontacted(self):
        catalog = array([[11, 4], [-12, 4], [13, 5], [14, 4]])
        history = array(
            [
                [2, 11, 4, -15, 0],
                [2, -12, 4, -20, 1],
                [2, 14, 4, -25, 2],
                [3, 11, 4, -100, 0],
                [3, 99, 4, -70, 2],
                [3, 13, 5, -30, 2],
            ]
        )
        x, ids, _, meta = i2i.generate(history, catalog, array([[0, 2, 11, -15]]), 0, 1, 100)
        self.assertEqual(set(ids.ravel()), {-12, 13})
        self.assertEqual(meta[0, 2], 2)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[ids.ravel() == -12, i2i.features.index("my_like")][0], 1)

    def test_extended_pool_preserves_prefix_and_resets_between_queries(self):
        catalog = array([[item, 1] for item in range(250)])
        history = array([[item, item, 1, -item - 10, 0] for item in range(250)])
        requests = array([[row, 1000 + row, 0, -1] for row in range(8)])
        _, original, _, _ = i2i.generate(history, catalog, requests, 0, 0, 100)
        _, wide, _, meta = i2i.generate(history, catalog, requests, 0, 0, 130)
        self.assertTrue(np.all(meta[:, 2] == 130))
        wide = wide.reshape(-1, 130)
        np.testing.assert_array_equal(wide[:, :100], original.reshape(-1, 100))
        for items in wide:
            self.assertEqual(len(set(items)), 130)
            np.testing.assert_array_equal(items, wide[0])

    def test_future_only_changes_labels(self):
        cut = -DAY
        before = [
            [2, 11, 4, cut - 1, 0],
            [2, 14, 4, cut - 10, 2],
            [2, -13, 4, cut - 20, 0],
            [3, -12, 4, cut - 200, 0],
            [3, 11, 4, cut - 100, 0],
        ]

        def snap(target):
            after = [
                [2, target, 4, cut, 2],
                [2, 11, 4, cut + 1, 2],
                [2, 14, 4, cut + 10, 2],
                [2, 99, 4, cut + DAY - 1, 2],
                [2, 100, 4, cut + DAY, 2],
                [3, 11, 4, cut + 4, 1],
            ]
            return i2i.generate(
                array(before + after), array([[99, 4]]), np.empty((0, 4), "i4"), cut, 0, 100
            )

        x, ids, y, m = snap(-13)
        x2, ids2, y2, m2 = snap(-12)
        np.testing.assert_array_equal(x, x2)
        np.testing.assert_array_equal(ids, ids2)
        np.testing.assert_array_equal(m, m2)
        self.assertEqual(m[0, 1], 2)
        self.assertEqual(set(ids.ravel()), {-12, -13})
        self.assertFalse(np.array_equal(y, y2))

    def test_metrics_include_misses_and_empty_lists(self):
        report = metrics(
            array([[0, 2, 1], [1, 1, 0], [2, 1, 2]]), np.array([1, 0, 1]), np.array([4.0, 3.0, 2.0])
        )
        self.assertAlmostEqual(report["recall@100"], 0.5)
        d = 1 / np.log2(3)
        self.assertAlmostEqual(report["ndcg@10"], (1 / (1 + d) + d) / 3)

    def test_signed_ids(self):
        ids = array([-(2**31), -1, 0, 2**31 - 1])
        keys = np.sort(encode(ids, ids[::-1]))
        self.assertTrue(contains(keys, encode(ids, ids[::-1])).all())
        self.assertFalse(contains(keys, encode(ids, ids)).any())

    def test_market_boundaries_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            items = pl.DataFrame(
                {
                    "item_id": [1, 2, 3, 4],
                    "location_id": [5, 5, 6, 6],
                    "microcat_id": [7, 7, 7, 8],
                    "region_id": [1, 1, 2, 1],
                }
            )
            items.write_parquet(d / "catalog.parquet")
            req = pl.DataFrame(
                {
                    "request_id": ["r1", "r2"],
                    "user_id": [14, 15],
                    "anchor_item_id": [1, 3],
                    "anchor_view_offset_us": [-1000000, -2000000],
                }
            )
            req.head(1).write_parquet(d / "requests.parquet")
            req.write_parquet(d / "requests_extra.parquet")
            h = pl.DataFrame(
                {
                    "user_id": [14, 15, 14],
                    "item_id": [1, 3, 2],
                    "event_time_offset_us": [-1000000, -2000000, -3000000],
                    "event_type": ["view", "view", "first_text_message"],
                    "location_id": [5, 6, 5],
                    "microcat_id": [7, 7, 7],
                    "region_id": [1, 2, 3],
                }
            )
            h.write_parquet(d / "history.parquet")
            index = Index(d, d / "cache")
            groups = list(batches(index, 0, 2))
            self.assertEqual([a[1].ravel().tolist() for a in groups], [[2], []])
            for name, keys in [("answer.csv", ["r1"]), ("answer_extra.csv", ["r1", "r2"])]:
                save_csv(d / name, keys, [""] * len(keys))
            self.assertEqual(validate(d, d)["short_lists"], 2)
            for bad in ("1", "2", "3", "4", "2 2", "666"):
                save_csv(d / "answer.csv", ["r1"], [bad])
                save_csv(d / "answer_extra.csv", ["r1", "r2"], [bad, ""])
                with self.assertRaises(ValueError):
                    validate(d, d)


if __name__ == "__main__":
    unittest.main()
