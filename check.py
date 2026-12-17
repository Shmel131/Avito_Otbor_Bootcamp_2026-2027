"""Independent check of both files against raw Parquet data, including moved listings."""

import argparse
import csv
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from dataset import KEY, requests


def contacts(data):
    pairs = []
    src = pq.ParquetFile(data / "history.parquet")
    for batch in src.iter_batches(
        columns=["user_id", "item_id", "event_type"], batch_size=2_000_000
    ):
        p = pl.from_arrow(batch).filter(pl.col("event_type") == "first_text_message")
        pairs.append(p.select("user_id", "item_id"))
    return pl.concat(pairs).unique()


def encode(user, item):
    # Exact, reversible packing of two signed int32 IDs, no float conversions.
    return (np.asarray(user, dtype=np.int32).view(np.uint32).astype(np.uint64) << 32) | np.asarray(
        item, dtype=np.int32
    ).view(np.uint32)


def forbidden(data):
    messages = contacts(data)
    return np.sort(encode(messages["user_id"], messages["item_id"]))


def contains(keys, values):
    if len(keys) == 0:
        return np.zeros_like(values, dtype=bool)
    pos = np.searchsorted(keys, values)
    return keys[np.minimum(pos, len(keys) - 1)] == values


def read_answer(path, expected):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError("Invalid header")
        rows = {}
        for request_id, items in reader:
            parts = items.split()
            if request_id in rows or len(parts) > 10 or len(set(map(int, parts))) != len(parts):
                raise ValueError(f"Duplicate or invalid row {request_id}")
            if " ".join(map(str, map(int, parts))) != items:
                raise ValueError(f"Bad formatting: {request_id}")
            rows[request_id] = items
    if set(rows) != set(expected["request_id"]):
        raise ValueError(f"Wrong request IDs in {path}")
    return rows


def validate(data, out, main_only=False):
    main, extra = requests(data)
    main_path = out / "answer.csv"
    if main_path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv exceeds Stepik's 5 MB limit")
    small = read_answer(main_path, main)
    if main_only:
        rows, extra = small, main
    else:
        rows = read_answer(out / "answer_extra.csv", extra)
    if any(rows[k] != v for k, v in small.items()):
        raise ValueError("Inconsistent answers between files")
    given = pl.Series(
        "results", [rows[k].split() for k in extra["request_id"]], dtype=pl.List(pl.String)
    )
    flat = (
        extra.with_columns(given)
        .explode("results")
        .drop_nulls("results")
        .select("user_id", "anchor_item_id", pl.col("results").cast(pl.Int32).alias("item_id"))
    )
    if (flat["anchor_item_id"] == flat["item_id"]).any():
        raise ValueError("Anchor recommended")
    catalog = pl.read_parquet(data / "catalog.parquet", columns=["item_id", *KEY])
    valid = flat.join(catalog, left_on="anchor_item_id", right_on="item_id", how="inner").join(
        catalog, on=["item_id", *KEY], how="semi"
    )
    if len(valid) != len(flat):
        raise ValueError("Inactive item, wrong category or wrong region")
    previous = contacts(data)
    if flat.join(previous, on=["user_id", "item_id"], how="semi").height:
        raise ValueError("Previously contacted item recommended")
    # A short list is valid only when the market actually runs out of items.
    short = extra.with_columns(given.list.len().alias("n")).filter(pl.col("n") < 10)
    if len(short):
        allowed = (
            short.join(catalog, left_on="anchor_item_id", right_on="item_id")
            .join(catalog, on=KEY)
            .filter(pl.col("anchor_item_id") != pl.col("item_id"))
            .join(previous, on=["user_id", "item_id"], how="anti")
            .group_by("request_id")
            .len()
        )
        if (
            short.join(allowed, on="request_id", how="left")
            .filter(pl.col("len").fill_null(0) != pl.col("n"))
            .height
        ):
            raise ValueError("Short list despite available candidates")
    return {
        "stepik_rows": len(small),
        "stepik_bytes": main_path.stat().st_size,
        "extra_rows": 0 if main_only else len(rows),
        "extra_bytes": 0 if main_only else (out / "answer_extra.csv").stat().st_size,
        "short_lists": int((given.list.len() < 10).sum()),
        "total_items": len(flat),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("out"))
    a = p.parse_args()
    print(validate(a.data, a.out))
