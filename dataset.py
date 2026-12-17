"""Map the four source tables to contiguous, per-market slices for the C++ engine."""

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

KEY = ["microcat_id", "region_id"]
TYPES = {"view": 0, "favorite": 1, "first_text_message": 2}
DAY = 86_400


def requests(data):
    small = pl.read_parquet(data / "requests.parquet")
    extra = pl.read_parquet(data / "requests_extra.parquet")
    for q in (small, extra):
        if q["request_id"].n_unique() != len(q) or any(q.null_count().row(0)):
            raise ValueError("Invalid request table")
    if small.join(extra, on=small.columns, how="anti").height:
        raise ValueError("requests_extra does not contain all Stepik queries")
    return small, extra


def seconds(name):
    # Negative, whole-second offsets in the public release. Never round across a cutoff.
    return (pl.col(name) // 1_000_000).cast(pl.Int32)


def check_offsets(df, name):
    t = df[name]
    if t.null_count() or t.max() > 0 or (t % 1_000_000).max() != 0:
        raise ValueError(f"Expected nonpositive offsets in whole seconds: {name}")


def partition(frame, cols, parts):
    # Keep only defined markets. A null region cannot match a request in this dataset.
    frame = frame.drop_nulls(KEY).sort(KEY, maintain_order=True)
    boundaries = frame.group_by(KEY, maintain_order=True).len()
    if any(frame.select(cols).null_count().row(0)):
        raise ValueError(f"Unexpected null in {cols}")
    block = frame.select(cols).cast(pl.Int32).to_numpy(order="c")
    start = 0
    for cat, region, count in boundaries.iter_rows():
        parts[cat, region].append(block[start : start + count])
        start += count


def dump(parts, markets, path, width):
    offsets = [0]
    with path.open("wb") as out:
        for key in markets:
            arrays = parts.pop(key, [])
            if arrays:
                a = np.concatenate(arrays)
                assert a.dtype == np.int32 and a.shape[1] == width
                a.tofile(out)
                offsets.append(offsets[-1] + len(a))
            else:
                offsets.append(offsets[-1])
    return offsets


def build(data, cache):
    cache.mkdir(exist_ok=True, parents=True)
    meta = cache / "meta.json"
    signature = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ["history", "catalog", "requests", "requests_extra"]:
        file = data / f"{name}.parquet"
        stat = file.stat()
        signature += f"-{stat.st_size}-{stat.st_mtime_ns}"
    if meta.exists() and json.loads(meta.read_text())["signature"] == signature:
        return
    meta.unlink(missing_ok=True)
    start = time.monotonic()
    small, q = requests(data)
    check_offsets(q, "anchor_view_offset_us")
    catalog = pl.read_parquet(data / "catalog.parquet")
    if catalog["item_id"].n_unique() != len(catalog):
        raise ValueError("Duplicate item ID")
    q = q.with_row_index("pos").join(
        catalog, left_on="anchor_item_id", right_on="item_id", how="left"
    )
    if any(q.select(KEY).null_count().row(0)):
        raise ValueError("Missing market for an anchor")
    q = q.with_columns(seconds("anchor_view_offset_us").alias("time"))
    print(f"{len(catalog):,} items, {len(small):,} main and {len(q):,} total requests", flush=True)
    queries, items, logs = defaultdict(list), defaultdict(list), defaultdict(list)
    partition(q, ["pos", "user_id", "anchor_item_id", "time"], queries)
    partition(catalog, ["item_id", "location_id"], items)
    del catalog, q
    source = pq.ParquetFile(data / "history.parquet")
    seen = 0
    for i, batch in enumerate(source.iter_batches(batch_size=2_000_000)):
        h = pl.from_arrow(batch)
        check_offsets(h, "event_time_offset_us")
        h = h.with_columns(
            seconds("event_time_offset_us").alias("time"),
            pl.col("event_type").replace_strict(TYPES, return_dtype=pl.Int32).alias("kind"),
        ).select(*KEY, "user_id", "item_id", "location_id", "time", "kind")
        partition(h, ["user_id", "item_id", "location_id", "time", "kind"], logs)
        seen += len(h)
        if i % 5 == 0:
            print(f"Indexed {seen:,}/{source.metadata.num_rows:,} events", flush=True)
    markets = sorted(set(logs) | set(items))
    info = {"signature": signature, "markets": markets}
    for label, parts, size in [("hist", logs, 5), ("cat", items, 2), ("req", queries, 4)]:
        info[label] = dump(parts, markets, cache / f"{label}.bin", size)
    meta.write_text(json.dumps(info))
    print(f"Indexed {len(markets)} markets in {time.monotonic() - start:.1f}s", flush=True)


class Index:
    def __init__(self, data, cache):
        build(data, cache)
        self.meta = json.loads((cache / "meta.json").read_text())
        self.markets = self.meta["markets"]
        self.files = {
            k: np.memmap(cache / f"{k}.bin", mode="r", dtype=np.int32).reshape(-1, w)
            for k, w in (("hist", 5), ("cat", 2), ("req", 4))
        }

    def get(self, k, market):
        start, end = self.meta[k][market : market + 2]
        return self.files[k][start:end]
