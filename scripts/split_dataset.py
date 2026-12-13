"""Split the downloaded S4E7-style CSV: last 1M rows = holdout, rest = train pool.

Streams in chunks so RAM stays bounded. Also reports data quality.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("data/raw/full.csv")
OUT = Path("data/raw")
TEST_ROWS = 1_000_000
SAMPLE_FRACTION = 0.10  # ~1.05M rows, fits in 7.6 GiB RAM
CHUNK = 400_000

rng = np.random.default_rng(42)
total = sum(1 for _ in open(SRC, "rb")) - 1
train_pool_rows = total - TEST_ROWS
print(f"total data rows: {total}; test rows: {TEST_ROWS}; train pool: {train_pool_rows}", flush=True)

train_path = OUT / "train_sample.csv"
test_path = OUT / "test_holdout.csv"
if train_path.exists():
    train_path.unlink()
if test_path.exists():
    test_path.unlink()

seen = 0
kept_train = 0
stats = {"missing": 0, "pos": 0, "rows": 0, "age_min": 10**9, "age_max": 0}
numeric_cols = ["Region_Code", "Annual_Premium", "Policy_Sales_Channel"]
first_test = True
first_train = True

for chunk in pd.read_csv(SRC, chunksize=CHUNK):
    lo, hi = seen, seen + len(chunk)
    seen = hi
    is_test = np.arange(lo, hi) >= train_pool_rows

    test = chunk.loc[is_test]
    train = chunk.loc[~is_test]

    if len(test):
        test.to_csv(test_path, mode="a", header=first_test, index=False)
        first_test = False

    if len(train):
        keep = rng.random(len(train)) < SAMPLE_FRACTION
        sample = train.loc[keep]
        if len(sample):
            sample.to_csv(train_path, mode="a", header=first_train, index=False)
            first_train = False
        kept_train += int(keep.sum())

    stats["missing"] += int(chunk[["Gender", "Age", "Vehicle_Age", "Vehicle_Damage",
                                  "Annual_Premium", "Policy_Sales_Channel", "Region_Code"]].isna().sum().sum())
    stats["pos"] += int(chunk["Response"].sum())
    stats["rows"] += len(chunk)
    stats["age_min"] = min(stats["age_min"], int(chunk["Age"].min()))
    stats["age_max"] = max(stats["age_max"], int(chunk["Age"].max()))
    print(f"  {seen:,} rows processed; train kept {kept_train:,}", flush=True)

summary = {
    "total_rows": total,
    "train_pool_rows": train_pool_rows,
    "test_rows": TEST_ROWS,
    "train_sampled_rows": kept_train,
    "sample_fraction": SAMPLE_FRACTION,
    "missing_values": stats["missing"],
    "positive_rate": stats["pos"] / stats["rows"],
    "age_min": stats["age_min"],
    "age_max": stats["age_max"],
}
Path("data/raw/split-summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
