"""Последний миллион строк из датасета определен как test
"""
import argparse
from pathlib import Path

import pandas as pd

from vehicle_insurance_prediction_service.ml.data import split_test_tail, cast, clean


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test_size", type=int, default=1_000_000)

    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = clean(df)
    df = cast(df)

    train, test = split_test_tail(df, args.test_size)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(
        args.output_dir / "train.parquet",
        index=False,
        compression="zstd"
    )
    test.to_parquet(
        args.output_dir / "test.parquet",
        index=False,
        compression="zstd"
    )

    print(f"Train + Validation: {len(train)}")
    print(f"Test: {len(test)}")


if __name__ == "__main__":
    main()
