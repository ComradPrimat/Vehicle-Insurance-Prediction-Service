"""Создание манифеста для кросс-валидации."""

import argparse
from pathlib import Path

import pandas as pd

from vehicle_insurance_prediction_service.ml.data import (
    make_fold_manifest
)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", type=str, default="Response")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    df = pd.read_parquet(args.input)

    manifest = make_fold_manifest(
        df=df,
        target=args.target,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    manifest.to_parquet(
        args.output_dir / "folds.parquet",
        index=False,
        compression="zstd",
    )


if __name__ == "__main__":
    main()
