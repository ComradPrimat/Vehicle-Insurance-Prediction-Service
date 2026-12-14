import numpy as np
import pandas as pd

from numpy.typing import ArrayLike
from sklearn.base import clone
from joblib import Parallel, delayed

from .metrics import evaluate


def _fit_fold(
    model,
    X_train,
    X_val,
    y_train,
    y_val,
    threshold,
):
    estimator = clone(model)

    estimator.fit(X_train, y_train)

    y_proba = estimator.predict_proba(X_val)[:, 1]

    metrics = evaluate(y_val, y_proba, threshold)

    return metrics, y_proba


def cross_validate(
    model,
    X: pd.DataFrame,
    y: ArrayLike,
    folds: ArrayLike,
    threshold: float = 0.5,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, np.ndarray]:

    y = np.asarray(y)
    folds = np.asarray(folds)

    if not (len(X) == len(y) == len(folds)):
        raise ValueError("X, y and folds must have equal lengths")

    if pd.isna(folds).any():
        raise ValueError("Fold assignments must not be missing")

    unique_folds = np.unique(folds)

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
    )(
        delayed(_fit_fold)(
            model,
            X.iloc[folds != fold],
            X.iloc[folds == fold],
            y[folds != fold],
            y[folds == fold],
            threshold,
        )
        for fold in unique_folds
    )

    fold_metrics = []
    oof = np.full(len(X), np.nan, dtype=np.float64)

    for fold, (metrics, y_proba) in zip(unique_folds, results):
        val_mask = folds == fold
        oof[val_mask] = y_proba

        fold_metrics.append({
            "fold": fold,
            **metrics,
        })

    return pd.DataFrame(fold_metrics).set_index("fold"), oof
