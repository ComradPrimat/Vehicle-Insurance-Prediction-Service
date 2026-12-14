import numpy as np
import pandas as pd

from numpy.typing import ArrayLike
from sklearn.base import clone

from .metrics import evaluate


def cross_validate(
    model,
    X: pd.DataFrame,
    y: ArrayLike,
    folds: ArrayLike,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Выполняет кросс-валидацию по заданным фолдам."""

    y = np.asarray(y)
    folds = np.asarray(folds)

    if not (len(X) == len(y) == len(folds)):
        raise ValueError("X, y and folds must have equal lengths")

    if pd.isna(folds).any():
        raise ValueError("Fold assignments must not be missing")

    fold_metrics = []
    oof = np.full(len(X), np.nan, dtype=np.float64)

    for fold in np.unique(folds):
        train_mask = folds != fold
        val_mask = folds == fold

        X_train = X.iloc[train_mask]
        y_train = y[train_mask]

        X_val = X.iloc[val_mask]
        y_val = y[val_mask]

        estimator = clone(model)
        estimator.fit(X_train, y_train)

        y_proba = estimator.predict_proba(X_val)[:, 1]

        metrics = evaluate(y_val, y_proba, threshold)

        fold_metrics.append({
            "fold": fold,
            **metrics,
        })

        oof[val_mask] = y_proba

    return pd.DataFrame(fold_metrics).set_index("fold"), oof
