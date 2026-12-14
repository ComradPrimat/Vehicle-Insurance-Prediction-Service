import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from .metrics import evaluate


def evaluate_test(
    model,
    X_test: pd.DataFrame,
    y_test: ArrayLike,
    threshold: float = 0.5,
) -> tuple[dict[str, float], np.ndarray]:
    """Оценивает обученную модель на независимой тестовой выборке."""

    y_test = np.asarray(y_test)

    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have equal lengths")

    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = evaluate(
        y_test,
        y_proba,
        threshold,
    )

    return metrics, y_proba
