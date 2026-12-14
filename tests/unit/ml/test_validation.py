import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier

from vehicle_insurance_prediction_service.ml.validation import (
    cross_validate,
)


def test_cross_validate():
    X = pd.DataFrame(
        {"feature": [10, 20, 30, 40, 50, 60]},
        index=[100, 101, 102, 103, 104, 105],
    )

    y = np.array([0, 0, 1, 0, 1, 1])
    folds = np.array([0, 1, 0, 1, 1, 0])

    model = DummyClassifier(strategy="prior")

    metrics, oof = cross_validate(model, X, y, folds)

    # Размерность результатов
    assert metrics.shape == (2, 9)
    assert metrics.index.tolist() == [0, 1]
    assert oof.shape == (6,)

    # Все наблюдения получили предсказания
    assert np.isfinite(oof).all()

    # Корректность OOF и порядка наблюдений
    np.testing.assert_allclose(
        oof,
        [1 / 3, 2 / 3, 1 / 3, 2 / 3, 2 / 3, 1 / 3],
    )

    # Корректность метрик
    np.testing.assert_allclose(metrics["roc_auc"], 0.5)
    np.testing.assert_allclose(metrics["accuracy"], 1 / 3)

    # Исходная модель осталась необученной
    assert not hasattr(model, "classes_")


def test_cross_validate_invalid_lengths():
    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = [0, 1]
    folds = [0, 1, 0]

    with pytest.raises(ValueError):
        cross_validate(DummyClassifier(), X, y, folds)


def test_cross_validate_missing_folds():
    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = [0, 1, 0]
    folds = [0, 1, np.nan]

    with pytest.raises(ValueError):
        cross_validate(DummyClassifier(), X, y, folds)
