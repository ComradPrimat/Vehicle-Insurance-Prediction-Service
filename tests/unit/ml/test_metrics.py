import pytest

from vehicle_insurance_prediction_service.ml.metrics import evaluate


def test_evaluate_perfect():
    y_true = [0, 0, 1, 1]
    y_proba = [0.0, 0.0, 1.0, 1.0]

    result = evaluate(y_true, y_proba)

    assert result == pytest.approx({
        "roc_auc": 1.0,
        "average_precision": 1.0,
        "log_loss": 0.0,
        "brier_score": 0.0,
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    })


def test_evaluate_threshold():
    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.3, 0.4, 0.8]

    low = evaluate(y_true, y_proba, threshold=0.4)
    high = evaluate(y_true, y_proba, threshold=0.5)

    assert low["recall"] == 1.0
    assert high["recall"] == 0.5

    assert low["f1"] == 1.0
    assert high["f1"] == pytest.approx(2 / 3)

    assert low["roc_auc"] == high["roc_auc"]
    assert low["log_loss"] == high["log_loss"]
