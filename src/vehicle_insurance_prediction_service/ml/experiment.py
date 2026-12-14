import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from numpy.typing import ArrayLike
from sklearn.base import clone

from .metrics import evaluate
from .validation import cross_validate


@dataclass
class ExperimentResult:
    run_id: str
    model_uri: str | None
    fold_metrics: pd.DataFrame
    oof_metrics: dict[str, float]
    oof: np.ndarray


def _serialize(value: Any) -> str:
    """Преобразует параметр в строку для MLflow."""
    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return str(value)

    return json.dumps(value, default=str, sort_keys=True)


def run_experiment(
    model,
    X: pd.DataFrame,
    y: ArrayLike,
    folds: ArrayLike,
    *,
    experiment_name: str,
    run_name: str | None = None,
    threshold: float = 0.5,
    n_jobs: int = 1,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
    save_model: bool = True,
    log_oof: bool = False,
    ids: ArrayLike | None = None,
) -> ExperimentResult:
    """Запускает эксперимент и логирует результаты в MLflow."""

    y = np.asarray(y)
    folds = np.asarray(folds)

    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(experiment_name)

    run_tags = {
        "model_class": type(model).__name__,
        **(tags or {}),
    }

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=run_name,
        tags=run_tags,
    ) as run:

        # 1. Логирование параметров

        model_params = {
            f"model.{key}": _serialize(value)
            for key, value in model.get_params(deep=True).items()
            if not hasattr(value, "get_params")
        }

        config_params = {
            f"config.{key}": _serialize(value)
            for key, value in (params or {}).items()
        }

        metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "n_folds": len(np.unique(folds)),
            "threshold": threshold,
            "n_jobs": n_jobs,
            "positive_rate": float(np.mean(y)),
        }

        all_params = {
            **model_params,
            **config_params,
            **{
                key: _serialize(value)
                for key, value in metadata.items()
            },
        }

        # MLflow batch logging ограничен размером пакета.
        items = list(all_params.items())

        for start in range(0, len(items), 100):
            mlflow.log_params(dict(items[start:start + 100]))

        # 2. Cross-validation

        fold_metrics, oof = cross_validate(
            model=model,
            X=X,
            y=y,
            folds=folds,
            threshold=threshold,
            n_jobs=n_jobs,
        )

        # 3. Агрегация метрик

        means = fold_metrics.mean()
        stds = fold_metrics.std().fillna(0.0)

        oof_metrics = evaluate(y, oof, threshold)

        logged_metrics = {}

        for name in means.index:
            logged_metrics[f"cv_{name}_mean"] = float(means[name])
            logged_metrics[f"cv_{name}_std"] = float(stds[name])

        for name, value in oof_metrics.items():
            logged_metrics[f"oof_{name}"] = float(value)

        # Метрики отдельных фолдов
        for fold, row in fold_metrics.iterrows():
            for name, value in row.items():
                logged_metrics[f"fold_{fold}_{name}"] = float(value)

        mlflow.log_metrics(logged_metrics)

        # 4. Сохранение таблиц метрик

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            fold_path = tmp_path / "fold_metrics.csv"
            summary_path = tmp_path / "metrics_summary.csv"

            fold_metrics.to_csv(fold_path)

            pd.DataFrame({
                "mean": means,
                "std": stds,
            }).to_csv(summary_path)

            mlflow.log_artifact(
                str(fold_path),
                artifact_path="validation",
            )

            mlflow.log_artifact(
                str(summary_path),
                artifact_path="validation",
            )

            # 5. Сохранение OOF (опционально)

            if log_oof:
                oof_data = {
                    "row_index": np.arange(len(y)),
                    "y_true": y,
                    "y_proba": oof,
                }

                if ids is not None:
                    oof_ids = np.asarray(ids)

                    if len(oof_ids) != len(y):
                        raise ValueError("ids and y must have equal lengths")

                    oof_data["id"] = oof_ids

                oof_path = tmp_path / "oof_predictions.parquet"

                pd.DataFrame(oof_data).to_parquet(
                    oof_path,
                    index=False,
                )

                mlflow.log_artifact(
                    str(oof_path),
                    artifact_path="validation",
                )

        # 6. Финальное обучение и сохранение модели

        model_uri = None

        if save_model:
            final_model = clone(model)
            final_model.fit(X, y)

            model_info = mlflow.sklearn.log_model(
                final_model,
                name="model",
            )

            model_uri = model_info.model_uri

    return ExperimentResult(
        run_id=run.info.run_id,
        model_uri=model_uri,
        fold_metrics=fold_metrics,
        oof_metrics=oof_metrics,
        oof=oof,
    )
