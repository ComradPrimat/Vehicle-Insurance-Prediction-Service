import os

import mlflow


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)


def configure_mlflow():
    """Настраивает локальное хранилище MLflow."""
    mlflow.set_tracking_uri(TRACKING_URI)

print(TRACKING_URI)
