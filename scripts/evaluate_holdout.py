"""Evaluate a trained CatBoost model on the reserved holdout CSV (chunked)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from vehicle_insurance_prediction_service.features import prepare

p = argparse.ArgumentParser()
p.add_argument("--model", default="artifacts/model.cbm")
p.add_argument("--data", default="data/raw/test_holdout.csv")
p.add_argument("--output", default="artifacts/holdout_metrics.json")
p.add_argument("--chunk", type=int, default=200_000)
a = p.parse_args()

model = CatBoostClassifier()
model.load_model(a.model)
path = Path("artifacts/threshold_1m.csv")
if path.exists():
    path.unlink()

y_parts, p_parts = [], []
rows = 0
first = True
for chunk in pd.read_csv(a.data, chunksize=a.chunk):
    y = chunk["Response"].to_numpy()
    prob = model.predict_proba(prepare(chunk))[:, 1]
    y_parts.append(y)
    p_parts.append(prob)
    rows += len(chunk)
    pd.DataFrame({"id": chunk["id"], "prob": prob, "y": y}
                 ).to_csv(path, mode="a", header=first, index=False)
    first = False
    print(f"scored {rows:,}", flush=True)

y = np.concatenate(y_parts)
prob = np.concatenate(p_parts)

# because the last 1M is ordered by id, also report an id-balanced view
metrics = {
    "rows": int(rows),
    "positive_rate": float(y.mean()),
    "roc_auc": float(roc_auc_score(y, prob)),
    "average_precision": float(average_precision_score(y, prob)),
    "log_loss": float(log_loss(y, prob)),
    "brier": float(brier_score_loss(y, prob)),
}
for thr in (0.5,):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    metrics[f"at_{thr}"] = {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "predicted_positive_rate": float(pred.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
# best-F1 threshold for reference
best = max(
    ((f1_score(y, (prob >= t).astype(int), zero_division=0), t) for t in np.arange(0.05, 0.96, 0.01)),
    key=lambda x: x[0],
)
metrics["best_f1"] = {"threshold": float(best[1]), "f1": float(best[0])}

# decile calibration
bins = np.quantile(prob, np.linspace(0, 1, 11))
idx = np.clip(np.searchsorted(bins, prob, side="right") - 1, 0, 9)
calib = []
for d in range(10):
    m = idx == d
    if m.sum():
        calib.append({"decile": d + 1, "n": int(m.sum()),
                      "mean_pred": float(prob[m].mean()), "actual": float(y[m].mean())})
metrics["calibration_deciles"] = calib

Path(a.output).write_text(json.dumps(metrics, indent=2))
print(json.dumps({k: v for k, v in metrics.items() if k != "calibration_deciles"}, indent=2))
