from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vehicle_insurance_prediction_service.inference import Customer, app
from vehicle_insurance_prediction_service.xgb_serving import inputs, resolve


def test_pick_logged_model():
    outputs = SimpleNamespace(model_outputs=[])
    client = SimpleNamespace(get_run=lambda run: SimpleNamespace(outputs=outputs))
    assert resolve(client, None, "run") == "runs:/run/model"
    outputs.model_outputs.append(SimpleNamespace(model_id="m-one"))
    assert resolve(client, None, "run") == "models:/m-one"
    outputs.model_outputs.append(SimpleNamespace(model_id="m-two"))
    with pytest.raises(ValueError):
        resolve(client, None, "run")
    assert resolve(client, "models:/m-two", None) == "models:/m-two"
    with pytest.raises(ValueError):
        resolve(client, "models:/m-two", "run")


def test_xgb_profile():
    row = Customer.model_config["json_schema_extra"]["example"]
    df = inputs([row])
    assert list(df.iloc[0]) == ["Male", 44, "True", "28", "False", "1-2 Year", "True", 40454, "26", 217]


def test_xgb_pipeline(tmp_path, monkeypatch):
    xgb = pytest.importorskip("xgboost")
    skops = pytest.importorskip("skops.io")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    row = Customer.model_config["json_schema_extra"]["example"]
    frame = inputs([{**row, "Previously_Insured": i % 2} for i in range(60)])
    enc = ColumnTransformer([("num", "passthrough", ["Age", "Vintage", "Annual_Premium"]),
                             ("cat", OneHotEncoder(handle_unknown="ignore"),
                              list(frame.select_dtypes(exclude="number").columns))])
    model = make_pipeline(enc, xgb.XGBClassifier(n_estimators=4, n_jobs=1))
    model.fit(frame, [1, 0] * 30)
    skops.dump(model, tmp_path / "model.skops")
    (tmp_path / "MLmodel").write_text(
        "model_id: m-test\nflavors:\n  sklearn:\n    serialization_format: skops\n    pickled_model: model.skops\n"
    )
    monkeypatch.setenv("MLFLOW_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("MLFLOW_MODEL_URI", raising=False)
    with TestClient(app) as client:
        result = client.post("/api/predict", json=row).json()
        assert result["model_type"] == "XGBoost"
        assert result["probability"] == pytest.approx(model.predict_proba(frame.iloc[:1])[0, 1])
        explanation = client.post("/api/explain", json=row).json()
        assert explanation["probability"] == result["probability"]
        assert "страховка" in explanation["factors"][0]["label"]
