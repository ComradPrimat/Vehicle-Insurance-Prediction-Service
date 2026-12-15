import json

import httpx
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from vehicle_insurance_prediction_service.app import app as web
from vehicle_insurance_prediction_service.features import CATEGORICAL, prepare
from vehicle_insurance_prediction_service.inference import Customer, app as inference

CUSTOMER = Customer.model_config["json_schema_extra"]["example"]


def test_gateway_forwards_to_standalone_inference(tmp_path, monkeypatch):
    rows = pd.DataFrame([{**CUSTOMER, "Age": 20 + i} for i in range(50)])
    model = CatBoostClassifier(
        iterations=3, cat_features=CATEGORICAL, allow_writing_files=False, verbose=False,
    ).fit(prepare(rows), np.arange(50) % 2)
    path = tmp_path / "model.cbm"
    model.save_model(str(path))
    monkeypatch.setenv("MODEL_PATH", str(path))
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"model_version": "fixture"}))

    with TestClient(inference) as service:
        assert service.get("/").status_code == 404
        expected = service.post("/api/predict", json=CUSTOMER)
        assert expected.status_code == 200
        assert expected.json()["model_version"] == "fixture"

        # The web process must obtain metadata and predictions from the service.
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.cbm"))
        monkeypatch.setenv("INFERENCE_URL", "http://inference:8000")
        http_client = httpx.Client

        def forward(request):
            assert request.url.host == "inference"
            return service.request(request.method, request.url.path, content=request.content,
                                   headers={"content-type": "application/json"})

        with monkeypatch.context() as patch:
            patch.setattr(httpx, "Client", lambda **kwargs: http_client(
                transport=httpx.MockTransport(forward), **kwargs))
            with TestClient(web) as gateway:
                assert gateway.get("/api/health").json() == {"status": "ready"}
                assert gateway.get("/api/model").json() == {"model_version": "fixture"}
                assert gateway.post("/api/predict", json=CUSTOMER).json() == expected.json()
                assert gateway.post("/api/predict", json={}).status_code == 422


@pytest.mark.parametrize("failure", ["timeout", "error", "malformed"])
def test_gateway_does_not_fall_back_to_local_model(monkeypatch, failure):
    monkeypatch.setenv("INFERENCE_URL", "http://inference:8000")
    http_client = httpx.Client

    def fail(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout")
        if failure == "error":
            return httpx.Response(500, text="internal detail")
        return httpx.Response(200, json={"probability": 11})

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: http_client(
        transport=httpx.MockTransport(fail), **kwargs))
    with TestClient(web) as client:
        response = client.post("/api/predict", json=CUSTOMER)
        assert response.status_code == 503
        assert response.json() == {"detail": "Inference unavailable."}
        assert client.get("/api/health").status_code == 503


def test_inference_missing_model_ignores_stale_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.cbm"))
    (tmp_path / "metrics.json").write_text(json.dumps({"model_version": "orphan"}))
    with TestClient(inference) as client:
        assert client.get("/api/health").json() == {"status": "model_missing"}
        assert client.get("/api/model").json() == {"status": "model_missing"}
        assert client.post("/api/predict", json=CUSTOMER).status_code == 503
        assert client.post("/api/predict", json={}).status_code == 422


def test_explanation_uses_the_same_prediction(tmp_path, monkeypatch):
    rows = pd.DataFrame([{**CUSTOMER, 'Age': 20+i, 'Previously_Insured': i%2} for i in range(50)])
    x = prepare(rows)
    model = CatBoostClassifier(iterations=6, depth=3, cat_features=CATEGORICAL,
                               allow_writing_files=False, verbose=False).fit(x, np.arange(50)%2)
    path = tmp_path / 'model.cbm'
    model.save_model(str(path))
    monkeypatch.setenv('MODEL_PATH', str(path))
    with TestClient(inference) as service:
        assert service.post('/api/explain', json={}).status_code == 422
        forecast = service.post('/api/predict', json=CUSTOMER).json()
        details = service.post('/api/explain', json=CUSTOMER).json()
        assert details['probability'] == pytest.approx(forecast['probability'])
        effects = [abs(row['effect']) for row in details['factors']]
        assert 1 <= len(effects) <= 3
        assert effects == sorted(effects, reverse=True)


@pytest.mark.parametrize('field,value', [
    ('Age', 19), ('Age', 86), ('Vintage', 364), ('Vintage', 9),
    ('Region_Code', 777), ('Policy_Sales_Channel', 27),
    ('Annual_Premium', 4000454), ('Annual_Premium', 2629),
])
def test_outside_training_support(field, value):
    with TestClient(inference) as service:
        for route in ('predict', 'explain'):
            result = service.post('/api/' + route, json={**CUSTOMER, field: value})
            assert result.status_code == 422
            assert result.json()['detail'][0]['loc'][-1] == field
