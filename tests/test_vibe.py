import json

import httpx
import pytest
from fastapi.testclient import TestClient

from vehicle_insurance_prediction_service.app import app
from vehicle_insurance_prediction_service.inference import Customer
from vehicle_insurance_prediction_service.vibe import parse_score

ROW = Customer.model_config["json_schema_extra"]["example"]


@pytest.mark.parametrize("value", ["-1", "1.01", "0.2 or 0.3", "20%", "NaN", "Infinity", "true", '"0.3"', "0,7", None, True])
def test_bad_score(value):
    with pytest.raises(ValueError):
        parse_score(value)


@pytest.mark.parametrize("value", ["0", " 0.3800\n", "1", "1.0"])
def test_score(value):
    assert parse_score(value) == float(value)


def test_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / 'missing.cbm'))
    monkeypatch.delenv("VIBE_URL", raising=False)
    with TestClient(app) as client:
        assert client.post('/api/vibe', json=ROW).status_code == 503
        monkeypatch.setenv("VIBE_URL", "https://test.invalid/chat")
        monkeypatch.setenv("VIBE_MODEL", "fixture")
        monkeypatch.setenv("VIBE_API_KEY", "fake-key")
        answers = iter(['0.42', '12%', None])

        async def fake_post(self, url, **kwargs):
            assert kwargs['headers']['Authorization'] == 'Bearer fake-key'
            payload = kwargs['json']
            assert payload['model'] == 'fixture'
            system, user = payload['messages']
            assert all(field in system['content'] for field in ROW)
            assert json.loads(user['content']) == ROW
            answer = next(answers)
            return httpx.Response(429 if answer is None else 200, request=httpx.Request('POST', url),
                                  json={'choices': [{'message': {'content': answer}}]})

        monkeypatch.setattr(httpx.AsyncClient, 'post', fake_post)
        assert client.post('/api/vibe', json={**ROW,'Age':500}).status_code == 422
        assert client.post('/api/vibe', json=ROW).json() == {'probability':.42}
        assert client.post('/api/vibe', json=ROW).status_code == 502
        assert client.post('/api/vibe', json=ROW).status_code == 429
