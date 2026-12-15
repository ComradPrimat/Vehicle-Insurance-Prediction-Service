import httpx
import pytest
from fastapi.testclient import TestClient

from vehicle_insurance_prediction_service.app import app
from vehicle_insurance_prediction_service.poster import app as renderer, busy

SPEC = {'scene': 'city', 'decade': 40, 'gender': 'Male', 'provider': 'sd-turbo', 'trim': 'blue', 'era': 'classic'}


def test_without_service(monkeypatch):
    monkeypatch.delenv('POSTER_SERVICE_URL', raising=False)
    with TestClient(app) as client:
        assert 'id="art" hidden' in client.get('/').text
        assert client.get('/static/studio.js').status_code == 200
        assert client.post('/api/poster', json=SPEC).status_code == 503


@pytest.mark.parametrize('code,content,expected', [
    (200, b'\x89PNG\r\n\x1a\nexample', 200), (200, b'<html>', 502),
    (429, b'', 429), (500, b'', 503),
])
def test_proxy(monkeypatch, code, content, expected):
    monkeypatch.setenv('POSTER_SERVICE_URL', 'http://poster.test/api/poster')
    monkeypatch.setenv('POSTER_SERVICE_TOKEN', 'example')
    real = httpx.AsyncClient
    def reply(request):
        import json
        assert json.loads(request.content) == SPEC
        assert request.headers['authorization'] == 'Bearer example'
        return httpx.Response(code, content=content)
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kwargs: real(
        transport=httpx.MockTransport(reply), **kwargs))
    with TestClient(app) as client:
        assert 'id="art" hidden' not in client.get('/').text
        assert client.post('/api/poster',json={**SPEC,'profile':{}}).status_code == 422
        r = client.post('/api/poster', json=SPEC)
        assert r.status_code == expected
        if expected == 200:
            assert r.content == content
            assert r.headers['cache-control'] == 'no-store'


def test_renderer_rejects_free_text_and_parallel_jobs(monkeypatch):
    monkeypatch.setenv('SD_TURBO_DIR', '/tmp')
    with TestClient(renderer) as client:
        assert client.post('/api/poster', json={**SPEC,'scene':'other'}).status_code == 422
        monkeypatch.setattr(busy, 'locked', lambda: True)
        assert client.post('/api/poster', json=SPEC).status_code == 429


def test_flux_closed_without_free_confirmation(monkeypatch):
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID','example')
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN','example')
    monkeypatch.delenv('CLOUDFLARE_WORKERS_FREE_CONFIRMED', raising=False)
    with TestClient(renderer) as client:
        assert client.get('/api/poster/providers').json()['flux'] is False
        assert client.post('/api/poster',json={**SPEC,'provider':'flux'}).status_code == 503


def test_flux_adapter(monkeypatch):
    import base64
    import json
    monkeypatch.setenv('CLOUDFLARE_ACCOUNT_ID','example')
    monkeypatch.setenv('CLOUDFLARE_API_TOKEN','example-token')
    monkeypatch.setenv('CLOUDFLARE_WORKERS_FREE_CONFIRMED','1')
    jpeg = b'\xff\xd8\xffexample'
    real = httpx.AsyncClient
    def reply(req):
        assert req.url.path.endswith('/accounts/example/ai/run/@cf/black-forest-labs/flux-1-schnell')
        assert req.headers['authorization'] == 'Bearer example-token'
        body = json.loads(req.content)
        assert set(body) == {'prompt','steps'}
        assert 'portrait' in body['prompt'] and '40s' in body['prompt']
        assert body['steps'] == 4
        assert 'cobalt blue enamel' in body['prompt'] and 'vintage driving coat' in body['prompt']
        return httpx.Response(200,json={'success':True,'result':{'image':base64.b64encode(jpeg).decode()}})
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    with TestClient(renderer) as client:
        assert client.get('/api/poster/providers').json()['flux']
        r = client.post('/api/poster', json={**SPEC,'provider':'flux'})
        assert r.status_code == 200 and r.content == jpeg and r.headers['content-type']=='image/jpeg'
