"""Web form and API gateway, with optional in-process prediction for local use."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .poster_contract import Poster
from .vibe import router as vibe_router
from .inference import TAGS, Customer, Explanation, Health, create_backend, Prediction, router

WEB = Path(__file__).resolve().parent / "web"


DESCRIPTION = """
Сервис прогнозирования отклика на предложение автострахования.

Модель обучена на данных Kaggle **Playground Series S4E7**. Версия доступна в /api/model.

**Что означает `Response = 1`:** клиент заинтересовался предложением.
Это не оценка права на страхование и не решение о выдаче полиса.

### Как пользоваться
1. `POST /api/predict` с JSON из 10 полей (пример — в схеме `Customer`).
2. Получить `probability`, бинарный `Response` и применённый `threshold`.

### Ошибки
* **422** — неверное поле, диапазон или категория (Pydantic).
* **503** — модель не загружена или сервис прогнозов недоступен.

Интерактивная форма: [`/`](/) · Метрики модели: [`/api/model`](/api/model)
""".strip()


class RemoteInference:
    """Forward validated requests only to the configured internal service."""

    def __init__(self, client):
        self.client = client

    def _request(self, method, path, schema=None, **kwargs):
        import httpx

        try:
            response = self.client.request(method, path, **kwargs)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            return schema.model_validate(payload) if schema else payload
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="Inference unavailable.") from exc

    def health(self) -> Health:
        return self._request("GET", "/api/health", Health)

    def model_info(self) -> dict:
        return self._request("GET", "/api/model")

    def explain(self, customer: Customer) -> Explanation:
        return self._request("POST", "/api/explain", Explanation, json=customer.model_dump())

    def predict(self, customer: Customer) -> Prediction:
        return self._request("POST", "/api/predict", Prediction, json=customer.model_dump())


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = os.getenv("INFERENCE_URL")
    if url:
        import httpx

        with httpx.Client(base_url=url, timeout=5, trust_env=False) as client:
            app.state.backend = RemoteInference(client)
            yield
    else:
        app.state.backend = create_backend()
        yield


app = FastAPI(
    title="Vehicle Insurance Prediction Service",
    summary="Прогноз отклика на автострахование · Kaggle S4E7",
    description=DESCRIPTION,
    version="1.0.0",
    openapi_tags=TAGS,
    contact={"name": "Vehicle Insurance Prediction Service"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

app.include_router(router)
app.include_router(vibe_router)
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")


@app.get("/api/poster/providers")
async def poster_providers():
    url = os.getenv("POSTER_SERVICE_URL")
    if not url:
        return {}
    import httpx
    headers = {}
    if token := os.getenv("POSTER_SERVICE_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            res = await client.get(url.rstrip('/') + '/providers', headers=headers)
            res.raise_for_status()
            values = res.json()
            return {k: values.get(k) is True for k in ('flux', 'sd-turbo')}
    except (httpx.HTTPError, ValueError, AttributeError):
        return {}


@app.post("/api/poster", response_class=Response, summary="Портрет водителя")
async def create_poster(spec: Poster):
    url = os.getenv("POSTER_SERVICE_URL")
    if not url:
        raise HTTPException(503, "Генерация не подключена.")
    import httpx

    headers = {}
    if token := os.getenv("POSTER_SERVICE_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(timeout=160, trust_env=False) as client:
            result = await client.post(url, json=spec.model_dump(), headers=headers)
            if result.status_code == 429:
                raise HTTPException(429, "Лимит запросов или генератор занят.")
            result.raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Сервис постеров недоступен.") from exc
    content = result.content
    image_type = 'image/jpeg' if content.startswith(b'\xff\xd8\xff') else 'image/png'
    if not content.startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')) or len(content)>8*1024*1024:
        raise HTTPException(502, "Некорректное изображение.")
    return Response(content, media_type=image_type, headers={"Cache-Control": "no-store"})


SWAGGER_CSS = """
<style>
  html{box-sizing:border-box;overflow-y:scroll}
  *,*::before,*::after{box-sizing:inherit}
  body{margin:0;background:#0b1220}
  .topbar{display:none}
  .swagger-ui{color:#dbe6f5}
  .swagger-ui .info .title,.swagger-ui .info p,.swagger-ui .info li,
  .swagger-ui .info a,.swagger-ui .opblock-tag,.swagger-ui .opblock-tag small,
  .swagger-ui label,.swagger-ui .tab li,.swagger-ui .response-col_status,
  .swagger-ui .response-col_description,.swagger-ui table thead tr th,
  .swagger-ui .parameter__name,.swagger-ui .parameter__type,
  .swagger-ui .model-title,.swagger-ui .model,.swagger-ui .prop-type,
  .swagger-ui section.models h4,.swagger-ui .markdown p{color:#dbe6f5}
  .swagger-ui .info .title small{background:rgba(92,230,180,.15);color:#9ff0d1}
  .swagger-ui .info .title small pre{background:transparent;color:#9ff0d1}
  .swagger-ui .scheme-container,.swagger-ui section.models,
  .swagger-ui .opblock .opblock-summary{border-color:#243450}
  .swagger-ui .scheme-container{background:#0e1728;box-shadow:none}
  .swagger-ui select,.swagger-ui input[type=text],.swagger-ui textarea{
    background:#0a1220;color:#dbe6f5;border:1px solid #243450;border-radius:8px}
  .swagger-ui .btn{background:#13203a;color:#dbe6f5;border-color:#2b3f60;border-radius:8px}
  .swagger-ui .btn.authorize{color:#8ef0c8;border-color:#3c8f76}
  .swagger-ui .model-box,.swagger-ui section.models .model-container{background:#0e1728}
  .swagger-ui .highlight-code,.swagger-ui .microlight{background:#0a1220 !important}
  .swagger-ui .opblock.opblock-post{background:rgba(92,230,180,.06);border-color:#2c6f59}
  .swagger-ui .opblock.opblock-get{background:rgba(99,168,255,.06);border-color:#2c5079}
  .swagger-ui .opblock.opblock-post .opblock-summary-method{background:#39c99a;color:#04221a}
  .swagger-ui .opblock.opblock-get .opblock-summary-method{background:#5b9bff;color:#06172e}
  .swagger-ui .opblock-tag{border-color:#1c2a42}
  .swagger-ui .topbar-wrapper img{filter:none}
</style>
"""


@app.get("/docs", include_in_schema=False, response_class=HTMLResponse)
def swagger_ui() -> HTMLResponse:
    """Swagger UI с оформлением под тёмную тему сервиса."""
    html = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} · Swagger",
        swagger_ui_parameters={"defaultModelsExpandDepth": 1, "docExpansion": "list"},
    )
    return HTMLResponse(html.body.decode().replace("</head>", f"{SWAGGER_CSS}</head>"))


@app.get("/redoc", include_in_schema=False, response_class=HTMLResponse)
def redoc_ui() -> HTMLResponse:
    """ReDoc-представление той же схемы."""
    return HTMLResponse(
        f"""<!doctype html><html><head><meta charset="utf-8">
        <title>{app.title} · ReDoc</title>
        <style>body{{margin:0;background:#0b1220}}</style></head>
        <body><redoc spec-url="{app.openapi_url}"></redoc>
        <script src="https://cdn.redoc.ly/redoc/latest/bundles/redoc.standalone.js"></script>
        </body></html>"""
    )


@app.get("/", include_in_schema=False)
def home() -> HTMLResponse:
    """Веб-форма прогноза."""
    html = (WEB / "index.html").read_text()
    if os.getenv("POSTER_SERVICE_URL"):
        html = html.replace('id="art" hidden', 'id="art"')
    if os.getenv("VIBE_URL") and os.getenv("VIBE_MODEL"):
        html = html.replace('id="vibe" hidden', 'id="vibe"')
    return HTMLResponse(html)
