"""FastAPI application: CatBoost inference + Swagger/OpenAPI documentation."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .features import prepare

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent / "web"
ARTIFACTS = ROOT / "artifacts"

DEFAULT_THRESHOLD = 0.5


def _metrics() -> dict:
    path = ARTIFACTS / "metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return {}


def _model_version() -> str:
    return str(_metrics().get("model_version", "v0.1.0"))


class Customer(BaseModel):
    """Профиль клиента — ровно те 10 признаков, на которых обучена модель.

    Все поля обязательны; лишние поля запрещены (HTTP 422).
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "Gender": "Male",
                "Age": 44,
                "Driving_License": 1,
                "Region_Code": 28,
                "Previously_Insured": 0,
                "Vehicle_Age": "1-2 Year",
                "Vehicle_Damage": "Yes",
                "Annual_Premium": 40454,
                "Policy_Sales_Channel": 26,
                "Vintage": 217,
            }
        },
    )

    Gender: Literal["Male", "Female"] = Field(description="Пол клиента")
    Age: int = Field(ge=18, le=100, description="Возраст, лет (18–100)")
    Driving_License: Literal[0, 1] = Field(description="Есть водительские права: 1 — да, 0 — нет")
    Region_Code: int = Field(ge=0, le=52, description="Код региона из датасета (0–52)")
    Previously_Insured: Literal[0, 1] = Field(
        description="Клиент уже застрахован: 1 — да, 0 — нет. Самый сильный признак модели."
    )
    Vehicle_Age: Literal["< 1 Year", "1-2 Year", "> 2 Years"] = Field(
        description="Возраст автомобиля"
    )
    Vehicle_Damage: Literal["Yes", "No"] = Field(
        description="Были ли повреждения автомобиля"
    )
    Annual_Premium: float = Field(ge=0, description="Годовая страховая премия в единицах датасета")
    Policy_Sales_Channel: int = Field(
        ge=1, le=163, description="Код канала продаж из датасета (1–163)"
    )
    Vintage: int = Field(ge=0, le=400, description="Дней сотрудничества с клиентом (0–400)")


class Prediction(BaseModel):
    """Результат прогноза."""

    probability: float = Field(
        ge=0, le=1, description="Оценённая моделью вероятность отклика (Response = 1)"
    )
    Response: int = Field(description="Бинарный прогноз при пороге `threshold`")
    threshold: float = Field(description="Порог бинаризации, применённый к вероятности")
    model_version: str = Field(description="Версия загруженного артефакта модели")


class Health(BaseModel):
    status: Literal["ready", "model_missing"] = Field(description="Готовность сервиса к прогнозу")


class Error(BaseModel):
    detail: str | list[dict] = Field(description="Описание ошибки")


TAGS = [
    {"name": "inference", "description": "Прогноз отклика на предложение автострахования."},
    {"name": "service", "description": "Состояние сервиса и метаданные модели."},
]

DESCRIPTION = """
Сервис прогнозирования отклика на предложение автострахования.

Модель — CatBoost, обученная на данных Kaggle **Playground Series S4E7**
(11.5 млн строк, holdout — последний 1 млн).

**Что означает `Response = 1`:** клиент заинтересовался предложением.
Это не оценка права на страхование и не решение о выдаче полиса.

### Как пользоваться
1. `POST /api/predict` с JSON из 10 полей (пример — в схеме `Customer`).
2. Получить `probability`, бинарный `Response` и применённый `threshold`.

### Ошибки
* **422** — неверное поле, диапазон или категория (Pydantic).
* **503** — артефакт модели не загружен.

Интерактивная форма: [`/`](/) · Метрики модели: [`/api/model`](/api/model)
""".strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", str(ARTIFACTS / "model.cbm")))
    app.state.model = None
    if path.exists():
        model = CatBoostClassifier()
        model.load_model(str(path))
        app.state.model = model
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
def home() -> FileResponse:
    """Веб-форма прогноза."""
    return FileResponse(WEB / "index.html")


@app.get(
    "/api/health",
    tags=["service"],
    summary="Готовность сервиса",
    description="Возвращает `ready`, если артефакт модели загружен при старте, иначе `model_missing`.",
    response_model=Health,
)
def health() -> Health:
    return Health(status="ready" if app.state.model is not None else "model_missing")


@app.get(
    "/api/model",
    tags=["service"],
    summary="Метрики и версия модели",
    description=(
        "Содержимое `artifacts/metrics.json`: качество на holdout, число строк, "
        "версия и происхождение артефакта."
    ),
    responses={200: {"description": "Метрики модели или `{'status': 'model_missing'}`."}},
)
def model_info() -> JSONResponse:
    metrics = _metrics()
    return JSONResponse(metrics if metrics else {"status": "model_missing"})


@app.post(
    "/api/predict",
    tags=["inference"],
    summary="Вероятность отклика",
    description=(
        "Принимает профиль клиента, валидирует его по схеме `Customer` и возвращает "
        "вероятность положительного отклика. Порог бинаризации — 0.5."
    ),
    response_model=Prediction,
    responses={
        200: {
            "description": "Успешный прогноз.",
            "content": {
                "application/json": {
                    "example": {
                        "probability": 0.3319,
                        "Response": 0,
                        "threshold": 0.5,
                        "model_version": "v1.0.0",
                    }
                }
            },
        },
        422: {"model": Error, "description": "Ошибка валидации входных данных."},
        503: {"model": Error, "description": "Модель не загружена."},
    },
)
def predict(customer: Customer) -> Prediction:
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not trained. Download data, run train.py, then restart the server.",
        )
    probability = float(
        app.state.model.predict_proba(prepare(pd.DataFrame([customer.model_dump()])))[:, 1][0]
    )
    return Prediction(
        probability=probability,
        Response=int(probability >= DEFAULT_THRESHOLD),
        threshold=DEFAULT_THRESHOLD,
        model_version=_model_version(),
    )
