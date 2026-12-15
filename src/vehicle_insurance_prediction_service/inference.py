"""Prediction API shared by the standalone inference process and the web gateway."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
DEFAULT_THRESHOLD = 0.5
CONTROLS = json.loads((Path(__file__).parent / 'web/static/controls.json').read_text())


def numeric_field(key, description):
    lo, hi = CONTROLS[key]
    return Field(ge=lo, le=hi, description=description)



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
    Age: int = numeric_field("Age", "Возраст, лет")
    Driving_License: Literal[0, 1] = Field(description="Есть водительские права: 1 — да, 0 — нет")
    Region_Code: int = Field(ge=0, le=52, description="Код региона из датасета (0–52)")
    Previously_Insured: Literal[0, 1] = Field(
        description="Клиент уже застрахован: 1 — да, 0 — нет."
    )
    Vehicle_Age: Literal["< 1 Year", "1-2 Year", "> 2 Years"] = Field(
        description="Возраст автомобиля"
    )
    Vehicle_Damage: Literal["Yes", "No"] = Field(
        description="Были ли повреждения автомобиля"
    )
    Annual_Premium: float = numeric_field("Annual_Premium", "Годовая премия в единицах датасета")
    Policy_Sales_Channel: int = Field(
        json_schema_extra={"enum": CONTROLS["Policy_Sales_Channel"]}, description="Код канала продаж из обучения"
    )
    Vintage: int = numeric_field("Vintage", "Дней сотрудничества с клиентом")


    @field_validator("Policy_Sales_Channel", "Region_Code")
    @classmethod
    def known_code(cls, value, info):
        if value not in CONTROLS[info.field_name]:
            raise ValueError("Такого кода нет в обучающей выборке")
        return value


class Prediction(BaseModel):
    """Результат прогноза."""

    probability: float = Field(
        ge=0, le=1, description="Оценённая моделью вероятность отклика (Response = 1)"
    )
    Response: int = Field(description="Бинарный прогноз при пороге `threshold`")
    threshold: float = Field(description="Порог бинаризации, применённый к вероятности")
    model_type: str = "CatBoost"
    model_version: str = Field(description="Версия загруженного артефакта модели")


class Factor(BaseModel):
    label: str
    effect: float = Field(description="SHAP contribution in log odds")


class Explanation(BaseModel):
    probability: float = Field(ge=0, le=1)
    factors: list[Factor]


class Health(BaseModel):
    status: Literal["ready", "model_missing"] = Field(description="Готовность сервиса к прогнозу")


class Error(BaseModel):
    detail: str | list[dict] = Field(description="Описание ошибки")


TAGS = [
    {"name": "inference", "description": "Прогноз отклика на предложение автострахования."},
    {"name": "service", "description": "Состояние сервиса и метаданные модели."},
]


def prediction_frame(model, frame):
    from . import features
    if hasattr(features, 'model_inputs'):
        return features.model_inputs(model, frame)
    return features.prepare(frame)


class LocalInference:
    """Load the model and its metadata once, from the same directory."""

    def __init__(self):
        self.model = None
        self.metrics = {}
        path = Path(os.environ.get("MODEL_PATH", ARTIFACTS / "model.cbm"))
        if not path.is_file():
            return

        # The gateway image does not install the ML stack.
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier().load_model(str(path))
        try:
            metrics = json.loads(path.with_name("metrics.json").read_text())
        except (ValueError, OSError):
            return
        if isinstance(metrics, dict):
            self.metrics = metrics

    def health(self) -> Health:
        return Health(status="ready" if self.model is not None else "model_missing")

    def model_info(self) -> dict:
        return self.metrics or {"status": "model_missing"}

    def predict(self, customer: Customer) -> Prediction:
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded.")

        import pandas as pd

        frame = pd.DataFrame([customer.model_dump()])
        x = prediction_frame(self.model, frame)
        probability = float(self.model.predict_proba(x)[0, 1])
        return Prediction(
            probability=probability,
            Response=int(probability >= DEFAULT_THRESHOLD),
            threshold=DEFAULT_THRESHOLD,
            model_version=str(self.metrics.get("model_version", "v0.1.0")),
        )

    def explain(self, customer: Customer) -> Explanation:
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded.")
        from .explanation import explain_profile
        return explain_profile(self.model, customer)


def create_backend():
    if os.getenv('REQUIRE_XGBOOST') == '1' or any(os.getenv(key) for key in ('MLFLOW_MODEL_DIR', 'MLFLOW_MODEL_URI', 'MLFLOW_RUN_ID')):
        from .xgb_serving import XGBInference
        return XGBInference()
    return LocalInference()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.backend = create_backend()
    yield


router = APIRouter()


@router.get(
    "/api/health",
    tags=["service"],
    summary="Готовность сервиса",
    description="Возвращает `ready`, если артефакт модели загружен при старте, иначе `model_missing`.",
    response_model=Health,
    responses={503: {"model": Error, "description": "Сервис прогнозов недоступен."}},
)
def health(request: Request) -> Health:
    return request.app.state.backend.health()


@router.get(
    "/api/model",
    tags=["service"],
    summary="Метрики и версия модели",
    description=(
        "Содержимое `artifacts/metrics.json`: качество на holdout, число строк, "
        "версия и происхождение артефакта."
    ),
    responses={503: {"model": Error, "description": "Сервис прогнозов недоступен."}},
)
def model_info(request: Request) -> dict:
    return request.app.state.backend.model_info()


@router.post(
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
        503: {"model": Error, "description": "Модель не загружена или сервис прогнозов недоступен."},
    },
)
def predict(customer: Customer, request: Request) -> Prediction:
    return request.app.state.backend.predict(customer)


@router.post("/api/explain", response_model=Explanation, tags=["inference"],
             summary="Три ведущих фактора прогноза по SHAP")
def explain(customer: Customer, request: Request) -> Explanation:
    return request.app.state.backend.explain(customer)


app = FastAPI(title="Vehicle Insurance Inference", lifespan=lifespan, openapi_tags=TAGS)
app.include_router(router)
