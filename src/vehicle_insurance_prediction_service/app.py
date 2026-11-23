import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from .features import prepare
ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent / 'web'
class Customer(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    Gender: Literal['Male','Female']
    Age: int = Field(ge=18,le=100)
    Driving_License: Literal[0,1]
    Region_Code: int = Field(ge=0,le=52)
    Previously_Insured: Literal[0,1]
    Vehicle_Age: Literal['< 1 Year','1-2 Year','> 2 Years']
    Vehicle_Damage: Literal['Yes','No']
    Annual_Premium: float = Field(ge=0)
    Policy_Sales_Channel: int = Field(ge=1,le=163)
    Vintage: int = Field(ge=0,le=400)
class Prediction(BaseModel):
    probability: float
    Response: int
    threshold: float
    model_version: str = "v0.1.0"
@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get('MODEL_PATH', str(ROOT/'artifacts/model.cbm')))
    app.state.model = None
    if path.exists():
        model = CatBoostClassifier(); model.load_model(str(path)); app.state.model = model
    yield
app = FastAPI(title='Insurance Cross Sell · S4E7',lifespan=lifespan)
@app.get('/',include_in_schema=False)
def home(): return FileResponse(WEB/'index.html')
@app.get('/api/model')
def model_info():
    import json
    path = ROOT/'artifacts/metrics.json'
    return json.loads(path.read_text()) if path.exists() else {'status':'model_missing'}

@app.get('/api/health')
def health(): return {'status':'ready' if app.state.model is not None else 'model_missing'}
@app.post('/api/predict',response_model=Prediction)
def predict(customer: Customer):
    if app.state.model is None:
        raise HTTPException(503, 'Model not trained. Download data, run train.py, then restart the server.')
    probability = float(app.state.model.predict_proba(prepare(pd.DataFrame([customer.model_dump()])))[:,1][0])
    return Prediction(probability=probability,Response=int(probability>=.5),threshold=.5)
