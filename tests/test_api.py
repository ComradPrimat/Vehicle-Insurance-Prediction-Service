import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from vehicle_insurance_prediction_service.app import app
from vehicle_insurance_prediction_service.features import prepare

CUSTOMER = dict(Gender='Male',Age=44,Driving_License=1,Region_Code=28,Previously_Insured=0,Vehicle_Age='1-2 Year',Vehicle_Damage='Yes',Annual_Premium=40454,Policy_Sales_Channel=26,Vintage=217)
def test_missing_model(monkeypatch,tmp_path):
    monkeypatch.setenv('MODEL_PATH',str(tmp_path/'missing.cbm'))
    with TestClient(app) as c:
        assert c.get('/').status_code==200
        assert c.get('/api/health').json()['status']=='model_missing'
        assert c.post('/api/predict',json=CUSTOMER).status_code==503
        assert c.post('/api/predict',json={**CUSTOMER,'Age':-1}).status_code==422
        assert c.post('/api/predict',json={**CUSTOMER,'Vehicle_Age':'invalid'}).status_code==422
        assert c.post('/api/predict',json={**CUSTOMER,'Region_Code':28.5}).status_code==422
        assert c.post('/api/predict',json={**CUSTOMER,'Response':1}).status_code==422
        assert c.post('/api/predict',json={}).status_code==422
        assert c.post('/api/predict',json={**CUSTOMER,'Annual_Premium':-1}).status_code==422

def test_real_model_inference(monkeypatch,tmp_path):
    # Synthetic fixture checks integration only, never deployed or presented as competition training.
    rows = pd.DataFrame([{**CUSTOMER,'Age':20+i,'Previously_Insured':i%2} for i in range(60)])
    from vehicle_insurance_prediction_service.features import CATEGORICAL
    model=CatBoostClassifier(iterations=5,depth=2,cat_features=CATEGORICAL,verbose=False,allow_writing_files=False)
    model.fit(prepare(rows),np.arange(60)%2)
    path=tmp_path/'fixture.cbm';model.save_model(str(path))
    monkeypatch.setenv('MODEL_PATH',str(path))
    with TestClient(app) as c:
        result=c.post('/api/predict',json=CUSTOMER)
        assert result.status_code==200
        actual=result.json()
        assert actual['probability']==pytest.approx(model.predict_proba(prepare(pd.DataFrame([CUSTOMER])))[0,1])
        assert actual['Response']==int(actual['probability']>=.5)
