import json
import subprocess
import sys

import numpy as np
import pandas as pd
from test_api import CUSTOMER


def test_training_submission(tmp_path):
    rng=np.random.default_rng(42)
    rows=pd.DataFrame([{**CUSTOMER,'id':i,'Age':int(rng.integers(20,80)),'Previously_Insured':i%2,'Response':i%2} for i in range(200)])
    train=tmp_path/'train.csv';test=tmp_path/'test.csv';out=tmp_path/'model'
    rows.to_csv(train,index=False)
    rows.iloc[:5].drop(columns='Response').assign(id=[12,91,13,48,21]).to_csv(test,index=False)
    subprocess.run([sys.executable,'-m','vehicle_insurance_prediction_service.train','--train',str(train),'--test',str(test),'--output',str(out),'--sample-fraction','1','--iterations','5','--predict-test'],check=True)
    metrics=json.loads((out/'metrics.json').read_text())
    assert metrics['source']=='train.csv'
    assert metrics['train_rows']+metrics['validation_rows']==200
    assert 0<=metrics['validation_roc_auc']<=1
    sub=pd.read_csv(out/'submission.csv')
    assert list(sub.columns)==['id','Response']
    assert sub.id.tolist()==[12,91,13,48,21]
    assert sub.Response.between(0,1).all()
    assert (out/'model.cbm').is_file()
