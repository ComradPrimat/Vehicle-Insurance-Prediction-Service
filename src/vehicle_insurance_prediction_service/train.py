"""Stratified validation, full refit and chunked Kaggle submission."""
import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from .features import CATEGORICAL, FEATURES, prepare


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='data/raw/train.csv')
    p.add_argument('--test', default='data/raw/test.csv')
    p.add_argument('--output', default='artifacts')
    p.add_argument('--sample-fraction', type=float, default=0.03, help='Uniform random sample from each CSV chunk; 1.0 uses full data')
    p.add_argument('--predict-test', action='store_true', help='Also generate submission.csv')
    p.add_argument('--task-type', choices=['CPU','GPU'], default='CPU')
    p.add_argument('--iterations', type=int, default=600)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    if not Path(a.train).exists():
        p.error(f'{a.train} not found. Download Kaggle data first (see README.md).')
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if not 0 < a.sample_fraction <= 1:
        p.error('--sample-fraction must be in (0,1]')
    import numpy as np
    rng = np.random.default_rng(42)
    parts = []; source_rows = 0
    for chunk in pd.read_csv(a.train, usecols=FEATURES+['Response'], chunksize=250000):
        source_rows += len(chunk)
        parts.append(chunk.loc[rng.random(len(chunk)) < a.sample_fraction].copy())
    df = pd.concat(parts,ignore_index=True)
    print(f'Source rows: {source_rows}; sampled rows: {len(df)}',flush=True)
    if df.Response.isna().any() or set(df.Response.unique()) != {0,1}:
        raise ValueError('Response must contain both binary classes and no missing labels')
    x = prepare(df); y = df.Response
    tr, va = train_test_split(range(len(df)), test_size=.2, stratify=y, random_state=42)
    params = dict(iterations=a.iterations, depth=6, learning_rate=.07, loss_function='Logloss', eval_metric='AUC', random_seed=42, thread_count=a.threads, cat_features=CATEGORICAL, task_type=a.task_type, allow_writing_files=False)
    model = CatBoostClassifier(**params)
    model.fit(x.iloc[tr], y.iloc[tr], eval_set=(x.iloc[va], y.iloc[va]), early_stopping_rounds=100, verbose=100)
    prob = model.predict_proba(x.iloc[va])[:,1]
    metrics = dict(validation_roc_auc=roc_auc_score(y.iloc[va],prob), validation_average_precision=average_precision_score(y.iloc[va],prob), validation_log_loss=log_loss(y.iloc[va],prob), train_rows=len(tr), validation_rows=len(va), source_rows=source_rows, sampled_rows=len(df), sample_fraction=a.sample_fraction, model_version="v0.1.0", task_type=a.task_type, seed=42, best_iterations=model.tree_count_, source=Path(a.train).name)
    params['iterations'] = model.tree_count_
    final = CatBoostClassifier(**params).fit(x,y,verbose=100)
    final.save_model(str(out/'model.cbm'))
    pd.Series(final.feature_importances_,index=FEATURES).sort_values(ascending=False).to_csv(out/'feature_importance.csv',header=['importance'])
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    if a.predict_test and Path(a.test).exists():
        path = out/'submission.csv'
        for i, chunk in enumerate(pd.read_csv(a.test,chunksize=100000)):
            pd.DataFrame({'id':chunk['id'],'Response':final.predict_proba(prepare(chunk))[:,1]}).to_csv(path,index=False,mode='w' if i==0 else 'a',header=i==0)
    print(json.dumps(metrics,indent=2))
if __name__ == '__main__': main()
