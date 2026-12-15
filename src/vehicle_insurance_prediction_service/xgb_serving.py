"""Load trusted MLflow XGBoost exports without changing training or weights."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .inference import Customer, Explanation, Factor, Health, Prediction


FIELDS = list(Customer.model_fields)
LABELS = dict(zip(FIELDS, ['Пол', 'Возраст', 'Права', 'Регион', 'Действующая страховка',
                           'Возраст автомобиля', 'Повреждения', 'Премия', 'Канал продаж',
                           'Дней с компанией'], strict=True))


def resolve(client, uri, run):
    if bool(uri) == bool(run):
        raise ValueError('Set exactly one of MLFLOW_MODEL_URI and MLFLOW_RUN_ID')
    if uri:
        return uri
    outputs = client.get_run(run).outputs
    ids = sorted({item.model_id for item in getattr(outputs, 'model_outputs', [])})
    if len(ids) > 1:
        raise ValueError('Multiple logged models. Set MLFLOW_MODEL_URI explicitly.')
    if ids:
        return f'models:/{ids[0]}'
    return f'runs:/{run}/model'


def inputs(rows):
    # Match features.json: the fitted OneHotEncoder stores strings even for flags.
    df = pd.DataFrame(rows, columns=FIELDS)
    for name in ('Previously_Insured', 'Driving_License'):
        df[name] = df[name].map({0: 'False', 1: 'True'})
    df['Vehicle_Damage'] = df.Vehicle_Damage.map({'Yes': 'True', 'No': 'False'})
    for name in ('Region_Code', 'Policy_Sales_Channel'):
        df[name] = df[name].astype('int64').astype(str)
    return df


def load_export(path):
    import yaml
    from skops.io import load

    meta = yaml.safe_load((path / 'MLmodel').read_text())
    flavor = meta['flavors']['sklearn']
    if flavor.get('serialization_format') != 'skops' or flavor['pickled_model'] != 'model.skops':
        raise ValueError('Expected sklearn Pipeline in MLflow skops format')
    # Keep the allowlist in source, never accept arbitrary types from the artifact.
    model = load(path / 'model.skops', trusted=['numpy.dtype', 'xgboost.core.Booster',
                                               'xgboost.sklearn.XGBClassifier'])
    return model, meta.get('model_id') or meta['run_id']


def fetch(directory):
    uri = os.getenv('MLFLOW_MODEL_URI')
    run = os.getenv('MLFLOW_RUN_ID')
    local = os.getenv('MLFLOW_MODEL_DIR')
    if local:
        if uri or run:
            raise ValueError('Choose a local model directory or a remote model')
        return Path(local).resolve()
    if not os.getenv('MLFLOW_TRACKING_URI'):
        raise ValueError('Set MLFLOW_TRACKING_URI for remote models')
    from mlflow.tracking import MlflowClient
    source = resolve(MlflowClient(), uri, run)
    import mlflow.artifacts
    return Path(mlflow.artifacts.download_artifacts(artifact_uri=source, dst_path=str(directory)))


class XGBInference:
    def __init__(self):
        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier

        with TemporaryDirectory() as temp:
            self.model, self.version = load_export(fetch(temp))
        if not isinstance(self.model, Pipeline) or not isinstance(self.model[-1], XGBClassifier):
            raise ValueError('Expected sklearn Pipeline ending in XGBClassifier')
        if list(self.model.classes_) != [0, 1]:
            raise ValueError('Expected binary classes [0, 1]')
        self.names = list(self.model.feature_names_in_)
        if sorted(self.names) != sorted(FIELDS):
            raise ValueError(f'Unexpected input columns: {self.names}')
        self.model[-1].set_params(device='cpu', n_jobs=2)
        self.booster = self.model[-1].get_booster()
        self.booster.set_param({'device': 'cpu', 'nthread': 2})
        self.columns = []
        for name in self.model[:-1].get_feature_names_out():
            raw = name.split('__', 1)[-1]
            matches = [k for k in FIELDS if raw == k or raw.startswith(k + '_')]
            if len(matches) != 1:
                raise ValueError(f'Unknown encoded feature: {name}')
            self.columns.append(matches[0])
        case = Customer(**Customer.model_config['json_schema_extra']['example'])
        self.explain(case)

    def health(self):
        return Health(status='ready')

    def model_info(self):
        return {'model_version': self.version, 'model_type': 'XGBoost', 'threshold': 0.5}

    def predict(self, customer):
        frame = inputs([customer.model_dump()])[self.names]
        p = float(self.model.predict_proba(frame)[0, 1])
        return Prediction(probability=p, Response=int(p >= .5), threshold=.5,
                          model_version=self.version, model_type='XGBoost')

    def explain(self, customer):
        from xgboost import DMatrix
        x = inputs([customer.model_dump()])[self.names]
        matrix = DMatrix(self.model[:-1].transform(x), nthread=2)
        limit = getattr(self.booster, 'best_iteration', -1) + 1
        contributions = self.booster.predict(matrix, pred_contribs=True, iteration_range=(0, limit))[0]
        probability = self.predict(customer).probability
        if not np.isclose(float(contributions.sum()), self.booster.predict(
                matrix, output_margin=True, iteration_range=(0, limit))[0], atol=1e-4):
            raise ValueError('SHAP contributions do not sum to the raw margin')
        if not np.isclose(probability, 1 / (1 + np.exp(-float(contributions.sum()))), atol=1e-4):
            raise ValueError('Prediction and SHAP disagree')
        effects = dict.fromkeys(FIELDS, 0.0)
        for name, value in zip(self.columns, contributions[:-1], strict=True):
            effects[name] += float(value)
        top = sorted(effects, key=lambda key: abs(effects[key]), reverse=True)[:3]
        return Explanation(probability=probability,
                           factors=[Factor(label=LABELS[k], effect=effects[k]) for k in top])
