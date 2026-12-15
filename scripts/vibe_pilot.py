"""Score the saved, anonymized Llama/CatBoost pilot without API calls."""
from pathlib import Path

import pandas as pd

from vehicle_insurance_prediction_service.ml.metrics import evaluate


def main():
    root = Path(__file__).resolve().parents[1] / 'docs' / 'pilot'
    scores = pd.read_json(root / 'scores.json')
    output = []
    for name in ['llama', 'catboost']:
        groups = pd.DataFrame([evaluate(g.actual, g[name]) for _, g in scores.groupby('group')])
        table = pd.DataFrame({'all_100': evaluate(scores.actual, scores[name]),
                              'mean_5_groups': groups.mean(), 'std_5_groups': groups.std()})
        output.append(table.assign(model=name))
    data = pd.concat(output).rename_axis('metric').reset_index()
    data[['model', 'metric', 'all_100', 'mean_5_groups', 'std_5_groups']].to_csv(
        root / 'pilot-metrics.csv', sep=';', decimal=',', index=False, float_format='%.6f', encoding='utf-8-sig'
    )


if __name__ == '__main__':
    main()
