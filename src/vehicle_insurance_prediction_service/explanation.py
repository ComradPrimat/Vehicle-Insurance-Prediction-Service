"""Local SHAP decomposition. Group derived columns with their source fields."""
from collections import defaultdict

import pandas as pd
from catboost import Pool

from .inference import Customer, Explanation, Factor, prediction_frame


def explain_profile(model, c: Customer) -> Explanation:
    labels = {
        'Age': f'Возраст клиента · {c.Age}',
        'Gender': 'Пол · ' + ('мужской' if c.Gender == 'Male' else 'женский'),
        'Driving_License': 'Есть права' if c.Driving_License else 'Нет прав',
        'Previously_Insured': 'Уже застрахован' if c.Previously_Insured else 'Нет страховки',
        'Region_Code': f'Регион · {c.Region_Code}',
        'Vehicle_Age': 'Возраст авто · ' + {'< 1 Year': 'до года', '1-2 Year': '1–2 года',
                                         '> 2 Years': 'более 2 лет'}[c.Vehicle_Age],
        'Vehicle_Damage': 'Были повреждения' if c.Vehicle_Damage == 'Yes' else 'Без повреждений',
        'Annual_Premium': f'Премия · {c.Annual_Premium:g}',
        'Policy_Sales_Channel': f'Канал продаж · {c.Policy_Sales_Channel}',
        'Vintage': f'Дней с компанией · {c.Vintage}',
    }
    groups = {'AgeBand': 'Age', 'Premium2630': 'Annual_Premium', 'VehicleAgeOrder': 'Vehicle_Age'}
    x = prediction_frame(model, pd.DataFrame([c.model_dump()]))
    if 'DamagedUninsured' in x:
        groups.update(dict.fromkeys(['Previously_Insured', 'Vehicle_Damage', 'DamagedUninsured'], 'joint'))
        labels['joint'] = labels['Previously_Insured'] + ', ' + labels['Vehicle_Damage'].lower()
    pool = Pool(x, cat_features=model.get_cat_feature_indices())
    effects = model.get_feature_importance(pool, type='ShapValues', thread_count=2)[0, :-1]
    grouped = defaultdict(float)
    for key, effect in zip(x.columns, effects, strict=True):
        grouped[groups.get(key, key)] += float(effect)
    ordered = sorted(grouped, key=lambda k: abs(grouped[k]), reverse=True)
    return Explanation(
        probability=float(model.predict_proba(pool)[0, 1]),
        factors=[Factor(label=labels[k], effect=grouped[k]) for k in ordered[:3] if grouped[k]],
    )
