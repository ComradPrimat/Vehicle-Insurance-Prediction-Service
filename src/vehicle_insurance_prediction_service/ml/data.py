"""Утилиты для работы с данными
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold


def split_test_tail(
    df: pd.DataFrame,
    test_size: int
)-> tuple[pd.DataFrame, pd.DataFrame]:
    """Разбиение датасета на train/test
    """
    if test_size <= 0:
        raise ValueError("Size of test part must be > 0")
    if len(df) <= test_size:
        raise ValueError("Dataset is too small")
    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]

    return train, test


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Исправляет известные аномалии в данных
    """
    df["Region_Code"] = df["Region_Code"].replace({39.2: 39})
    return df


def cast(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит типы столбцов на месте
    """
    # ID
    df["id"] = df["id"].astype("int32")

    # Пол категориальный
    df["Gender"] = df["Gender"].astype("category")

    # Возраст водителя
    df["Age"] = df["Age"].astype("int8")

    # Наличие водительского удостоверения
    df["Driving_License"] = df["Driving_License"].astype("bool")

    # Код региона
    df["Region_Code"] = df["Region_Code"].astype("int8").astype("category")

    # Наличие страховки
    df["Previously_Insured"] = df["Previously_Insured"].astype("bool")

    # Возраст автомобиля
    vehicle_age_order = ["< 1 Year", "1-2 Year", "> 2 Years"]
    df["Vehicle_Age"] = pd.Categorical(
        df["Vehicle_Age"],
        categories=vehicle_age_order,
        ordered=True,
    )

    # Наличие повреждений автомобиля
    df["Vehicle_Damage"] = df["Vehicle_Damage"].map({"Yes": True, "No": False})

    # Годовая страховая премия
    df["Annual_Premium"] = df["Annual_Premium"].astype("float32")

    # Канал продаж
    df["Policy_Sales_Channel"] = df["Policy_Sales_Channel"].astype("int16").astype("category")

    # Продолжительность взаимодействия со страховой компанией (дни)
    df["Vintage"] = df["Vintage"].astype("int16")

    # Целевая переменная - гарантия страховки
    df["Response"] = df["Response"].astype("bool")

    return df


def make_fold_manifest(
    df: pd.DataFrame,
    target: str,
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    """Создаёт манифест разбиения датасета для кросс-валидации."""

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    folds = np.full(len(df), -1, dtype=np.int8)

    for fold, (_, val_indices) in enumerate(
        cv.split(df, df[target])
    ):
        folds[val_indices] = fold

    if np.any(folds == -1):
        raise RuntimeError("Some observations were not assigned to a fold")

    return pd.DataFrame({
        "id": df["id"].to_numpy(),
        "fold": folds,
    })
