import pandas as pd
import pytest


from vehicle_insurance_prediction_service.ml.data import split_test_tail, cast


def test_split_test_tail():
    df = pd.DataFrame({"id": range(10)})

    train_val, test = split_test_tail(df, test_size=3)

    assert train_val["id"].tolist() == list(range(7))
    assert test["id"].tolist() == [7, 8, 9]


@pytest.mark.parametrize("test_size", [0, -1, 10, 11])
def test_split_test_tail_invalid_size(test_size):
    df = pd.DataFrame({"id": range(10)})

    with pytest.raises(ValueError):
        split_test_tail(df, test_size)


def test_cast():
    df = pd.DataFrame({
        "id": [0, 1, 2],
        "Gender": ["Male", "Female", "Male"],
        "Age": [25, 40, 60],
        "Driving_License": [1, 0, 1],
        "Region_Code": [28.0, 39.2, 15.0],
        "Previously_Insured": [0, 1, 0],
        "Vehicle_Age": ["< 1 Year", "1-2 Year", "> 2 Years"],
        "Vehicle_Damage": ["Yes", "No", "Yes"],
        "Annual_Premium": [35000.0, 25000.0, 45000.0],
        "Policy_Sales_Channel": [124.0, 26.0, 152.0],
        "Vintage": [100, 200, 299],
        "Response": [1, 0, 1],
    })

    result = cast(df)

    # Проверка схемы типов
    expected_dtypes = {
        "id": "int32",
        "Gender": "category",
        "Age": "int8",
        "Driving_License": "bool",
        "Region_Code": "category",
        "Previously_Insured": "bool",
        "Vehicle_Age": "category",
        "Vehicle_Damage": "bool",
        "Annual_Premium": "float32",
        "Policy_Sales_Channel": "category",
        "Vintage": "int16",
        "Response": "bool",
    }

    assert result.dtypes.astype(str).to_dict() == expected_dtypes

    # Проверка количества и порядка записей
    assert result.shape == (3, 12)
    assert result["id"].tolist() == [0, 1, 2]

    # Проверка преобразования значений
    assert result["Vehicle_Damage"].tolist() == [True, False, True]
    assert result["Response"].tolist() == [True, False, True]

    # Проверка сохранения аномального кода региона
    assert result["Region_Code"].tolist() == pytest.approx(
        [28.0, 39.2, 15.0]
    )

    # Проверка порядка категорий
    assert result["Vehicle_Age"].cat.ordered
    assert result["Vehicle_Age"].cat.categories.tolist() == [
        "< 1 Year", "1-2 Year", "> 2 Years"
    ]

    # Проверка отсутствия новых пропусков
    assert not result.isna().any().any()
