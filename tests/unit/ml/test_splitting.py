import pandas as pd
import pytest


from vehicle_insurance_prediction_service.ml.splitting import split_test_tail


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
