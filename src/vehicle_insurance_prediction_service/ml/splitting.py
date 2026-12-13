import pandas as pd


def split_test_tail(
    df: pd.DataFrame,
    test_size: int
)-> tuple[pd.DataFrame, pd.DataFrame]:
    if test_size <= 0:
        raise ValueError("Size of test part must be > 0")
    if len(df) <= test_size:
        raise ValueError("Dataset is too small")
    train_val = df.iloc[:-test_size]
    test = df.iloc[-test_size:]

    return train_val, test
