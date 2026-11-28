import pandas as pd


def _clean(df):
    df = df.dropna(subset=["price"]).drop_duplicates()
    return df[(df["price"] > 0) & (df["price"] <= df["price"].quantile(0.99))].copy()


def test_dropna_removes_nan_price(small_df):
    df = small_df.copy()
    df.loc[0, "price"] = None
    out = df.dropna(subset=["price"])
    assert out["price"].isna().sum() == 0
    assert len(out) == len(small_df) - 1


def test_drop_duplicates(small_df):
    df = pd.concat([small_df, small_df.iloc[[0]]], ignore_index=True)
    assert len(df.drop_duplicates()) == len(small_df)


def test_clean_no_nan_no_dupes(small_df):
    df = small_df.copy()
    df.loc[0, "price"] = None
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    out = _clean(df)
    assert out["price"].isna().sum() == 0
    assert out.duplicated().sum() == 0


def test_clean_cuts_outliers(small_df):
    df = small_df.copy()
    df.loc[0, "price"] = df["price"].max() * 100
    assert _clean(df)["price"].max() <= df["price"].quantile(0.99)