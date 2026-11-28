import pickle

import numpy as np
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor


@pytest.fixture(scope="session")
def small_df():
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame({
        "listing_id": range(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.uniform(51.3, 51.6, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.integers(1, 4, n).astype(float),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Southwark", "Croydon"], n),
        "property_type": rng.choice(["Entire rental unit", "Entire condo", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
    })
    df["price"] = (50 + 20 * df["accommodates"] + 10 * df["bedrooms"] + rng.normal(0, 5, n)).clip(lower=1.0)
    return df


@pytest.fixture(scope="session")
def fitted_pipeline(small_df):
    drop = ["price", "snapshot_date", "listing_id"]
    X = small_df[[c for c in small_df.columns if c not in drop]]
    y = small_df["price"]
    num = X.select_dtypes(include=["number"]).columns.tolist()
    cat = X.select_dtypes(exclude=["number"]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    pipe = Pipeline([
        ("preprocessor", pre),
        ("regressor", HistGradientBoostingRegressor(max_iter=50, random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


@pytest.fixture()
def tmp_model_path(tmp_path, fitted_pipeline):
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    return path


@pytest.fixture()
def client(tmp_model_path, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_model_path)
    from fastapi.testclient import TestClient
    with TestClient(app_module.app) as c:
        yield c