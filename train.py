import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def require_env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Не задана переменная окружения: {name}")
    return value


def main():
    key_id = require_env("YC_KEY_ID")
    access_key = require_env("YC_ACCESS_KEY")
    s3_bucket = require_env("YC_BUCKET")
    s3_endpoint = os.environ.get("YC_ENDPOINT", "https://storage.yandexcloud.net")
    s3_region = os.environ.get("YC_REGION", "ru-central1")
    s3_key = os.environ.get("S3_KEY", "prepared/train.csv")

    model_path = Path("/app/out/model.pkl")
    random_state = 42

    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=key_id,
        aws_secret_access_key=access_key,
        region_name=s3_region,
    )
    response = s3.get_object(Bucket=s3_bucket, Key=s3_key)
    df = pd.read_csv(response["Body"])
    print("Размер таблицы:", df.shape)

    df = df.dropna(subset=["price"]).drop_duplicates()
    df = df[(df["price"] > 0) & (df["price"] <= df["price"].quantile(0.99))].copy()
    print("После очистки:", df.shape)

    target = "price"
    drop_cols = ["price", "snapshot_date", "listing_id"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    print("Train:", X_train.shape, "Test:", X_test.shape)

    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, random_state=random_state
        )),
    ])

    model.fit(X_train, y_train)
    print("Модель обучена.")

    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2   = r2_score(y_test, y_pred)
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R2:   {r2:.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print("Модель сохранена:", model_path, f"({model_path.stat().st_size} байт)")

if __name__ == "__main__":
    main()