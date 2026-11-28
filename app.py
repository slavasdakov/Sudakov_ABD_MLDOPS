import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path("/app/out/model.pkl")

# глобал для модели — заполняется в lifespan
ml_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}. Сначала запусти сервис train.")
    with open(MODEL_PATH, "rb") as f:
        ml_model = pickle.load(f)
    print(f"Модель загружена из {MODEL_PATH}")
    yield
    ml_model = None


app = FastAPI(title="Airbnb Price Predictor", lifespan=lifespan)


class PredictRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    accommodates: int = Field(..., ge=1)
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[float] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictResponse(BaseModel):
    price: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ml_model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if ml_model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    payload = req.model_dump()
    X = pd.DataFrame([payload])

    try:
        pred = float(ml_model.predict(X)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка предсказания: {e}")

    if not np.isfinite(pred):
        raise HTTPException(status_code=500, detail="Модель вернула невалидное значение")
    return PredictResponse(price=pred)