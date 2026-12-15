from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "co2_model.joblib"
FEATURES = ["engine", "cylandr", "fuelcomb"]

app = FastAPI(
    title="Vehicle CO2 Emissions Prediction API",
    description="Predicts vehicle CO2 emissions from engine specifications.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class VehicleInput(BaseModel):
    engine: float = Field(gt=0, description="Engine size in litres")
    cylandr: int = Field(gt=0, description="Number of cylinders")
    fuelcomb: float = Field(gt=0, description="Combined fuel consumption")


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {
        "status": "running",
        "model_loaded": load_model() is not None,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists(),
    }


@app.post("/predict")
def predict(data: VehicleInput):
    model = load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not trained yet. Run: python train.py",
        )

    values = data.model_dump()
    input_df = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = model.predict(input_df)[0]
    return {"prediction": float(prediction)}
