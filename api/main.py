"""FastAPI service exposing the churn model.

Loads random_forest_churn.joblib once at startup, derives label encoders
and defaults from the training CSV, and exposes a POST /predict endpoint.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.preprocessing import build_artifacts, encode_input

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "random_forest_churn.joblib"

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    feature_order, encoders, defaults = build_artifacts()
    state["feature_order"] = feature_order
    state["encoders"] = encoders
    state["defaults"] = defaults
    state["categorical_choices"] = {
        col: sorted(mapping.keys()) for col, mapping in encoders.items()
    }
    yield
    state.clear()


app = FastAPI(title="Student Churn Predictor", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    features: dict[str, Any]


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability: float


@app.get("/")
def root():
    return {"status": "ok", "service": "student-churn-predictor"}


@app.get("/health")
def health():
    return {"ok": "model" in state}


@app.get("/schema")
def schema():
    """Expose feature names + categorical choices so the UI can build forms."""
    return {
        "feature_order": state["feature_order"],
        "categorical_choices": state["categorical_choices"],
        "defaults": state["defaults"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")

    row = encode_input(
        req.features,
        state["feature_order"],
        state["encoders"],
        state["defaults"],
    )
    X = pd.DataFrame([row], columns=state["feature_order"])

    model = state["model"]
    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)
    return PredictResponse(
        prediction=pred,
        label="Churned" if pred == 1 else "Active",
        probability=proba,
    )
