from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
import joblib
import pandas as pd
import torch

from api.schemas import ETAPredictionRequest, ETAPredictionResponse
from src.features import extract_features
from src.model import ETAQuantileNet

ARTIFACTS_DIR = Path("artifacts")
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    scaler = joblib.load(ARTIFACTS_DIR / "feature_scaler.joblib")
    ckpt = torch.load(ARTIFACTS_DIR / "eta_quantile_mlp.pt", map_location="cpu", weights_only=True)
    model = ETAQuantileNet(in_features=ckpt["in_features"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    state["scaler"] = scaler
    state["model"] = model
    yield
    state.clear()

app = FastAPI(title="ETA Uncertainty Predictor", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict-eta", response_model=ETAPredictionResponse)
def predict_eta(req: ETAPredictionRequest):
    row = pd.DataFrame([{
        "pickup_latitude": req.pickup_lat,
        "pickup_longitude": req.pickup_lon,
        "dropoff_latitude": req.dropoff_lat,
        "dropoff_longitude": req.dropoff_lon,
        "pickup_datetime": req.pickup_datetime.replace(tzinfo=None),
    }])

    raw_feats = extract_features(row)
    scaled_feats = state["scaler"].transform(raw_feats)

    with torch.no_grad():
        preds = state["model"](torch.tensor(scaled_feats, dtype=torch.float32)).squeeze(0).tolist()

    p10, p50, p90 = round(preds[0], 1), round(preds[1], 1), round(preds[2], 1)
    return ETAPredictionResponse(
        fast_eta_mins=p10,
        expected_eta_mins=p50,
        slow_eta_mins=p90,
        uncertainty_spread_mins=round(p90 - p10, 1),
    )