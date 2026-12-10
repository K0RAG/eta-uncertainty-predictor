# ETA Uncertainty Predictor (Multi-Quantile PyTorch + FastAPI)

Predicts calibrated arrival-time intervals (`p10`, `p50`, `p90`) rather than single point estimates, capturing time-of-day and directional traffic uncertainty across ~1.45M NYC taxi trips.

## Architecture
- **Shared Feature Pipeline (`src/features.py`):** Computes Haversine distance, Manhattan grid distance, directional deltas, cyclical compass bearing (`sin`/`cos`), and continuous cyclical clock/day-of-week embeddings—shared verbatim between training and FastAPI inference to prevent training-serving skew.
- **Non-Crossing Quantile MLP (`src/model.py` & `src/loss.py`):** Trained jointly with Multi-Quantile Pinball Loss (`q = 0.1, 0.5, 0.9`) using `F.softplus` positive increments so `p10 <= p50 <= p90` holds mathematically on every input.
- **Low-Latency Inference API (`api/main.py`):** Loads the fitted `StandardScaler` and PyTorch checkpoint once via FastAPI's `lifespan` hook and serves `/predict-eta`.

## Quickstart

```bash
# 1. Create environment & install dependencies
uv venv eta && source eta/bin/activate
uv pip install -r requirements.txt

# 2. Start the API server (uses pre-trained artifacts in artifacts/)
uvicorn api.main:app --reload

# 3. Run unit & integration tests
pytest -v
```

## Example Request & Response

```bash
curl -X POST http://127.0.0.1:8000/predict-eta \
  -H "Content-Type: application/json" \
  -d '{"pickup_lat": 40.7580, "pickup_lon": -73.9855, "dropoff_lat": 40.6413, "dropoff_lon": -73.7781, "pickup_datetime": "2026-12-09T17:30:00"}'
```

```json
{
  "fast_eta_mins": 52.7,
  "expected_eta_mins": 71.1,
  "slow_eta_mins": 93.7,
  "uncertainty_spread_mins": 41.0
}
```

## Test Set Calibration Benchmark (217,046 Chronological Trips)

| Model | 80% Coverage (PICP) | Mean Width (MPIW mins) | p50 MAE (mins) | Lower Tail (`< p10`) | Upper Tail (`< p90`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch Quantile MLP** | **0.7746** | **10.49** | **3.76** | **0.0970** | **0.8715** |
| **Sklearn Quantile GBDT** | 0.7663 | 10.12 | 3.80 | 0.0880 | 0.8543 |
