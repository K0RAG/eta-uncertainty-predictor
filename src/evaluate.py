# src/evaluate.py
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

from src.features import FEATURE_COLS, extract_features
from src.model import ETAQuantileNet

DATA_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")

def compute_metrics(y_true: np.ndarray, preds: np.ndarray) -> dict:
    p10, p50, p90 = preds[:, 0], preds[:, 1], preds[:, 2]
    in_interval = (y_true >= p10) & (y_true <= p90)
    return {
        "PICP_80_target": float(np.mean(in_interval)),
        "MPIW_mins": float(np.mean(p90 - p10)),
        "p50_MAE_mins": float(np.mean(np.abs(y_true - p50))),
        "below_p10_target_0.10": float(np.mean(y_true < p10)),
        "below_p90_target_0.90": float(np.mean(y_true < p90)),
    }

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    scaler = joblib.load(ARTIFACTS_DIR / "feature_scaler.joblib")
    X_train = scaler.transform(extract_features(train_df))
    y_train = train_df["duration_mins"].to_numpy()

    X_test = scaler.transform(extract_features(test_df))
    y_test = test_df["duration_mins"].to_numpy()

    ckpt = torch.load(ARTIFACTS_DIR / "eta_quantile_mlp.pt", map_location=device, weights_only=True)
    model = ETAQuantileNet(in_features=ckpt["in_features"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        nn_preds = model(torch.tensor(X_test, dtype=torch.float32, device=device)).cpu().numpy()

    nn_metrics = compute_metrics(y_test, nn_preds)

    sub_idx = np.linspace(0, len(X_train) - 1, min(250_000, len(X_train)), dtype=int)
    gbdt_preds = []
    for q in (0.1, 0.5, 0.9):
        gbdt = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=150, random_state=42)
        gbdt.fit(X_train[sub_idx], y_train[sub_idx])
        gbdt_preds.append(gbdt.predict(X_test))
    gbdt_preds = np.column_stack(gbdt_preds)
    gbdt_metrics = compute_metrics(y_test, gbdt_preds)

    results = pd.DataFrame([nn_metrics, gbdt_metrics], index=["PyTorch Quantile MLP", "Sklearn Quantile GBDT"])
    print("\n=== Test Set Calibration & Accuracy Benchmark ===")
    print(results.round(4).to_string())

if __name__ == "__main__":
    main()