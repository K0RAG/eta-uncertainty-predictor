from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from src.dataset import ETADataset
from src.features import FEATURE_COLS, extract_features
from src.loss import MultiQuantilePinballLoss
from src.model import ETAQuantileNet

DATA_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")

def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    running_loss = 0.0

    with torch.set_grad_enabled(is_train):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * len(X_batch)

    return running_loss / len(loader.dataset)

def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")

    X_train_raw = extract_features(train_df)
    X_val_raw = extract_features(val_df)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    joblib.dump(scaler, ARTIFACTS_DIR / "feature_scaler.joblib")

    train_ds = ETADataset(X_train, train_df["duration_mins"].to_numpy())
    val_ds = ETADataset(X_val, val_df["duration_mins"].to_numpy())

    train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4096, shuffle=False, num_workers=2, pin_memory=True)

    model = ETAQuantileNet(in_features=len(FEATURE_COLS)).to(device)
    criterion = MultiQuantilePinballLoss(quantiles=(0.1, 0.5, 0.9))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    for epoch in range(1, 16):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d} | Train Pinball: {train_loss:.4f} | Val Pinball: {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_state_dict": model.state_dict(), "in_features": len(FEATURE_COLS)},
                ARTIFACTS_DIR / "eta_quantile_mlp.pt",
            )

    print(f"Saved best model checkpoint (Val Pinball = {best_val_loss:.4f})")

if __name__ == "__main__":
    main()