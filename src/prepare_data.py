from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/train.csv")
OUT_DIR = Path("data/processed")

LAT_MIN, LAT_MAX = 40.50, 40.95
LON_MIN, LON_MAX = -74.25, -73.70

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df["duration_mins"] = df["trip_duration"] / 60.0

    valid_mask = (
        df["pickup_datetime"].notna()
        & (df["duration_mins"] >= 1.0)
        & (df["duration_mins"] <= 180.0)
        & df["pickup_latitude"].between(LAT_MIN, LAT_MAX)
        & df["dropoff_latitude"].between(LAT_MIN, LAT_MAX)
        & df["pickup_longitude"].between(LON_MIN, LON_MAX)
        & df["dropoff_longitude"].between(LON_MIN, LON_MAX)
    )
    df = df.loc[valid_mask, [
        "pickup_datetime",
        "pickup_latitude",
        "pickup_longitude",
        "dropoff_latitude",
        "dropoff_longitude",
        "duration_mins",
    ]].copy()

    df = df.sort_values("pickup_datetime").reset_index(drop=True)

    n = len(df)
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    train_df.to_parquet(OUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(OUT_DIR / "val.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test.parquet", index=False)

    print(f"Cleaned rows: {n:,} | Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

if __name__ == "__main__":
    main()