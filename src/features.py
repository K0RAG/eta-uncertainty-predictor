import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0

FEATURE_COLS = [
    "haversine_km",
    "manhattan_km",
    "delta_lat",
    "delta_lon",
    "bearing_sin",
    "bearing_cos",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def manhattan_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    north_south = haversine_km(lat1, lon1, lat2, lon1)
    east_west = haversine_km(lat1, lon1, lat1, lon2)
    return north_south + east_west

def compass_bearing_rad(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    lat1_r, lat2_r = np.radians(lat1), np.radians(lat2)
    dlon_r = np.radians(lon2 - lon1)
    y = np.sin(dlon_r) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon_r)
    return np.arctan2(y, x)

def extract_features(df: pd.DataFrame) -> np.ndarray:
    lat1 = df["pickup_latitude"].to_numpy(dtype=np.float64)
    lon1 = df["pickup_longitude"].to_numpy(dtype=np.float64)
    lat2 = df["dropoff_latitude"].to_numpy(dtype=np.float64)
    lon2 = df["dropoff_longitude"].to_numpy(dtype=np.float64)
    dt = pd.to_datetime(df["pickup_datetime"])

    hav = haversine_km(lat1, lon1, lat2, lon2)
    man = manhattan_km(lat1, lon1, lat2, lon2)
    bearing = compass_bearing_rad(lat1, lon1, lat2, lon2)

    frac_hour = dt.dt.hour.to_numpy() + dt.dt.minute.to_numpy() / 60.0
    hour_angle = 2.0 * np.pi * frac_hour / 24.0

    dow = dt.dt.day_of_week.to_numpy()
    dow_angle = 2.0 * np.pi * dow / 7.0
    is_weekend = (dow >= 5).astype(np.float32)

    return np.column_stack([
        hav,
        man,
        lat2 - lat1,
        lon2 - lon1,
        np.sin(bearing),
        np.cos(bearing),
        np.sin(hour_angle),
        np.cos(hour_angle),
        np.sin(dow_angle),
        np.cos(dow_angle),
        is_weekend,
    ]).astype(np.float32)