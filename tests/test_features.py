import numpy as np
import pandas as pd
from src.features import extract_features, haversine_km

def test_midnight_wraparound_continuity():
    df = pd.DataFrame([
        {"pickup_latitude": 40.75, "pickup_longitude": -73.98, "dropoff_latitude": 40.76, "dropoff_longitude": -73.97, "pickup_datetime": "2026-12-09 23:55:00"},
        {"pickup_latitude": 40.75, "pickup_longitude": -73.98, "dropoff_latitude": 40.76, "dropoff_longitude": -73.97, "pickup_datetime": "2026-12-10 00:05:00"},
    ])
    feats = extract_features(df)
    assert np.allclose(feats[0, 6:8], feats[1, 6:8], atol=0.05)

def test_times_square_to_jfk_distance():
    dist = haversine_km(np.array([40.7580]), np.array([-73.9855]), np.array([40.6413]), np.array([-73.7781]))[0]
    assert 20.0 <= dist <= 23.0