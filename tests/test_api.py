from fastapi.testclient import TestClient
from api.main import app

def test_predict_eta_endpoint():
    with TestClient(app) as client:
        resp = client.post(
            "/predict-eta",
            json={
                "pickup_lat": 40.7580,
                "pickup_lon": -73.9855,
                "dropoff_lat": 40.6413,
                "dropoff_lon": -73.7781,
                "pickup_datetime": "2026-12-09T17:30:00",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["fast_eta_mins"] <= body["expected_eta_mins"] <= body["slow_eta_mins"]