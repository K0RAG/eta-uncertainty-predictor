from datetime import datetime, timezone
from pydantic import BaseModel, Field

class ETAPredictionRequest(BaseModel):
    pickup_lat: float = Field(..., ge=40.50, le=40.95, examples=[40.7580])
    pickup_lon: float = Field(..., ge=-74.25, le=-73.70, examples=[-73.9855])
    dropoff_lat: float = Field(..., ge=40.50, le=40.95, examples=[40.6413])
    dropoff_lon: float = Field(..., ge=-74.25, le=-73.70, examples=[-73.7781])
    pickup_datetime: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        examples=["2026-12-09T17:30:00"],
    )

class ETAPredictionResponse(BaseModel):
    fast_eta_mins: float
    expected_eta_mins: float
    slow_eta_mins: float
    uncertainty_spread_mins: float