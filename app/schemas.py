from pydantic import BaseModel, Field
from typing import List

class PredictRequest(BaseModel):
    # we will use 64 numbers per request
    values: List[float] = Field(..., min_length=64, max_length=64)

class PredictResponse(BaseModel):
    anomaly_score: float
    device: str