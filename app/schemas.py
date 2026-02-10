from pydantic import BaseModel
from typing import List

class PredictRequest(BaseModel):
    values: List[float]

class PredictResponse(BaseModel):
    anomaly_score: float