from fastapi import FastAPI
from app.schemas import PredictRequest, PredictResponse
from app.inference import predict
from app.devices import get_device

app = FastAPI()

device = get_device()

@app.get("/")
def root():
    return {"status": "running", "device": device}

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    score = predict(req.values)
    return {"anomaly_score": score}