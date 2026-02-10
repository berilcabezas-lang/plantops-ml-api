from app.benchmark import run_benchmark
from fastapi import FastAPI
import torch
from app.schemas import PredictRequest, PredictResponse
from app.devices import get_device
from app.inference import load_model, predict

app = FastAPI(title="PlantOps ML API", version="0.2.0")

device_str = get_device()
device = torch.device(device_str)

model, window = load_model(device=device)

@app.get("/")
def root():
    return {"status": "running", "device": device_str, "window": window}

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    score = predict(model=model, device=device, values=req.values)
    return {"anomaly_score": score, "device": device_str}

@app.get("/benchmark")
def benchmark():
    avg_ms = run_benchmark(model, device, window)
    return {
        "device": device_str,
        "avg_inference_ms": avg_ms
    }