# PlantOps ML API

A simple **PyTorch + FastAPI** service for anomaly detection on industrial sensor data.
Designed as a portfolio project demonstrating **machine learning inference, GPU acceleration, and API deployment**.

---

## What this project shows

* Training a PyTorch model
* Saving and loading model weights
* REST API for ML inference using FastAPI
* GPU acceleration on Mac (MPS) with CPU fallback
* Benchmark endpoint for inference speed

---

## Example Use Case

Monitoring industrial equipment such as:

* pumps
* turbines
* compressors

Sensor signals can be analyzed to detect:

* spikes
* drift
* abnormal patterns

The API returns an anomaly score that can be used for early fault detection.

---

## Project Structure

plantops-ml-api/

app/ → API and inference code
data/ → example requests
models/ → trained model weights
train.py → training script

---

## Installation

Create virtual environment:

python3 -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

---

## Train Model

python train.py

This creates:
models/model.pt

---

## Run API

uvicorn app.main:app --reload

Open in browser:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Benchmark

[http://127.0.0.1:8000/benchmark](http://127.0.0.1:8000/benchmark)

Shows average inference latency and device (CPU or MPS GPU).

---

## Technologies Used

* Python
* PyTorch
* FastAPI
* NumPy

---

## Author

Beril Cabezas
[https://github.com/berilcabezas-lang](https://github.com/berilcabezas-lang)
