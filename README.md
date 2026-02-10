# PlantOps ML API

A simple **PyTorch + FastAPI** project that demonstrates:

* Industrial sensor anomaly scoring
* REST API for inference
* GPU acceleration on Mac (MPS) or CPU fallback

This project is designed as a portfolio project for AI / ML engineering roles, with an OT (operational technology) / power-plant style use case.

---

## Features

* FastAPI inference API
* PyTorch device detection (MPS / CUDA / CPU)
* Example sensor data
* Easy to run locally

---

## Project Structure

plantops-ml-api/

app/ → API code
data/ → example requests
models/ → saved model weights (future)

---

## Installation

Create virtual environment:

python3 -m venv .venv
source .venv/bin/activate

Install dependencies:

pip install -r requirements.txt

---

## Run the API

uvicorn app.main:app --reload

Open in browser:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Test the API

Example request:

{
"values": [10,11,10,10,50]
}

---

## Example Use Case

Monitoring industrial sensor signals such as:

* vibration
* temperature
* pressure

The API returns an anomaly score that can be used for early fault detection.

---

## Author

Beril Cabezas

GitHub: [https://github.com/berilcabezas-lang](https://github.com/berilcabezas-lang)
