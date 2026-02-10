import time
import torch

def run_benchmark(model, device, window, runs=200):
    x = torch.randn(1, window).to(device)

    # warmup
    for _ in range(10):
        _ = model(x)

    start = time.time()

    for _ in range(runs):
        _ = model(x)

    end = time.time()

    avg_ms = (end - start) / runs * 1000
    return round(avg_ms, 3)