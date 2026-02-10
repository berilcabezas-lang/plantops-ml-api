import numpy as np

def predict(values):
    score = float(np.std(values))
    return score