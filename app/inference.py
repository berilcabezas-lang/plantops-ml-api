import torch
import torch.nn as nn

class AnomalyMLP(nn.Module):
    def __init__(self, window: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

def load_model(device: torch.device):
    ckpt = torch.load("models/model.pt", map_location="cpu")
    window = ckpt["window"]
    model = AnomalyMLP(window=window)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)
    return model, window

@torch.inference_mode()
def predict(model, device: torch.device, values):
    x = torch.tensor(values, dtype=torch.float32).unsqueeze(0)  # (1, 64)
    x = x.to(device)
    y = model(x).squeeze().item()  # 0..1
    return float(y)