import os
import numpy as np
import torch
import torch.nn as nn

# ----- simple model: small MLP (fast)
class AnomalyMLP(nn.Module):
    def __init__(self, window: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # output anomaly probability 0..1
        )

    def forward(self, x):
        return self.net(x)

def make_synthetic_data(n_samples=4000, window=64, seed=0):
    rng = np.random.default_rng(seed)

    # Normal signals: sine wave + noise
    X = []
    y = []
    for _ in range(n_samples):
        t = np.linspace(0, 2*np.pi, window)
        base = np.sin(t) + 0.05 * rng.normal(size=window)

        label = 0
        # Inject anomaly sometimes
        if rng.random() < 0.35:
            label = 1
            anomaly_type = rng.integers(0, 3)

            if anomaly_type == 0:
                # spike
                idx = rng.integers(5, window-5)
                base[idx:idx+2] += rng.uniform(2.0, 4.0)
            elif anomaly_type == 1:
                # drift
                base += np.linspace(0, rng.uniform(0.5, 1.5), window)
            else:
                # stuck sensor (flatline section)
                start = rng.integers(5, window-10)
                base[start:start+8] = base[start]

        X.append(base.astype(np.float32))
        y.append([label])

    X = np.stack(X)  # (N, window)
    y = np.array(y, dtype=np.float32)  # (N, 1)
    return X, y

def main():
    window = 64
    X, y = make_synthetic_data(n_samples=4000, window=window, seed=42)

    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)

    model = AnomalyMLP(window=window)
    loss_fn = nn.BCELoss()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    batch = 128
    epochs = 8

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X_t.size(0))
        X_t = X_t[perm]
        y_t = y_t[perm]

        total_loss = 0.0
        for i in range(0, X_t.size(0), batch):
            xb = X_t[i:i+batch]
            yb = y_t[i:i+batch]

            pred = model(xb)
            loss = loss_fn(pred, yb)

            optim.zero_grad()
            loss.backward()
            optim.step()

            total_loss += float(loss.item()) * xb.size(0)

        avg_loss = total_loss / X_t.size(0)
        print(f"epoch {epoch}/{epochs} loss={avg_loss:.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "window": window},
        "models/model.pt"
    )
    print("Saved model to models/model.pt")

if __name__ == "__main__":
    main()