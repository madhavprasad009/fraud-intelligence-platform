"""
Module 5: PyTorch Autoencoder for anomaly detection.

Idea: train ONLY on normal transactions. The network learns to rebuild "normal".
A fraud transaction is rebuilt badly -> high reconstruction error -> anomaly.
This can catch new fraud patterns that the supervised XGBoost never saw.
"""
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_DIR, PROCESSED, REPORT_DIR
from src.feature_engineering.features import FEATURES

AE_PATH = MODEL_DIR / "autoencoder.pt"
AE_SCALER = MODEL_DIR / "autoencoder_scaler.joblib"
LOG_COLS = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
            "error_balance_orig", "error_balance_dest", "amount_to_balance", "orig_txn_count",
            "dest_txn_count", "dest_unique_senders", "orig_velocity_24h"]


class AutoEncoder(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _prep(X: pd.DataFrame) -> np.ndarray:
    X = X.copy()
    for c in LOG_COLS:
        X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
    return X.to_numpy(dtype=np.float32)


def reconstruction_error(model, scaler, X: pd.DataFrame) -> np.ndarray:
    x = torch.tensor(scaler.transform(_prep(X)), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        return ((model(x) - x) ** 2).mean(dim=1).numpy()


def main(epochs: int = 15, batch: int = 1024):
    torch.manual_seed(0)
    df = pd.read_parquet(PROCESSED)
    X = df[[f"f_{c}" for c in FEATURES]]
    X.columns = FEATURES
    y = df["isFraud"].to_numpy()
    cut = df["step"].quantile(0.8)
    tr, te = (df["step"] <= cut).to_numpy(), (df["step"] > cut).to_numpy()

    normal = X[tr & (y == 0)]
    scaler = StandardScaler().fit(_prep(normal))
    xt = torch.tensor(scaler.transform(_prep(normal)), dtype=torch.float32)

    model = AutoEncoder(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        total = 0.0
        model.train()
        for i in range(0, len(xt), batch):
            b = xt[perm[i:i + batch]]
            opt.zero_grad()
            loss = loss_fn(model(b), b)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"epoch {ep + 1:2d}/{epochs} loss {total / len(xt):.5f}")

    err = reconstruction_error(model, scaler, X[te])
    threshold = float(np.percentile(reconstruction_error(model, scaler, normal.sample(min(50000, len(normal)), random_state=0)), 99))
    res = {
        "roc_auc": round(float(roc_auc_score(y[te], err)), 4),
        "pr_auc": round(float(average_precision_score(y[te], err)), 4),
        "threshold_p99_normal": round(threshold, 5),
        "recall_at_threshold": round(float((err[y[te] == 1] > threshold).mean()), 4),
        "flag_rate_at_threshold": round(float((err > threshold).mean()), 4),
    }
    torch.save(model.state_dict(), AE_PATH)
    joblib.dump({"scaler": scaler, "threshold": threshold}, AE_SCALER)
    (REPORT_DIR / "autoencoder_metrics.json").write_text(json.dumps(res, indent=2))
    print("Autoencoder (unsupervised, never saw fraud labels):", res)
    return res


if __name__ == "__main__":
    main()
