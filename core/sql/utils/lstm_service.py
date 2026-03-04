"""LSTM time-series forecasting for patient vitals / observations.

Pipeline
--------
1. Load ``observations.csv``, keep rows with numeric values.
2. Group by ``(patient_id, display)`` to form per-vital time series.
3. Filter for series with >= ``min_series_len`` observations.
4. Per-series min-max normalisation to [0, 1].
5. Sliding-window: input = past ``seq_len`` values → target = next value.
6. Train / val / test split **by patient** (70/15/15).
7. Train a small PyTorch LSTM (1-2 layers, configurable hidden size).
8. Evaluate with RMSE and MAE (rescaled to original units).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from core.commons.logger import get_logger

log = get_logger(__name__)

# ── data helpers ──────────────────────────────────────────────────────────


def load_observations(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    df["effectiveDateTime"] = pd.to_datetime(
        df["effectiveDateTime"], utc=True, errors="coerce",
    )
    df = df.dropna(subset=["effectiveDateTime"])
    df = df.sort_values(["patient_id", "display", "effectiveDateTime"])
    return df


def build_sequences(
    df: pd.DataFrame,
    seq_len: int = 8,
    min_series_len: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Build sliding-window sequences from per-(patient, vital) series.

    Returns
    -------
    X : (N, seq_len, 1)  — input windows (normalised)
    y : (N, 1)           — target values (normalised)
    meta : list of dicts with patient_id, display, vmin, vmax per window
    """
    X_all, y_all, meta = [], [], []

    for (pid, disp), grp in df.groupby(["patient_id", "display"]):
        vals = grp["value"].values.astype(np.float32)
        if len(vals) < min_series_len:
            continue

        vmin, vmax = vals.min(), vals.max()
        rng = vmax - vmin if vmax != vmin else 1.0
        normed = (vals - vmin) / rng

        for i in range(len(normed) - seq_len):
            X_all.append(normed[i : i + seq_len])
            y_all.append(normed[i + seq_len])
            meta.append({
                "patient_id": pid,
                "display": disp,
                "vmin": float(vmin),
                "vmax": float(vmax),
            })

    X = np.array(X_all, dtype=np.float32).reshape(-1, seq_len, 1)
    y = np.array(y_all, dtype=np.float32).reshape(-1, 1)
    log.info("Built %d sequences (seq_len=%d) from %d series",
             len(X), seq_len, df.groupby(["patient_id", "display"]).ngroups)
    return X, y, meta


def split_by_patient(
    X: np.ndarray,
    y: np.ndarray,
    meta: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """Split windows by patient so no patient leaks across splits."""
    pids = list({m["patient_id"] for m in meta})
    rng = np.random.RandomState(seed)
    rng.shuffle(pids)

    n_train = int(len(pids) * train_ratio)
    n_val = int(len(pids) * val_ratio)
    train_pids = set(pids[:n_train])
    val_pids = set(pids[n_train : n_train + n_val])
    test_pids = set(pids[n_train + n_val :])

    def _mask(pid_set):
        return np.array([m["patient_id"] in pid_set for m in meta])

    tr = _mask(train_pids)
    va = _mask(val_pids)
    te = _mask(test_pids)

    log.info("Split — train=%d  val=%d  test=%d  (patients %d/%d/%d)",
             tr.sum(), va.sum(), te.sum(),
             len(train_pids), len(val_pids), len(test_pids))
    return (
        (X[tr], y[tr], [m for m, f in zip(meta, tr) if f]),
        (X[va], y[va], [m for m, f in zip(meta, va) if f]),
        (X[te], y[te], [m for m, f in zip(meta, te) if f]),
    )


# ── model ─────────────────────────────────────────────────────────────────


class VitalsLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ── training ──────────────────────────────────────────────────────────────


def train_lstm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    hidden_size: int = 64,
    num_layers: int = 1,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> tuple[VitalsLSTM, list[float], list[float]]:
    """Train LSTM and return (model, train_losses, val_losses)."""

    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val), torch.from_numpy(y_val),
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    model = VitalsLSTM(
        input_size=1, hidden_size=hidden_size, num_layers=num_layers,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        # train
        model.train()
        running = 0.0
        for xb, yb in train_dl:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        train_losses.append(running / len(train_ds))

        # validate
        model.eval()
        running_v = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                pred = model(xb)
                running_v += criterion(pred, yb).item() * xb.size(0)
        val_losses.append(running_v / len(val_ds))

        if epoch % 5 == 0 or epoch == 1:
            log.info("Epoch %d/%d — train_loss=%.6f  val_loss=%.6f",
                     epoch, epochs, train_losses[-1], val_losses[-1])

    return model, train_losses, val_losses


# ── evaluation ────────────────────────────────────────────────────────────


def evaluate(
    model: VitalsLSTM,
    X_test: np.ndarray,
    y_test: np.ndarray,
    meta_test: list[dict],
) -> dict:
    """Evaluate model on test set.  Returns metrics in original scale."""
    model.eval()
    with torch.no_grad():
        preds_norm = model(torch.from_numpy(X_test)).numpy().flatten()
    y_norm = y_test.flatten()

    # Rescale to original values
    preds_orig = np.empty_like(preds_norm)
    y_orig = np.empty_like(y_norm)
    for i, m in enumerate(meta_test):
        rng = m["vmax"] - m["vmin"] if m["vmax"] != m["vmin"] else 1.0
        preds_orig[i] = preds_norm[i] * rng + m["vmin"]
        y_orig[i] = y_norm[i] * rng + m["vmin"]

    rmse = float(np.sqrt(np.mean((preds_orig - y_orig) ** 2)))
    mae = float(np.mean(np.abs(preds_orig - y_orig)))

    # Per-vital metrics
    per_vital: dict[str, dict] = {}
    displays = np.array([m["display"] for m in meta_test])
    for disp in np.unique(displays):
        mask = displays == disp
        if mask.sum() < 2:
            continue
        d_rmse = float(np.sqrt(np.mean((preds_orig[mask] - y_orig[mask]) ** 2)))
        d_mae = float(np.mean(np.abs(preds_orig[mask] - y_orig[mask])))
        per_vital[disp] = {"rmse": round(d_rmse, 4), "mae": round(d_mae, 4),
                           "n_samples": int(mask.sum())}

    metrics = {
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "n_test_samples": len(y_test),
        "per_vital": per_vital,
    }
    log.info("Test — RMSE=%.4f  MAE=%.4f  (%d samples)", rmse, mae, len(y_test))
    return metrics


def get_test_predictions(
    model: VitalsLSTM,
    X_test: np.ndarray,
    y_test: np.ndarray,
    meta_test: list[dict],
) -> pd.DataFrame:
    """Return a DataFrame with actual, predicted, patient_id, display."""
    model.eval()
    with torch.no_grad():
        preds_norm = model(torch.from_numpy(X_test)).numpy().flatten()
    y_norm = y_test.flatten()

    rows = []
    for i, m in enumerate(meta_test):
        rng = m["vmax"] - m["vmin"] if m["vmax"] != m["vmin"] else 1.0
        rows.append({
            "patient_id": m["patient_id"],
            "display": m["display"],
            "actual": float(y_norm[i] * rng + m["vmin"]),
            "predicted": float(preds_norm[i] * rng + m["vmin"]),
        })
    return pd.DataFrame(rows)


# ── save / load ───────────────────────────────────────────────────────────


def save_artifacts(
    model: VitalsLSTM,
    metrics: dict,
    train_losses: list[float],
    val_losses: list[float],
    predictions_df: pd.DataFrame,
    artifacts_dir: Path,
    hidden_size: int = 64,
    num_layers: int = 1,
    seq_len: int = 8,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), artifacts_dir / "lstm_weights.pt")

    metrics["hidden_size"] = hidden_size
    metrics["num_layers"] = num_layers
    metrics["seq_len"] = seq_len
    metrics["train_losses"] = [round(l, 6) for l in train_losses]
    metrics["val_losses"] = [round(l, 6) for l in val_losses]

    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    predictions_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)
    log.info("Saved LSTM artifacts to %s", artifacts_dir)


def load_model(artifacts_dir: Path, hidden_size: int = 64,
               num_layers: int = 1) -> VitalsLSTM:
    model = VitalsLSTM(input_size=1, hidden_size=hidden_size,
                       num_layers=num_layers)
    model.load_state_dict(
        torch.load(artifacts_dir / "lstm_weights.pt", weights_only=True)
    )
    model.eval()
    return model
