import json

import numpy as np
import pandas as pd
import torch

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.ehr_requests import (
    EhrTrainLstmRequest,
    EhrPredictLstmRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    PredictResponse,
    TrainResponse,
)
from core.sql.crud import datasets_crud, model_runs_crud, metrics_crud
from core.sql.database.context_manager import get_db

log = get_logger(__name__)

OBS_CSV = PROJECT_ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "observations.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "lstm_vitals"


def train_lstm(req: EhrTrainLstmRequest) -> TrainResponse:
    if not OBS_CSV.exists():
        return TrainResponse(status="error", message="observations.csv not found")

    from core.sql.utils.lstm_service import (
        load_observations,
        build_sequences,
        split_by_patient,
        train_lstm as _train,
        evaluate,
        get_test_predictions,
        save_artifacts,
    )

    df = load_observations(OBS_CSV)

    X, y, meta = build_sequences(df, seq_len=req.seq_len,
                                 min_series_len=req.min_series_len)

    if len(X) < 50:
        return TrainResponse(
            status="error",
            message=f"Only {len(X)} sequences built — need more data. "
                    "Try reducing seq_len or min_series_len.",
        )

    (X_tr, y_tr, m_tr), (X_va, y_va, m_va), (X_te, y_te, m_te) = \
        split_by_patient(X, y, meta)

    model, train_losses, val_losses = _train(
        X_tr, y_tr, X_va, y_va,
        hidden_size=req.hidden_size,
        num_layers=req.num_layers,
        epochs=req.epochs,
        batch_size=req.batch_size,
        lr=req.learning_rate,
    )

    metrics = evaluate(model, X_te, y_te, m_te)
    preds_df = get_test_predictions(model, X_te, y_te, m_te)

    save_artifacts(
        model, metrics, train_losses, val_losses, preds_df, ARTIFACTS_DIR,
        hidden_size=req.hidden_size, num_layers=req.num_layers,
        seq_len=req.seq_len,
    )

    # Log to DB
    hyperparams = json.dumps({
        "seq_len": req.seq_len,
        "hidden_size": req.hidden_size,
        "num_layers": req.num_layers,
        "epochs": req.epochs,
        "batch_size": req.batch_size,
        "learning_rate": req.learning_rate,
    })

    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "mimic_demo_observations")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="lstm_vitals_forecast",
            model_type="pytorch_lstm",
            dataset_id=dataset_id,
            hyperparameters=hyperparams,
        )

        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=train_losses[-1] if train_losses else None,
            test_score=metrics["test_rmse"],
        )

        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        metrics_crud.bulk_create_metrics(db, run.id, flat, split="test")

        run_id = run.id

    log.info("LSTM train done — run_id=%d  RMSE=%.4f  MAE=%.4f",
             run_id, metrics["test_rmse"], metrics["test_mae"])

    return TrainResponse(
        status="success",
        message=(
            f"LSTM trained ({req.epochs} epochs). "
            f"Test RMSE={metrics['test_rmse']:.4f}, MAE={metrics['test_mae']:.4f}"
        ),
        run_id=run_id,
        train_score=train_losses[-1] if train_losses else None,
        test_score=metrics["test_rmse"],
    )


def predict_lstm(req: EhrPredictLstmRequest) -> PredictResponse:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return PredictResponse(
            status="error",
            details={"message": "Run /ehr/train-lstm first"},
        )

    from core.sql.utils.lstm_service import load_observations, load_model

    saved = json.loads(metrics_path.read_text())
    hidden_size = saved.get("hidden_size", 64)
    num_layers = saved.get("num_layers", 1)
    seq_len = saved.get("seq_len", 8)

    model = load_model(ARTIFACTS_DIR, hidden_size=hidden_size,
                       num_layers=num_layers)

    df = load_observations(OBS_CSV)
    mask = (df["patient_id"] == req.patient_id) & (df["display"] == req.display)
    series = df.loc[mask, "value"].values.astype(np.float32)

    if len(series) < seq_len:
        return PredictResponse(
            status="error",
            details={
                "message": f"Patient has only {len(series)} observations for "
                           f"'{req.display}', need at least {seq_len}",
            },
        )

    vmin, vmax = series.min(), series.max()
    rng = vmax - vmin if vmax != vmin else 1.0
    normed = (series - vmin) / rng

    # Auto-regressive multi-step prediction
    window = normed[-seq_len:].copy().astype(np.float32)
    predictions = []
    model.eval()
    for _ in range(req.n_steps):
        inp = torch.from_numpy(window.reshape(1, seq_len, 1))
        with torch.no_grad():
            pred_norm = model(inp).item()
        pred_orig = float(pred_norm) * float(rng) + float(vmin)
        predictions.append(round(pred_orig, 2))
        window = np.append(window[1:], np.float32(pred_norm))

    return PredictResponse(
        status="success",
        prediction=f"Next {req.n_steps} values for {req.display}",
        confidence=None,
        details={
            "patient_id": req.patient_id,
            "display": req.display,
            "last_actual": round(float(series[-1]), 2),
            "predictions": predictions,
        },
    )
