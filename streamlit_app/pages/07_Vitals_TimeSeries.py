import streamlit as st
import requests
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Vitals — LSTM Time Series", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

METRICS_PATH = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "lstm_vitals" / "metrics.json"
PREDS_PATH = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "lstm_vitals" / "test_predictions.csv"
OBS_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "observations.csv"

st.title("Patient Vitals — LSTM Time-Series Forecasting")
st.caption(
    "An LSTM model trained on per-(patient, vital) observation sequences. "
    "Given a window of past values it predicts the next measurement."
)

# ── Load artifacts ───────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


@st.cache_data(ttl=300)
def load_predictions():
    if PREDS_PATH.exists():
        return pd.read_csv(PREDS_PATH)
    return None


@st.cache_data(ttl=300)
def load_observations():
    if OBS_PATH.exists():
        return pd.read_csv(OBS_PATH)
    return None


metrics = load_metrics()
preds_df = load_predictions()
obs_df = load_observations()

# ── Metrics summary ──────────────────────────────────────────────────────────

if metrics:
    st.subheader("Model Performance")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Test RMSE", f"{metrics.get('test_rmse', 0):.4f}")
    mc2.metric("Test MAE", f"{metrics.get('test_mae', 0):.4f}")
    mc3.metric("Seq Length", metrics.get("seq_len", "—"))
    mc4.metric("Hidden Size", metrics.get("hidden_size", "—"))

    # Per-vital metrics
    per_vital = metrics.get("per_vital", {})
    if per_vital:
        rows = [{"Vital": k, "RMSE": v["rmse"], "MAE": v["mae"],
                 "Samples": v.get("n_samples", 0)}
                for k, v in per_vital.items()]
        vdf = pd.DataFrame(rows).sort_values("RMSE")
        st.markdown("**Per-vital metrics**")
        st.dataframe(vdf, use_container_width=True, hide_index=True)

    st.divider()

    # Training loss curve
    train_losses = metrics.get("train_losses", [])
    val_losses = metrics.get("val_losses", [])
    if train_losses:
        st.subheader("Training Loss Curve")
        loss_df = pd.DataFrame({
            "Epoch": list(range(1, len(train_losses) + 1)) * 2,
            "Loss": train_losses + val_losses,
            "Split": ["Train"] * len(train_losses) + ["Val"] * len(val_losses),
        })
        fig = px.line(loss_df, x="Epoch", y="Loss", color="Split",
                      title="MSE Loss per Epoch")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
else:
    st.info("No LSTM model trained yet. Use the training section below.")

# ── Actual vs Predicted ──────────────────────────────────────────────────────

if preds_df is not None and not preds_df.empty:
    st.subheader("Actual vs Predicted (Test Set)")

    avail_pats = sorted(preds_df["patient_id"].unique().tolist())
    sel_pat = st.selectbox("Patient", avail_pats, key="avp_pat")

    pat_preds = preds_df[preds_df["patient_id"] == sel_pat]
    avail_vitals = sorted(pat_preds["display"].unique().tolist())
    sel_vital = st.selectbox("Vital sign", avail_vitals, key="avp_vital")

    series = pat_preds[pat_preds["display"] == sel_vital].reset_index(drop=True)
    if not series.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=series.index, y=series["actual"],
            mode="lines+markers", name="Actual",
        ))
        fig.add_trace(go.Scatter(
            x=series.index, y=series["predicted"],
            mode="lines+markers", name="Predicted",
        ))
        fig.update_layout(
            title=f"{sel_vital} — Actual vs Predicted",
            xaxis_title="Sample index", yaxis_title="Value",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No predictions for this patient/vital combination.")

    st.divider()

# ── Train model ──────────────────────────────────────────────────────────────

st.subheader("Train LSTM Model")

tc1, tc2 = st.columns(2)
with tc1:
    seq_len = st.slider("Sequence length (lookback)", 3, 32, 8, 1)
    hidden_size = st.selectbox("Hidden size", [32, 64, 128], index=1)
    num_layers = st.selectbox("LSTM layers", [1, 2], index=0)
with tc2:
    epochs = st.slider("Epochs", 5, 100, 30, 5)
    batch_size = st.selectbox("Batch size", [32, 64, 128], index=1)
    lr = st.select_slider("Learning rate", [1e-4, 5e-4, 1e-3, 5e-3], value=1e-3)

if st.button("Train LSTM"):
    with st.spinner("Training LSTM on CPU (this may take a minute)..."):
        try:
            r = requests.post(f"{API}/ehr/train-lstm", json={
                "seq_len": seq_len,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
            }, timeout=600)
            r.raise_for_status()
            st.success(f"Done: {r.json()}")
        except Exception as e:
            st.error(f"Training failed: {e}")

st.divider()

# ── Predict future values ────────────────────────────────────────────────────

st.subheader("Predict Future Values")

if obs_df is not None:
    pred_pats = sorted(obs_df["patient_id"].dropna().unique().tolist())
    pred_patient = st.selectbox("Patient ID", pred_pats, key="pred_pat")

    pat_obs = obs_df[obs_df["patient_id"] == pred_patient]
    pred_vitals = sorted(pat_obs["display"].dropna().unique().tolist())
    pred_vital = st.selectbox("Vital sign", pred_vitals, key="pred_vital")

    n_steps = st.slider("Steps to forecast", 1, 20, 5)

    if st.button("Predict"):
        with st.spinner("Running forecast..."):
            try:
                r = requests.post(f"{API}/ehr/predict-lstm", json={
                    "patient_id": pred_patient,
                    "display": pred_vital,
                    "n_steps": n_steps,
                }, timeout=30)
                r.raise_for_status()
                result = r.json()
                if result.get("status") == "success":
                    details = result.get("details", {})
                    predictions = details.get("predictions", [])
                    last_actual = details.get("last_actual", 0)

                    st.success(f"Last actual: {last_actual} → Predicted: {predictions}")

                    # Chart: historical + predicted
                    hist = pat_obs[pat_obs["display"] == pred_vital]["value"].tolist()
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=list(range(len(hist))), y=hist,
                        mode="lines+markers", name="Historical",
                    ))
                    fig.add_trace(go.Scatter(
                        x=list(range(len(hist), len(hist) + len(predictions))),
                        y=predictions,
                        mode="lines+markers", name="Forecast",
                        line=dict(dash="dash"),
                    ))
                    fig.update_layout(
                        title=f"{pred_vital} — Historical + Forecast",
                        xaxis_title="Time step", yaxis_title="Value",
                        height=400,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error(result.get("details", {}).get("message", "Prediction failed"))
            except Exception as e:
                st.error(f"Prediction failed: {e}")
else:
    st.warning("observations.csv not found.")
