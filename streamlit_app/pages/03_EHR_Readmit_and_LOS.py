import streamlit as st
import requests
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="EHR — Readmission & LOS", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

READMIT_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "readmit_cls" / "metrics.json"
READMIT_NN_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "readmit_nn" / "metrics.json"
READMIT_XGB_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "readmit_xgb" / "metrics.json"
LOS_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "ehr" / "los_reg" / "metrics.json"
DIABETES_CSV = ROOT / "core" / "data" / "processed" / "ehr" / "diabetes_clean_split.csv"

st.title("EHR — Readmission Prediction & Length-of-Stay Regression")

# ── Load metrics ──────────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_json(path_str: str):
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text())
    return None


readmit_lr = load_json(str(READMIT_METRICS))
readmit_nn = load_json(str(READMIT_NN_METRICS))
readmit_xgb = load_json(str(READMIT_XGB_METRICS))
los = load_json(str(LOS_METRICS))

# ── Readmission Model Comparison ─────────────────────────────────────────────

st.subheader("Readmission Classifier — Model Comparison")

models = {}
if readmit_lr:
    models["LogReg"] = readmit_lr
if readmit_nn:
    models["Neural Net"] = readmit_nn
if readmit_xgb:
    models["XGBoost"] = readmit_xgb

if models:
    # Comparison table
    rows = []
    for name, m in models.items():
        rows.append({
            "Model": name,
            "Train Acc": f"{m.get('train_accuracy', 0):.4f}",
            "Test Acc": f"{m.get('test_accuracy', 0):.4f}",
            "Test F1": f"{m.get('test_f1', 0):.4f}",
            "ROC-AUC": f"{m.get('test_roc_auc', 0):.4f}",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Bar chart comparison
    metric_names = ["test_accuracy", "test_f1", "test_roc_auc"]
    fig = go.Figure()
    for name, m in models.items():
        fig.add_trace(go.Bar(
            name=name,
            x=["Accuracy", "F1", "ROC-AUC"],
            y=[m.get(k, 0) for k in metric_names],
        ))
    fig.update_layout(
        barmode="group", title="Readmission — Model Comparison",
        yaxis_title="Score", height=400,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No readmission models trained yet. Use the training section below.")

st.divider()

# ── LOS metrics ───────────────────────────────────────────────────────────────

st.subheader("Length-of-Stay Regression")
if los:
    l1, l2, l3 = st.columns(3)
    l1.metric("Test R²", f"{los.get('test_r2', 0):.4f}")
    l2.metric("Test MAE", f"{los.get('test_mae', 0):.4f}")
    l3.metric("Test RMSE", f"{los.get('test_rmse', 0):.4f}")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=los.get("test_r2", 0),
        title={"text": "R² Score"},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": "#ff7f0e"},
            "steps": [
                {"range": [0, 0.3], "color": "#ffcccc"},
                {"range": [0.3, 0.6], "color": "#ffffcc"},
                {"range": [0.6, 1.0], "color": "#ccffcc"},
            ],
        },
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No LOS metrics found.")

st.divider()

# ── Feature list ──────────────────────────────────────────────────────────────

st.subheader("Feature List")
if DIABETES_CSV.exists():
    df_head = pd.read_csv(DIABETES_CSV, nrows=0)
    st.write(f"**{len(df_head.columns)} features** in the diabetes dataset:")
    st.code(", ".join(df_head.columns.tolist()))
else:
    st.info("Diabetes CSV not found — features unavailable.")

st.divider()

# ── Train Models ──────────────────────────────────────────────────────────────

st.subheader("Train Models")

tab_lr, tab_nn, tab_xgb, tab_los = st.tabs(["LogReg", "Neural Network", "XGBoost", "LOS Regressor"])

with tab_lr:
    readmit_model = st.selectbox("Classifier type", ["random_forest"], key="readmit_model")
    readmit_est = st.number_input("n_estimators", min_value=1, value=100, step=50, key="readmit_est")
    readmit_ts = st.slider("Test size", 0.1, 0.4, 0.2, 0.05, key="readmit_ts")
    if st.button("Train LogReg"):
        with st.spinner("Training readmission LogReg..."):
            try:
                r = requests.post(f"{API}/ehr/train/readmit", json={
                    "model_type": readmit_model,
                    "n_estimators": int(readmit_est),
                    "test_size": float(readmit_ts),
                }, timeout=300)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")

with tab_nn:
    nc1, nc2 = st.columns(2)
    with nc1:
        nn_hidden = st.text_input("Hidden sizes (comma-sep)", "128,64", key="nn_hidden")
        nn_epochs = st.slider("Epochs", 5, 200, 30, 5, key="nn_epochs")
        nn_dropout = st.slider("Dropout", 0.0, 0.5, 0.3, 0.05, key="nn_dropout")
    with nc2:
        nn_batch = st.selectbox("Batch size", [64, 128, 256, 512], index=2, key="nn_batch")
        nn_lr = st.select_slider("Learning rate", [1e-4, 5e-4, 1e-3, 5e-3], value=1e-3, key="nn_lr")
    if st.button("Train Neural Network"):
        hidden_sizes = [int(x.strip()) for x in nn_hidden.split(",") if x.strip().isdigit()]
        if not hidden_sizes:
            hidden_sizes = [128, 64]
        with st.spinner("Training Neural Network (this may take a few minutes)..."):
            try:
                r = requests.post(f"{API}/ehr/train/readmit-nn", json={
                    "hidden_sizes": hidden_sizes,
                    "epochs": nn_epochs,
                    "batch_size": nn_batch,
                    "learning_rate": nn_lr,
                    "dropout": nn_dropout,
                }, timeout=600)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")

with tab_xgb:
    xc1, xc2 = st.columns(2)
    with xc1:
        xgb_est = st.number_input("n_estimators", min_value=10, value=200, step=50, key="xgb_est")
        xgb_depth = st.slider("Max depth", 1, 15, 6, 1, key="xgb_depth")
    with xc2:
        xgb_lr = st.select_slider("Learning rate", [0.01, 0.05, 0.1, 0.2, 0.3], value=0.1, key="xgb_lr")
    if st.button("Train XGBoost"):
        with st.spinner("Training XGBoost classifier..."):
            try:
                r = requests.post(f"{API}/ehr/train/readmit-xgboost", json={
                    "n_estimators": int(xgb_est),
                    "max_depth": xgb_depth,
                    "learning_rate": xgb_lr,
                }, timeout=300)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")

with tab_los:
    los_model = st.selectbox("Regressor type", ["gradient_boosting"], key="los_model")
    los_ts = st.slider("Test size", 0.1, 0.4, 0.2, 0.05, key="los_ts")
    if st.button("Train LOS"):
        with st.spinner("Training LOS model..."):
            try:
                r = requests.post(f"{API}/ehr/train/los", json={
                    "model_type": los_model,
                    "test_size": float(los_ts),
                }, timeout=300)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")
