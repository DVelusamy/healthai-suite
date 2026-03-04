import streamlit as st
import requests
import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Imaging — Multi-label", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

METRICS_PATH = ROOT / "core" / "sql" / "ml_artifacts" / "imaging" / "nih_multilabel" / "nih_multilabel" / "metrics.json"
LABEL_MAP_PATH = ROOT / "core" / "sql" / "ml_artifacts" / "imaging" / "nih_multilabel" / "nih_multilabel" / "label_map.json"

st.title("NIH Chest X-ray Multi-label Classification")

# ── Metrics display ──────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_metrics():
    if METRICS_PATH.exists():
        raw = METRICS_PATH.read_text().strip()
        if raw:
            return json.loads(raw)
    return None


@st.cache_data(ttl=300)
def load_label_map():
    if LABEL_MAP_PATH.exists():
        raw = LABEL_MAP_PATH.read_text().strip()
        if raw:
            return json.loads(raw)
    # Fallback: hardcoded NIH chest X-ray labels
    return [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
        "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
        "No Finding", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
    ]


metrics = load_metrics()
label_map = load_label_map()

if metrics:
    st.subheader("Model Performance")
    st.metric("Mean AUC", f"{metrics.get('mean_auc', 0):.4f}")

    per_class = metrics.get("per_class", {})
    if per_class:
        rows = [{"Label": lbl, "AUC": vals.get("auc", 0), "F1": vals.get("f1", 0)} for lbl, vals in per_class.items()]
        df_metrics = pd.DataFrame(rows).sort_values("AUC", ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Per-class metrics**")
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        with col2:
            fig = px.bar(
                df_metrics, x="AUC", y="Label", orientation="h",
                title="Per-class AUC", color="AUC",
                color_continuous_scale="Blues",
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), height=500)
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No metrics found. Train a model first.")

st.divider()

# ── Actions ──────────────────────────────────────────────────────────────────

st.subheader("Actions")

model_arch = st.selectbox("Model architecture", ["densenet121"], index=0)

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown("**Preprocess**")
    image_dir = st.text_input("Image directory", value="core/data/raw/imaging/nih")
    if st.button("Run Preprocess"):
        with st.spinner("Preprocessing..."):
            try:
                r = requests.post(f"{API}/imaging/preprocess", json={
                    "image_dir": image_dir,
                }, timeout=300)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Preprocess failed: {e}")

with col_b:
    st.markdown("**Train**")
    epochs = st.number_input("Epochs", min_value=1, value=10, step=1)
    batch_size = st.number_input("Batch size", min_value=1, value=32, step=8)
    lr = st.number_input("Learning rate", min_value=1e-6, value=1e-4, format="%.6f")
    if st.button("Start Training"):
        with st.spinner("Training in progress..."):
            try:
                r = requests.post(f"{API}/imaging/train", json={
                    "model_arch": model_arch,
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "learning_rate": float(lr),
                }, timeout=600)
                r.raise_for_status()
                st.success(f"Training complete: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")

with col_c:
    st.markdown("**Fetch Metrics**")
    run_id = st.number_input("Run ID", min_value=1, value=1, step=1, key="metrics_run")
    if st.button("Get Metrics"):
        with st.spinner("Fetching..."):
            try:
                r = requests.post(f"{API}/imaging/metrics", json={"run_id": int(run_id)}, timeout=30)
                r.raise_for_status()
                st.json(r.json())
            except Exception as e:
                st.error(f"Metrics fetch failed: {e}")

st.divider()

# ── Predict on upload ────────────────────────────────────────────────────────

st.subheader("Predict on Upload")
predict_run_id = st.number_input("Run ID for prediction", min_value=1, value=1, step=1, key="pred_run")
uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    st.image(uploaded, caption="Uploaded image", width=300)
    if st.button("Predict"):
        with st.spinner("Running inference..."):
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                r = requests.post(f"{API}/imaging/predict", json={
                    "run_id": int(predict_run_id),
                    "image_path": tmp_path,
                }, timeout=60)
                r.raise_for_status()
                result = r.json()
                st.success("Prediction complete")
                st.json(result)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
