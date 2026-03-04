import streamlit as st
import requests
import json
from pathlib import Path

import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Text — Specialty Classifier", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

TFIDF_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "text" / "mtsamples_cls" / "metrics.json"
BIOBERT_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "text" / "biobert_cls" / "metrics.json"

st.title("Medical Transcription Specialty Classifier")

# ── Helpers ──────────────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_json(path: str):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    return None


def render_metrics(metrics: dict, label: str):
    """Render summary metrics + per-class table + heatmap."""
    st.markdown(f"#### {label}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Val Accuracy", f"{metrics.get('val_accuracy', 0):.2%}")
    m2.metric("Val Macro F1", f"{metrics.get('val_macro_f1', 0):.4f}")
    m3.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0):.2%}")
    m4.metric("Test Macro F1", f"{metrics.get('test_macro_f1', 0):.4f}")

    per_class = metrics.get("per_class", {})
    if per_class:
        skip = {"macro avg", "weighted avg"}
        rows = []
        for cls, vals in per_class.items():
            if cls in skip:
                continue
            rows.append({
                "Specialty": cls.strip(),
                "Precision": vals.get("precision", 0),
                "Recall": vals.get("recall", 0),
                "F1": vals.get("f1-score", vals.get("f1", 0)),
                "Support": vals.get("support", 0),
            })
        df_cls = pd.DataFrame(rows).sort_values("F1", ascending=False)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Per-class metrics**")
            st.dataframe(df_cls, use_container_width=True, hide_index=True, height=500)
        with col2:
            top_n = df_cls.head(20)
            fig = px.imshow(
                top_n[["Precision", "Recall", "F1"]].values,
                x=["Precision", "Recall", "F1"],
                y=top_n["Specialty"].tolist(),
                color_continuous_scale="Blues",
                aspect="auto",
                title=f"Top 20 Specialties — {label}",
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)


# ── Metrics display ──────────────────────────────────────────────────────────

st.subheader("Model Performance")

tfidf_m = load_json(str(TFIDF_METRICS))
biobert_m = load_json(str(BIOBERT_METRICS))

if tfidf_m or biobert_m:
    # Comparison summary
    if tfidf_m and biobert_m:
        st.markdown("**Head-to-head comparison**")
        comp = pd.DataFrame({
            "Metric": ["Test Accuracy", "Test Macro F1", "Val Accuracy", "Val Macro F1"],
            "TF-IDF + LogReg": [
                tfidf_m.get("test_accuracy", 0),
                tfidf_m.get("test_macro_f1", 0),
                tfidf_m.get("val_accuracy", 0),
                tfidf_m.get("val_macro_f1", 0),
            ],
            "BioBERT + Head": [
                biobert_m.get("test_accuracy", 0),
                biobert_m.get("test_macro_f1", 0),
                biobert_m.get("val_accuracy", 0),
                biobert_m.get("val_macro_f1", 0),
            ],
        })
        comp["Delta"] = comp["BioBERT + Head"] - comp["TF-IDF + LogReg"]
        st.dataframe(comp, use_container_width=True, hide_index=True)
        st.divider()

    tab_labels = []
    tab_data = []
    if tfidf_m:
        tab_labels.append("TF-IDF + LogReg")
        tab_data.append(("TF-IDF + LogReg", tfidf_m))
    if biobert_m:
        tab_labels.append("BioBERT + Head")
        tab_data.append(("BioBERT + Head", biobert_m))

    tabs = st.tabs(tab_labels)
    for tab, (label, m) in zip(tabs, tab_data):
        with tab:
            render_metrics(m, label)
else:
    st.info("No metrics found. Train a model first.")

st.divider()

# ── Train ────────────────────────────────────────────────────────────────────

st.subheader("Train Model")

train_tab1, train_tab2 = st.tabs(["TF-IDF (fast)", "BioBERT (slower, better)"])

with train_tab1:
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        model_type = st.selectbox("Model type", ["tfidf_lr", "tfidf_svm", "bow_nb"])
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05, key="tfidf_ts")
        max_features = st.number_input("Max features", min_value=100, value=5000, step=500)
    with col_t2:
        st.markdown("")
        st.markdown("")
        if st.button("Train TF-IDF"):
            with st.spinner("Training TF-IDF model..."):
                try:
                    r = requests.post(f"{API}/text/train", json={
                        "model_type": model_type,
                        "test_size": float(test_size),
                        "max_features": int(max_features),
                    }, timeout=300)
                    r.raise_for_status()
                    st.success(f"Training complete: {r.json()}")
                except Exception as e:
                    st.error(f"Training failed: {e}")

with train_tab2:
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        biobert_model = st.selectbox(
            "Pretrained model",
            ["dmis-lab/biobert-base-cased-v1.2", "emilyalsentzer/Bio_ClinicalBERT"],
        )
        head_type = st.selectbox("Classifier head", ["logreg", "svm"])
        max_len = st.selectbox("Max token length", [128, 256, 512], index=2)
    with col_b2:
        st.markdown("")
        st.markdown("")
        st.caption(
            "Extracts [CLS] embeddings from BioBERT, then trains a "
            "LogReg/SVM head. CPU-friendly — no GPU needed. "
            "First run downloads the model (~400 MB)."
        )
        if st.button("Train BioBERT"):
            with st.spinner("Extracting embeddings & training (this may take a few minutes on CPU)..."):
                try:
                    r = requests.post(f"{API}/text/train-biobert", json={
                        "model_name": biobert_model,
                        "head_type": head_type,
                        "max_length": int(max_len),
                    }, timeout=1800)
                    r.raise_for_status()
                    st.success(f"Training complete: {r.json()}")
                except Exception as e:
                    st.error(f"Training failed: {e}")

st.divider()

# ── Predict ──────────────────────────────────────────────────────────────────

st.subheader("Predict Specialty")

run_id = st.number_input("Run ID", min_value=1, value=1, step=1)
text_input = st.text_area("Paste clinical text here", height=200,
                          placeholder="e.g. Patient presented with chest pain and shortness of breath...")

if st.button("Predict"):
    if not text_input.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Classifying..."):
            try:
                r = requests.post(f"{API}/text/predict", json={
                    "run_id": int(run_id),
                    "text": text_input,
                }, timeout=30)
                r.raise_for_status()
                result = r.json()
                st.success("Prediction complete")
                st.json(result)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
