import streamlit as st
import requests
import json
from pathlib import Path

st.set_page_config(page_title="HealthAI Suite", layout="wide", page_icon="🏥")

API = "http://localhost:8000"
ROOT = Path.cwd()


def check_health():
    try:
        r = requests.get(f"{API}/health", timeout=5)
        r.raise_for_status()
        return True, r.json()
    except Exception:
        return False, None


st.title("HealthAI Suite")
st.markdown("End-to-end healthcare analytics platform — imaging, EHR, clinical text, patient feedback, and FHIR data.")

st.divider()

# --- Health check ---
ok, data = check_health()
if ok:
    st.success(f"FastAPI backend is **running** at `{API}`  —  status: {data.get('status', 'ok')}")
else:
    st.error(f"FastAPI backend is **not reachable** at `{API}`. Start it with `uvicorn main:app`.")

st.divider()

# --- Summary cards ---
st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

# Count available datasets
datasets = []
data_dir = ROOT / "core" / "data" / "processed"
for p in data_dir.rglob("*.csv"):
    datasets.append(p.stem)

# Count trained models
artifacts_dir = ROOT / "core" / "sql" / "ml_artifacts"
models = []
for p in artifacts_dir.rglob("metrics.json"):
    models.append(p.parent.name)

col1.metric("Processed Datasets", len(datasets))
col2.metric("Trained Models", len(models))
col3.metric("API Endpoints", 18)

st.divider()

# --- Domain cards ---
st.subheader("Domains")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("#### Medical Imaging")
    st.caption("NIH Chest X-ray multi-label classification with DenseNet-121.")
    imaging_metrics = artifacts_dir / "imaging" / "nih_multilabel" / "nih_multilabel" / "metrics.json"
    if imaging_metrics.exists():
        m = json.loads(imaging_metrics.read_text())
        st.metric("Mean AUC", f"{m.get('mean_auc', 0):.4f}")

with c2:
    st.markdown("#### Clinical Text")
    st.caption("Medical transcription specialty classification (42 classes).")
    text_metrics = artifacts_dir / "text" / "mtsamples_cls" / "metrics.json"
    if text_metrics.exists():
        m = json.loads(text_metrics.read_text())
        st.metric("Test Accuracy", f"{m.get('test_accuracy', 0):.2%}")

with c3:
    st.markdown("#### EHR Analytics")
    st.caption("Diabetes readmission prediction and length-of-stay regression.")
    readmit_metrics = artifacts_dir / "ehr" / "readmit_cls" / "metrics.json"
    if readmit_metrics.exists():
        m = json.loads(readmit_metrics.read_text())
        st.metric("Readmit ROC-AUC", f"{m.get('test_roc_auc', 0):.4f}")

c4, c5, c6 = st.columns(3)

with c4:
    st.markdown("#### Patient Clustering")
    st.caption("K-Means clustering and association-rule mining on diabetic patients.")
    cluster_file = ROOT / "core" / "data" / "processed" / "ehr" / "clustering" / "cluster_profiles.csv"
    if cluster_file.exists():
        import pandas as pd
        df = pd.read_csv(cluster_file)
        st.metric("Clusters", len(df))

with c5:
    st.markdown("#### Patient Feedback")
    st.caption("HCAHPS survey star-rating analytics across US hospitals.")
    hcahps_file = ROOT / "core" / "data" / "processed" / "feedback" / "hcahps_clean.csv"
    if hcahps_file.exists():
        import pandas as pd
        df = pd.read_csv(hcahps_file)
        st.metric("Hospitals", len(df))

with c6:
    st.markdown("#### FHIR Explorer")
    st.caption("FHIR-format patient demographics, encounters, and lab observations.")
    patients_file = ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "patients.csv"
    if patients_file.exists():
        import pandas as pd
        df = pd.read_csv(patients_file)
        st.metric("Patients", len(df))
