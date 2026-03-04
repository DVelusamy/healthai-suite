import streamlit as st
import requests
import json
from pathlib import Path

import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Feedback — HCAHPS Analytics", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

HCAHPS_CLEAN = ROOT / "core" / "data" / "processed" / "feedback" / "hcahps_clean.csv"
HCAHPS_STATE = ROOT / "core" / "data" / "processed" / "feedback" / "hcahps_state_means.csv"
SENTIMENT_METRICS = ROOT / "core" / "sql" / "ml_artifacts" / "feedback" / "sentiment" / "metrics.json"

st.title("HCAHPS Patient Feedback Analytics")

# ── Load data ────────────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_hospitals():
    if HCAHPS_CLEAN.exists():
        return pd.read_csv(HCAHPS_CLEAN)
    return None


@st.cache_data(ttl=300)
def load_state_means():
    if HCAHPS_STATE.exists():
        return pd.read_csv(HCAHPS_STATE)
    return None


@st.cache_data(ttl=300)
def load_sentiment_metrics():
    if SENTIMENT_METRICS.exists():
        return json.loads(SENTIMENT_METRICS.read_text())
    return None


hospitals = load_hospitals()
state_means = load_state_means()

if hospitals is None:
    st.error("Hospital-level HCAHPS data not found.")
    st.stop()

# ── Summary metrics ──────────────────────────────────────────────────────────

st.subheader("Summary")
s1, s2, s3 = st.columns(3)
s1.metric("Total Hospitals", len(hospitals))
if "hcahps_overall" in hospitals.columns:
    s2.metric("Avg Overall Rating", f"{hospitals['hcahps_overall'].mean():.2f}")
    s3.metric("Median Overall Rating", f"{hospitals['hcahps_overall'].median():.2f}")

st.divider()

# ── Top states chart ─────────────────────────────────────────────────────────

if state_means is not None and "hcahps_overall" in state_means.columns:
    st.subheader("Top States by Overall HCAHPS Score")
    top_k = st.slider("Number of states", 5, min(50, len(state_means)), 20, 5)
    top_states = state_means.sort_values("hcahps_overall", ascending=False).head(top_k)

    fig = px.bar(
        top_states, x="state", y="hcahps_overall",
        title=f"Top {top_k} States — HCAHPS Overall",
        color="hcahps_overall",
        color_continuous_scale="Greens",
        text_auto=".2f",
    )
    fig.update_layout(xaxis_tickangle=-45, height=450)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Hospital Explorer ────────────────────────────────────────────────────────

st.subheader("Hospital Explorer")

fc1, fc2 = st.columns(2)
with fc1:
    all_states = sorted(hospitals["state"].dropna().unique().tolist())
    selected_states = st.multiselect("Filter by state", all_states, default=[])

with fc2:
    search = st.text_input("Search by facility name")

filtered = hospitals.copy()
if selected_states:
    filtered = filtered[filtered["state"].isin(selected_states)]
if search.strip():
    filtered = filtered[filtered["facility_name"].str.contains(search.strip(), case=False, na=False)]

st.dataframe(filtered, use_container_width=True, hide_index=True, height=500)
st.caption(f"Showing {len(filtered)} of {len(hospitals)} hospitals.")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SENTIMENT ANALYSIS SECTION
# ══════════════════════════════════════════════════════════════════════════════

st.header("Sentiment Analysis")
st.caption(
    "Sentiment labels are derived from hcahps_overall: "
    "positive (>= 4.0), neutral (2.5–4.0), negative (< 2.5). "
    "Proxy text is generated from each hospital's star ratings."
)

# ── Sentiment distribution ───────────────────────────────────────────────────

if "hcahps_overall" in hospitals.columns:
    def _sentiment(v):
        if v >= 4.0:
            return "positive"
        if v >= 2.5:
            return "neutral"
        return "negative"

    sent_counts = hospitals["hcahps_overall"].apply(_sentiment).value_counts()
    color_map = {"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"}

    sc1, sc2 = st.columns([1, 2])
    with sc1:
        st.markdown("**Sentiment distribution**")
        for label in ["positive", "neutral", "negative"]:
            cnt = sent_counts.get(label, 0)
            st.metric(label.capitalize(), cnt)
    with sc2:
        fig = px.pie(
            names=sent_counts.index, values=sent_counts.values,
            title="Hospital Sentiment Distribution",
            color=sent_counts.index,
            color_discrete_map=color_map,
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Model comparison ─────────────────────────────────────────────────────────

sent_metrics = load_sentiment_metrics()

if sent_metrics:
    st.subheader("Model Comparison")

    trad = sent_metrics.get("traditional")
    pre = sent_metrics.get("pretrained")

    if trad and pre:
        comp = pd.DataFrame({
            "Metric": ["Test Accuracy", "Test Macro F1"],
            "TF-IDF + LogReg": [trad["test_accuracy"], trad["test_macro_f1"]],
            "Pretrained (zero-shot)": [pre["test_accuracy"], pre["test_macro_f1"]],
        })
        comp["Delta"] = comp["Pretrained (zero-shot)"] - comp["TF-IDF + LogReg"]
        st.dataframe(comp, use_container_width=True, hide_index=True)

    tab_labels = []
    tab_data = []
    if trad:
        tab_labels.append("TF-IDF + LogReg")
        tab_data.append(("Traditional", trad))
    if pre:
        tab_labels.append("Pretrained (zero-shot)")
        tab_data.append(("Pretrained", pre))

    if tab_labels:
        tabs = st.tabs(tab_labels)
        for tab, (name, m) in zip(tabs, tab_data):
            with tab:
                c1, c2 = st.columns(2)
                c1.metric("Test Accuracy", f"{m['test_accuracy']:.2%}")
                c2.metric("Test Macro F1", f"{m['test_macro_f1']:.4f}")

                pc = m.get("per_class", {})
                skip = {"macro avg", "weighted avg"}
                rows = []
                for cls, vals in pc.items():
                    if cls in skip:
                        continue
                    rows.append({
                        "Class": cls,
                        "Precision": vals.get("precision", 0),
                        "Recall": vals.get("recall", 0),
                        "F1": vals.get("f1-score", vals.get("f1", 0)),
                        "Support": vals.get("support", 0),
                    })
                if rows:
                    st.dataframe(
                        pd.DataFrame(rows).sort_values("F1", ascending=False),
                        use_container_width=True, hide_index=True,
                    )

    st.divider()

# ── Train sentiment model ────────────────────────────────────────────────────

st.subheader("Train Sentiment Model")

tr1, tr2 = st.columns(2)
with tr1:
    run_pretrained = st.checkbox("Also evaluate pretrained HF model", value=True)
    pretrained_n = st.number_input(
        "Pretrained sample size", min_value=50, value=500, step=50,
        help="Number of hospitals to evaluate with the pretrained model (more = slower)",
    )
with tr2:
    max_feat = st.number_input("TF-IDF max features", min_value=100, value=3000, step=500)
    if st.button("Train Sentiment"):
        with st.spinner("Training sentiment model (pretrained step may take a few minutes)..."):
            try:
                r = requests.post(f"{API}/feedback/train-sentiment", json={
                    "run_pretrained": run_pretrained,
                    "pretrained_sample_n": int(pretrained_n),
                    "max_features": int(max_feat),
                }, timeout=1800)
                r.raise_for_status()
                st.success(f"Done: {r.json()}")
            except Exception as e:
                st.error(f"Training failed: {e}")

st.divider()

# ── Predict sentiment ────────────────────────────────────────────────────────

st.subheader("Predict Sentiment")

user_text = st.text_area(
    "Enter hospital feedback text",
    height=120,
    placeholder="e.g. This hospital has excellent cleanliness and great nurse communication. Overall rating 4 out of 5 stars.",
)

if st.button("Predict Sentiment"):
    if not user_text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Classifying..."):
            try:
                r = requests.post(f"{API}/feedback/predict-sentiment", json={
                    "text": user_text,
                }, timeout=30)
                r.raise_for_status()
                result = r.json()
                pred = result.get("prediction", "unknown")
                conf = result.get("confidence", 0)
                emoji = {"positive": "green", "neutral": "orange", "negative": "red"}.get(pred, "gray")
                st.markdown(f"**Predicted sentiment:** :{emoji}[{pred}] (confidence: {conf:.2%})")
                details = result.get("details", {})
                if details and isinstance(details, dict) and "message" not in details:
                    st.bar_chart(pd.Series(details, name="Probability"))
            except Exception as e:
                st.error(f"Prediction failed: {e}")
