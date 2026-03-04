import streamlit as st
from pathlib import Path

import pandas as pd
import plotly.express as px

st.set_page_config(page_title="EHR — Clustering & Association Rules", layout="wide")

ROOT = Path.cwd()

CLUSTER_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "clustering" / "cluster_profiles.csv"
ASSOC_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "assoc_rules" / "assoc_rules.csv"

st.title("EHR — Patient Clustering & Association Rules")

# ── Cluster profiles ─────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_clusters():
    if CLUSTER_PATH.exists():
        return pd.read_csv(CLUSTER_PATH)
    return None


@st.cache_data(ttl=300)
def load_rules():
    if ASSOC_PATH.exists():
        return pd.read_csv(ASSOC_PATH)
    return None


clusters = load_clusters()

if clusters is not None:
    st.subheader("Cluster Profiles")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.dataframe(clusters, use_container_width=True, hide_index=True)
    with col2:
        if "size" in clusters.columns:
            fig = px.bar(
                clusters, x="cluster", y="size",
                title="Cluster Sizes",
                color="cluster",
                text_auto=True,
            )
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No 'size' column in cluster profiles.")
else:
    st.info("Cluster profiles CSV not found.")

st.divider()

# ── Association rules ────────────────────────────────────────────────────────

rules = load_rules()

if rules is not None:
    st.subheader("Association Rules")

    fc1, fc2 = st.columns(2)
    with fc1:
        min_conf = st.slider("Min confidence", 0.0, 1.0, 0.5, 0.05)
    with fc2:
        min_lift = st.slider("Min lift", 0.0, float(rules["lift"].max()) if "lift" in rules.columns else 5.0, 1.0, 0.1)

    top_n = st.slider("Show top N rules", 5, 100, 20, 5)

    filtered = rules.copy()
    if "confidence" in filtered.columns:
        filtered = filtered[filtered["confidence"] >= min_conf]
    if "lift" in filtered.columns:
        filtered = filtered[filtered["lift"] >= min_lift]
        filtered = filtered.sort_values("lift", ascending=False)

    display_cols = [c for c in ["antecedents", "consequents", "support", "confidence", "lift"] if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(top_n), use_container_width=True, hide_index=True)
    st.caption(f"Showing {min(top_n, len(filtered))} of {len(filtered)} rules matching filters.")
else:
    st.info("Association rules CSV not found.")
