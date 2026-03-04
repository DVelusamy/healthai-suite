import streamlit as st
from pathlib import Path

import pandas as pd
import plotly.express as px

st.set_page_config(page_title="FHIR — Demo Explorer", layout="wide")

ROOT = Path.cwd()

PATIENTS_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "patients.csv"
ENCOUNTERS_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "encounters.csv"
OBSERVATIONS_PATH = ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "observations.csv"

st.title("FHIR Demo Explorer")

# ── Load data ────────────────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def load_patients():
    if PATIENTS_PATH.exists():
        return pd.read_csv(PATIENTS_PATH)
    return None


@st.cache_data(ttl=300)
def load_encounters():
    if ENCOUNTERS_PATH.exists():
        return pd.read_csv(ENCOUNTERS_PATH)
    return None


@st.cache_data(ttl=300)
def load_observations():
    if OBSERVATIONS_PATH.exists():
        return pd.read_csv(OBSERVATIONS_PATH)
    return None


patients = load_patients()
encounters = load_encounters()
observations = load_observations()

if patients is None:
    st.error("Patients CSV not found.")
    st.stop()

# ── Patient selector ─────────────────────────────────────────────────────────

st.subheader("Patient Demographics")

patient_ids = patients["id"].astype(str).tolist()
selected_pid = st.selectbox("Select patient", patient_ids)

patient_row = patients[patients["id"].astype(str) == selected_pid]
if not patient_row.empty:
    row = patient_row.iloc[0]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Gender", row.get("gender", "—"))
    d2.metric("Birth Date", str(row.get("birthDate", "—")))
    d3.metric("Marital Status", row.get("maritalStatus", "—"))
    d4.metric("Language", row.get("language", "—"))

st.divider()

# ── Encounters ───────────────────────────────────────────────────────────────

if encounters is not None:
    st.subheader("Encounters")
    pid_col = "patient_id" if "patient_id" in encounters.columns else "id"
    pat_enc = encounters[encounters[pid_col].astype(str) == selected_pid]
    if pat_enc.empty:
        st.info("No encounters for this patient.")
    else:
        st.dataframe(pat_enc, use_container_width=True, hide_index=True)
else:
    st.info("Encounters CSV not found.")

st.divider()

# ── Observations ─────────────────────────────────────────────────────────────

if observations is not None:
    st.subheader("Lab Observations")

    pid_col_obs = "patient_id" if "patient_id" in observations.columns else "id"
    pat_obs = observations[observations[pid_col_obs].astype(str) == selected_pid].copy()

    if pat_obs.empty:
        st.info("No observations for this patient.")
    else:
        # Lab code filter
        display_col = "display" if "display" in pat_obs.columns else "code"
        available_codes = sorted(pat_obs[display_col].dropna().unique().tolist())
        selected_codes = st.multiselect("Filter by lab code / display", available_codes, default=available_codes[:5] if len(available_codes) > 5 else available_codes)

        if selected_codes:
            pat_obs = pat_obs[pat_obs[display_col].isin(selected_codes)]

        st.dataframe(pat_obs, use_container_width=True, hide_index=True)

        # Time-series chart
        if "effectiveDateTime" in pat_obs.columns and "value" in pat_obs.columns:
            chart_data = pat_obs.copy()
            chart_data["value"] = pd.to_numeric(chart_data["value"], errors="coerce")
            chart_data = chart_data.dropna(subset=["value", "effectiveDateTime"])
            chart_data["effectiveDateTime"] = pd.to_datetime(chart_data["effectiveDateTime"], errors="coerce")
            chart_data = chart_data.dropna(subset=["effectiveDateTime"])

            if not chart_data.empty:
                fig = px.line(
                    chart_data.sort_values("effectiveDateTime"),
                    x="effectiveDateTime", y="value",
                    color=display_col,
                    title="Observations Over Time",
                    markers=True,
                )
                fig.update_layout(height=450)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No numeric observation values to chart.")
else:
    st.info("Observations CSV not found.")
