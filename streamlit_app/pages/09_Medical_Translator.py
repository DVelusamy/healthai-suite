import streamlit as st
import requests

st.set_page_config(page_title="Medical Translator", layout="wide")

API = "http://localhost:8000"

LANG_OPTIONS = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "Hindi": "hi",
}

VALID_PAIRS = {
    ("en", "es"), ("en", "fr"), ("en", "hi"),
    ("es", "en"), ("fr", "en"),
}

SAMPLE_PHRASES = [
    "Take this medication twice daily with food.",
    "Do you have any allergies to medications?",
    "Your blood pressure is elevated. We need to monitor it closely.",
    "Please describe your symptoms. When did they start?",
    "You need to fast for 12 hours before the blood test.",
    "The patient has a history of diabetes and hypertension.",
    "Apply the ointment to the affected area three times a day.",
    "We will schedule a follow-up appointment in two weeks.",
    "The chest X-ray shows no signs of pneumonia.",
    "Are you currently taking any other medications?",
    "The surgery was successful. Recovery will take about six weeks.",
    "Your lab results are within the normal range.",
]

st.title("Medical Translator")
st.caption(
    "Translate medical phrases between languages using Helsinki-NLP/opus-mt "
    "MarianMT models. All models run locally on CPU."
)

# ── Language selection ────────────────────────────────────────────────────────

col_src, col_tgt = st.columns(2)
with col_src:
    source_name = st.selectbox("Source Language", list(LANG_OPTIONS.keys()), index=0)
with col_tgt:
    # Filter target options to valid pairs
    source_code = LANG_OPTIONS[source_name]
    valid_targets = [
        name for name, code in LANG_OPTIONS.items()
        if (source_code, code) in VALID_PAIRS
    ]
    if not valid_targets:
        st.warning(f"No translation targets available from {source_name}.")
        target_name = None
    else:
        target_name = st.selectbox("Target Language", valid_targets, index=0)

target_code = LANG_OPTIONS.get(target_name, "") if target_name else ""

# Show which model will be used
pair_key = (source_code, target_code)
if pair_key in VALID_PAIRS:
    st.info(f"Model: `Helsinki-NLP/opus-mt-{source_code}-{target_code}`")

st.divider()

# ── Sample phrases ────────────────────────────────────────────────────────────

st.subheader("Sample Medical Phrases")
st.caption("Click a phrase to use it as input.")

# Store selected sample
if "translator_input" not in st.session_state:
    st.session_state.translator_input = ""

cols = st.columns(3)
for i, phrase in enumerate(SAMPLE_PHRASES):
    with cols[i % 3]:
        if st.button(phrase[:45] + ("..." if len(phrase) > 45 else ""), key=f"sample_{i}"):
            st.session_state.translator_input = phrase

st.divider()

# ── Translation input ────────────────────────────────────────────────────────

st.subheader("Translate")

input_text = st.text_area(
    "Enter text to translate:",
    value=st.session_state.translator_input,
    height=120,
    key="translate_input",
)

if st.button("Translate", type="primary", disabled=(not target_name)):
    if not input_text.strip():
        st.warning("Please enter text to translate.")
    else:
        with st.spinner(
            f"Translating {source_name} -> {target_name} "
            f"(first translation downloads the model)..."
        ):
            try:
                r = requests.post(f"{API}/translator/translate", json={
                    "text": input_text.strip(),
                    "source_lang": source_code,
                    "target_lang": target_code,
                }, timeout=300)
                r.raise_for_status()
                result = r.json()

                if result.get("status") == "success":
                    st.success("Translation complete!")

                    # Display result
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        st.markdown(f"**{source_name} (input):**")
                        st.info(input_text)
                    with rc2:
                        st.markdown(f"**{target_name} (output):**")
                        st.success(result["translated_text"])

                    # Show BLEU score if available
                    bleu = result.get("bleu_score")
                    ref = result.get("reference")
                    if bleu is not None:
                        st.divider()
                        bc1, bc2 = st.columns([1, 3])
                        with bc1:
                            st.metric("BLEU Score", f"{bleu:.4f}")
                        with bc2:
                            st.markdown(f"**Reference translation:** {ref}")
                            if bleu > 0.5:
                                st.caption("Excellent translation quality.")
                            elif bleu > 0.3:
                                st.caption("Good translation quality.")
                            else:
                                st.caption(
                                    "Moderate quality. BLEU penalises valid "
                                    "paraphrases, so the translation may still be correct."
                                )

                    st.caption(f"Model: `{result.get('model', '')}`")
                else:
                    st.error(result.get("translated_text", "Translation failed."))
            except Exception as e:
                st.error(f"Translation failed: {e}")

st.divider()

# ── Supported pairs table ────────────────────────────────────────────────────

st.subheader("Supported Language Pairs")
pairs_data = [
    {"Source": "English", "Target": "Spanish", "Model": "opus-mt-en-es"},
    {"Source": "English", "Target": "French", "Model": "opus-mt-en-fr"},
    {"Source": "English", "Target": "Hindi", "Model": "opus-mt-en-hi"},
    {"Source": "Spanish", "Target": "English", "Model": "opus-mt-es-en"},
    {"Source": "French", "Target": "English", "Model": "opus-mt-fr-en"},
]
st.dataframe(pairs_data, use_container_width=True, hide_index=True)
