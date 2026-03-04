import streamlit as st
import requests
from pathlib import Path

st.set_page_config(page_title="Healthcare Chatbot", layout="wide")

API = "http://localhost:8000"
ROOT = Path.cwd()

INDEX_PATH = ROOT / "core" / "sql" / "ml_artifacts" / "chatbot" / "faiss.index"

st.title("Healthcare RAG Chatbot")
st.caption(
    "Ask questions about healthcare, diabetes readmission, chest X-rays, "
    "patient vitals, hospital ratings, and more. Powered by FAISS retrieval "
    "and Flan-T5 generation."
)

# ── Sidebar: Index management ────────────────────────────────────────────────

with st.sidebar:
    st.subheader("Knowledge Base")

    index_exists = INDEX_PATH.exists()
    if index_exists:
        st.success("Index is built and ready.")
    else:
        st.warning("Index not built yet. Click below to build it.")

    rebuild = st.checkbox("Force rebuild", value=False)

    if st.button("Build / Rebuild Index"):
        with st.spinner("Building knowledge base (this may take a minute on first run)..."):
            try:
                r = requests.post(f"{API}/chatbot/build-index", json={
                    "rebuild": rebuild,
                }, timeout=300)
                r.raise_for_status()
                result = r.json()
                if result.get("status") == "success":
                    st.success(
                        f"Index built: {result.get('total_documents', 0)} documents, "
                        f"dim={result.get('embedding_dim', 0)}"
                    )
                    doc_types = result.get("doc_types", {})
                    if doc_types:
                        st.json(doc_types)
                else:
                    st.info(result.get("message", ""))
            except Exception as e:
                st.error(f"Build failed: {e}")

    st.divider()
    st.subheader("Settings")
    top_k = st.slider("Retrieved documents (top-k)", 1, 15, 5)

    st.divider()
    st.markdown(
        "**Data sources:**\n"
        "- Model performance metrics\n"
        "- HCAHPS hospital ratings\n"
        "- Patient demographics\n"
        "- Medical specialties\n"
        "- Medical FAQ (25 topics)"
    )

# ── Chat interface ────────────────────────────────────────────────────────────

# Initialise chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Retrieved Sources", expanded=False):
                for src in msg["sources"]:
                    score = src.get("score", 0)
                    source = src.get("source", "unknown")
                    doc_type = src.get("type", "")
                    text_preview = src.get("text", "")[:200]
                    st.markdown(
                        f"**[{src.get('rank', '?')}]** (score: {score:.4f}) "
                        f"*{source}* ({doc_type})\n\n"
                        f"> {text_preview}..."
                    )

# Chat input
if user_input := st.chat_input("Ask a healthcare question..."):
    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{API}/chatbot/ask", json={
                    "question": user_input,
                    "top_k": top_k,
                }, timeout=120)
                r.raise_for_status()
                result = r.json()

                if result.get("status") == "success":
                    answer = result.get("answer", "No answer generated.")
                    sources = result.get("sources", [])

                    st.markdown(answer)

                    if sources:
                        with st.expander("Retrieved Sources", expanded=False):
                            for src in sources:
                                score = src.get("score", 0)
                                source = src.get("source", "unknown")
                                doc_type = src.get("type", "")
                                text_preview = src.get("text", "")[:200]
                                st.markdown(
                                    f"**[{src.get('rank', '?')}]** (score: {score:.4f}) "
                                    f"*{source}* ({doc_type})\n\n"
                                    f"> {text_preview}..."
                                )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                else:
                    err_msg = result.get("answer", "Error occurred.")
                    st.error(err_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": f"Error: {err_msg}",
                    })
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"Error: {e}",
                })

# ── Example questions ─────────────────────────────────────────────────────────

if not st.session_state.chat_history:
    st.divider()
    st.subheader("Example Questions")

    examples = [
        "What is diabetes and how is it diagnosed?",
        "How well does the readmission prediction model perform?",
        "What are the most common chest X-ray findings?",
        "Which states have the highest hospital ratings?",
        "What is the LSTM model used for in this project?",
        "What medical specialties are in the dataset?",
    ]

    cols = st.columns(3)
    for i, ex in enumerate(examples):
        with cols[i % 3]:
            st.info(f"*\"{ex}\"*")
