"""
Healthcare RAG Chatbot Service
- Builds a FAISS vector index from project data
- Uses sentence-transformers/all-MiniLM-L6-v2 for embeddings (via transformers)
- Uses google/flan-t5-base for answer generation
"""

import json
import sys
import types
from pathlib import Path

# ── lzma shim (pyenv Python may lack _lzma C extension) ──────────────────────
if "_lzma" not in sys.modules:
    try:
        import _lzma  # noqa: F401 – test if it works
    except ImportError:

        class _LZMAStub:
            FORMAT_AUTO = 0; FORMAT_XZ = 1; FORMAT_ALONE = 2; FORMAT_RAW = 3
            CHECK_NONE = 0; CHECK_CRC32 = 1; CHECK_CRC64 = 4; CHECK_SHA256 = 10
            MF_HC3 = 3; MF_HC4 = 4; MF_BT2 = 18; MF_BT3 = 19; MF_BT4 = 20
            MODE_FAST = 1; MODE_NORMAL = 2
            PRESET_DEFAULT = 6; PRESET_EXTREME = 0x80000000

            class LZMACompressor:
                def __init__(self, *a, **kw): pass
                def compress(self, data): return data
                def flush(self): return b""

            class LZMADecompressor:
                def __init__(self, *a, **kw):
                    self.eof = True
                    self.needs_input = False
                def decompress(self, data, max_length=-1): return data

            @staticmethod
            def _encode_filter_properties(f): return b""
            @staticmethod
            def _decode_filter_properties(fid, data): return {}
            @staticmethod
            def is_check_supported(cid): return True

        _mod = types.ModuleType("_lzma")
        for _k, _v in _LZMAStub.__dict__.items():
            if not _k.startswith("__"):
                setattr(_mod, _k, _v)
        sys.modules["_lzma"] = _mod

# ── Now safe to import transformers / faiss ───────────────────────────────────

import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer, T5ForConditionalGeneration, T5Tokenizer

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger

log = get_logger(__name__)

ARTIFACTS_DIR = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "chatbot"
INDEX_PATH = ARTIFACTS_DIR / "faiss.index"
DOCS_PATH = ARTIFACTS_DIR / "documents.json"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_NAME = "google/flan-t5-base"

# Lazy-loaded globals
_embed_tokenizer = None
_embed_model = None
_gen_tokenizer = None
_gen_model = None
_faiss_index = None
_documents: list[dict] | None = None


# ── Medical FAQ ───────────────────────────────────────────────────────────────

MEDICAL_FAQ = [
    {
        "q": "What is diabetes mellitus?",
        "a": "Diabetes mellitus is a chronic metabolic disease characterized by elevated blood glucose levels. Type 1 is caused by autoimmune destruction of insulin-producing beta cells; Type 2 results from insulin resistance and relative insulin deficiency.",
    },
    {
        "q": "What are common symptoms of diabetes?",
        "a": "Common symptoms include frequent urination (polyuria), excessive thirst (polydipsia), unexplained weight loss, fatigue, blurred vision, slow-healing wounds, and increased infections.",
    },
    {
        "q": "What is HbA1c and why is it important?",
        "a": "HbA1c (glycated hemoglobin) measures average blood glucose over 2-3 months. A normal HbA1c is below 5.7%, prediabetes is 5.7-6.4%, and diabetes is 6.5% or higher. It is a key metric for diabetes management.",
    },
    {
        "q": "What is hospital readmission?",
        "a": "Hospital readmission is when a patient is admitted to a hospital within a specified period (usually 30 days) after being discharged. High readmission rates may indicate suboptimal care, inadequate discharge planning, or poor patient follow-up.",
    },
    {
        "q": "What factors predict hospital readmission?",
        "a": "Key predictors include number of prior inpatient visits, number of diagnoses, number of medications, length of stay, age, discharge disposition, and whether the patient had emergency visits.",
    },
    {
        "q": "What is length of stay (LOS) in healthcare?",
        "a": "Length of stay (LOS) is the duration in days between a patient's admission and discharge from a hospital. Longer LOS is associated with higher costs, greater infection risk, and may indicate more complex conditions.",
    },
    {
        "q": "What is a chest X-ray used for?",
        "a": "A chest X-ray is a radiological imaging test that visualizes the lungs, heart, blood vessels, airway, and bones of the chest. It is used to detect pneumonia, heart failure, lung cancer, tuberculosis, and other thoracic conditions.",
    },
    {
        "q": "What are common chest X-ray findings?",
        "a": "Common findings include atelectasis (lung collapse), cardiomegaly (enlarged heart), pleural effusion, pneumonia/infiltration, pneumothorax, pulmonary edema, nodules/masses, and emphysema.",
    },
    {
        "q": "What is atelectasis?",
        "a": "Atelectasis is the partial or complete collapse of a lung or lung lobe. It can be caused by airway blockage, pressure on the lung, or post-surgical complications. It appears as increased opacity on chest X-ray.",
    },
    {
        "q": "What is cardiomegaly?",
        "a": "Cardiomegaly refers to an enlarged heart, identified on chest X-ray when the cardiac silhouette exceeds 50% of the thoracic width. It may indicate heart failure, valvular disease, or cardiomyopathy.",
    },
    {
        "q": "What are vital signs?",
        "a": "Vital signs are basic physiological measurements including heart rate (pulse), blood pressure, respiratory rate, body temperature, and oxygen saturation (SpO2). They are critical indicators of a patient's health status.",
    },
    {
        "q": "What is a normal heart rate?",
        "a": "A normal resting heart rate for adults is 60-100 beats per minute. Bradycardia is below 60 bpm, and tachycardia is above 100 bpm. Athletes may have resting rates as low as 40-50 bpm.",
    },
    {
        "q": "What is the HCAHPS survey?",
        "a": "HCAHPS (Hospital Consumer Assessment of Healthcare Providers and Systems) is a standardized patient satisfaction survey covering communication with nurses/doctors, responsiveness, pain management, cleanliness, quietness, discharge information, and overall rating.",
    },
    {
        "q": "What do HCAHPS star ratings measure?",
        "a": "HCAHPS star ratings (1-5 stars) measure patient experience across dimensions: communication, responsiveness, environment (cleanliness, quietness), care transitions, and overall hospital rating. Higher stars indicate better patient experience.",
    },
    {
        "q": "What is ROC-AUC in machine learning?",
        "a": "ROC-AUC (Receiver Operating Characteristic - Area Under the Curve) measures a classifier's ability to distinguish between classes. AUC of 1.0 means perfect classification, 0.5 means random guessing. It is threshold-independent.",
    },
    {
        "q": "What is F1 score?",
        "a": "The F1 score is the harmonic mean of precision and recall, providing a balanced measure of a model's accuracy. It ranges from 0 to 1, with 1 being perfect. It is especially useful for imbalanced datasets.",
    },
    {
        "q": "What is RMSE?",
        "a": "Root Mean Squared Error (RMSE) measures the average prediction error for regression models. It penalizes larger errors more heavily than MAE. Lower RMSE indicates better model performance.",
    },
    {
        "q": "What is LSTM used for in healthcare?",
        "a": "LSTM (Long Short-Term Memory) is a recurrent neural network used for time-series forecasting of patient vitals, predicting disease progression, early warning systems, and analyzing sequential medical data like EHR records.",
    },
    {
        "q": "What is FHIR?",
        "a": "FHIR (Fast Healthcare Interoperability Resources) is a standard for exchanging healthcare information electronically. It defines resources like Patient, Encounter, Observation, and uses REST APIs for data exchange between healthcare systems.",
    },
    {
        "q": "What is XGBoost?",
        "a": "XGBoost (Extreme Gradient Boosting) is a tree-based ensemble algorithm. It builds sequential decision trees where each new tree corrects errors of the previous ones. It is fast, handles missing values, and often achieves state-of-the-art results on tabular data.",
    },
    {
        "q": "What is the difference between precision and recall?",
        "a": "Precision measures the proportion of predicted positives that are truly positive (avoiding false positives). Recall (sensitivity) measures the proportion of actual positives that are correctly identified (avoiding false negatives).",
    },
    {
        "q": "What is pneumothorax?",
        "a": "Pneumothorax is the presence of air in the pleural space between the lung and chest wall, causing partial or complete lung collapse. It can be spontaneous, traumatic, or tension pneumothorax (a medical emergency).",
    },
    {
        "q": "What is K-Means clustering used for in healthcare?",
        "a": "K-Means clustering groups patients into clusters based on similar characteristics like demographics, diagnoses, and treatment patterns. It helps identify patient subgroups for targeted interventions and resource allocation.",
    },
    {
        "q": "What are association rules in healthcare?",
        "a": "Association rule mining discovers relationships between medical conditions, medications, and procedures. For example, it might find that patients with diabetes and hypertension frequently also have kidney disease, helping with comorbidity analysis.",
    },
    {
        "q": "What is medical text classification?",
        "a": "Medical text classification assigns clinical notes to categories such as medical specialties (Cardiology, Orthopedics, etc.). It uses NLP techniques like TF-IDF, word embeddings, or transformers to process unstructured clinical text.",
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _mean_pooling(model_output, attention_mask):
    """Mean pooling — take attention mask into account for averaging."""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return (
        torch.sum(token_embeddings * input_mask_expanded, 1)
        / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    )


def _get_embed_model():
    """Load the embedding model (all-MiniLM-L6-v2) via transformers directly."""
    global _embed_tokenizer, _embed_model
    if _embed_model is None:
        log.info("Loading embedding model: %s", EMBED_MODEL_NAME)
        _embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
        _embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
        _embed_model.eval()
    return _embed_tokenizer, _embed_model


def _encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Encode texts into normalised embeddings using mean pooling."""
    tokenizer, model = _get_embed_model()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**encoded)
        emb = _mean_pooling(outputs, encoded["attention_mask"])
        # L2 normalise
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        all_embeddings.append(emb.numpy())

    return np.vstack(all_embeddings).astype(np.float32)


def _get_gen_model():
    global _gen_tokenizer, _gen_model
    if _gen_model is None:
        log.info("Loading generation model: %s", GEN_MODEL_NAME)
        _gen_tokenizer = T5Tokenizer.from_pretrained(GEN_MODEL_NAME)
        _gen_model = T5ForConditionalGeneration.from_pretrained(GEN_MODEL_NAME)
    return _gen_tokenizer, _gen_model


# ── Document collection ──────────────────────────────────────────────────────


def _collect_metrics_docs() -> list[dict]:
    """Summarise all metrics.json files as text documents."""
    docs = []
    arts = PROJECT_ROOT / "core" / "sql" / "ml_artifacts"

    metric_files = list(arts.rglob("metrics.json"))
    for mf in metric_files:
        data = json.loads(mf.read_text())
        rel = mf.relative_to(PROJECT_ROOT)
        model_name = mf.parent.name

        lines = [f"Model: {model_name} (artifact: {rel})"]
        for k, v in data.items():
            if isinstance(v, (int, float)):
                lines.append(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
            elif isinstance(v, dict) and k == "per_class":
                lines.append(f"  per_class: {len(v)} classes")
            elif isinstance(v, dict) and k == "per_vital":
                lines.append(f"  per_vital: {len(v)} vitals")
            elif isinstance(v, list):
                lines.append(f"  {k}: list[{len(v)}]")

        text = "\n".join(lines)
        docs.append({"text": text, "source": str(rel), "type": "model_metrics"})

    log.info("Collected %d metrics documents", len(docs))
    return docs


def _collect_hcahps_docs() -> list[dict]:
    """Summarise HCAHPS hospital data."""
    csv_path = PROJECT_ROOT / "core" / "data" / "processed" / "feedback" / "hcahps_clean.csv"
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)
    docs = []

    docs.append({
        "text": (
            f"HCAHPS Patient Satisfaction Survey Summary: {len(df)} hospitals across "
            f"{df['state'].nunique()} states. Average overall rating: "
            f"{df['hcahps_overall'].mean():.2f}/5. "
            f"Highest-rated state average: {df.groupby('state')['hcahps_overall'].mean().idxmax()}. "
            f"Rating columns include cleanliness, communication, responsiveness, "
            f"quietness, recommendation, and overall star rating."
        ),
        "source": "hcahps_clean.csv",
        "type": "hcahps_summary",
    })

    top_states = df["state"].value_counts().head(15).index
    for state in top_states:
        sdf = df[df["state"] == state]
        text = (
            f"HCAHPS data for state {state}: {len(sdf)} hospitals. "
            f"Average overall rating: {sdf['hcahps_overall'].mean():.2f}. "
            f"Average cleanliness: {sdf['h_clean_star_rating'].mean():.2f}. "
            f"Average recommendation: {sdf['h_recmnd_star_rating'].mean():.2f}."
        )
        docs.append({"text": text, "source": "hcahps_clean.csv", "type": "hcahps_state"})

    log.info("Collected %d HCAHPS documents", len(docs))
    return docs


def _collect_patient_docs() -> list[dict]:
    """Summarise patient demographics."""
    csv_path = PROJECT_ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo" / "patients.csv"
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)
    gender_dist = df["gender"].value_counts().to_dict()
    marital_dist = df["maritalStatus"].value_counts().to_dict()

    text = (
        f"MIMIC Demo Patient Demographics: {len(df)} patients. "
        f"Gender distribution: {gender_dist}. "
        f"Marital status distribution: {marital_dist}. "
        f"Columns: id, gender, birthDate, maritalStatus, language."
    )
    return [{"text": text, "source": "patients.csv", "type": "patient_demographics"}]


def _collect_specialty_docs() -> list[dict]:
    """Summarise medical specialties from mtsamples."""
    csv_path = PROJECT_ROOT / "core" / "data" / "processed" / "text" / "mtsamples_split.csv"
    if not csv_path.exists():
        return []

    df = pd.read_csv(csv_path)
    docs = []

    label_counts = df["label"].value_counts()
    docs.append({
        "text": (
            f"Medical Transcription Samples: {len(df)} documents across "
            f"{df['label'].nunique()} medical specialties. "
            f"Top specialties: {', '.join(f'{lbl} ({cnt})' for lbl, cnt in label_counts.head(10).items())}."
        ),
        "source": "mtsamples_split.csv",
        "type": "specialty_summary",
    })

    for label in label_counts.head(20).index:
        subset = df[df["label"] == label]
        sample_text = subset["text"].iloc[0][:200] if len(subset) > 0 else ""
        text = (
            f"Medical specialty: {label}. "
            f"Number of transcription samples: {len(subset)}. "
            f"Example excerpt: {sample_text}..."
        )
        docs.append({"text": text, "source": "mtsamples_split.csv", "type": "specialty_detail"})

    log.info("Collected %d specialty documents", len(docs))
    return docs


def _collect_faq_docs() -> list[dict]:
    """Convert FAQ pairs into documents."""
    docs = []
    for item in MEDICAL_FAQ:
        text = f"Q: {item['q']}\nA: {item['a']}"
        docs.append({"text": text, "source": "medical_faq", "type": "faq"})
    log.info("Collected %d FAQ documents", len(docs))
    return docs


# ── Index building ────────────────────────────────────────────────────────────


def build_index() -> dict:
    """Build FAISS index from all project knowledge sources."""
    global _faiss_index, _documents

    all_docs = []
    all_docs.extend(_collect_metrics_docs())
    all_docs.extend(_collect_hcahps_docs())
    all_docs.extend(_collect_patient_docs())
    all_docs.extend(_collect_specialty_docs())
    all_docs.extend(_collect_faq_docs())

    if not all_docs:
        return {"status": "error", "message": "No documents found to index"}

    log.info("Embedding %d documents...", len(all_docs))
    texts = [d["text"] for d in all_docs]
    embeddings = _encode_texts(texts)

    # Already L2-normalised by _encode_texts
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalised = cosine
    index.add(embeddings)

    # Save
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    DOCS_PATH.write_text(json.dumps(all_docs, indent=2))

    _faiss_index = index
    _documents = all_docs

    summary = {}
    for d in all_docs:
        t = d["type"]
        summary[t] = summary.get(t, 0) + 1

    log.info("FAISS index built: %d docs, dim=%d", len(all_docs), dim)
    return {
        "status": "success",
        "total_documents": len(all_docs),
        "embedding_dim": dim,
        "doc_types": summary,
    }


def _load_index():
    """Load persisted FAISS index and documents."""
    global _faiss_index, _documents
    if _faiss_index is not None and _documents is not None:
        return

    if not INDEX_PATH.exists() or not DOCS_PATH.exists():
        raise FileNotFoundError("Index not built. Call /chatbot/build-index first.")

    _faiss_index = faiss.read_index(str(INDEX_PATH))
    _documents = json.loads(DOCS_PATH.read_text())
    log.info("Loaded FAISS index: %d docs", len(_documents))


# ── Query pipeline ────────────────────────────────────────────────────────────


def query_chatbot(question: str, top_k: int = 5) -> dict:
    """RAG pipeline: embed query -> FAISS retrieval -> flan-t5 generation."""
    _load_index()

    # Embed query
    q_emb = _encode_texts([question])

    # Retrieve top-k
    scores, indices = _faiss_index.search(q_emb, top_k)
    retrieved = []
    for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < 0:
            continue
        doc = _documents[idx]
        retrieved.append({
            "rank": i + 1,
            "score": round(float(score), 4),
            "text": doc["text"],
            "source": doc["source"],
            "type": doc["type"],
        })

    # Build context
    context_parts = [r["text"] for r in retrieved]
    context = "\n\n".join(context_parts)

    # Generate answer with flan-t5
    prompt = (
        f"Answer the following healthcare question using the provided context. "
        f"If the context does not contain enough information, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    tokenizer, gen_model = _get_gen_model()
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = gen_model.generate(
        **inputs,
        max_new_tokens=256,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=3,
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {
        "answer": answer,
        "sources": retrieved,
        "question": question,
    }
