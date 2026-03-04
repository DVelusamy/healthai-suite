"""BioBERT feature-extraction pipeline for medical specialty classification.

Strategy (Mac/CPU-friendly):
    1. Load a pretrained BioBERT (or ClinicalBERT) tokenizer + model.
    2. For each text, extract the [CLS] token embedding (768-d).
    3. Train a LogisticRegression or SVM on the embeddings.
    4. Save the sklearn classifier + label encoder to disk.
       (The HuggingFace model is NOT saved — it's re-downloaded from
        the hub on demand and cached by transformers.)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

from core.commons.logger import get_logger

log = get_logger(__name__)

# ── defaults ──────────────────────────────────────────────────────────────

DEFAULT_MODEL_NAME = "dmis-lab/biobert-base-cased-v1.2"
MAX_LENGTH = 512
BATCH_SIZE = 16  # batch size for embedding extraction


# ── embedding extraction ──────────────────────────────────────────────────

def _load_transformer(model_name: str):
    """Load tokenizer + model (cached by HuggingFace)."""
    log.info("Loading tokenizer + model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def extract_cls_embeddings(
    texts: list[str],
    tokenizer,
    model,
    max_length: int = MAX_LENGTH,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Extract [CLS] token embeddings for a list of texts.

    Returns ndarray of shape (len(texts), hidden_size).
    """
    all_embeddings = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        outputs = model(**encoded)
        cls_emb = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        all_embeddings.append(cls_emb.cpu().numpy())

        if (start // batch_size) % 10 == 0:
            done = min(start + batch_size, len(texts))
            log.info("Embedded %d / %d texts", done, len(texts))

    return np.vstack(all_embeddings)


# ── training ──────────────────────────────────────────────────────────────

def train_biobert_classifier(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    model_name: str = DEFAULT_MODEL_NAME,
    head_type: str = "logreg",
    max_length: int = MAX_LENGTH,
) -> tuple[object, LabelEncoder, dict]:
    """Train a BioBERT-embedding + sklearn head classifier.

    Parameters
    ----------
    df_train, df_val, df_test : DataFrames with 'text' and 'label' columns.
    model_name : HuggingFace model identifier.
    head_type  : 'logreg' or 'svm'.
    max_length : Max token length for BioBERT tokenizer.

    Returns
    -------
    (classifier, label_encoder, metrics_dict)
    """
    tokenizer, transformer = _load_transformer(model_name)

    log.info("Extracting train embeddings (%d texts)...", len(df_train))
    X_train = extract_cls_embeddings(
        df_train["text"].tolist(), tokenizer, transformer, max_length,
    )
    log.info("Extracting val embeddings (%d texts)...", len(df_val))
    X_val = extract_cls_embeddings(
        df_val["text"].tolist(), tokenizer, transformer, max_length,
    )
    log.info("Extracting test embeddings (%d texts)...", len(df_test))
    X_test = extract_cls_embeddings(
        df_test["text"].tolist(), tokenizer, transformer, max_length,
    )

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(df_train["label"])
    y_val = le.transform(df_val["label"])
    y_test = le.transform(df_test["label"])

    # Train head
    if head_type == "svm":
        clf = LinearSVC(max_iter=2000, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42, solver="lbfgs", n_jobs=-1)

    log.info("Training %s head on %d-d embeddings...", head_type, X_train.shape[1])
    clf.fit(X_train, y_train)

    # Evaluate
    y_val_pred = clf.predict(X_val)
    y_test_pred = clf.predict(X_test)

    val_acc = accuracy_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred, average="macro", zero_division=0)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average="macro", zero_division=0)

    report = classification_report(
        y_test, y_test_pred,
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model_name": model_name,
        "head_type": head_type,
        "max_length": max_length,
        "embedding_dim": int(X_train.shape[1]),
        "val_accuracy": round(val_acc, 4),
        "val_macro_f1": round(val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "per_class": {
            k: {m: round(v, 4) for m, v in vals.items()}
            for k, vals in report.items()
            if isinstance(vals, dict)
        },
    }

    log.info(
        "BioBERT %s — val_acc=%.4f  test_acc=%.4f  test_macro_f1=%.4f",
        head_type, val_acc, test_acc, test_f1,
    )
    return clf, le, metrics


def save_biobert_artifacts(
    clf,
    le: LabelEncoder,
    metrics: dict,
    artifacts_dir: Path,
) -> None:
    """Persist classifier, label encoder, and metrics to disk."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, artifacts_dir / "classifier.pkl")
    joblib.dump(le, artifacts_dir / "label_encoder.pkl")

    import json
    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    log.info("Saved BioBERT artifacts to %s", artifacts_dir)


def load_biobert_artifacts(artifacts_dir: Path):
    """Load classifier + label encoder from disk."""
    clf = joblib.load(artifacts_dir / "classifier.pkl")
    le = joblib.load(artifacts_dir / "label_encoder.pkl")
    return clf, le


def predict_biobert(
    text: str,
    clf,
    le: LabelEncoder,
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = MAX_LENGTH,
) -> tuple[str, dict]:
    """Predict specialty for a single text.

    Returns (predicted_label, {label: probability/decision_score}).
    """
    tokenizer, transformer = _load_transformer(model_name)
    emb = extract_cls_embeddings([text], tokenizer, transformer, max_length)

    pred_idx = clf.predict(emb)[0]
    pred_label = le.inverse_transform([pred_idx])[0]

    # Get confidence scores
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(emb)[0]
        details = {le.inverse_transform([i])[0]: round(float(p), 4) for i, p in enumerate(probs)}
    elif hasattr(clf, "decision_function"):
        scores = clf.decision_function(emb)[0]
        details = {le.inverse_transform([i])[0]: round(float(s), 4) for i, s in enumerate(scores)}
    else:
        details = {}

    return pred_label, details
