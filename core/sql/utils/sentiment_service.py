"""Sentiment analysis on HCAHPS patient-feedback data.

The HCAHPS dataset contains only numeric star ratings (no free-text
comments).  We therefore:

1. **Derive sentiment labels** from ``hcahps_overall``:
       positive  (>= 4.0)
       neutral   (>= 2.5 and < 4.0)
       negative  (< 2.5)

2. **Generate proxy text** that describes each hospital's ratings in
   natural language so that NLP models have something to work with.

3. **Traditional approach** — TF-IDF + LogisticRegression trained on
   (proxy_text → sentiment).

4. **Pretrained approach** — HuggingFace zero-shot sentiment pipeline
   (``cardiffnlp/twitter-roberta-base-sentiment-latest``).  No training
   needed; we just measure how well its positive/neutral/negative
   predictions agree with our derived labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split

from core.commons.logger import get_logger

log = get_logger(__name__)

# ── label + text helpers ──────────────────────────────────────────────────

MEASURE_LABELS = {
    "h_clean_star_rating": "cleanliness",
    "h_comp_1_star_rating": "nurse communication",
    "h_comp_2_star_rating": "doctor communication",
    "h_comp_5_star_rating": "staff responsiveness",
    "h_comp_6_star_rating": "medication communication",
    "h_hsp_rating_star_rating": "overall hospital rating",
    "h_quiet_star_rating": "nighttime quietness",
    "h_recmnd_star_rating": "willingness to recommend",
}


def _star_word(val: float) -> str:
    if val >= 4.0:
        return "excellent"
    if val >= 3.0:
        return "good"
    if val >= 2.0:
        return "fair"
    return "poor"


def derive_sentiment(overall: float) -> str:
    if overall >= 4.0:
        return "positive"
    if overall >= 2.5:
        return "neutral"
    return "negative"


def build_proxy_text(row: pd.Series) -> str:
    """Create a short natural-language description from star ratings."""
    parts = [f"{row['facility_name']} in {row['state']}."]
    for col, label in MEASURE_LABELS.items():
        val = row.get(col)
        if pd.notna(val):
            parts.append(f"{label} is {_star_word(val)} ({val:.0f} stars)")
    parts.append(f"Overall score {row['hcahps_overall']:.2f} out of 5.")
    return ". ".join(parts)


def prepare_sentiment_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``sentiment`` and ``proxy_text`` columns."""
    df = df.copy()
    df["sentiment"] = df["hcahps_overall"].apply(derive_sentiment)
    df["proxy_text"] = df.apply(build_proxy_text, axis=1)
    return df


# ── traditional model ─────────────────────────────────────────────────────

def train_traditional(
    df: pd.DataFrame,
    test_size: float = 0.2,
    max_features: int = 3000,
    random_state: int = 42,
) -> tuple[TfidfVectorizer, LogisticRegression, dict]:
    """Train TF-IDF + LogReg on proxy_text → sentiment."""
    df = prepare_sentiment_df(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["proxy_text"], df["sentiment"],
        test_size=test_size, random_state=random_state, stratify=df["sentiment"],
    )

    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), stop_words="english")
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=random_state, solver="lbfgs")
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "approach": "tfidf_logreg",
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "per_class": {
            k: {m: round(v, 4) for m, v in vals.items()}
            for k, vals in report.items()
            if isinstance(vals, dict)
        },
        "label_distribution": df["sentiment"].value_counts().to_dict(),
    }

    log.info("Traditional sentiment — acc=%.4f  macro_f1=%.4f", acc, macro_f1)
    return vec, clf, metrics


# ── pretrained zero-shot ──────────────────────────────────────────────────

HF_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# The HF model outputs labels like LABEL_0/1/2 or positive/neutral/negative
# depending on the model. We map both conventions.
_HF_LABEL_MAP = {
    "negative": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
}


def evaluate_pretrained(
    df: pd.DataFrame,
    model_name: str = HF_MODEL,
    sample_n: int = 500,
) -> dict:
    """Run a pretrained HF sentiment pipeline and compare to derived labels.

    We sample ``sample_n`` rows to keep runtime short on CPU.
    """
    from transformers import pipeline

    df = prepare_sentiment_df(df)
    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=42)

    log.info("Loading pretrained sentiment pipeline: %s", model_name)
    pipe = pipeline("sentiment-analysis", model=model_name, device=-1, top_k=1)

    texts = df["proxy_text"].tolist()
    # Truncate long texts for the pipeline (max 512 tokens)
    texts = [t[:512] for t in texts]

    log.info("Running inference on %d texts...", len(texts))
    raw_preds = pipe(texts, batch_size=16, truncation=True)

    preds = []
    for pred_list in raw_preds:
        top = pred_list[0]
        mapped = _HF_LABEL_MAP.get(top["label"], top["label"])
        preds.append(mapped)

    y_true = df["sentiment"].tolist()
    acc = accuracy_score(y_true, preds)
    macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)
    report = classification_report(y_true, preds, output_dict=True, zero_division=0)

    metrics = {
        "approach": "pretrained_zero_shot",
        "model_name": model_name,
        "sample_n": len(df),
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "per_class": {
            k: {m: round(v, 4) for m, v in vals.items()}
            for k, vals in report.items()
            if isinstance(vals, dict)
        },
        "label_distribution": pd.Series(y_true).value_counts().to_dict(),
    }

    log.info("Pretrained sentiment — acc=%.4f  macro_f1=%.4f", acc, macro_f1)
    return metrics


# ── save / load ───────────────────────────────────────────────────────────

def save_artifacts(
    vec: TfidfVectorizer,
    clf: LogisticRegression,
    trad_metrics: dict,
    pretrained_metrics: dict | None,
    artifacts_dir: Path,
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, artifacts_dir / "vectorizer.pkl")
    joblib.dump(clf, artifacts_dir / "classifier.pkl")

    combined = {
        "traditional": trad_metrics,
    }
    if pretrained_metrics:
        combined["pretrained"] = pretrained_metrics

    with open(artifacts_dir / "metrics.json", "w") as f:
        json.dump(combined, f, indent=2)

    log.info("Saved sentiment artifacts to %s", artifacts_dir)


def load_artifacts(artifacts_dir: Path):
    vec = joblib.load(artifacts_dir / "vectorizer.pkl")
    clf = joblib.load(artifacts_dir / "classifier.pkl")
    return vec, clf


def predict_sentiment(text: str, vec: TfidfVectorizer, clf: LogisticRegression) -> tuple[str, dict]:
    """Predict sentiment for a single text string."""
    X = vec.transform([text])
    label = clf.predict(X)[0]
    probs = clf.predict_proba(X)[0]
    details = {cls: round(float(p), 4) for cls, p in zip(clf.classes_, probs)}
    return label, details
