from pathlib import Path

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


def load_mtsamples(raw_dir: str | Path) -> pd.DataFrame:
    """Load mtsamples.csv, keep text + label columns, drop empty rows."""
    csv_path = Path(raw_dir) / "mtsamples.csv"
    df = pd.read_csv(csv_path)

    df = df.rename(columns={"transcription": "text", "medical_specialty": "label"})
    df = df[["text", "label"]]
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().astype(bool) & df["label"].str.strip().astype(bool)]
    df = df.reset_index(drop=True)

    log.info("Loaded mtsamples: %d → %d rows after dropping empties", before, len(df))
    return df


def deterministic_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Add a 'split' column (train/val/test) with 70/15/15 ratio."""
    train_df, temp_df = train_test_split(
        df, train_size=train_ratio, random_state=random_state,
    )

    relative_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        temp_df, train_size=relative_val, random_state=random_state,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    result = pd.concat([train_df, val_df, test_df], ignore_index=True)
    counts = result["split"].value_counts().to_dict()
    log.info("Split counts: %s", counts)
    return result


def preprocess_and_save(
    raw_dir: str | Path,
    out_csv: str | Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Full pipeline: load → clean → split → save.

    Returns (df, split_counts).
    """
    df = load_mtsamples(raw_dir)
    df = deterministic_split(df)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    counts = df["split"].value_counts().to_dict()
    log.info("Saved %s  (%d rows)", out_csv, len(df))
    return df, counts


# ── training helpers ───────────────────────────────────────────────────

def build_tfidf_and_model(
    df_train: pd.DataFrame,
    max_features: int = 5000,
    random_state: int = 42,
) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Fit a TF-IDF vectorizer + LogisticRegression on training data."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(df_train["text"])
    y_train = df_train["label"]

    clf = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        solver="lbfgs",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    train_acc = clf.score(X_train, y_train)
    log.info("Training complete — train accuracy: %.4f  (classes=%d)",
             train_acc, len(clf.classes_))
    return vectorizer, clf


def eval_text_model(
    vec: TfidfVectorizer,
    clf: LogisticRegression,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
) -> dict:
    """Evaluate the model on val and test splits.

    Returns a dict with val_accuracy, test_accuracy, test_macro_f1,
    and per_class report.
    """
    # val metrics
    X_val = vec.transform(df_val["text"])
    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(df_val["label"], y_val_pred)
    val_f1 = f1_score(df_val["label"], y_val_pred, average="macro", zero_division=0)

    # test metrics
    X_test = vec.transform(df_test["text"])
    y_test_pred = clf.predict(X_test)
    test_acc = accuracy_score(df_test["label"], y_test_pred)
    test_f1 = f1_score(df_test["label"], y_test_pred, average="macro", zero_division=0)

    report = classification_report(
        df_test["label"], y_test_pred, output_dict=True, zero_division=0,
    )

    metrics = {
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

    log.info("Eval — val_acc=%.4f  test_acc=%.4f  test_macro_f1=%.4f",
             val_acc, test_acc, test_f1)
    return metrics
