from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.commons.logger import get_logger

log = get_logger(__name__)

# columns to drop before training (ids, raw targets, split label)
_DROP_COLS = [
    "encounter_id", "patient_nbr",
    "readmitted", "readmit_bin", "los",
    "time_in_hospital", "split",
]


def load_diabetes(raw_dir: str | Path) -> pd.DataFrame:
    """Load diabetic_data.csv, replace '?' with NaN, handle missing values."""
    csv_path = Path(raw_dir) / "diabetic_data.csv"
    df = pd.read_csv(csv_path, na_values="?")
    log.info("Loaded diabetes: %d rows, %d cols", len(df), len(df.columns))

    # drop columns that are almost entirely missing
    drop_cols = ["weight", "payer_code"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # fill remaining categorical NaNs with "Unknown"
    cat_cols = df.select_dtypes(include="object").columns
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    # fill remaining numeric NaNs with median
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    log.info("After cleaning: %d rows, %d cols, NaN total=%d",
             len(df), len(df.columns), df.isna().sum().sum())
    return df


def derive_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived target columns.

    readmit_bin : 1 if readmitted <30 days, else 0
    los         : numeric copy of time_in_hospital
    """
    df = df.copy()
    df["readmit_bin"] = np.where(df["readmitted"] == "<30", 1, 0)
    df["los"] = df["time_in_hospital"]
    log.info("Derived targets — readmit_bin mean=%.3f, los mean=%.2f",
             df["readmit_bin"].mean(), df["los"].mean())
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
    """Full pipeline: load → clean → derive targets → split → save."""
    df = load_diabetes(raw_dir)
    df = derive_targets(df)
    df = deterministic_split(df)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    counts = df["split"].value_counts().to_dict()
    log.info("Saved %s  (%d rows)", out_csv, len(df))
    return df, counts


# ── training helpers ───────────────────────────────────────────────────

def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that scales numerics and one-hot encodes categoricals."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        remainder="drop",
    )


def prep_for_cls(
    df_split: pd.DataFrame,
    target: str = "readmit_bin",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split into X/y arrays for train, val, test."""
    drop = [c for c in _DROP_COLS if c in df_split.columns]

    train = df_split[df_split["split"] == "train"]
    val = df_split[df_split["split"] == "val"]
    test = df_split[df_split["split"] == "test"]

    X_train = train.drop(columns=drop)
    y_train = train[target]
    X_val = val.drop(columns=drop)
    y_val = val[target]
    X_test = test.drop(columns=drop)
    y_test = test[target]

    log.info("prep_for_cls target=%s — train=%d, val=%d, test=%d",
             target, len(X_train), len(X_val), len(X_test))
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_cls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[Pipeline, dict]:
    """Train LogisticRegression pipeline for readmission classification."""
    preprocessor = _build_preprocessor(X_train)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=500, solver="saga", n_jobs=-1)),
    ])
    pipe.fit(X_train, y_train)

    train_acc = pipe.score(X_train, y_train)
    val_acc = pipe.score(X_val, y_val)
    test_acc = pipe.score(X_test, y_test)

    y_test_pred = pipe.predict(X_test)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

    try:
        y_test_prob = pipe.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, y_test_prob)
    except Exception:
        test_auc = None

    metrics = {
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1": round(test_f1, 4),
    }
    if test_auc is not None:
        metrics["test_roc_auc"] = round(test_auc, 4)

    log.info("CLS — train=%.4f  val=%.4f  test=%.4f  f1=%.4f",
             train_acc, val_acc, test_acc, test_f1)
    return pipe, metrics


def train_nn_cls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    hidden_sizes: tuple[int, ...] = (128, 64),
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    dropout: float = 0.3,
) -> tuple["torch.nn.Module", "ColumnTransformer", dict]:
    """Train a PyTorch feedforward NN for readmission classification.

    Returns (model, preprocessor, metrics).
    The preprocessor is a fitted ColumnTransformer (needed for inference).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    preprocessor = _build_preprocessor(X_train)
    X_tr = preprocessor.fit_transform(X_train)
    X_va = preprocessor.transform(X_val)
    X_te = preprocessor.transform(X_test)

    # Sparse → dense
    if hasattr(X_tr, "toarray"):
        X_tr = X_tr.toarray()
    if hasattr(X_va, "toarray"):
        X_va = X_va.toarray()
    if hasattr(X_te, "toarray"):
        X_te = X_te.toarray()

    in_features = X_tr.shape[1]

    # Build model
    layers = []
    prev = in_features
    for h in hidden_sizes:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    model = nn.Sequential(*layers)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    train_ds = TensorDataset(X_tr_t, y_tr_t)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            log.info("NN epoch %d/%d — loss=%.4f", epoch, epochs, loss.item())

    # Evaluate
    model.eval()

    def _predict(X_arr):
        with torch.no_grad():
            logits = model(torch.tensor(X_arr, dtype=torch.float32)).squeeze(1)
            probs = torch.sigmoid(logits).numpy()
        return (probs >= 0.5).astype(int), probs

    y_tr_pred, _ = _predict(X_tr)
    y_va_pred, _ = _predict(X_va)
    y_te_pred, y_te_prob = _predict(X_te)

    train_acc = accuracy_score(y_train, y_tr_pred)
    val_acc = accuracy_score(y_val, y_va_pred)
    test_acc = accuracy_score(y_test, y_te_pred)
    test_f1_val = f1_score(y_test, y_te_pred, zero_division=0)

    try:
        test_auc = roc_auc_score(y_test, y_te_prob)
    except Exception:
        test_auc = None

    metrics = {
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1": round(test_f1_val, 4),
    }
    if test_auc is not None:
        metrics["test_roc_auc"] = round(test_auc, 4)

    log.info("NN CLS — train=%.4f  val=%.4f  test=%.4f  f1=%.4f  auc=%s",
             train_acc, val_acc, test_acc, test_f1_val,
             f"{test_auc:.4f}" if test_auc else "N/A")
    return model, preprocessor, metrics


def train_xgb_cls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate_xgb: float = 0.1,
) -> tuple["Pipeline", dict]:
    """Train XGBoost classifier pipeline for readmission classification."""
    from xgboost import XGBClassifier

    preprocessor = _build_preprocessor(X_train)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate_xgb,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X_train, y_train)

    train_acc = pipe.score(X_train, y_train)
    val_acc = pipe.score(X_val, y_val)
    test_acc = pipe.score(X_test, y_test)

    y_test_pred = pipe.predict(X_test)
    test_f1_val = f1_score(y_test, y_test_pred, zero_division=0)

    try:
        y_test_prob = pipe.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, y_test_prob)
    except Exception:
        test_auc = None

    metrics = {
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1": round(test_f1_val, 4),
    }
    if test_auc is not None:
        metrics["test_roc_auc"] = round(test_auc, 4)

    log.info("XGB CLS — train=%.4f  val=%.4f  test=%.4f  f1=%.4f  auc=%s",
             train_acc, val_acc, test_acc, test_f1_val,
             f"{test_auc:.4f}" if test_auc else "N/A")
    return pipe, metrics


def train_reg(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_estimators: int = 100,
) -> tuple[Pipeline, dict]:
    """Train RandomForestRegressor pipeline for LOS prediction."""
    preprocessor = _build_preprocessor(X_train)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(
            n_estimators=n_estimators, random_state=42, n_jobs=-1,
        )),
    ])
    pipe.fit(X_train, y_train)

    train_r2 = pipe.score(X_train, y_train)
    val_r2 = pipe.score(X_val, y_val)

    y_test_pred = pipe.predict(X_test)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

    metrics = {
        "train_r2": round(train_r2, 4),
        "val_r2": round(val_r2, 4),
        "test_r2": round(test_r2, 4),
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
    }

    log.info("REG — train_r2=%.4f  val_r2=%.4f  test_r2=%.4f  mae=%.4f",
             train_r2, val_r2, test_r2, test_mae)
    return pipe, metrics


# ── unsupervised helpers ──────────────────────────────────────────────

# numeric features suitable for clustering (exclude IDs and targets)
_CLUSTER_NUM_COLS = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]


def cluster_patients(
    df: pd.DataFrame,
    k: int = 5,
    out_dir: str | Path | None = None,
) -> tuple[np.ndarray, float, pd.DataFrame]:
    """K-Means clustering on numeric features.

    Returns (labels, silhouette_score, profiles_df).
    """
    num_cols = [c for c in _CLUSTER_NUM_COLS if c in df.columns]
    X = df[num_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)))

    df_out = df.copy()
    df_out["cluster"] = labels

    # cluster profiles: mean of each numeric feature per cluster
    profiles = df_out.groupby("cluster")[num_cols].mean().round(2)
    profiles["size"] = df_out.groupby("cluster").size()
    profiles = profiles.reset_index()

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_dir / "clusters.csv", index=False)
        profiles.to_csv(out_dir / "cluster_profiles.csv", index=False)
        log.info("Saved clusters.csv and cluster_profiles.csv to %s", out_dir)

    log.info("Clustering k=%d — silhouette=%.4f, sizes=%s",
             k, sil, profiles["size"].tolist())
    return labels, float(round(sil, 4)), profiles


# columns to binarize for association rules
_ASSOC_COLS = [
    "metformin", "insulin", "change", "diabetesMed",
    "readmitted", "A1Cresult", "max_glu_serum",
    "age", "gender",
]


def assoc_rules_mining(
    df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.3,
    out_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Association rule mining on binarized categorical features.

    Uses mlxtend apriori + association_rules on one-hot style items.
    """
    from mlxtend.frequent_patterns import apriori, association_rules

    cols = [c for c in _ASSOC_COLS if c in df.columns]
    sub = df[cols].copy()

    # build transaction-style boolean DataFrame: col=value items
    frames = []
    for col in cols:
        dummies = pd.get_dummies(sub[col], prefix=col, prefix_sep="=")
        frames.append(dummies)
    basket = pd.concat(frames, axis=1).astype(bool)

    log.info("Basket shape: %s  (items=%d)", basket.shape, basket.shape[1])

    freq = apriori(basket, min_support=min_support, use_colnames=True)
    if freq.empty:
        log.warning("No frequent itemsets found at min_support=%.3f", min_support)
        return pd.DataFrame()

    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    # convert frozensets to strings for serialisation
    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))

    # round numeric columns
    for col in ["support", "confidence", "lift", "leverage", "conviction"]:
        if col in rules.columns:
            rules[col] = rules[col].round(4)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rules.to_csv(out_dir / "assoc_rules.csv", index=False)
        log.info("Saved %d rules to %s/assoc_rules.csv", len(rules), out_dir)

    log.info("Association rules: %d rules (support>=%.3f, confidence>=%.3f)",
             len(rules), min_support, min_confidence)
    return rules
