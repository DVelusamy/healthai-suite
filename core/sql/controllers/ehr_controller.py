import json

import joblib
import pandas as pd

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.ehr_requests import (
    EhrPreprocessRequest,
    EhrTrainReadmitRequest,
    EhrTrainReadmitNnRequest,
    EhrTrainReadmitXgbRequest,
    EhrTrainLosRequest,
    EhrMetricsRequest,
    EhrClusterRequest,
    EhrAssocRulesRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.apis.schemas.responses.ehr_responses import (
    AssocRulesResponse,
    ClusterResponse,
)
from core.sql.crud import datasets_crud, model_runs_crud, metrics_crud
from core.sql.database.context_manager import get_db
from core.sql.utils.ehr_service import (
    preprocess_and_save,
    prep_for_cls,
    train_cls,
    train_reg,
    train_nn_cls,
    train_xgb_cls,
    cluster_patients,
    assoc_rules_mining,
)

log = get_logger(__name__)

NOT_IMPL = "not implemented"

RAW_DIABETES_DIR = PROJECT_ROOT / "core" / "data" / "raw" / "ehr" / "diabetes"
PROCESSED_DIR = PROJECT_ROOT / "core" / "data" / "processed" / "ehr"
SPLIT_CSV = PROCESSED_DIR / "diabetes_clean_split.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "ehr"


def preprocess(req: EhrPreprocessRequest) -> PreprocessResponse:
    df, split_counts = preprocess_and_save(RAW_DIABETES_DIR, SPLIT_CSV)

    dataset_name = "diabetes_readmission_processed"
    with get_db() as db:
        if datasets_crud.get_dataset_by_name(db, dataset_name) is None:
            datasets_crud.create_dataset(
                db,
                name=dataset_name,
                description=(
                    f"Diabetes cleaned & split ({len(df)} rows, "
                    f"readmit_bin + los targets, splits: {split_counts})"
                ),
                data_type="ehr",
                file_path=str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
            )

    log.info("EHR preprocess complete: %d rows, %d cols", len(df), len(df.columns))
    return PreprocessResponse(
        status="success",
        message=f"Cleaned & split. Splits: {split_counts}",
        rows=len(df),
        columns=len(df.columns),
    )


def train_readmit(req: EhrTrainReadmitRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    X_train, y_train, X_val, y_val, X_test, y_test = prep_for_cls(df, target="readmit_bin")

    pipe, eval_metrics = train_cls(X_train, y_train, X_val, y_val, X_test, y_test)

    # save artifacts
    out_dir = ARTIFACTS_DIR / "readmit_cls"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "readmit_cls.pkl")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # log to DB
    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "diabetes_readmission_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="diabetes_readmit_cls",
            model_type="logreg_pipeline",
            dataset_id=dataset_id,
            hyperparameters=json.dumps({
                "model_type": req.model_type,
                "n_estimators": req.n_estimators,
            }),
        )
        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=eval_metrics["train_accuracy"],
            test_score=eval_metrics["test_accuracy"],
        )
        metrics_crud.bulk_create_metrics(db, run.id, eval_metrics, split="test")
        run_id = run.id

    log.info("Readmit train done — run_id=%d, test_acc=%.4f", run_id, eval_metrics["test_accuracy"])
    return TrainResponse(
        status="success",
        message=f"Readmit classifier trained. test_acc={eval_metrics['test_accuracy']:.4f}",
        run_id=run_id,
        train_score=eval_metrics["train_accuracy"],
        test_score=eval_metrics["test_accuracy"],
    )


def train_readmit_nn(req: EhrTrainReadmitNnRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    X_train, y_train, X_val, y_val, X_test, y_test = prep_for_cls(df, target="readmit_bin")

    import torch
    model, preprocessor, eval_metrics = train_nn_cls(
        X_train, y_train, X_val, y_val, X_test, y_test,
        hidden_sizes=tuple(req.hidden_sizes),
        epochs=req.epochs,
        batch_size=req.batch_size,
        lr=req.learning_rate,
        dropout=req.dropout,
    )

    # save artifacts
    out_dir = ARTIFACTS_DIR / "readmit_nn"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "readmit_nn.pt")
    joblib.dump(preprocessor, out_dir / "preprocessor.pkl")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # log to DB
    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "diabetes_readmission_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="diabetes_readmit_nn",
            model_type="pytorch_feedforward",
            dataset_id=dataset_id,
            hyperparameters=json.dumps({
                "hidden_sizes": req.hidden_sizes,
                "epochs": req.epochs,
                "batch_size": req.batch_size,
                "learning_rate": req.learning_rate,
                "dropout": req.dropout,
            }),
        )
        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=eval_metrics["train_accuracy"],
            test_score=eval_metrics["test_accuracy"],
        )
        metrics_crud.bulk_create_metrics(db, run.id, eval_metrics, split="test")
        run_id = run.id

    log.info("NN readmit done — run_id=%d, test_acc=%.4f", run_id, eval_metrics["test_accuracy"])
    return TrainResponse(
        status="success",
        message=f"NN classifier trained. test_acc={eval_metrics['test_accuracy']:.4f}",
        run_id=run_id,
        train_score=eval_metrics["train_accuracy"],
        test_score=eval_metrics["test_accuracy"],
    )


def train_readmit_xgboost(req: EhrTrainReadmitXgbRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    X_train, y_train, X_val, y_val, X_test, y_test = prep_for_cls(df, target="readmit_bin")

    pipe, eval_metrics = train_xgb_cls(
        X_train, y_train, X_val, y_val, X_test, y_test,
        n_estimators=req.n_estimators,
        max_depth=req.max_depth,
        learning_rate_xgb=req.learning_rate,
    )

    # save artifacts
    out_dir = ARTIFACTS_DIR / "readmit_xgb"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "readmit_xgb.pkl")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # log to DB
    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "diabetes_readmission_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="diabetes_readmit_xgb",
            model_type="xgboost_pipeline",
            dataset_id=dataset_id,
            hyperparameters=json.dumps({
                "n_estimators": req.n_estimators,
                "max_depth": req.max_depth,
                "learning_rate": req.learning_rate,
            }),
        )
        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=eval_metrics["train_accuracy"],
            test_score=eval_metrics["test_accuracy"],
        )
        metrics_crud.bulk_create_metrics(db, run.id, eval_metrics, split="test")
        run_id = run.id

    log.info("XGBoost readmit done — run_id=%d, test_acc=%.4f", run_id, eval_metrics["test_accuracy"])
    return TrainResponse(
        status="success",
        message=f"XGBoost classifier trained. test_acc={eval_metrics['test_accuracy']:.4f}",
        run_id=run_id,
        train_score=eval_metrics["train_accuracy"],
        test_score=eval_metrics["test_accuracy"],
    )


def train_los(req: EhrTrainLosRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    X_train, y_train, X_val, y_val, X_test, y_test = prep_for_cls(df, target="los")

    pipe, eval_metrics = train_reg(X_train, y_train, X_val, y_val, X_test, y_test)

    # save artifacts
    out_dir = ARTIFACTS_DIR / "los_reg"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "los_reg.pkl")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # log to DB
    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "diabetes_readmission_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="diabetes_los_reg",
            model_type="rf_regressor_pipeline",
            dataset_id=dataset_id,
            hyperparameters=json.dumps({"model_type": req.model_type}),
        )
        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=eval_metrics["train_r2"],
            test_score=eval_metrics["test_r2"],
        )
        metrics_crud.bulk_create_metrics(db, run.id, eval_metrics, split="test")
        run_id = run.id

    log.info("LOS train done — run_id=%d, test_r2=%.4f", run_id, eval_metrics["test_r2"])
    return TrainResponse(
        status="success",
        message=f"LOS regressor trained. test_r2={eval_metrics['test_r2']:.4f}, test_mae={eval_metrics['test_mae']:.4f}",
        run_id=run_id,
        train_score=eval_metrics["train_r2"],
        test_score=eval_metrics["test_r2"],
    )


def metrics(req: EhrMetricsRequest) -> MetricsResponse:
    return MetricsResponse(status=NOT_IMPL, run_id=req.run_id)


def cluster(req: EhrClusterRequest) -> ClusterResponse:
    if not SPLIT_CSV.exists():
        return ClusterResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    out_dir = PROCESSED_DIR / "clustering"

    labels, sil, profiles = cluster_patients(df, k=req.n_clusters, out_dir=out_dir)

    cluster_sizes = {
        str(row["cluster"]): int(row["size"])
        for _, row in profiles.iterrows()
    }

    log.info("Cluster done — k=%d, silhouette=%.4f", req.n_clusters, sil)
    return ClusterResponse(
        status="success",
        message=f"K-Means clustering (k={req.n_clusters}), silhouette={sil:.4f}",
        n_clusters=req.n_clusters,
        silhouette=sil,
        cluster_sizes=cluster_sizes,
    )


def assoc_rules(req: EhrAssocRulesRequest) -> AssocRulesResponse:
    if not SPLIT_CSV.exists():
        return AssocRulesResponse(status="error", message="Run /ehr/diabetes/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    out_dir = PROCESSED_DIR / "assoc_rules"

    rules_df = assoc_rules_mining(
        df,
        min_support=req.min_support,
        min_confidence=req.min_confidence,
        out_dir=out_dir,
    )

    top_rules = rules_df.head(20).to_dict(orient="records") if not rules_df.empty else []

    log.info("Assoc rules done — %d rules found", len(rules_df))
    return AssocRulesResponse(
        status="success",
        message=f"Found {len(rules_df)} rules (support>={req.min_support}, confidence>={req.min_confidence})",
        rules_count=len(rules_df),
        rules=top_rules,
    )
