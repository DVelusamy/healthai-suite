import json
import joblib
import pandas as pd

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.text_requests import (
    TextPreprocessRequest,
    TextTrainRequest,
    TextTrainBiobertRequest,
    TextMetricsRequest,
    TextPredictRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.crud import datasets_crud, model_runs_crud, metrics_crud
from core.sql.database.context_manager import get_db
from core.sql.utils.text_service import (
    preprocess_and_save,
    build_tfidf_and_model,
    eval_text_model,
)

log = get_logger(__name__)

NOT_IMPL = "not implemented"

RAW_TEXT_DIR = PROJECT_ROOT / "core" / "data" / "raw" / "text" / "mtsamples"
PROCESSED_DIR = PROJECT_ROOT / "core" / "data" / "processed" / "text"
SPLIT_CSV = PROCESSED_DIR / "mtsamples_split.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "text" / "mtsamples_cls"
BIOBERT_ARTIFACTS_DIR = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "text" / "biobert_cls"


def preprocess(req: TextPreprocessRequest) -> PreprocessResponse:
    df, split_counts = preprocess_and_save(RAW_TEXT_DIR, SPLIT_CSV)

    dataset_name = "mtsamples_processed"
    with get_db() as db:
        if datasets_crud.get_dataset_by_name(db, dataset_name) is None:
            datasets_crud.create_dataset(
                db,
                name=dataset_name,
                description=(
                    f"MT Samples preprocessed ({len(df)} rows, splits: {split_counts})"
                ),
                data_type="text",
                file_path=str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
            )

    log.info("Text preprocess complete: %d rows, %d cols", len(df), len(df.columns))
    return PreprocessResponse(
        status="success",
        message=f"Preprocessed & split. Splits: {split_counts}",
        rows=len(df),
        columns=len(df.columns),
    )


def train(req: TextTrainRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /text/preprocess first")

    df = pd.read_csv(SPLIT_CSV)
    df_train = df[df["split"] == "train"]
    df_val = df[df["split"] == "val"]
    df_test = df[df["split"] == "test"]

    # train
    vec, clf = build_tfidf_and_model(df_train, max_features=req.max_features)

    # evaluate
    eval_metrics = eval_text_model(vec, clf, df_val, df_test)

    # save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, ARTIFACTS_DIR / "vectorizer.pkl")
    joblib.dump(clf, ARTIFACTS_DIR / "model.pkl")
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    # log to DB
    hyperparams = json.dumps({
        "max_features": req.max_features,
        "model_type": req.model_type,
        "test_size": req.test_size,
    })

    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "mtsamples_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="mtsamples_specialty_cls",
            model_type="tfidf_logreg",
            dataset_id=dataset_id,
            hyperparameters=hyperparams,
        )

        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=clf.score(vec.transform(df_train["text"]), df_train["label"]),
            test_score=eval_metrics["test_accuracy"],
        )

        flat_metrics = {
            k: v for k, v in eval_metrics.items() if isinstance(v, float)
        }
        metrics_crud.bulk_create_metrics(db, run.id, flat_metrics, split="test")

        run_id = run.id

    log.info("Text train complete — run_id=%d, test_acc=%.4f",
             run_id, eval_metrics["test_accuracy"])

    return TrainResponse(
        status="success",
        message=f"Trained TF-IDF + LogReg. test_acc={eval_metrics['test_accuracy']:.4f}",
        run_id=run_id,
        train_score=clf.score(vec.transform(df_train["text"]), df_train["label"]),
        test_score=eval_metrics["test_accuracy"],
    )


def train_biobert(req: TextTrainBiobertRequest) -> TrainResponse:
    if not SPLIT_CSV.exists():
        return TrainResponse(status="error", message="Run /text/preprocess first")

    from core.sql.utils.biobert_service import (
        train_biobert_classifier,
        save_biobert_artifacts,
    )

    df = pd.read_csv(SPLIT_CSV)
    df_train = df[df["split"] == "train"]
    df_val = df[df["split"] == "val"]
    df_test = df[df["split"] == "test"]

    clf, le, eval_metrics = train_biobert_classifier(
        df_train, df_val, df_test,
        model_name=req.model_name,
        head_type=req.head_type,
        max_length=req.max_length,
    )

    save_biobert_artifacts(clf, le, eval_metrics, BIOBERT_ARTIFACTS_DIR)

    # log to DB
    hyperparams = json.dumps({
        "model_name": req.model_name,
        "head_type": req.head_type,
        "max_length": req.max_length,
    })

    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "mtsamples_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="mtsamples_biobert_cls",
            model_type=f"biobert_{req.head_type}",
            dataset_id=dataset_id,
            hyperparameters=hyperparams,
        )

        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=eval_metrics.get("val_accuracy"),
            test_score=eval_metrics["test_accuracy"],
        )

        flat_metrics = {
            k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))
        }
        metrics_crud.bulk_create_metrics(db, run.id, flat_metrics, split="test")

        run_id = run.id

    log.info("BioBERT train complete — run_id=%d, test_acc=%.4f",
             run_id, eval_metrics["test_accuracy"])

    return TrainResponse(
        status="success",
        message=(
            f"BioBERT ({req.model_name}) + {req.head_type}. "
            f"test_acc={eval_metrics['test_accuracy']:.4f}, "
            f"test_macro_f1={eval_metrics['test_macro_f1']:.4f}"
        ),
        run_id=run_id,
        train_score=eval_metrics.get("val_accuracy"),
        test_score=eval_metrics["test_accuracy"],
    )


def metrics(req: TextMetricsRequest) -> MetricsResponse:
    return MetricsResponse(status=NOT_IMPL, run_id=req.run_id)


def predict(req: TextPredictRequest) -> PredictResponse:
    return PredictResponse(status=NOT_IMPL)
