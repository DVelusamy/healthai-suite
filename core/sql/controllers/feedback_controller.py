from pathlib import Path

import pandas as pd

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.feedback_requests import (
    FeedbackPreprocessRequest,
    FeedbackSummaryRequest,
    FeedbackTrainSentimentRequest,
    FeedbackPredictSentimentRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.apis.schemas.responses.feedback_responses import FeedbackSummaryResponse
from core.sql.crud import datasets_crud, model_runs_crud, metrics_crud
from core.sql.database.context_manager import get_db
from core.sql.utils.feedback_service import preprocess_and_save

log = get_logger(__name__)

RAW_FEEDBACK_DIR = PROJECT_ROOT / "core" / "data" / "raw" / "feedback" / "hcahps"
PROCESSED_DIR = PROJECT_ROOT / "core" / "data" / "processed" / "feedback"
CLEAN_CSV = PROCESSED_DIR / "hcahps_clean.csv"
STATE_CSV = PROCESSED_DIR / "hcahps_state_means.csv"
SENTIMENT_ARTIFACTS = PROJECT_ROOT / "core" / "sql" / "ml_artifacts" / "feedback" / "sentiment"


def preprocess(req: FeedbackPreprocessRequest) -> PreprocessResponse:
    df_clean, df_state = preprocess_and_save(RAW_FEEDBACK_DIR, PROCESSED_DIR)

    dataset_name = "hcahps_processed"
    with get_db() as db:
        if datasets_crud.get_dataset_by_name(db, dataset_name) is None:
            datasets_crud.create_dataset(
                db,
                name=dataset_name,
                description=(
                    f"HCAHPS tidied ({len(df_clean)} hospitals, "
                    f"{len(df_state)} states)"
                ),
                data_type="feedback",
                file_path=str(CLEAN_CSV.relative_to(PROJECT_ROOT)),
            )

    log.info("Feedback preprocess complete: %d hospitals, %d states",
             len(df_clean), len(df_state))
    return PreprocessResponse(
        status="success",
        message=f"Tidied {len(df_clean)} hospitals across {len(df_state)} states",
        rows=len(df_clean),
        columns=len(df_clean.columns),
    )


def summary(req: FeedbackSummaryRequest) -> FeedbackSummaryResponse:
    if not CLEAN_CSV.exists():
        return FeedbackSummaryResponse(
            status="error",
            message="Run /feedback/preprocess first",
        )

    df = pd.read_csv(CLEAN_CSV)
    top_n = req.top_n

    # top hospitals by hcahps_overall
    top_hospitals = (
        df.nlargest(top_n, "hcahps_overall")[
            ["facility_id", "facility_name", "state", "hcahps_overall"]
        ]
        .to_dict(orient="records")
    )

    # top states from state means file
    top_states: list[dict] = []
    if STATE_CSV.exists():
        st = pd.read_csv(STATE_CSV)
        top_states = (
            st.nlargest(top_n, "hcahps_overall")[
                ["state", "hospital_count", "hcahps_overall"]
            ]
            .to_dict(orient="records")
        )

    return FeedbackSummaryResponse(
        status="success",
        message=f"Top {top_n} hospitals and states by HCAHPS overall score",
        total_hospitals=len(df),
        summary=[
            {"section": "top_hospitals", "data": top_hospitals},
            {"section": "top_states", "data": top_states},
        ],
    )


def train_sentiment(req: FeedbackTrainSentimentRequest) -> TrainResponse:
    if not CLEAN_CSV.exists():
        return TrainResponse(status="error", message="Run /feedback/preprocess first")

    from core.sql.utils.sentiment_service import (
        train_traditional,
        evaluate_pretrained,
        save_artifacts,
    )

    import json as _json

    df = pd.read_csv(CLEAN_CSV)

    # Traditional model
    vec, clf, trad_metrics = train_traditional(
        df, max_features=req.max_features,
    )

    # Pretrained zero-shot (optional, slower)
    pretrained_metrics = None
    if req.run_pretrained:
        pretrained_metrics = evaluate_pretrained(
            df, sample_n=req.pretrained_sample_n,
        )

    save_artifacts(vec, clf, trad_metrics, pretrained_metrics, SENTIMENT_ARTIFACTS)

    # Log to DB
    hyperparams = _json.dumps({
        "max_features": req.max_features,
        "run_pretrained": req.run_pretrained,
    })

    with get_db() as db:
        dataset = datasets_crud.get_dataset_by_name(db, "hcahps_processed")
        dataset_id = dataset.id if dataset else 1

        run = model_runs_crud.create_model_run(
            db,
            run_name="hcahps_sentiment",
            model_type="tfidf_logreg_sentiment",
            dataset_id=dataset_id,
            hyperparameters=hyperparams,
        )

        model_runs_crud.update_model_run_status(
            db, run.id, status="completed",
            train_score=trad_metrics["test_accuracy"],
            test_score=trad_metrics["test_accuracy"],
        )

        flat = {k: v for k, v in trad_metrics.items() if isinstance(v, (int, float))}
        metrics_crud.bulk_create_metrics(db, run.id, flat, split="test")

        run_id = run.id

    msg = f"Traditional: acc={trad_metrics['test_accuracy']:.4f}"
    if pretrained_metrics:
        msg += f" | Pretrained: acc={pretrained_metrics['test_accuracy']:.4f}"

    log.info("Sentiment train complete — run_id=%d, %s", run_id, msg)

    return TrainResponse(
        status="success",
        message=msg,
        run_id=run_id,
        train_score=trad_metrics["test_accuracy"],
        test_score=trad_metrics["test_accuracy"],
    )


def predict_sentiment_ctrl(req: FeedbackPredictSentimentRequest) -> PredictResponse:
    from core.sql.utils.sentiment_service import load_artifacts, predict_sentiment

    if not (SENTIMENT_ARTIFACTS / "classifier.pkl").exists():
        return PredictResponse(
            status="error",
            prediction=None,
            details={"message": "Run /feedback/train-sentiment first"},
        )

    vec, clf = load_artifacts(SENTIMENT_ARTIFACTS)
    label, details = predict_sentiment(req.text, vec, clf)

    return PredictResponse(
        status="success",
        prediction=label,
        confidence=details.get(label, 0.0),
        details=details,
    )
