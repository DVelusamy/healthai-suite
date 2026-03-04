from pathlib import Path

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.imaging_requests import (
    ImagingPreprocessRequest,
    ImagingTrainRequest,
    ImagingMetricsRequest,
    ImagingPredictRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.crud import datasets_crud
from core.sql.database.context_manager import get_db
from core.sql.utils.imaging_service import build_master, split_master

log = get_logger(__name__)

NOT_IMPL = "not implemented"

PROCESSED_DIR = PROJECT_ROOT / "core" / "data" / "processed" / "imaging"
MASTER_CSV = PROCESSED_DIR / "nih_master.csv"
SPLIT_CSV = PROCESSED_DIR / "nih_master_split.csv"


def preprocess(req: ImagingPreprocessRequest) -> PreprocessResponse:
    raw_dir = Path(req.image_dir)
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir

    # 1. build master (join images ↔ labels)
    row_count = build_master(raw_dir, MASTER_CSV)

    # 2. add split column
    split_counts = split_master(MASTER_CSV, SPLIT_CSV)

    # 3. log processed dataset to DB
    dataset_name = "nih_chest_xray_processed"
    with get_db() as db:
        existing = datasets_crud.get_dataset_by_name(db, dataset_name)
        if existing is None:
            datasets_crud.create_dataset(
                db,
                name=dataset_name,
                description=(
                    f"NIH Chest X-ray preprocessed master "
                    f"({row_count} rows, splits: {split_counts})"
                ),
                data_type="imaging",
                file_path=str(SPLIT_CSV.relative_to(PROJECT_ROOT)),
            )

    import pandas as pd
    col_count = len(pd.read_csv(SPLIT_CSV, nrows=0).columns)

    log.info("Imaging preprocess complete: %d rows, %d cols", row_count, col_count)
    return PreprocessResponse(
        status="success",
        message=f"Master built & split. Splits: {split_counts}",
        rows=row_count,
        columns=col_count,
    )


def train(req: ImagingTrainRequest) -> TrainResponse:
    return TrainResponse(status=NOT_IMPL)


def metrics(req: ImagingMetricsRequest) -> MetricsResponse:
    return MetricsResponse(status=NOT_IMPL, run_id=req.run_id)


def predict(req: ImagingPredictRequest) -> PredictResponse:
    return PredictResponse(status=NOT_IMPL)
