"""Seed / default values inserted on first run."""

from core.sql.database.context_manager import get_db
from core.sql.orm_models.dataset import Dataset
from core.commons.logger import get_logger

log = get_logger(__name__)

DEFAULT_DATASETS = [
    {
        "name": "diabetes_readmission",
        "description": "Diabetes 130-US hospitals (1999-2008) readmission dataset",
        "data_type": "ehr",
        "file_path": "core/data/raw/ehr/diabetes/diabetic_data.csv",
    },
    {
        "name": "mtsamples",
        "description": "Medical transcription samples",
        "data_type": "text",
        "file_path": "core/data/raw/text/mtsamples/mtsamples.csv",
    },
    {
        "name": "nih_chest_xray",
        "description": "NIH Chest X-ray metadata",
        "data_type": "imaging",
        "file_path": "core/data/raw/imaging/nih/Data_Entry_2017_v2020.csv",
    },
    {
        "name": "hcahps_feedback",
        "description": "HCAHPS hospital patient feedback survey",
        "data_type": "feedback",
        "file_path": "core/data/raw/feedback/hcahps/HCAHPS-Hospital.csv",
    },
]


def seed_defaults() -> None:
    """Insert default datasets if the table is empty."""
    with get_db() as db:
        if db.query(Dataset).count() > 0:
            log.info("Defaults already seeded — skipping.")
            return

        for item in DEFAULT_DATASETS:
            db.add(Dataset(**item))

        log.info("Seeded %d default dataset(s).", len(DEFAULT_DATASETS))
