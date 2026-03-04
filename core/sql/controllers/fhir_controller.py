from pathlib import Path

from core.commons.config import PROJECT_ROOT
from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.fhir_requests import FhirExtractDemoRequest
from core.sql.apis.schemas.responses.fhir_responses import FhirExtractResponse
from core.sql.crud import datasets_crud
from core.sql.database.context_manager import get_db
from core.sql.utils.fhir_service import (
    extract_encounters,
    extract_observations,
    extract_patients,
)

log = get_logger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "core" / "data" / "processed" / "ehr" / "mimic_demo"


def extract_demo(req: FhirExtractDemoRequest) -> FhirExtractResponse:
    fhir_dir = Path(req.fhir_dir)
    if not fhir_dir.is_absolute():
        fhir_dir = PROJECT_ROOT / fhir_dir

    counts: dict[str, int] = {
        "patients": extract_patients(fhir_dir, PROCESSED_DIR),
        "encounters": extract_encounters(fhir_dir, PROCESSED_DIR),
        "observations": extract_observations(fhir_dir, PROCESSED_DIR),
    }

    dataset_name = "mimic_fhir_demo_extracted"
    with get_db() as db:
        if datasets_crud.get_dataset_by_name(db, dataset_name) is None:
            datasets_crud.create_dataset(
                db,
                name=dataset_name,
                description=(
                    f"MIMIC FHIR demo extraction — "
                    f"patients: {counts['patients']}, "
                    f"encounters: {counts['encounters']}, "
                    f"observations: {counts['observations']}"
                ),
                data_type="ehr",
                file_path=str(PROCESSED_DIR.relative_to(PROJECT_ROOT)),
            )

    total = sum(counts.values())
    log.info("FHIR extraction complete: %s (total %d)", counts, total)
    return FhirExtractResponse(
        status="success",
        message=f"Extracted {total} resources from MIMIC FHIR demo",
        resources_extracted=counts,
    )
