from fastapi import APIRouter

from core.sql.apis.schemas.requests.fhir_requests import FhirExtractDemoRequest
from core.sql.apis.schemas.responses.fhir_responses import FhirExtractResponse
from core.sql.controllers import fhir_controller

router = APIRouter(prefix="/ehr/fhir", tags=["FHIR"])


@router.post("/extract-demo", response_model=FhirExtractResponse)
def extract_demo(req: FhirExtractDemoRequest):
    return fhir_controller.extract_demo(req)
