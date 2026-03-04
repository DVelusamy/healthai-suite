from fastapi import APIRouter

from core.sql.apis.schemas.requests.translator_requests import TranslateRequest
from core.sql.apis.schemas.responses.translator_responses import (
    TranslateResponse,
    SupportedPairsResponse,
)
from core.sql.controllers import translator_controller

router = APIRouter(prefix="/translator", tags=["Translator"])


@router.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    return translator_controller.translate(req)


@router.get("/supported-pairs", response_model=SupportedPairsResponse)
def supported_pairs():
    return translator_controller.supported_pairs()
