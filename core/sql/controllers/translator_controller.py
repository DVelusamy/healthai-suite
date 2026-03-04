from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.translator_requests import TranslateRequest
from core.sql.apis.schemas.responses.translator_responses import (
    TranslateResponse,
    SupportedPairsResponse,
)

log = get_logger(__name__)


def translate(req: TranslateRequest) -> TranslateResponse:
    from core.sql.utils.translator_service import translate as _translate

    try:
        result = _translate(req.text, req.source_lang, req.target_lang)
    except ValueError as e:
        return TranslateResponse(status="error", translated_text=str(e))

    log.info(
        "Translated %s→%s: '%s' -> '%s'",
        req.source_lang, req.target_lang,
        req.text[:50], result["translated_text"][:50],
    )
    return TranslateResponse(
        status="success",
        translated_text=result["translated_text"],
        source_lang=result["source_lang"],
        target_lang=result["target_lang"],
        source_name=result["source_name"],
        target_name=result["target_name"],
        model=result["model"],
        bleu_score=result.get("bleu_score"),
        reference=result.get("reference"),
    )


def supported_pairs() -> SupportedPairsResponse:
    from core.sql.utils.translator_service import list_supported_pairs

    return SupportedPairsResponse(
        status="success",
        pairs=list_supported_pairs(),
    )
