from pydantic import BaseModel, Field


class TranslateResponse(BaseModel):
    status: str
    translated_text: str = ""
    source_lang: str = ""
    target_lang: str = ""
    source_name: str = ""
    target_name: str = ""
    model: str = ""
    bleu_score: float | None = None
    reference: str | None = None


class SupportedPairsResponse(BaseModel):
    status: str
    pairs: list[dict] = Field(default_factory=list)
