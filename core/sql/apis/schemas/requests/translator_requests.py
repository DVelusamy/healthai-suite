from pydantic import BaseModel, Field


class TranslateRequest(BaseModel):
    text: str = Field(..., description="Text to translate")
    source_lang: str = Field(..., description="Source language code (en, es, fr, hi)")
    target_lang: str = Field(..., description="Target language code (en, es, fr, hi)")
