from pydantic import BaseModel, Field


class FeedbackSummaryResponse(BaseModel):
    status: str
    message: str = ""
    total_hospitals: int = 0
    summary: list[dict] = Field(default_factory=list)
