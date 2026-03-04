from pydantic import BaseModel, Field


class StatusResponse(BaseModel):
    status: str = Field(..., description="Operation status")
    message: str = Field(default="", description="Human-readable detail")


class PreprocessResponse(BaseModel):
    status: str
    message: str = ""
    rows: int = Field(default=0, description="Number of rows after preprocessing")
    columns: int = Field(default=0, description="Number of columns after preprocessing")


class TrainResponse(BaseModel):
    status: str
    message: str = ""
    run_id: int = Field(default=0, description="Created model-run ID")
    train_score: float | None = None
    test_score: float | None = None


class MetricsResponse(BaseModel):
    status: str
    run_id: int
    metrics: dict[str, float] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    status: str
    prediction: str | None = None
    confidence: float | None = None
    details: dict | None = None
