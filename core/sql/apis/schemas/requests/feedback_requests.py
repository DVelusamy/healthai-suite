from pydantic import BaseModel, Field


class FeedbackPreprocessRequest(BaseModel):
    dataset_name: str = Field(default="hcahps_feedback", description="Registered dataset name")
    survey_file: str = Field(default="HCAHPS-Hospital.csv", description="Survey CSV filename")


class FeedbackSummaryRequest(BaseModel):
    dataset_name: str = Field(default="hcahps_feedback", description="Registered dataset name")
    top_n: int = Field(default=10, ge=1, description="Number of top results to return")


class FeedbackTrainSentimentRequest(BaseModel):
    run_pretrained: bool = Field(
        default=True,
        description="Also evaluate a pretrained HuggingFace sentiment model",
    )
    pretrained_sample_n: int = Field(
        default=500, ge=50,
        description="Number of samples for pretrained evaluation (controls speed)",
    )
    max_features: int = Field(default=3000, ge=100, description="TF-IDF max features")


class FeedbackPredictSentimentRequest(BaseModel):
    text: str = Field(..., description="Hospital feedback text to classify")
