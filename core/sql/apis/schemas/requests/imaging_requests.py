from pydantic import BaseModel, Field


class ImagingPreprocessRequest(BaseModel):
    image_dir: str = Field(..., description="Path to raw image directory")
    target_size: list[int] = Field(default=[224, 224], description="Resize target [H, W]")
    normalize: bool = Field(default=True, description="Apply pixel normalization")


class ImagingTrainRequest(BaseModel):
    dataset_name: str = Field(default="nih_chest_xray", description="Registered dataset name")
    model_arch: str = Field(default="densenet121", description="Model architecture")
    epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)


class ImagingMetricsRequest(BaseModel):
    run_id: int = Field(..., description="Model run ID to fetch metrics for")


class ImagingPredictRequest(BaseModel):
    run_id: int = Field(..., description="Model run ID to use for prediction")
    image_path: str = Field(..., description="Path to the input image")
