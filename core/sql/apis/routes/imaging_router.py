from fastapi import APIRouter

from core.sql.apis.schemas.requests.imaging_requests import (
    ImagingPreprocessRequest,
    ImagingTrainRequest,
    ImagingMetricsRequest,
    ImagingPredictRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.controllers import imaging_controller

router = APIRouter(prefix="/imaging", tags=["Imaging"])


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess(req: ImagingPreprocessRequest):
    return imaging_controller.preprocess(req)


@router.post("/train", response_model=TrainResponse)
def train(req: ImagingTrainRequest):
    return imaging_controller.train(req)


@router.post("/metrics", response_model=MetricsResponse)
def metrics(req: ImagingMetricsRequest):
    return imaging_controller.metrics(req)


@router.post("/predict", response_model=PredictResponse)
def predict(req: ImagingPredictRequest):
    return imaging_controller.predict(req)
