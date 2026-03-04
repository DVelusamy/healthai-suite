from fastapi import APIRouter

from core.sql.apis.schemas.requests.text_requests import (
    TextPreprocessRequest,
    TextTrainRequest,
    TextTrainBiobertRequest,
    TextMetricsRequest,
    TextPredictRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.controllers import text_controller

router = APIRouter(prefix="/text", tags=["Text / NLP"])


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess(req: TextPreprocessRequest):
    return text_controller.preprocess(req)


@router.post("/train", response_model=TrainResponse)
def train(req: TextTrainRequest):
    return text_controller.train(req)


@router.post("/train-biobert", response_model=TrainResponse)
def train_biobert(req: TextTrainBiobertRequest):
    return text_controller.train_biobert(req)


@router.post("/metrics", response_model=MetricsResponse)
def metrics(req: TextMetricsRequest):
    return text_controller.metrics(req)


@router.post("/predict", response_model=PredictResponse)
def predict(req: TextPredictRequest):
    return text_controller.predict(req)
