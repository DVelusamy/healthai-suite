from fastapi import APIRouter

from core.sql.apis.schemas.requests.feedback_requests import (
    FeedbackPreprocessRequest,
    FeedbackSummaryRequest,
    FeedbackTrainSentimentRequest,
    FeedbackPredictSentimentRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.apis.schemas.responses.feedback_responses import FeedbackSummaryResponse
from core.sql.controllers import feedback_controller

router = APIRouter(prefix="/feedback", tags=["Feedback"])


@router.post("/preprocess", response_model=PreprocessResponse)
def preprocess(req: FeedbackPreprocessRequest):
    return feedback_controller.preprocess(req)


@router.post("/summary", response_model=FeedbackSummaryResponse)
def summary(req: FeedbackSummaryRequest):
    return feedback_controller.summary(req)


@router.post("/train-sentiment", response_model=TrainResponse)
def train_sentiment(req: FeedbackTrainSentimentRequest):
    return feedback_controller.train_sentiment(req)


@router.post("/predict-sentiment", response_model=PredictResponse)
def predict_sentiment(req: FeedbackPredictSentimentRequest):
    return feedback_controller.predict_sentiment_ctrl(req)
