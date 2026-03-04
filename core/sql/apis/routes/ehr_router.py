from fastapi import APIRouter

from core.sql.apis.schemas.requests.ehr_requests import (
    EhrPreprocessRequest,
    EhrTrainReadmitRequest,
    EhrTrainReadmitNnRequest,
    EhrTrainReadmitXgbRequest,
    EhrTrainLosRequest,
    EhrTrainLstmRequest,
    EhrPredictLstmRequest,
    EhrMetricsRequest,
    EhrClusterRequest,
    EhrAssocRulesRequest,
)
from core.sql.apis.schemas.responses.common_responses import (
    MetricsResponse,
    PredictResponse,
    PreprocessResponse,
    TrainResponse,
)
from core.sql.apis.schemas.responses.ehr_responses import (
    AssocRulesResponse,
    ClusterResponse,
)
from core.sql.controllers import ehr_controller, lstm_controller

router = APIRouter(prefix="/ehr", tags=["EHR"])


@router.post("/diabetes/preprocess", response_model=PreprocessResponse)
def preprocess(req: EhrPreprocessRequest):
    return ehr_controller.preprocess(req)


@router.post("/train/readmit", response_model=TrainResponse)
def train_readmit(req: EhrTrainReadmitRequest):
    return ehr_controller.train_readmit(req)


@router.post("/train/readmit-nn", response_model=TrainResponse)
def train_readmit_nn(req: EhrTrainReadmitNnRequest):
    return ehr_controller.train_readmit_nn(req)


@router.post("/train/readmit-xgboost", response_model=TrainResponse)
def train_readmit_xgb(req: EhrTrainReadmitXgbRequest):
    return ehr_controller.train_readmit_xgboost(req)


@router.post("/train/los", response_model=TrainResponse)
def train_los(req: EhrTrainLosRequest):
    return ehr_controller.train_los(req)


@router.post("/metrics", response_model=MetricsResponse)
def metrics(req: EhrMetricsRequest):
    return ehr_controller.metrics(req)


@router.post("/cluster", response_model=ClusterResponse)
def cluster(req: EhrClusterRequest):
    return ehr_controller.cluster(req)


@router.post("/assoc-rules", response_model=AssocRulesResponse)
def assoc_rules(req: EhrAssocRulesRequest):
    return ehr_controller.assoc_rules(req)


@router.post("/train-lstm", response_model=TrainResponse)
def train_lstm(req: EhrTrainLstmRequest):
    return lstm_controller.train_lstm(req)


@router.post("/predict-lstm", response_model=PredictResponse)
def predict_lstm(req: EhrPredictLstmRequest):
    return lstm_controller.predict_lstm(req)
