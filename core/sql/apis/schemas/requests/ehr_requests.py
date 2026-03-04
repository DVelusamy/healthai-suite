from pydantic import BaseModel, Field


class EhrPreprocessRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    drop_columns: list[str] = Field(default_factory=list, description="Columns to drop")
    handle_missing: str = Field(default="median", description="Missing-value strategy (median, mean, drop)")


class EhrTrainReadmitRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    model_type: str = Field(default="random_forest", description="Classifier type")
    test_size: float = Field(default=0.2, gt=0, lt=1)
    n_estimators: int = Field(default=100, ge=1)


class EhrTrainLosRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    model_type: str = Field(default="gradient_boosting", description="Regressor type")
    test_size: float = Field(default=0.2, gt=0, lt=1)


class EhrTrainReadmitNnRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    hidden_sizes: list[int] = Field(default=[128, 64], description="Hidden layer sizes")
    epochs: int = Field(default=30, ge=1, le=200, description="Training epochs")
    batch_size: int = Field(default=256, ge=32, description="Batch size")
    learning_rate: float = Field(default=1e-3, gt=0, description="Learning rate")
    dropout: float = Field(default=0.3, ge=0, lt=1, description="Dropout rate")


class EhrTrainReadmitXgbRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    n_estimators: int = Field(default=200, ge=10, description="Number of boosting rounds")
    max_depth: int = Field(default=6, ge=1, le=15, description="Max tree depth")
    learning_rate: float = Field(default=0.1, gt=0, description="XGBoost learning rate")


class EhrTrainLstmRequest(BaseModel):
    seq_len: int = Field(default=8, ge=3, le=32, description="Lookback window length")
    hidden_size: int = Field(default=64, ge=16, le=256, description="LSTM hidden size")
    num_layers: int = Field(default=1, ge=1, le=3, description="Number of LSTM layers")
    epochs: int = Field(default=30, ge=1, le=200, description="Training epochs")
    batch_size: int = Field(default=64, ge=8, description="Batch size")
    learning_rate: float = Field(default=1e-3, gt=0, description="Learning rate")
    min_series_len: int = Field(default=10, ge=5, description="Min observations per series")


class EhrPredictLstmRequest(BaseModel):
    patient_id: str = Field(..., description="Patient ID to predict for")
    display: str = Field(default="Foley", description="Vital sign / observation type")
    n_steps: int = Field(default=5, ge=1, le=50, description="Number of future steps to predict")


class EhrMetricsRequest(BaseModel):
    run_id: int = Field(..., description="Model run ID to fetch metrics for")


class EhrClusterRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    n_clusters: int = Field(default=4, ge=2)
    algorithm: str = Field(default="kmeans", description="Clustering algorithm (kmeans, dbscan)")


class EhrAssocRulesRequest(BaseModel):
    dataset_name: str = Field(default="diabetes_readmission", description="Registered dataset name")
    min_support: float = Field(default=0.1, gt=0, le=1)
    min_confidence: float = Field(default=0.5, gt=0, le=1)
