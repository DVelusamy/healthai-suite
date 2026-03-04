from pydantic import BaseModel, Field


class TextPreprocessRequest(BaseModel):
    dataset_name: str = Field(default="mtsamples", description="Registered dataset name")
    text_column: str = Field(default="transcription", description="Column containing text")
    label_column: str = Field(default="medical_specialty", description="Target label column")
    max_features: int = Field(default=5000, ge=100)


class TextTrainRequest(BaseModel):
    dataset_name: str = Field(default="mtsamples", description="Registered dataset name")
    model_type: str = Field(default="tfidf_lr", description="Model type (tfidf_lr, tfidf_svm, bow_nb)")
    test_size: float = Field(default=0.2, gt=0, lt=1)
    max_features: int = Field(default=5000, ge=100, description="TF-IDF max features")


class TextTrainBiobertRequest(BaseModel):
    dataset_name: str = Field(default="mtsamples", description="Registered dataset name")
    model_name: str = Field(
        default="dmis-lab/biobert-base-cased-v1.2",
        description="HuggingFace model (dmis-lab/biobert-base-cased-v1.2 or emilyalsentzer/Bio_ClinicalBERT)",
    )
    head_type: str = Field(default="logreg", description="Classifier head: logreg or svm")
    max_length: int = Field(default=512, ge=64, le=512, description="Max token length")


class TextMetricsRequest(BaseModel):
    run_id: int = Field(..., description="Model run ID to fetch metrics for")


class TextPredictRequest(BaseModel):
    run_id: int = Field(..., description="Model run ID to use for prediction")
    text: str = Field(..., description="Clinical text to classify")
