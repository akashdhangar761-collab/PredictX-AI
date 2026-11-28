from typing import Any, Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    rows: int
    columns: list[str]
    dtypes: dict[str, str]
    preview: list[dict[str, Any]]


class TrainRequest(BaseModel):
    file_id: str = Field(..., description="ID returned by the upload endpoint")
    target_column: str = Field(..., description="Column the model should predict")
    task_type: Optional[str] = Field(
        default=None,
        description="'classification' or 'regression'. Auto-detected if omitted.",
    )
    model_name: str = Field(
        default="random_forest",
        description="random_forest, linear, or gradient_boosting",
    )


class TrainResponse(BaseModel):
    model_id: str
    task_type: str
    model_name: str
    target_column: str
    features: list[str]
    metrics: dict[str, float]
    feature_importance: dict[str, float]


class PredictRequest(BaseModel):
    model_id: str = Field(..., description="ID returned by the train endpoint")
    inputs: dict[str, Any] = Field(
        ..., description="Feature name -> value for a single prediction"
    )


class PredictResponse(BaseModel):
    model_id: str
    prediction: Any
    probabilities: Optional[dict[str, float]] = None


class ModelInfo(BaseModel):
    model_id: str
    task_type: str
    model_name: str
    target_column: str
    features: list[str]
    metrics: dict[str, float]


class ErrorResponse(BaseModel):
    detail: str