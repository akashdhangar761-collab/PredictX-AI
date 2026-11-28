from fastapi import APIRouter

from app.schemas import ModelInfo, TrainRequest, TrainResponse
from app.services.model_service import get_model_info, list_models, train_model

router = APIRouter(prefix="/api", tags=["Train"])


@router.post("/train", response_model=TrainResponse)
def train(request: TrainRequest):
    """Train a model on an uploaded CSV and return metrics and a model_id."""
    return train_model(
        file_id=request.file_id,
        target_column=request.target_column,
        task_type=request.task_type,
        model_name=request.model_name,
    )


@router.get("/models", response_model=list[ModelInfo])
def models():
    """List all saved models."""
    return list_models()


@router.get("/models/{model_id}", response_model=ModelInfo)
def model_details(model_id: str):
    """Get details and metrics for one saved model."""
    return get_model_info(model_id)