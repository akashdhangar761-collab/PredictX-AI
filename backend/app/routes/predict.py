from fastapi import APIRouter

from app.schemas import PredictRequest, PredictResponse
from app.services.model_service import predict

router = APIRouter(prefix="/api", tags=["Predict"])


@router.post("/predict", response_model=PredictResponse)
def make_prediction(request: PredictRequest):
    """Run a single prediction using a trained model."""
    return predict(model_id=request.model_id, inputs=request.inputs)