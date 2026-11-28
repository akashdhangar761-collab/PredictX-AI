from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import UploadResponse
from app.services.data_service import save_upload

router = APIRouter(prefix="/api", tags=["Upload"])


@router.post("/upload", response_model=UploadResponse)
async def upload_csv(file: UploadFile = File(...)):
    """Upload a CSV file and get back a file_id plus a data summary."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    return save_upload(file.filename, content)