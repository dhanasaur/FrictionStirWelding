from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from app.schemas.prediction import PredictionResponse
from app.services.inference import MLService, ml_service
from typing import Literal

router = APIRouter()

@router.get("/health")
async def health_check():
    return {"status": "ok"}

@router.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_uts(
    file: UploadFile = File(...),
    service: MLService = Depends(lambda: ml_service)
):
    # 1. Validate File Type
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG and PNG are allowed.")
    
    # 2. Validate File Size (approximate content-length check if available, or read chunk)
    # FastAPI UploadFile relies on SpooledTemporaryFile. We can check file.size if available or read.
    # A strict size check might require reading the stream or checking headers.
    # For a robust solution, we read and check length.
    MAX_SIZE = 5 * 1024 * 1024 # 5MB
    
    # Read file content
    contents = await file.read()
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Max size is 5MB.")
    
    # Reset file cursor for the ML service (if it reads it, but we can pass BytesIO)
    # The ML service takes 'image_file', which can be a file-like object.
    # Since we read it into 'contents' (bytes), we can wrap it.
    import io
    image_stream = io.BytesIO(contents)
    
    try:
        prediction = service.predict(image_stream)
        return PredictionResponse(
            predicted_uts_mpa=prediction,
            unit="MPa",
            filename=file.filename
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
