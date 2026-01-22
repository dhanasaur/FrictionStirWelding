from pydantic import BaseModel
from typing import Optional

class PredictionResponse(BaseModel):
    predicted_uts_mpa: float
    unit: str = "MPa"
    filename: Optional[str] = None
