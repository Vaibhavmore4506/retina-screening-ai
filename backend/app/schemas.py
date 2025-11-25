# backend/app/schemas.py
from pydantic import BaseModel
from typing import Dict

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
