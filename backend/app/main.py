# backend/app/main.py
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model_utils import RetinalPredictor
from schemas import PredictionResponse

app = FastAPI(title="Retinal Disease Classifier API")

# Allow all origins during development. In production, set to exact frontend origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(__file__)
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")

# Replace with your labels and correct ordering used in training
CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "AMD",
    "Other"
]

MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)

# Try to load model at startup
predictor = None
try:
    predictor = RetinalPredictor(MODEL_PATH, class_names=CLASS_NAMES)
    print(f"Loaded model from {MODEL_PATH}")
except Exception as e:
    predictor = None
    print(f"Warning: model failed to load at startup: {e}")

@app.get("/")
async def root():
    return {"status": "ok", "message": "Retinal classifier API is running"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded on server")
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")
    contents = await file.read()
    try:
        label, confidence, probs = predictor.predict(contents)
        return PredictionResponse(label=label, confidence=confidence, probabilities=probs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
