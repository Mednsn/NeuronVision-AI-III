"""API FastAPI : charge le modèle une seule fois et expose /health et /predict."""
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
from config import WEIGHTS_PATH, CONFIDENCE

app = FastAPI(title="NeuroVision AI API", description="API expérimentale de détection sur IRM", version="1.0")
model = None

@app.on_event("startup")
def load_model_at_startup():
    global model
    if WEIGHTS_PATH.exists(): model = YOLO(str(WEIGHTS_PATH))

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...), confidence: float = CONFIDENCE):
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle indisponible. Entraînez le modèle et placez best.pt dans models/.")
    if not file.filename or Path(file.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
        raise HTTPException(status_code=400, detail="Format accepté : jpg, jpeg, png ou bmp.")
    if not 0 <= confidence <= 1: raise HTTPException(status_code=422, detail="confidence doit être entre 0 et 1.")
    try:
        raw = await file.read()
        image = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Le fichier ne contient pas une image lisible.")
    result = model.predict(image, conf=confidence, verbose=False)[0]
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        detections.append({"class_id": class_id, "class_name": model.names[class_id],
                           "confidence": round(float(box.conf.item()), 4),
                           "bbox_xyxy": [round(float(x), 2) for x in box.xyxy[0].tolist()]})
    return {"filename": file.filename, "detections_count": len(detections),
            "message": "Détection terminée" if detections else "Aucune tumeur détectée", "detections": detections}
