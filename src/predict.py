"""Prédiction YOLO sur une image."""
from pathlib import Path
from ultralytics import YOLO
from config import WEIGHTS_PATH, CONFIDENCE


def load_model(weights_path: Path = WEIGHTS_PATH):
    if not weights_path.exists():
        raise FileNotFoundError(f"Poids du modèle introuvables : {weights_path}. Lancez src/train.py d'abord.")
    return YOLO(str(weights_path))


def predict_image(image, confidence: float = CONFIDENCE, model=None):
    model = model or load_model()
    return model.predict(source=image, conf=confidence, verbose=False)[0]
