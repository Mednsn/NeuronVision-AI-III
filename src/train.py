"""Entraînement YOLOv8. Exécuter depuis la racine : python -m src.train"""
import shutil
import time
import torch
from ultralytics import YOLO
from config import DATA_YAML, WEIGHTS_PATH, RUNS_DIR, IMAGE_SIZE, EPOCHS, BATCH_SIZE, SEED


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError("data/data.yaml absent. Exécutez d'abord le notebook 02.")
    device = 0 if torch.cuda.is_available() else "cpu"
    print("GPU disponible :", torch.cuda.is_available())
    if torch.cuda.is_available(): print("GPU :", torch.cuda.get_device_name(0))
    model = YOLO("yolov8n.pt")
    start = time.time()
    model.train(data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMAGE_SIZE, batch=BATCH_SIZE,
                patience=10, device=device, project=str(RUNS_DIR), name="neurovision_yolov8n",
                seed=SEED, plots=True, degrees=3.0, translate=0.05, scale=0.10,
                fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.10, mosaic=0.0)
    best = RUNS_DIR / "neurovision_yolov8n" / "weights" / "best.pt"
    if best.exists():
        WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, WEIGHTS_PATH)
        print("Meilleur modèle copié vers :", WEIGHTS_PATH)
    print(f"Durée : {(time.time()-start)/60:.2f} minutes")

if __name__ == "__main__": main()
