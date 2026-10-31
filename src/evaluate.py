"""Evaluation finale sur le split test et sauvegarde des métriques."""
import json
import torch
import pandas as pd
from ultralytics import YOLO
from config import DATA_YAML, WEIGHTS_PATH, REPORTS_DIR, IMAGE_SIZE


def main():
    if not WEIGHTS_PATH.exists(): raise FileNotFoundError("models/best.pt absent. Entraînez le modèle d'abord.")
    if not DATA_YAML.exists(): raise FileNotFoundError("data/data.yaml absent. Préparez le dataset d'abord.")
    model = YOLO(str(WEIGHTS_PATH))
    device = 0 if torch.cuda.is_available() else "cpu"
    metrics = model.val(data=str(DATA_YAML), split="test", imgsz=IMAGE_SIZE, device=device, plots=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {key: float(value) for key, value in metrics.results_dict.items()}
    pd.DataFrame([{"metric": k, "value": v} for k, v in results.items()]).to_csv(REPORTS_DIR / "test_metrics.csv", index=False)
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__": main()
