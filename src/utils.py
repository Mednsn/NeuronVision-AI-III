"""Fonctions utilitaires partagées par le projet."""
from pathlib import Path
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_data_config(path: Path | None = None) -> dict:
    path = path or (project_root() / "data" / "data.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Fichier dataset introuvable : {path}. Lancez le notebook 02.")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_iou(box_a, box_b) -> float:
    """IoU entre deux boîtes au format (x1, y1, x2, y2)."""
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, box_a[2]-box_a[0]) * max(0, box_a[3]-box_a[1])
    area_b = max(0, box_b[2]-box_b[0]) * max(0, box_b[3]-box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0
