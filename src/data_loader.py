"""Lecture et statistiques simples du dataset YOLO préparé."""
from pathlib import Path
from .utils import project_root, IMAGE_EXTENSIONS


def get_dataset_summary(root: Path | None = None) -> dict:
    root = root or project_root() / "data"
    summary = {}
    for split in ("train", "valid", "test"):
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        images = [p for p in images_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS] if images_dir.exists() else []
        labels = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        summary[split] = {"images": len(images), "labels": len(labels), "missing_labels": sum(not (labels_dir / f"{p.stem}.txt").exists() for p in images)}
    return summary
