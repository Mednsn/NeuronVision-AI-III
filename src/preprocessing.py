"""Contrôles simples des annotations YOLO et préparation des répertoires."""
from pathlib import Path
import cv2
from .utils import IMAGE_EXTENSIONS


def validate_yolo_label(label_path: Path, number_of_classes: int) -> tuple[bool, str]:
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:  # annotation vide : image sans objet annoté, à confirmer avec la source
        return True, ""
    for line_no, line in enumerate(text.splitlines(), 1):
        values = line.split()
        if len(values) != 5:
            return False, f"ligne {line_no}: 5 valeurs attendues"
        try:
            class_id = int(values[0])
            xc, yc, width, height = map(float, values[1:])
        except ValueError:
            return False, f"ligne {line_no}: valeurs non numériques"
        if not 0 <= class_id < number_of_classes:
            return False, f"ligne {line_no}: class_id hors limites"
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < width <= 1 and 0 < height <= 1):
            return False, f"ligne {line_no}: coordonnées YOLO invalides"
    return True, ""


def inspect_image(image_path: Path) -> bool:
    return image_path.suffix.lower() in IMAGE_EXTENSIONS and cv2.imread(str(image_path)) is not None
