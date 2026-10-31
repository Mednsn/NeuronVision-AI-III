from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
EXTRACT_DIR = PROJECT_DIR / "extract"
MODELS_DIR = PROJECT_DIR / "models"
RUNS_DIR = PROJECT_DIR / "runs"
REPORTS_DIR = PROJECT_DIR / "reports"
WEIGHTS_PATH = MODELS_DIR / "best.pt"
DATA_YAML = DATA_DIR / "data.yaml"


CLASS_NAMES = ["tumor"]
IMAGE_SIZE = 640
EPOCHS = 50
BATCH_SIZE = 8
CONFIDENCE = 0.25
SEED = 42
