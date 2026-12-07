from pathlib import Path

import config as _cfg

_DEFAULT_DATASET_BASE = Path(__file__).parent / "dataset"

# config.DATASET_DIR comes from the PANORAMIC_DATASET_DIR environment variable;
# if it is empty, ./dataset is used.
_DATASET_BASE = Path(_cfg.DATASET_DIR) if getattr(_cfg, "DATASET_DIR", "") else _DEFAULT_DATASET_BASE

# Raw dataset
IMAGES_DIR = _DATASET_BASE / "Original JPG Images"
ANNOTS_DIR = _DATASET_BASE / "original_annots_yolo"

# Derived dataset directories (created at runtime)
REMAPPED_ANNOTS_DIR = _DATASET_BASE / "original_annots_yolo_remapped"

# Project outputs
PROJECT_DIR = Path(__file__).parent
DATA_DIR    = PROJECT_DIR / "data"
MODELS_DIR  = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

_MODEL_STEM = Path(getattr(_cfg, "TRAIN", {}).get("model", "yolo")).stem
# e.g. "yolo26s.pt" → "yolo26s", "yolo26m.pt" → "yolo26m"

BASELINE_MODELS_DIR  = MODELS_DIR  / _MODEL_STEM
BASELINE_RESULTS_DIR = RESULTS_DIR / f"01_{_MODEL_STEM}_baseline"
