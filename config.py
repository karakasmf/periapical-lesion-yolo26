import os

# Dataset root: the folder that contains "Original JPG Images" and "original_annots".
# Set the PANORAMIC_DATASET_DIR environment variable (see README).
DATASET_DIR = os.environ.get("PANORAMIC_DATASET_DIR", "")

CROP = {
    "top":    0.10,
    "bottom": 0.10,
    "left":   0.10,
    "right":  0.10,
}

CLAHE = {
    "clip_limit":     2.0,
    "tile_grid_size": (8, 8),
}

CLASS_MAP = {3: 0, 4: 0, 5: 0}
CLASS_NAMES = ["periapical"]

# PAI 3/4/5 siniflarini birlestirmeden (nc=3) calistirmak icin ayri profil.
# main.py --multiclass bayragiyla CLASS_MAP/CLASS_NAMES yerine kullanilir.
MULTICLASS = {
    "class_map":   {3: 0, 4: 1, 5: 2},
    "class_names": ["PAI3", "PAI4", "PAI5"],
}

AUG = {
    "rotation_range": 10,
    "scale_range": (0.9, 1.1),
    "noise_std": 10,
    "noise_prob": 0.5,
    "flip_prob": 0.5,
    "augment_copies": 3,
}

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_SEED = 42

TRAIN = {
    "model":    "yolo26s.pt",
    "epochs":   100,
    "batch":    16,
    "imgsz":    640,
    "patience": 20,
    "lr0":      0.01,
    "device":   0,
    "workers":  4,
}
