import shutil
from pathlib import Path
from ultralytics import YOLO


def train(train_cfg, yaml_path, models_dir):
    train_cfg  = dict(train_cfg)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if (models_dir / "best.pt").exists():
        print(f"Egitim zaten tamamlanmis: {models_dir / 'best.pt'} "
              f"(yeniden egitmek icin {models_dir} klasorunu silin)")
        return None

    last_pt = models_dir / "run" / "weights" / "last.pt"
    if last_pt.exists():
        print(f"Checkpoint bulundu, devam ediliyor: {last_pt}")
        model   = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        model   = YOLO(train_cfg["model"])
        results = model.train(
            data=str(yaml_path),
            epochs=train_cfg["epochs"],
            batch=train_cfg["batch"],
            imgsz=train_cfg["imgsz"],
            patience=train_cfg["patience"],
            lr0=train_cfg["lr0"],
            device=train_cfg["device"],
            workers=train_cfg["workers"],
            project=str(models_dir),
            name="run",
        )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        dest = models_dir / "best.pt"
        shutil.copy2(best_weights, dest)
        print(f"En iyi agirlik: {dest}")

    return results
