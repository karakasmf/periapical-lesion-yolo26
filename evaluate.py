import json
import time
from pathlib import Path
from ultralytics import YOLO


def evaluate(model_path, yaml_path, results_dir, split="test", tta=False):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))

    t0      = time.perf_counter()
    metrics = model.val(
        data=str(yaml_path),
        split=split,
        project=str(results_dir),
        name=f"eval_{split}",
        save_json=True,
        augment=tta,
    )
    eval_time_s = time.perf_counter() - t0

    result = {
        "map50": float(metrics.box.map50),
        "map":   float(metrics.box.map),
        "mp":    float(metrics.box.mp),
        "mr":    float(metrics.box.mr),
        "tta":                   tta,
        "eval_time_s":           round(eval_time_s, 3),
        "inference_ms_per_image": round(float(metrics.speed.get("inference", 0.0)), 3),
    }

    if len(metrics.names) > 1:
        result["per_class"] = [
            {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            for row in metrics.summary()
        ]

    metrics_file = results_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n--- {split.upper()} Metrikleri ---")
    print(f"mAP@0.5:      {result['map50']:.4f}")
    print(f"mAP@0.5:0.95: {result['map']:.4f}")
    print(f"Precision:    {result['mp']:.4f}")
    print(f"Recall:       {result['mr']:.4f}")
    print(f"Süre:         {eval_time_s:.1f}s  ({result['inference_ms_per_image']:.1f} ms/görüntü)")

    if "per_class" in result:
        print("\n--- Sınıf Bazında ---")
        for row in result["per_class"]:
            print(f"  {row['Class']:>10}: mAP50={row['mAP50']:.4f}  mAP50-95={row['mAP50-95']:.4f}  "
                  f"P={row['Box-P']:.4f}  R={row['Box-R']:.4f}  (n={row['Instances']})")

    return metrics
