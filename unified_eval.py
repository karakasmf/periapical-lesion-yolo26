"""
Tüm deneyleri tek protokolde yeniden değerlendirir.

Sorun:
  01_yolo26s/m  →  Ultralytics model.val()  (sadece GPU inference süresi)
  02–08         →  pycocotools COCOeval     (wall-clock end-to-end süresi)

Bu script 01 ve 01m'yi de pycocotools ile wall-clock timing ile ölçer;
02–08'in mevcut metrics.json'ları doğrudan okunur (zaten pycocotools).

Sonuç:
  results/unified_metrics.json   — tüm deneylerin karşılaştırılabilir tablosu
  results/01_yolo26s_baseline/metrics_unified.json
  results/01_yolo26m_baseline/metrics_unified.json

Kullanım:
  python unified_eval.py
  python unified_eval.py --conf 0.01
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO as UltralyticsYOLO

import paths


BASELINE_EXPERIMENTS = [
    ("yolo26s", "01_yolo26s_baseline"),
    ("yolo26m", "01_yolo26m_baseline"),
]

# Augmentation deneyi — eğitildikten sonra çalıştır:
#   python main.py --only-augment && python main.py --only-train --aug-run
#   python unified_eval.py --aug
AUG_EXPERIMENTS = [
    ("yolo26s_aug", "01_yolo26s_aug_baseline"),
]

OTHER_EXPERIMENTS = [
    ("02_hybrid_multiply",    "02 — YOLO × Xception"),
    ("03_hybrid_mlp",         "03 — FusionMLP"),
    ("04_hybrid_mlp_spatial", "04 — FusionMLP + Spatial Prior"),
    ("05_hybrid_mlp_mcdropout", "05 — FusionMLP + MC Dropout"),
    ("06_hybrid_full",        "06 — FusionMLP + Spatial + MC Dropout"),
    ("07_ensemble_wbf",       "07 — Ensemble WBF"),
    ("08_ensemble_nms",       "08 — Ensemble NMS"),
]


def _read_gt(lbl_path: Path, img_w: int, img_h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, xc, yc, bw, bh = map(float, parts)
            x1 = (xc - bw / 2) * img_w
            y1 = (yc - bh / 2) * img_h
            x2 = (xc + bw / 2) * img_w
            y2 = (yc + bh / 2) * img_h
            boxes.append([x1, y1, x2, y2])
    return boxes


def _coco_pr_at_f1(evaluator: COCOeval):
    """F1-optimal noktadaki Precision ve Recall'u döndürür."""
    pr   = evaluator.eval["precision"]   # (T, R, K, A, M)
    pr50 = pr[0, :, :, 0, 2].mean(axis=1)
    rc   = np.linspace(0, 1, 101)
    valid = pr50 > -1
    if valid.any():
        f1   = 2 * pr50[valid] * rc[valid] / (pr50[valid] + rc[valid] + 1e-8)
        best = int(np.argmax(f1))
        return float(pr50[valid][best]), float(rc[valid][best])
    return 0.0, 0.0


N_WARMUP = 5   # GPU steady-state için ısınma görüntüsü sayısı


def evaluate_yolo_unified(model_stem: str,
                           results_subdir: str,
                           conf: float = 0.01,
                           model_path_override: Path = None) -> dict:
    """YOLO modelini pycocotools + wall-clock timing ile değerlendirir.

    İki ayrı timing metriği üretir:
      inference_ms_gpu_only   — Ultralytics speed['inference'] (saf GPU, ön/son işleme hariç)
      inference_ms_wall_clock — end-to-end duvar saati (imread + predict dahil, N_WARMUP ısınma sonrası)
    """
    model_path  = model_path_override if model_path_override \
                  else paths.MODELS_DIR / model_stem / "best.pt"
    results_dir = paths.RESULTS_DIR / results_subdir
    data_dir    = paths.DATA_DIR

    if not model_path.exists():
        raise FileNotFoundError(f"Model bulunamadi: {model_path}")

    print(f"\n{'='*60}")
    print(f"Model: {model_stem}  →  {results_subdir}")
    print(f"{'='*60}")

    model = UltralyticsYOLO(str(model_path))

    test_img_dir = data_dir / "images" / "test"
    test_lbl_dir = data_dir / "labels" / "test"
    img_paths    = sorted(test_img_dir.glob("*.jpg"))
    print(f"Test goruntu sayisi: {len(img_paths)}")

    # ── COCO GT ──────────────────────────────────────────────────────────────
    coco_images, coco_anns, ann_id = [], [], 1
    for img_id, img_path in enumerate(img_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        coco_images.append({"id": img_id, "file_name": img_path.name,
                             "width": w, "height": h})
        for box in _read_gt(test_lbl_dir / img_path.with_suffix(".txt").name, w, h):
            x1, y1, x2, y2 = box
            coco_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            })
            ann_id += 1

    results_dir.mkdir(parents=True, exist_ok=True)
    gt_file = results_dir / "gt_coco_unified.json"
    with open(gt_file, "w") as f:
        json.dump({"images": coco_images, "annotations": coco_anns,
                   "categories": [{"id": 1, "name": "periapical"}]}, f)

    # ── GPU-only timing: Ultralytics model.val() ─────────────────────────────
    print(f"GPU-only timing olculuyor (Ultralytics model.val)...")
    yaml_path = data_dir / "dataset.yaml"
    val_metrics = model.val(data=str(yaml_path), split="test", verbose=False)
    gpu_only_ms = float(val_metrics.speed.get("inference", 0.0))
    print(f"  GPU-only: {gpu_only_ms:.1f} ms/goruntu")

    # ── Tahmin: N_WARMUP ısınma + wall-clock timing ───────────────────────────
    print(f"Wall-clock timing olculuyor ({N_WARMUP} isinma goruntusunden sonra)...")
    coco_results = []
    # Isınma — zamana dahil değil
    for wp in img_paths[:N_WARMUP]:
        _ = model.predict(str(wp), conf=conf, verbose=False)

    t0 = time.perf_counter()
    for img_id, img_path in enumerate(img_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        preds = model.predict(str(img_path), conf=conf, verbose=False)[0]
        if len(preds.boxes):
            boxes  = preds.boxes.xyxy.cpu().numpy()
            scores = preds.boxes.conf.cpu().numpy()
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = (float(v) for v in box)
                coco_results.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":        [x1, y1, x2 - x1, y2 - y1],
                    "score":       float(score),
                })
    eval_time_s = time.perf_counter() - t0
    n_imgs = len(img_paths)

    if not coco_results:
        print("[!] Hic tahmin yok.")
        return {}

    pred_file = results_dir / "pred_coco_unified.json"
    with open(pred_file, "w") as f:
        json.dump(coco_results, f)

    # ── pycocotools mAP ───────────────────────────────────────────────────────
    coco_gt   = COCO(str(gt_file))
    coco_dt   = coco_gt.loadRes(str(pred_file))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    mp, mr = _coco_pr_at_f1(evaluator)

    wall_clock_ms = round(eval_time_s * 1000 / max(n_imgs, 1), 3)

    result = {
        "map50":                     float(evaluator.stats[1]),
        "map":                       float(evaluator.stats[0]),
        "mp":                        mp,
        "mr":                        mr,
        "eval_time_s":               round(eval_time_s, 3),
        "inference_ms_gpu_only":     round(gpu_only_ms, 3),
        "inference_ms_wall_clock":   wall_clock_ms,
        # Geriye dönük uyumluluk için (tablo sütunu olarak wall-clock kullanılır)
        "inference_ms_per_image":    wall_clock_ms,
        "n_warmup":                  N_WARMUP,
        "conf":                      conf,
        "protocol":                  "pycocotools",
        "timing":                    "wall_clock_end_to_end_post_warmup",
    }

    metrics_file = results_dir / "metrics_unified.json"
    with open(metrics_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"mAP@0.5:          {result['map50']:.4f}")
    print(f"mAP@0.5:0.95:     {result['map']:.4f}")
    print(f"Precision:        {mp:.4f}")
    print(f"Recall:           {mr:.4f}")
    print(f"GPU-only:         {gpu_only_ms:.1f} ms/goruntu  (Ultralytics speed)")
    print(f"Wall-clock:       {wall_clock_ms:.1f} ms/goruntu  (end-to-end, {N_WARMUP} isinma sonrasi)")
    print(f"Kayit: {metrics_file}")

    return result


def load_existing(results_subdir: str) -> dict:
    """Mevcut metrics.json'u yükler."""
    metrics_file = paths.RESULTS_DIR / results_subdir / "metrics.json"
    if not metrics_file.exists():
        print(f"  [!] Bulunamadi: {metrics_file}")
        return {}
    with open(metrics_file) as f:
        return json.load(f)


def print_table(all_results: list):
    """Birleşik karşılaştırma tablosunu yazdırır."""
    baseline_map50 = None
    for entry in all_results:
        if "01_yolo26s" in entry.get("subdir", ""):
            baseline_map50 = entry["metrics"].get("map50")
            break

    header = f"{'#':<3} {'Deney':<44} {'mAP@0.5':>8} {'mAP@0.5:0.95':>13} {'P':>7} {'R':>7} {'DeltamAP':>9} {'ms/img':>8}"
    print(f"\n{'='*len(header)}")
    print(header)
    print("-" * len(header))

    for entry in all_results:
        m      = entry["metrics"]
        name   = entry["name"]
        num    = entry["num"]
        map50  = m.get("map50",  0.0)
        map_   = m.get("map",    0.0)
        mp     = m.get("mp",     0.0)
        mr     = m.get("mr",     0.0)
        ms     = m.get("inference_ms_per_image", 0.0)
        delta  = f"{map50 - baseline_map50:+.4f}" if baseline_map50 and num != "01s" else "---"
        print(f"{num:<3} {name:<44} {map50:>8.4f} {map_:>13.4f} {mp:>7.3f} {mr:>7.3f} {delta:>9} {ms:>8.1f}")

    print("=" * len(header))
    print(f"\n* Delta mAP@0.5: YOLOv26s Baseline ({baseline_map50:.4f}) referans alinmistir.")
    print(f"* Protokol: pycocotools COCOeval, timing: wall-clock end-to-end")


def _global_warmup(model_stems: list, data_dir: Path, n: int = 10):
    """Tüm modelleri sırayla birkaç görüntüyle çalıştırıp GPU'yu ısıtır."""
    img_paths = sorted((data_dir / "images" / "test").glob("*.jpg"))[:n]
    if not img_paths:
        return
    print(f"\nGlobal GPU isinmasi ({n} goruntu x {len(model_stems)} model)...")
    for stem in model_stems:
        mp = paths.MODELS_DIR / stem / "best.pt"
        if not mp.exists():
            continue
        m = UltralyticsYOLO(str(mp))
        for p in img_paths:
            _ = m.predict(str(p), conf=0.01, verbose=False)
        print(f"  {stem} isinmasi tamamlandi.")


def main():
    parser = argparse.ArgumentParser(description="Birlesik pycocotools degerlendirmesi")
    parser.add_argument("--conf", type=float, default=0.01,
                        help="YOLO confidence alt siniri (varsayilan: 0.01)")
    parser.add_argument("--aug", action="store_true",
                        help="Augmentation deneyi de degerlendir (yolo26s_aug/best.pt gerekli)")
    args = parser.parse_args()

    unified = {}

    # Degerlendirme listesi: aug istendiyse onu da ekle
    experiments = list(BASELINE_EXPERIMENTS)
    if args.aug:
        experiments += AUG_EXPERIMENTS

    # ── Global GPU ısınması (her model için eşit başlangıç koşulu) ────────────
    _global_warmup([s for s, _ in experiments], paths.DATA_DIR)

    # ── Baseline'ları yeniden değerlendir ─────────────────────────────────────
    for model_stem, subdir in experiments:
        result = evaluate_yolo_unified(model_stem, subdir, conf=args.conf)
        unified[subdir] = result

    # ── Diğer deneylerin mevcut metriklerini oku ──────────────────────────────
    print(f"\n{'='*60}")
    print("Mevcut metrikler okunuyor (02-08)...")
    for subdir, _ in OTHER_EXPERIMENTS:
        unified[subdir] = load_existing(subdir)

    # ── Birleşik JSON kaydet ──────────────────────────────────────────────────
    unified_file = paths.RESULTS_DIR / "unified_metrics.json"
    with open(unified_file, "w") as f:
        json.dump(unified, f, indent=2)
    print(f"\nBirlesik metrikler kaydedildi: {unified_file}")

    # ── Tablo ─────────────────────────────────────────────────────────────────
    all_results = [
        {"num": "01s", "name": "YOLOv26s Baseline",
         "subdir": "01_yolo26s_baseline", "metrics": unified.get("01_yolo26s_baseline", {})},
        {"num": "01m", "name": "YOLOv26m Baseline",
         "subdir": "01_yolo26m_baseline", "metrics": unified.get("01_yolo26m_baseline", {})},
    ]
    for subdir, name in OTHER_EXPERIMENTS:
        num = subdir[:2]
        all_results.append({"num": num, "name": name, "subdir": subdir,
                             "metrics": unified.get(subdir, {})})

    print_table(all_results)


if __name__ == "__main__":
    main()
