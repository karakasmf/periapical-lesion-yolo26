"""
Ensemble degerlendirme: WBF veya NMS ile iki YOLO modelini birlestirir.

Kullanım:
    python ensemble_wbf.py                           # WBF (varsayilan)
    python ensemble_wbf.py --mode nms                # NMS ensemble
    python ensemble_wbf.py --iou 0.4                 # IoU esigi
    python ensemble_wbf.py --conf 0.01               # confidence alt siniri
    python ensemble_wbf.py --models yolo26s yolo26m  # model isimlerini belirt
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO as UltralyticsYOLO

import paths

RESULTS_WBF    = paths.RESULTS_DIR / "07_ensemble_wbf"
RESULTS_NMS    = paths.RESULTS_DIR / "08_ensemble_nms"
DEFAULT_MODELS = ["yolo26s", "yolo26m"]


def _greedy_nms(boxes: list, scores: list, iou_thr: float):
    """Tüm kutuları birleştirip greedy NMS uygular; (boxes, scores) döndürür."""
    if not boxes:
        return [], []
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    arr   = np.array(boxes, dtype=np.float32)
    sc    = np.array(scores, dtype=np.float32)
    keep, suppressed = [], set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        b1 = arr[i]
        for j in order:
            if j in suppressed or j == i:
                continue
            b2   = arr[j]
            ix1  = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
            ix2  = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
            if union > 0 and inter / union > iou_thr:
                suppressed.add(j)
    return arr[keep].tolist(), sc[keep].tolist()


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


def evaluate_wbf(data_dir: Path = paths.DATA_DIR,
                 results_dir: Path = RESULTS_WBF,
                 model_stems: list = None,
                 iou_thr: float = 0.5,
                 skip_box_thr: float = 0.0001,
                 conf: float = 0.01,
                 mode: str = "wbf") -> dict:
    if model_stems is None:
        model_stems = DEFAULT_MODELS

    model_paths = [paths.MODELS_DIR / stem / "best.pt" for stem in model_stems]
    for mp in model_paths:
        if not mp.exists():
            raise FileNotFoundError(f"Model bulunamadi: {mp}  (once egit)")

    models = [UltralyticsYOLO(str(mp)) for mp in model_paths]
    print(f"\n{len(models)} model yuklendi: {model_stems}")

    test_img_dir = data_dir / "images" / "test"
    test_lbl_dir = data_dir / "labels" / "test"
    img_paths    = sorted(test_img_dir.glob("*.jpg"))
    print(f"Test goruntu sayisi: {len(img_paths)}")

    # ── COCO GT ──────────────────────────────────────────────────────────────────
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
    gt_file = results_dir / "gt_coco.json"
    with open(gt_file, "w") as f:
        json.dump({"images": coco_images, "annotations": coco_anns,
                   "categories": [{"id": 1, "name": "periapical"}]}, f)

    # GPU ısınması — zamana dahil değil
    for _wp in img_paths[:5]:
        for _m in models:
            _ = _m.predict(str(_wp), conf=conf, verbose=False)

    # ── Tahmin ───────────────────────────────────────────────────────────────────
    print(f"Mod: {mode.upper()}")
    coco_results = []
    _t0 = time.perf_counter()
    for img_id, img_path in enumerate(img_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]

        boxes_list, scores_list, labels_list = [], [], []
        for model in models:
            preds = model.predict(str(img_path), conf=conf, verbose=False)[0]
            if not len(preds.boxes):
                boxes_list.append([])
                scores_list.append([])
                labels_list.append([])
                continue
            raw_boxes  = preds.boxes.xyxy.cpu().numpy()
            raw_scores = preds.boxes.conf.cpu().numpy()
            norm_boxes = np.clip(raw_boxes / np.array([w, h, w, h]), 0.0, 1.0)
            boxes_list.append(norm_boxes.tolist())
            scores_list.append(raw_scores.tolist())
            labels_list.append([0] * len(raw_scores))

        if all(len(b) == 0 for b in boxes_list):
            continue

        if mode == "nms":
            all_boxes  = [b for bl in boxes_list for b in bl]
            all_scores = [s for sl in scores_list for s in sl]
            fused_boxes, fused_scores = _greedy_nms(all_boxes, all_scores, iou_thr)
        else:
            fused_boxes, fused_scores, _ = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list,
                iou_thr=iou_thr, skip_box_thr=skip_box_thr,
            )

        for box, score in zip(fused_boxes, fused_scores):
            x1 = float(box[0] * w)
            y1 = float(box[1] * h)
            x2 = float(box[2] * w)
            y2 = float(box[3] * h)
            coco_results.append({
                "image_id": img_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score),
            })

    eval_time_s = time.perf_counter() - _t0
    n_imgs = len(img_paths)

    if not coco_results:
        print("[!] Hic tahmin yok, esigi dusur: --conf 0.001")
        return {}

    pred_file = results_dir / "pred_coco.json"
    with open(pred_file, "w") as f:
        json.dump(coco_results, f)

    # ── pycocotools mAP ──────────────────────────────────────────────────────────
    coco_gt   = COCO(str(gt_file))
    coco_dt   = coco_gt.loadRes(str(pred_file))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # precision / recall (F1-optimal threshold @ IoU=0.5)
    pr    = evaluator.eval["precision"]   # (T, R, K, A, M)
    pr50  = pr[0, :, :, 0, 2].mean(axis=1)
    rc    = np.linspace(0, 1, 101)
    valid = pr50 > -1
    if valid.any():
        f1   = 2 * pr50[valid] * rc[valid] / (pr50[valid] + rc[valid] + 1e-8)
        best = int(np.argmax(f1))
        mp, mr = float(pr50[valid][best]), float(rc[valid][best])
    else:
        mp = mr = 0.0

    result = {
        "map50":                  float(evaluator.stats[1]),
        "map":                    float(evaluator.stats[0]),
        "mp":                     mp,
        "mr":                     mr,
        "models":                 model_stems,
        "mode":                   mode,
        "iou_thr":                iou_thr,
        "conf":                   conf,
        "n_preds":                len(coco_results),
        "eval_time_s":            round(eval_time_s, 3),
        "inference_ms_per_image": round(eval_time_s * 1000 / max(n_imgs, 1), 3),
    }
    metrics_file = results_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n--- WBF Ensemble Sonuclari ---")
    print(f"Modeller:     {model_stems}")
    print(f"mAP@0.5:      {result['map50']:.4f}")
    print(f"mAP@0.5:0.95: {result['map']:.4f}")
    print(f"Precision:    {mp:.4f}")
    print(f"Recall:       {mr:.4f}")
    print(f"Süre:         {eval_time_s:.1f}s  ({result['inference_ms_per_image']:.1f} ms/görüntü)")
    print(f"Kayit:        {metrics_file}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Ensemble degerlendirme (WBF veya NMS)")
    parser.add_argument("--mode",   type=str,   default="wbf", choices=["wbf", "nms"],
                        help="Birlesim modu: wbf (varsayilan) veya nms")
    parser.add_argument("--iou",    type=float, default=0.5,
                        help="IoU esigi (varsayilan: 0.5)")
    parser.add_argument("--conf",   type=float, default=0.01,
                        help="YOLO confidence alt siniri (varsayilan: 0.01)")
    parser.add_argument("--models", type=str,   nargs="+", default=None,
                        help="Model isimleri (orn. yolo26s yolo26m)")
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()

    if args.results_dir:
        results_dir = Path(args.results_dir)
    elif args.mode == "nms":
        results_dir = RESULTS_NMS
    else:
        results_dir = RESULTS_WBF

    evaluate_wbf(model_stems=args.models, iou_thr=args.iou,
                 conf=args.conf, results_dir=results_dir, mode=args.mode)


if __name__ == "__main__":
    main()
