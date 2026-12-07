"""
External cross-dataset genellenebilirlik testi - DENTEX (MICCAI 2023).

Kaynak: ibrahimhamamci/DENTEX (Hugging Face), "quadrant-enumeration-disease" alt
kumesi, category_id_3==2 ("Periapical Lesion") diagnoz sinifi. 3 farkli
kurumdan toplanmis panoramik rontgenler (farkli cihaz/protokol) - dis-bazli
(bolgesel degil) kutu anotasyonu, bizim modelimizle olcek olarak
karsilastirilabilir (Kaggle "Dental Disease Panoramic" setinin aksine).

Egitim YOK - sadece mevcut best.pt agirliklariyla (yolo26s, yolo26m, WBF, NMS)
zero-shot inference + pycocotools COCOeval. Ayni on isleme zinciri (crop+CLAHE)
egitimle tutarlilik icin uygulanir. Train+valid GT split'leri birlestirilir
(bizim tarafimizda egitim yapilmadigi icin sizinti riski yok).

Kullanim:
    python external_eval_dentex.py
    python external_eval_dentex.py --limit 20   # hizli duman testi
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

import config
import paths
from ensemble_wbf import _greedy_nms
from image_augmentation import apply_clahe, crop_image_and_labels

# DENTEX_ROOT: extracted DENTEX folder (contains training_data/ and validation_data/).
# DENTEX_VAL_JSON: validation labels (validation_triple.json); default <DENTEX_ROOT>/validation_triple.json.
DENTEX_BASE = Path(os.environ.get("DENTEX_ROOT", "DENTEX"))
SOURCES = [
    {
        "json": DENTEX_BASE / "training_data" / "quadrant-enumeration-disease" / "train_quadrant_enumeration_disease.json",
        "img_dir": DENTEX_BASE / "training_data" / "quadrant-enumeration-disease" / "xrays",
    },
    {
        "json": Path(os.environ.get("DENTEX_VAL_JSON", DENTEX_BASE / "validation_triple.json")),
        "img_dir": DENTEX_BASE / "validation_data" / "quadrant_enumeration_disease" / "xrays",
    },
]
PERIAPICAL_CAT3_ID = 2  # categories_3: 0=Impacted,1=Caries,2=Periapical Lesion,3=Deep Caries

RESULTS_DIR = paths.RESULTS_DIR / "external_dentex"
CONF = 0.01


def collect_periapical_images(limit=None):
    """Tum kaynaklardan (train+valid) periapical lesion iceren goruntuleri toplar."""
    collected = []
    for src in SOURCES:
        with open(src["json"], encoding="utf-8") as f:
            d = json.load(f)
        imgs = {im["id"]: im for im in d["images"]}
        anns_per_img = {}
        for a in d["annotations"]:
            if a["category_id_3"] == PERIAPICAL_CAT3_ID:
                anns_per_img.setdefault(a["image_id"], []).append(a)
        for iid, anns in anns_per_img.items():
            im = imgs[iid]
            collected.append({
                "img_path": src["img_dir"] / im["file_name"],
                "width": im["width"], "height": im["height"],
                "anns": anns,
            })
    if limit:
        collected = collected[:limit]
    return collected


def build_preprocessed_samples(items):
    samples = []
    skipped = 0
    for v in items:
        img = cv2.imread(str(v["img_path"]))
        if img is None:
            skipped += 1
            continue
        w, h = v["width"], v["height"]
        yolo_labels = []
        for a in v["anns"]:
            x, y, bw, bh = a["bbox"]
            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            yolo_labels.append([0, xc, yc, bw / w, bh / h])

        cropped, new_labels = crop_image_and_labels(img, yolo_labels, **config.CROP)
        if not new_labels:
            skipped += 1
            continue
        final_img = apply_clahe(cropped, **config.CLAHE)
        samples.append({"base": v["img_path"].stem, "image": final_img, "labels": new_labels})

    print(f"On islenmis ornek sayisi: {len(samples)}  (atlanan: {skipped})")
    return samples


def build_gt_coco(samples):
    images, annotations = [], []
    ann_id = 1
    for img_id, s in enumerate(samples, 1):
        h, w = s["image"].shape[:2]
        images.append({"id": img_id, "file_name": f"{s['base']}.jpg", "width": w, "height": h})
        for lbl in s["labels"]:
            _, xc, yc, bw, bh = lbl
            x1 = (xc - bw / 2) * w
            y1 = (yc - bh / 2) * h
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [x1, y1, bw * w, bh * h],
                "area": bw * w * bh * h, "iscrowd": 0,
            })
            ann_id += 1
    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "periapical"}]}


def predict_all(model, samples, conf=CONF):
    out = []
    for s in samples:
        h, w = s["image"].shape[:2]
        r = model.predict(s["image"], conf=conf, verbose=False)[0]
        if len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            norm = np.clip(boxes / np.array([w, h, w, h]), 0.0, 1.0)
        else:
            norm, scores = np.zeros((0, 4)), np.zeros((0,))
        out.append((norm.tolist(), scores.tolist()))
    return out


def run_coco_eval(gt_dict, coco_results, results_dir, tag):
    results_dir.mkdir(parents=True, exist_ok=True)
    gt_file   = results_dir / f"gt_{tag}.json"
    pred_file = results_dir / f"pred_{tag}.json"
    with open(gt_file, "w") as f:
        json.dump(gt_dict, f)
    with open(pred_file, "w") as f:
        json.dump(coco_results, f)

    if not coco_results:
        print(f"[{tag}] Hic tahmin yok.")
        return None

    coco_gt = COCO(str(gt_file))
    coco_dt = coco_gt.loadRes(str(pred_file))
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    pr   = ev.eval["precision"]
    pr50 = pr[0, :, :, 0, 2].mean(axis=1)
    rc   = np.linspace(0, 1, 101)
    valid = pr50 > -1
    if valid.any():
        f1   = 2 * pr50[valid] * rc[valid] / (pr50[valid] + rc[valid] + 1e-8)
        best = int(np.argmax(f1))
        mp, mr = float(pr50[valid][best]), float(rc[valid][best])
    else:
        mp = mr = 0.0

    result = {
        "tag": tag,
        "map50": float(ev.stats[1]),
        "map":   float(ev.stats[0]),
        "mp": mp, "mr": mr,
        "n_preds": len(coco_results),
        "n_images": len(gt_dict["images"]),
        "n_gt_boxes": len(gt_dict["annotations"]),
    }
    with open(results_dir / f"metrics_{tag}.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n--- {tag} ---")
    print(f"mAP@0.5:      {result['map50']:.4f}")
    print(f"mAP@0.5:0.95: {result['map']:.4f}")
    print(f"Precision:    {mp:.4f}")
    print(f"Recall:       {mr:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="DENTEX external periapical lesion degerlendirmesi")
    parser.add_argument("--limit", type=int, default=None, help="Hizli duman testi icin ornek sayisini sinirla")
    args = parser.parse_args()

    t0 = time.perf_counter()
    items = collect_periapical_images(limit=args.limit)
    print(f"Periapical lesion iceren goruntu (train+valid): {len(items)}")

    samples = build_preprocessed_samples(items)
    gt_dict = build_gt_coco(samples)

    model_paths = {
        "yolo26s": paths.MODELS_DIR / "yolo26s" / "best.pt",
        "yolo26m": paths.MODELS_DIR / "yolo26m" / "best.pt",
    }
    for name, p in model_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Model bulunamadi: {p}")

    models = {name: YOLO(str(p)) for name, p in model_paths.items()}

    for name, m in models.items():
        for s in samples[:5]:
            m.predict(s["image"], conf=CONF, verbose=False)

    preds = {name: predict_all(m, samples) for name, m in models.items()}

    results_summary = {}

    for name in model_paths:
        coco_results = []
        for img_id, (boxes, scores) in enumerate(preds[name], 1):
            h, w = samples[img_id - 1]["image"].shape[:2]
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
                coco_results.append({"image_id": img_id, "category_id": 1,
                                      "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
        results_summary[name] = run_coco_eval(gt_dict, coco_results, RESULTS_DIR, name)

    for mode in ["wbf", "nms"]:
        coco_results = []
        for img_id in range(1, len(samples) + 1):
            boxes_list  = [preds["yolo26s"][img_id - 1][0], preds["yolo26m"][img_id - 1][0]]
            scores_list = [preds["yolo26s"][img_id - 1][1], preds["yolo26m"][img_id - 1][1]]
            labels_list = [[0] * len(sc) for sc in scores_list]
            if all(len(b) == 0 for b in boxes_list):
                continue
            if mode == "nms":
                all_boxes  = [b for bl in boxes_list for b in bl]
                all_scores = [sc for sl in scores_list for sc in sl]
                fused_boxes, fused_scores = _greedy_nms(all_boxes, all_scores, 0.5)
            else:
                fused_boxes, fused_scores, _ = weighted_boxes_fusion(
                    boxes_list, scores_list, labels_list, iou_thr=0.5, skip_box_thr=0.0001,
                )
            h, w = samples[img_id - 1]["image"].shape[:2]
            for box, score in zip(fused_boxes, fused_scores):
                x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
                coco_results.append({"image_id": img_id, "category_id": 1,
                                      "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
        results_summary[f"ensemble_{mode}"] = run_coco_eval(
            gt_dict, coco_results, RESULTS_DIR, f"ensemble_{mode}"
        )

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    print(f"\nToplam sure: {time.perf_counter() - t0:.1f} sn")
    print(f"Sonuclar: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
