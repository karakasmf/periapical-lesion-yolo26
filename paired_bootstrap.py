"""
Eslesmis (paired) bootstrap: iki deneyin AYNI goruntu orneklemi uzerinde
mAP@0.5 farkinin guven araligini hesaplar.

Marjinal CI'lar ortusse bile, goruntu basina fark tutarliysa paired test
anlamlilik gosterebilir.

Kullanim:
    python paired_bootstrap.py
    python paired_bootstrap.py --a 08_ensemble_nms --b 01_yolo26m_baseline
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import paths


def _find_gt_pred(results_dir: Path):
    gt_candidates = sorted(results_dir.glob("gt_coco*.json"))
    pred_candidates = sorted(results_dir.glob("pred_coco*.json"))
    if not gt_candidates or not pred_candidates:
        raise FileNotFoundError(f"GT/pred JSON bulunamadi: {results_dir}")
    gt = next((f for f in gt_candidates if "unified" in f.name), gt_candidates[0])
    pred = next((f for f in pred_candidates if "unified" in f.name), pred_candidates[0])
    return gt, pred


def _load(results_subdir: str):
    gt_file, pred_file = _find_gt_pred(paths.RESULTS_DIR / results_subdir)
    with open(gt_file) as f:
        gt = json.load(f)
    with open(pred_file) as f:
        pred = json.load(f)
    return gt, pred


def _ap50_on_sample(gt_data, pred_by_img, ann_by_img, img_info_by_id, sampled_ids):
    new_images, new_anns, new_preds = [], [], []
    new_ann_id = 1
    for new_img_id, orig_id in enumerate(sampled_ids, 1):
        info = img_info_by_id[orig_id]
        new_images.append({"id": new_img_id, "file_name": info["file_name"],
                           "width": info["width"], "height": info["height"]})
        for ann in ann_by_img.get(orig_id, []):
            new_anns.append({"id": new_ann_id, "image_id": new_img_id,
                             "category_id": 1, "bbox": ann["bbox"],
                             "area": ann["area"], "iscrowd": 0})
            new_ann_id += 1
        for p in pred_by_img.get(orig_id, []):
            new_preds.append({"image_id": new_img_id, "category_id": 1,
                              "bbox": p["bbox"], "score": p["score"]})
    if not new_anns or not new_preds:
        return None
    coco_gt = COCO()
    coco_gt.dataset = {"images": new_images, "annotations": new_anns,
                       "categories": [{"id": 1, "name": "periapical"}]}
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(new_preds)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    pr = ev.eval["precision"][0, :, 0, 0, 2]
    return float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap delta mAP@0.5")
    parser.add_argument("--a", default="08_ensemble_nms", help="Deney A (ust)")
    parser.add_argument("--b", default="01_yolo26m_baseline", help="Deney B (alt)")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gt_a, pred_a = _load(args.a)
    gt_b, pred_b = _load(args.b)

    # Iki deneyin GT'si ayni test setine dayanmali; file_name uzerinden eslestir
    name_to_id_a = {img["file_name"]: img["id"] for img in gt_a["images"]}
    name_to_id_b = {img["file_name"]: img["id"] for img in gt_b["images"]}
    common = sorted(set(name_to_id_a) & set(name_to_id_b))
    print(f"Ortak test goruntusu: {len(common)}")

    def group(gt, pred):
        pb, ab = {}, {}
        for p in pred:
            pb.setdefault(p["image_id"], []).append(p)
        for a in gt["annotations"]:
            ab.setdefault(a["image_id"], []).append(a)
        info = {img["id"]: img for img in gt["images"]}
        return pb, ab, info

    pb_a, ab_a, info_a = group(gt_a, pred_a)
    pb_b, ab_b, info_b = group(gt_b, pred_b)

    rng = random.Random(args.seed)
    deltas, a_scores, b_scores = [], [], []
    for it in range(args.n_bootstrap):
        sampled_names = rng.choices(common, k=len(common))
        ids_a = [name_to_id_a[n] for n in sampled_names]
        ids_b = [name_to_id_b[n] for n in sampled_names]
        sa = _ap50_on_sample(gt_a, pb_a, ab_a, info_a, ids_a)
        sb = _ap50_on_sample(gt_b, pb_b, ab_b, info_b, ids_b)
        if sa is None or sb is None:
            continue
        deltas.append(sa - sb)
        a_scores.append(sa)
        b_scores.append(sb)

    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_leq0 = float((deltas <= 0).mean())

    result = {
        "experiment_a": args.a,
        "experiment_b": args.b,
        "n_bootstrap": args.n_bootstrap,
        "n_images": len(common),
        "delta_mean": float(deltas.mean()),
        "delta_std": float(deltas.std()),
        "delta_ci95_lo": float(lo),
        "delta_ci95_hi": float(hi),
        "p_delta_leq_0": p_leq0,
        "significant": bool(lo > 0),
        "deltas": [float(d) for d in deltas],
    }

    out = paths.RESULTS_DIR / f"paired_bootstrap_{args.a}_vs_{args.b}.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nPaired bootstrap (n={args.n_bootstrap}):")
    print(f"  {args.a}  vs  {args.b}")
    print(f"  delta mAP@0.5 ortalama: {result['delta_mean']:+.4f}")
    print(f"  %95 GA: [{lo:+.4f}, {hi:+.4f}]")
    print(f"  P(delta<=0) = {p_leq0:.4f}")
    print(f"  Anlamli (GA 0'i dislamiyor mu?): {'EVET' if result['significant'] else 'HAYIR'}")
    print(f"  Kayit: {out}")


if __name__ == "__main__":
    main()
