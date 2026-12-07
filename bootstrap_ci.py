"""
Ensemble deneyleri (07-WBF ve 08-NMS) için bootstrap güven aralığı hesaplar.

Yeniden eğitim gerektirmez — mevcut tahminleri test setinde bootstraple örnekler.

Kullanım:
    python bootstrap_ci.py
    python bootstrap_ci.py --n-bootstrap 2000 --seed 42
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import paths

RESULTS_DIRS = {
    "07_WBF":  paths.RESULTS_DIR / "07_ensemble_wbf",
    "08_NMS":  paths.RESULTS_DIR / "08_ensemble_nms",
    "01s_YOLO26s": paths.RESULTS_DIR / "01_yolo26s_baseline",
    "01m_YOLO26m": paths.RESULTS_DIR / "01_yolo26m_baseline",
}


def _find_gt_pred(results_dir: Path):
    """GT ve tahmin JSON dosyalarını bulur."""
    gt_candidates = sorted(results_dir.glob("gt_coco*.json"))
    pred_candidates = sorted(results_dir.glob("pred_coco*.json"))
    if not gt_candidates:
        raise FileNotFoundError(f"GT JSON bulunamadi: {results_dir}")
    if not pred_candidates:
        raise FileNotFoundError(f"Pred JSON bulunamadi: {results_dir}")
    # unified versiyonu tercih et
    gt   = next((f for f in gt_candidates if "unified" in f.name), gt_candidates[0])
    pred = next((f for f in pred_candidates if "unified" in f.name), pred_candidates[0])
    return gt, pred


def bootstrap_map50(gt_file: Path, pred_file: Path, n_bootstrap: int, seed: int) -> dict:
    """Görüntü düzeyinde bootstrap ile mAP@0.5 güven aralığı hesaplar."""
    rng = random.Random(seed)

    with open(gt_file) as f:
        gt_data = json.load(f)
    with open(pred_file) as f:
        pred_data = json.load(f)

    img_ids = [img["id"] for img in gt_data["images"]]
    n = len(img_ids)

    # Tahminleri image_id'ye göre grupla
    pred_by_img = {}
    for p in pred_data:
        pred_by_img.setdefault(p["image_id"], []).append(p)

    # GT annotation'ları image_id'ye göre grupla
    ann_by_img = {}
    for a in gt_data["annotations"]:
        ann_by_img.setdefault(a["image_id"], []).append(a)

    img_info_by_id = {img["id"]: img for img in gt_data["images"]}

    bootstrap_scores = []
    for _ in range(n_bootstrap):
        sampled_ids = rng.choices(img_ids, k=n)

        # id çakışmasını önlemek için yeniden numaralandır
        new_images, new_anns, new_preds = [], [], []
        new_ann_id = 1
        for new_img_id, orig_id in enumerate(sampled_ids, 1):
            orig_info = img_info_by_id[orig_id]
            new_images.append({
                "id": new_img_id,
                "file_name": orig_info["file_name"],
                "width": orig_info["width"],
                "height": orig_info["height"],
            })
            for ann in ann_by_img.get(orig_id, []):
                new_anns.append({
                    "id": new_ann_id,
                    "image_id": new_img_id,
                    "category_id": 1,
                    "bbox": ann["bbox"],
                    "area": ann["area"],
                    "iscrowd": 0,
                })
                new_ann_id += 1
            for p in pred_by_img.get(orig_id, []):
                new_preds.append({
                    "image_id": new_img_id,
                    "category_id": 1,
                    "bbox": p["bbox"],
                    "score": p["score"],
                })

        if not new_anns or not new_preds:
            continue

        coco_gt = COCO()
        coco_gt.dataset = {
            "images": new_images,
            "annotations": new_anns,
            "categories": [{"id": 1, "name": "periapical"}],
        }
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(new_preds)

        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        # AP@IoU=0.50: precision[iou_idx=0, recall, class=0, area=all, maxDets=100]
        pr = ev.eval["precision"][0, :, 0, 0, 2]
        ap50 = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
        bootstrap_scores.append(ap50)

    arr = np.array(bootstrap_scores)
    return {
        "n_bootstrap":  n_bootstrap,
        "n_images":     n,
        "map50_mean":   float(np.mean(arr)),
        "map50_std":    float(np.std(arr)),
        "ci95_lo":      float(np.percentile(arr, 2.5)),
        "ci95_hi":      float(np.percentile(arr, 97.5)),
    }


def main():
    parser = argparse.ArgumentParser(description="Ensemble mAP@0.5 bootstrap CI")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    print(f"Bootstrap CI (n={args.n_bootstrap}, seed={args.seed})\n")
    print(f"{'Deney':<18} {'mAP@0.5':>8}  {'95% CI':>20}  {'±':>7}")
    print("-" * 60)

    all_results = {}
    for name, rdir in RESULTS_DIRS.items():
        try:
            gt_file, pred_file = _find_gt_pred(rdir)
        except FileNotFoundError as e:
            print(f"{name:<18}  ATLA: {e}")
            continue

        res = bootstrap_map50(gt_file, pred_file, args.n_bootstrap, args.seed)
        all_results[name] = res

        ci = f"[{res['ci95_lo']:.4f}, {res['ci95_hi']:.4f}]"
        half = (res["ci95_hi"] - res["ci95_lo"]) / 2
        print(f"{name:<18} {res['map50_mean']:>8.4f}  {ci:>22}  ±{half:.4f}")

    # JSON kaydet
    out_file = paths.RESULTS_DIR / "bootstrap_ci.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nKaydedildi: {out_file}")

    # 07 vs 08 karşılaştırması
    if "07_WBF" in all_results and "08_NMS" in all_results:
        w = all_results["07_WBF"]
        n = all_results["08_NMS"]
        overlap = w["ci95_lo"] <= n["ci95_hi"] and n["ci95_lo"] <= w["ci95_hi"]
        print(f"\n07 WBF 95% CI: [{w['ci95_lo']:.4f}, {w['ci95_hi']:.4f}]")
        print(f"08 NMS 95% CI: [{n['ci95_lo']:.4f}, {n['ci95_hi']:.4f}]")
        if overlap:
            print("-> CI'lar ortusiyor: 07 ile 08 arasindaki fark istatistiksel olarak ANLAMLI DEGIL.")
        else:
            print("-> CI'lar ortusmuyor: fark istatistiksel olarak anlamli.")


if __name__ == "__main__":
    main()
