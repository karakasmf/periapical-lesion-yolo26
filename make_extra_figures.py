# -*- coding: utf-8 -*-
"""Additional figures for the paper. All values are read from the results/ JSON files
and the label files; outputs are written to results/figures/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import paths

FIG = paths.RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _unified_metrics():
    """Metrics of all experiments, written by unified_eval.py (results/unified_metrics.json)."""
    f = paths.RESULTS_DIR / "unified_metrics.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} bulunamadi; once  python unified_eval.py  calistirin.")
    with open(f) as fh:
        return json.load(fh)

# Ortak font boyutlari (fig2/fig3 ile uyumlu, BUYUK ve okunakli)
LBL_FS   = 23   # eksen basliklari
TICK_FS  = 20   # eksen degerleri
ANNOT_FS = 17   # grafik ici aciklama/etiket
LEG_FS   = 19   # gosterge (legend)

EXPS = {
    "01s_YOLOv26s": dict(dir="01_yolo26s_baseline", gt="gt_coco_unified.json",
                         pred="pred_coco_unified.json", color="#7FA8D0"),
    "01m_YOLOv26m": dict(dir="01_yolo26m_baseline", gt="gt_coco_unified.json",
                         pred="pred_coco_unified.json", color="#5A86B8"),
    "07_WBF":       dict(dir="07_ensemble_wbf", gt="gt_coco.json",
                         pred="pred_coco.json", color="#E0A458"),
    "08_NMS":       dict(dir="08_ensemble_nms", gt="gt_coco.json",
                         pred="pred_coco.json", color="#D2792E"),
}

# Egri grafikleri (PR, AP-IoU) icin yuksek-kontrastli ayrik palet + cizgi stili + marker
CURVE_STYLE = {
    "01s_YOLOv26s": dict(color="#1f77b4", ls="-",  marker="o", label="YOLO26s"),  # mavi
    "01m_YOLOv26m": dict(color="#2ca02c", ls="--", marker="s", label="YOLO26m"),  # yesil
    "07_WBF":       dict(color="#ff7f0e", ls="-.", marker="^", label="WBF"),        # turuncu
    "08_NMS":       dict(color="#d62728", ls=":",  marker="D", label="NMS"),        # kirmizi
}


def _coco_eval(subdir, gt_name, pred_name):
    rdir = paths.RESULTS_DIR / subdir
    coco_gt = COCO(str(rdir / gt_name))
    coco_dt = coco_gt.loadRes(str(rdir / pred_name))
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate()
    return ev


# ════════════════════════════════════════════════════════════════════════════
# #1 — Dogruluk-Gecikme Pareto grafigi (8 deney)
# ════════════════════════════════════════════════════════════════════════════
def fig_pareto():
    unified = _unified_metrics()
    spec = [  # (ad, results alt klasoru, renk, marker)
        ("YOLO26s",        "01_yolo26s_baseline",     "#7FA8D0", "o"),
        ("YOLO26m",        "01_yolo26m_baseline",     "#5A86B8", "o"),
        ("Hybrid×",        "02_hybrid_multiply",      "#B79CD0", "s"),
        ("FusionMLP",      "03_hybrid_mlp",           "#A98AC9", "s"),
        ("Fusion+Spatial", "04_hybrid_mlp_spatial",   "#9B7BC2", "s"),
        ("Fusion+MCD",     "05_hybrid_mlp_mcdropout", "#8D6CBB", "s"),
        ("Fusion+Sp+MCD",  "06_hybrid_full",          "#7F5DB4", "s"),
        ("Ensemble WBF",   "07_ensemble_wbf",         "#E0A458", "D"),
        ("Ensemble NMS",   "08_ensemble_nms",         "#D2792E", "D"),
    ]
    pts = [(name, unified[sd]["inference_ms_per_image"], unified[sd]["map50"], c, mk)
           for name, sd, c, mk in spec if "map50" in unified.get(sd, {})]
    base_map50 = unified["01_yolo26s_baseline"]["map50"]
    ms_all = [p[1] for p in pts]; map_all = [p[2] for p in pts]
    # Etiket yerlesimi: (dx_pt, dy_pt, ha, ok_var_mi) — cakisan kumeler icin lider cizgi
    lbl = {
        "YOLO26s":        (12,  -3, "left",  False),
        "YOLO26m":        (12,   5, "left",  False),
        "Hybrid×":        (40,  30, "left",  True),
        "FusionMLP":      (40, -34, "left",  True),
        "Fusion+Spatial": (12,  -6, "left",  False),
        "Fusion+MCD":     (-14, 14, "right", False),
        "Fusion+Sp+MCD":  (12,  -4, "left",  False),
        "Ensemble WBF":   (48, -26, "left",  True),
        "Ensemble NMS":   (48,  22, "left",  True),
    }
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    for name, ms, mp, c, mk in pts:
        ax.scatter(ms, mp, s=250, c=c, marker=mk, edgecolor="#222",
                   linewidth=1.2, zorder=3)
        dx, dy, ha, arrow = lbl[name]
        kw = dict(xytext=(dx, dy), textcoords="offset points", fontsize=15,
                  weight="bold", ha=ha, va="center")
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-", color="#888", lw=1.0)
        ax.annotate(name, (ms, mp), **kw)
    # baseline referans cizgisi
    x_max = max(ms_all) * 1.15
    ax.axhline(base_map50, color="#999", linestyle=":", linewidth=1.2)
    ax.text(x_max * 0.9, base_map50, " s baseline", fontsize=14, color="#777", va="center")
    ax.set_xlabel("Inference time (ms/image)", fontsize=LBL_FS)
    ax.set_ylabel("mAP@0.5", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlim(min(ms_all) * 0.5, x_max)
    ax.set_ylim(min(map_all) - 0.015, max(map_all) + 0.011)
    plt.tight_layout()
    out = FIG / "fig_pareto_accuracy_latency.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #1 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #2 — Recall vs YOLO guven esigi (yapisal recall tavani)
# ════════════════════════════════════════════════════════════════════════════
def _load_preds_gt(subdir, gt_name, pred_name):
    rdir = paths.RESULTS_DIR / subdir
    gt = json.load(open(rdir / gt_name))
    preds = json.load(open(rdir / pred_name))
    # GT kutu sayisi (image_id -> list of boxes)
    gt_by_img = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        gt_by_img.setdefault(a["image_id"], []).append([x, y, x+w, y+h])
    pr_by_img = {}
    for p in preds:
        x, y, w, h = p["bbox"]
        pr_by_img.setdefault(p["image_id"], []).append((p["score"], [x, y, x+w, y+h]))
    return gt_by_img, pr_by_img


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0


def fig_recall_vs_conf():
    fig, ax = plt.subplots(figsize=(9, 6))
    for key, mk in [("01s_YOLOv26s", "-"), ("01m_YOLOv26m", "--")]:
        e = EXPS[key]
        gt_by_img, pr_by_img = _load_preds_gt(e["dir"], e["gt"], e["pred"])
        total_gt = sum(len(v) for v in gt_by_img.values())
        threshs = np.linspace(0.0, 0.9, 46)
        recalls = []
        for t in threshs:
            tp_imgs = 0
            matched = 0
            for img_id, gts in gt_by_img.items():
                preds = [b for (s, b) in pr_by_img.get(img_id, []) if s >= t]
                used = set()
                for g in gts:
                    best, bj = 0.5, -1
                    for j, pb in enumerate(preds):
                        if j in used:
                            continue
                        i = _iou(g, pb)
                        if i >= best:
                            best, bj = i, j
                    if bj >= 0:
                        used.add(bj); matched += 1
            recalls.append(matched / total_gt if total_gt else 0)
        ax.plot(threshs, recalls, mk, linewidth=2.2, color=e["color"],
                label=key.split("_")[1].replace("YOLOv26", "YOLO26"))
    ax.axvline(0.10, color="#D2792E", linestyle=":", linewidth=2.0)
    ax.text(0.125, 0.18, "hybrid operating\nthreshold (conf=0.10)",
            fontsize=ANNOT_FS, color="#B5601F")
    ax.set_xlabel("YOLO confidence threshold", fontsize=LBL_FS)
    ax.set_ylabel("Recall @ IoU=0.5", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.legend(fontsize=LEG_FS, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG / "fig_recall_vs_confidence.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #2 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #3 — Precision-Recall egrileri (s, m, WBF, NMS) @ IoU=0.5
# ════════════════════════════════════════════════════════════════════════════
def fig_pr_curves():
    rc = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(10, 6.6))
    for key in ["01s_YOLOv26s", "01m_YOLOv26m", "07_WBF", "08_NMS"]:
        e = EXPS[key]; st = CURVE_STYLE[key]
        ev = _coco_eval(e["dir"], e["gt"], e["pred"])
        pr = ev.eval["precision"][0, :, 0, 0, 2]  # IoU=0.5, class0, area=all, maxDet=100
        pr = np.where(pr > -1, pr, 0)
        ax.plot(rc, pr, linewidth=3.0, color=st["color"], linestyle=st["ls"],
                label=st["label"])
    ax.set_xlabel("Recall", fontsize=LBL_FS)
    ax.set_ylabel("Precision", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=LEG_FS, loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG / "fig_pr_curves.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #3 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #6 — AP vs IoU esigi (NMS/WBF lokalizasyon nuansi)
# ════════════════════════════════════════════════════════════════════════════
def fig_ap_vs_iou():
    iou_th = np.linspace(0.5, 0.95, 10)
    fig, ax = plt.subplots(figsize=(10, 6.6))
    for key in ["01s_YOLOv26s", "01m_YOLOv26m", "07_WBF", "08_NMS"]:
        e = EXPS[key]; st = CURVE_STYLE[key]
        ev = _coco_eval(e["dir"], e["gt"], e["pred"])
        aps = []
        for i in range(10):
            p = ev.eval["precision"][i, :, 0, 0, 2]
            aps.append(float(np.mean(p[p > -1])) if (p > -1).any() else 0)
        ax.plot(iou_th, aps, linestyle=st["ls"], marker=st["marker"],
                linewidth=2.8, markersize=9, color=st["color"], label=st["label"])
    ax.set_xlabel("IoU threshold", fontsize=LBL_FS)
    ax.set_ylabel("Average Precision (AP)", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.legend(fontsize=LEG_FS, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG / "fig_ap_vs_iou.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #6 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #7 — Lezyon konum isi haritasi (test seti GT merkezleri)
# ════════════════════════════════════════════════════════════════════════════
def fig_spatial_heatmap():
    import cv2
    lbl_dir = paths.DATA_DIR / "labels" / "test"
    img_dir = paths.DATA_DIR / "images" / "test"
    G = 64
    heat = np.zeros((G, G))
    for f in lbl_dir.glob("*.txt"):
        for line in open(f):
            parts = line.split()
            if len(parts) != 5:
                continue
            _, xc, yc, bw, bh = map(float, parts)
            ix = min(G-1, int(xc*G)); iy = min(G-1, int(yc*G))
            heat[iy, ix] += 1
    from scipy.ndimage import gaussian_filter
    heat = gaussian_filter(heat, sigma=2)
    heat = heat / heat.max() if heat.max() > 0 else heat

    # Arka plan icin ornek bir rontgen sec (cok lezyonlu, temsili)
    bg_path = None
    best = -1
    for f in sorted(img_dir.glob("*.jpg")):
        lf = lbl_dir / f.with_suffix(".txt").name
        n = sum(1 for _ in open(lf)) if lf.exists() else 0
        if n > best:
            best, bg_path = n, f
    bg = cv2.cvtColor(cv2.imread(str(bg_path)), cv2.COLOR_BGR2RGB)
    Hh, Ww = bg.shape[:2]

    # Isi haritasini goruntu boyutuna olcekle
    heat_full = cv2.resize(heat, (Ww, Hh), interpolation=cv2.INTER_CUBIC)

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.imshow(bg, extent=[0, 1, 1, 0], aspect="auto")
    im = ax.imshow(heat_full, extent=[0, 1, 1, 0], cmap="jet",
                   alpha=0.5, interpolation="bilinear", aspect="auto")
    ax.set_xlabel("Normalized x (image width)", fontsize=LBL_FS)
    ax.set_ylabel("Normalized y (height)", fontsize=LBL_FS)
    ax.set_xticks([0.0, 0.5, 1.0]); ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(labelsize=TICK_FS)
    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
    cb.set_label("Lesion density (norm.)", fontsize=18)
    cb.ax.tick_params(labelsize=TICK_FS)
    plt.tight_layout()
    out = FIG / "fig_spatial_heatmap.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #7 {out.name}  (arka plan: {bg_path.name})")


# ════════════════════════════════════════════════════════════════════════════
# #8 — Lezyon boyut dagilimi (kucuk nesne zorlugu)
# ════════════════════════════════════════════════════════════════════════════
def fig_size_distribution():
    from PIL import Image
    lbl_dir = paths.DATA_DIR / "labels" / "test"
    img_dir = paths.DATA_DIR / "images" / "test"
    # COCO kucuk/orta/buyuk esikleri piksel^2 cinsinden. Etiketler on islenmis (kirpilmis)
    # goruntuye gore normalize oldugu icin her goruntunun gercek boyutu kullanilir.
    areas = []
    for f in lbl_dir.glob("*.txt"):
        img_path = img_dir / f.with_suffix(".jpg").name
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        for line in open(f):
            parts = line.split()
            if len(parts) != 5:
                continue
            _, xc, yc, bw, bh = map(float, parts)
            areas.append((bw*W) * (bh*H))
    areas = np.array(areas)
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.hist(np.sqrt(areas), bins=40, color="#5A86B8", edgecolor="#222", alpha=0.85)
    ax.axvline(32, color="#2ECC40", linestyle="--", linewidth=2.4, label="small/medium (32 px)")
    ax.axvline(96, color="#FF4136", linestyle="--", linewidth=2.4, label="medium/large (96 px)")
    pct_small = (areas < 32**2).mean()*100
    pct_med = ((areas >= 32**2) & (areas < 96**2)).mean()*100
    ax.text(0.975, 0.46, f"small: {pct_small:.0f}%\nmedium: {pct_med:.0f}%\nlarge: {100-pct_small-pct_med:.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=ANNOT_FS,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999"))
    ax.set_xlabel("Lesion size  √area (pixels)", fontsize=LBL_FS)
    ax.set_ylabel("Count", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.legend(fontsize=16, loc="upper right", framealpha=0.95)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG / "fig_lesion_size_dist.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #8 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #5 — Paired bootstrap delta dagilimi (ensemble - m anlamliligi)
# ════════════════════════════════════════════════════════════════════════════
def fig_bootstrap_delta():
    jf = paths.RESULTS_DIR / "paired_bootstrap_08_ensemble_nms_vs_01_yolo26m_baseline.json"
    d = json.load(open(jf))
    deltas = np.array(d.get("deltas", []))
    if len(deltas) == 0:
        print("  #5 ATLANDI: deltas henuz kayitli degil.")
        return
    lo, hi = d["delta_ci95_lo"], d["delta_ci95_hi"]
    mean = d["delta_mean"]
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.hist(deltas, bins=40, color="#D2792E", edgecolor="#222", alpha=0.85)
    ax.axvline(0, color="#333", linestyle="-", linewidth=2.2, label="no difference (Δ=0)")
    ax.axvline(mean, color="#2ECC40", linestyle="--", linewidth=2.4,
               label=f"mean Δ = {mean:+.4f}")
    ax.axvspan(lo, hi, color="#FFD27F", alpha=0.35, label="95% CI")
    ax.set_xlabel("Δ mAP@0.5  (NMS Ensemble − YOLO26m)", fontsize=LBL_FS)
    ax.set_ylabel("Bootstrap count", fontsize=LBL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_xlim(left=-0.004)
    ax.legend(fontsize=16, loc="upper left", framealpha=0.95)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG / "fig_bootstrap_delta.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #5 {out.name}")


# ════════════════════════════════════════════════════════════════════════════
# #9 — On isleme oncesi/sonrasi (ham vs crop+CLAHE) yan yana
# ════════════════════════════════════════════════════════════════════════════
def fig_preprocessing():
    import cv2
    import config
    import image_augmentation as ia

    raw_dir = paths.IMAGES_DIR
    # data/images/test icindeki bir goruntunun ham karsiligini sec
    test_imgs = sorted((paths.DATA_DIR / "images" / "test").glob("*.jpg"))
    stem = None
    for p in test_imgs:
        if (raw_dir / p.name).exists():
            stem = p.name
            break
    if stem is None:
        print("  #9 ATLANDI: eslesen ham goruntu bulunamadi.")
        return

    raw = cv2.cvtColor(cv2.imread(str(raw_dir / stem)), cv2.COLOR_BGR2RGB)
    # On isleme: kenar kirpma -> CLAHE (egitimle ayni zincir)
    cropped, _ = ia.crop_image_and_labels(cv2.imread(str(raw_dir / stem)), [], **config.CROP)
    proc = cv2.cvtColor(ia.apply_clahe(cropped, **config.CLAHE), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].imshow(raw); axes[0].set_title("Original", fontsize=22, weight="bold")
    axes[1].imshow(proc); axes[1].set_title("Preprocessed (crop + CLAHE)",
                                            fontsize=22, weight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out = FIG / "fig_preprocessing.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #9 {out.name}  (goruntu: {stem})")


# ════════════════════════════════════════════════════════════════════════════
# #10 — Augmentation teknikleri (her biri etiketli)
# ════════════════════════════════════════════════════════════════════════════
def fig_augmentation():
    import cv2
    import config
    import image_augmentation as ia

    # On islenmis bir test goruntusunu baz al (egitim augmentasyonu bu girdilere uygulanir)
    test_imgs = sorted((paths.DATA_DIR / "images" / "test").glob("*.jpg"))
    base_path = test_imgs[0]
    base = cv2.imread(str(base_path))
    cfg = config.AUG

    def rgb(im):
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    rot, _   = ia.rotate_image_and_labels(base.copy(), [], cfg["rotation_range"])      # +10°
    scl, _   = ia.scale_image_and_labels(base.copy(), [], cfg["scale_range"][1])       # ×1.10
    flp, _   = ia.flip_image_and_labels(base.copy(), [])                               # yatay flip
    nse      = ia.add_gaussian_noise(base.copy(), cfg["noise_std"])                    # std=10

    top = [
        (rgb(base), "Original"),
        (rgb(rot),  f"Rotation (+{cfg['rotation_range']}°)"),
        (rgb(scl),  f"Scale (×{cfg['scale_range'][1]})"),
    ]
    bottom = [
        (rgb(flp),  "Horizontal Flip"),
        (rgb(nse),  f"Gaussian Noise (std={cfg['noise_std']})"),
    ]

    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(2, 6)
    # Ust satir: 3 panel tam genislik (her biri 2 sutun)
    top_axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
                fig.add_subplot(gs[0, 4:6])]
    # Alt satir: 2 panel ortalanmis (sutun 1-3 ve 3-5; kenarlarda bosluk)
    bot_axes = [fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]

    for ax, (im, title) in zip(top_axes, top):
        ax.imshow(im); ax.set_title(title, fontsize=17, weight="bold"); ax.axis("off")
    for ax, (im, title) in zip(bot_axes, bottom):
        ax.imshow(im); ax.set_title(title, fontsize=17, weight="bold"); ax.axis("off")
    plt.tight_layout()
    out = FIG / "fig_augmentation.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  #10 {out.name}  (goruntu: {base_path.name})")


if __name__ == "__main__":
    print("Ek gorseller uretiliyor:")
    fig_pareto()
    fig_pr_curves()
    fig_ap_vs_iou()
    fig_spatial_heatmap()
    fig_size_distribution()
    fig_bootstrap_delta()
    fig_recall_vs_conf()   # en yavas, sona
    print("Tamamlandi.")
