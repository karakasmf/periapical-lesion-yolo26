# -*- coding: utf-8 -*-
"""Figures for the paper: pipeline diagram, mAP@0.5 with bootstrap CIs, sample detections.

All numbers are read from the results/ folder (run the evaluation scripts first)."""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

import paths

FIG_DIR = paths.RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _unified_metrics():
    """Metrics of all experiments, written by unified_eval.py (results/unified_metrics.json)."""
    f = paths.RESULTS_DIR / "unified_metrics.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} bulunamadi; once  python unified_eval.py  calistirin.")
    with open(f) as fh:
        return json.load(fh)


# ════════════════════════════════════════════════════════════════════════════
# Sekil 1 — Pipeline diyagrami (semantik)
# ════════════════════════════════════════════════════════════════════════════
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, text, color):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                           linewidth=1.4, edgecolor="#222", facecolor=color)
        ax.add_patch(b)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=9, weight="bold", wrap=True)

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                            mutation_scale=14, linewidth=1.3, color="#333")
        ax.add_patch(a)

    # Girdi -> on isleme
    box(1, 26, 15, 9, "Panoramic\nRadiograph", "#E8EEF7")
    box(19, 26, 16, 9, "Preprocessing\n(10% crop\n+ CLAHE)", "#D6E4F0")
    arrow(16, 30.5, 19, 30.5)

    # YOLOv26s ve m
    box(40, 32, 18, 8, "YOLO26s", "#CDE8D5")
    box(40, 20, 18, 8, "YOLO26m", "#CDE8D5")
    arrow(35, 30.5, 40, 35.5)
    arrow(35, 30.5, 40, 24)

    # Ensemble
    box(64, 26, 16, 9, "Ensemble\n(WBF / NMS)", "#F7E2C0")
    arrow(58, 35.5, 64, 31)
    arrow(58, 24, 64, 29)

    # Sonuc
    box(84, 26, 14, 9, "Lesion\nDetection", "#F3CFCF")
    arrow(80, 30.5, 84, 30.5)

    # Hibrit dal (alt) — YALNIZCA YOLOv26s onerilerini kullanir
    box(40, 5, 18, 8, "Xception\nRe-scoring", "#E5D4F0")
    box(64, 5, 16, 8, "FusionMLP", "#E5D4F0")
    # YOLOv26s sol-alt kosesinden sola, asagi, sonra Xception'a (YOLOv26m'i atla)
    ax.plot([40, 37, 37], [33, 33, 9], color="#7B5EA7", linewidth=1.3, linestyle=":")
    arrow(37, 9, 40, 9)
    ax.text(33.5, 21, "YOLO26s\nonly", ha="center", fontsize=7,
            style="italic", color="#7B5EA7")
    arrow(58, 9, 64, 9)
    ax.text(70, 1.5, "Hybrid branch", ha="center",
            fontsize=8, style="italic", color="#555")

    plt.tight_layout()
    out = FIG_DIR / "fig1_pipeline.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  {out}")


# ════════════════════════════════════════════════════════════════════════════
# Sekil 2 — mAP@0.5 karsilastirmasi + bootstrap CI
# ════════════════════════════════════════════════════════════════════════════
def fig_map_ci():
    ci_file = paths.RESULTS_DIR / "bootstrap_ci.json"
    ci = json.load(open(ci_file)) if ci_file.exists() else {}

    labels = ["YOLO26s", "YOLO26m", "Ensemble\nWBF", "Ensemble\nNMS"]
    keys   = ["01s_YOLO26s", "01m_YOLO26m", "07_WBF", "08_NMS"]
    subdirs = ["01_yolo26s_baseline", "01_yolo26m_baseline", "07_ensemble_wbf", "08_ensemble_nms"]
    unified = _unified_metrics()
    means  = [unified[s]["map50"] for s in subdirs]
    colors = ["#7FA8D0", "#5A86B8", "#E0A458", "#D2792E"]

    los, his = [], []
    for k, m in zip(keys, means):
        if k in ci:
            los.append(m - ci[k]["ci95_lo"]); his.append(ci[k]["ci95_hi"] - m)
        else:
            los.append(0); his.append(0)

    fig, ax = plt.subplots(figsize=(10, 6.2))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=[los, his], capsize=6, color=colors,
                  edgecolor="#222", linewidth=1.1, error_kw={"elinewidth": 1.3})
    # Deger etiketleri ust hata cubugunun uzerine yerlestirilir (okunabilirlik)
    for xi, m, hi in zip(x, means, his):
        ax.text(xi, m + hi + 0.010, f"{m:.4f}", ha="center", fontsize=22, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=22)
    ax.set_ylabel("mAP@0.5", fontsize=23)
    ax.tick_params(axis="y", labelsize=20)
    ax.set_ylim(0.55, 0.80)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = FIG_DIR / "fig2_map_ci.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  {out}")


# ════════════════════════════════════════════════════════════════════════════
# Sekil 3 — Ornek tespitler (GT vs YOLO26m, conf=0.25)
# ════════════════════════════════════════════════════════════════════════════
def _read_gt(lbl_path, w, h):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in open(lbl_path):
        parts = line.split()
        if len(parts) != 5:
            continue
        _, xc, yc, bw, bh = map(float, parts)
        boxes.append([(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h])
    return boxes


def fig_samples():
    from ultralytics import YOLO as UltralyticsYOLO
    model = UltralyticsYOLO(str(paths.MODELS_DIR / "yolo26m" / "best.pt"))
    test_img = paths.DATA_DIR / "images" / "test"
    test_lbl = paths.DATA_DIR / "labels" / "test"

    # GT'si olan ilk 6 goruntuyu sec (2x3 izgara)
    chosen = []
    for img_path in sorted(test_img.glob("*.jpg")):
        lbl = test_lbl / img_path.with_suffix(".txt").name
        gt = _read_gt(lbl, 1, 1)
        if gt:
            chosen.append(img_path)
        if len(chosen) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, img_path in zip(axes.flat, chosen):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)

        # GT — yesil (Ground Truth)
        for x1, y1, x2, y2 in _read_gt(test_lbl / img_path.with_suffix(".txt").name, w, h):
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                   edgecolor="#2ECC40", linewidth=2.0))
        # Tahmin — kirmizi (Prediction)
        preds = model.predict(str(img_path), conf=0.25, verbose=False)[0]
        for b, s in zip(preds.boxes.xyxy.cpu().numpy(), preds.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = b
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                   edgecolor="#FF4136", linewidth=1.6, linestyle="--"))
            ax.text(x1, y1-5, f"{s:.2f}", color="#FF4136", fontsize=22, weight="bold")
        ax.set_title(img_path.name, fontsize=23)
        ax.axis("off")

    # Ingilizce gosterge (legend)
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#2ECC40", lw=2.0, label="Ground Truth (GT)"),
        Line2D([0], [0], color="#FF4136", lw=1.6, linestyle="--", label="Prediction"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               fontsize=22, frameon=False, bbox_to_anchor=(0.5, -0.01))
    plt.subplots_adjust(hspace=0.12, wspace=0.05)
    plt.tight_layout(rect=[0, 0.04, 1, 1], h_pad=0.4)
    out = FIG_DIR / "fig3_samples.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  {out}")


if __name__ == "__main__":
    print("Sekiller uretiliyor:")
    fig_pipeline()
    fig_map_ci()
    fig_samples()
    print("Tamamlandi.")
