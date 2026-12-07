"""
Tüm results/*/metrics.json dosyalarını okuyup karşılaştırma tablosu basar
ve results/summary.txt dosyasına kaydeder.

Kullanım:
    python main.py --summary
"""

import json
from datetime import datetime
from pathlib import Path

import paths

LABELS = {
    "01_yolo26s_baseline":       "01  YOLOv26s Baseline",
    "01_yolo26m_baseline":       "01  YOLOv26m Baseline",
    "02_hybrid_multiply":        "02  Hybrid: YOLO × Xception",
    "03_hybrid_mlp":             "03  Hybrid: FusionMLP",
    "04_hybrid_mlp_spatial":     "04  FusionMLP + Spatial Prior",
    "05_hybrid_mlp_mcdropout":   "05  FusionMLP + MC Dropout",
    "06_hybrid_full":            "06  FusionMLP + Spatial + MC Dropout",
    "07_ensemble_wbf":           "07  Ensemble WBF  (s + m)",
    "08_ensemble_nms":           "08  Ensemble NMS  (s + m)",
}


def _load(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def run_summary(results_dir: Path = paths.RESULTS_DIR):
    entries = []
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        m = _load(d / "metrics.json")
        if m is None:
            continue
        label = LABELS.get(d.name, d.name)
        entries.append((label, m))

    if not entries:
        print("[!] Hic sonuc bulunamadi.")
        return

    # baseline: yolo26s, yoksa ilk entry
    baseline_map50 = next(
        (m.get("map50", 0.0) for lbl, m in entries if "yolo26s" in lbl),
        entries[0][1].get("map50", 0.0),
    )

    has_time = any("inference_ms_per_image" in m for _, m in entries)

    # sutun genislikleri
    name_w = max(len(e[0]) for e in entries) + 2
    sep    = "=" * (name_w + 52 + (10 if has_time else 0))
    dash   = "-" * len(sep)

    lines = []
    lines.append(f"Olusturulma: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(sep)
    lines.append("  DENEY KARSILASTIRMA TABLOSU")
    lines.append(sep)

    hdr = f"  {'Deney':<{name_w}} {'mAP@0.5':>8} {'mAP':>8} {'P':>7} {'R':>7} {'Δ mAP':>7}"
    if has_time:
        hdr += f" {'ms/img':>8}"
    lines.append(hdr)
    lines.append(dash)

    for label, m in entries:
        map50 = m.get("map50", 0.0)
        delta = map50 - baseline_map50
        delta_str = f"{delta:>+7.4f}" if label != entries[0][0] else f"{'—':>7}"
        row = (
            f"  {label:<{name_w}} "
            f"{map50:>8.4f} "
            f"{m.get('map', 0.0):>8.4f} "
            f"{m.get('mp', 0.0):>7.4f} "
            f"{m.get('mr', 0.0):>7.4f} "
            f"{delta_str}"
        )
        if has_time:
            ms = m.get("inference_ms_per_image", None)
            row += f" {ms:>8.1f}" if ms is not None else f" {'—':>8}"
        unc = m.get("uncertainty_mean")
        if unc is not None:
            row += f"  unc={unc:.4f}"
        lines.append(row)

    lines.append(sep)

    # eksik sonuclar
    found_dirs = {d.name for d in results_dir.iterdir() if d.is_dir()}
    missing = [name for name in LABELS if name not in found_dirs]
    if missing:
        lines.append("")
        for name in missing:
            lines.append(f"  [?] Henuz yok: {LABELS[name]}")

    output = "\n".join(lines)
    print(f"\n{output}")

    out_file = results_dir / "summary.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(output + "\n")
    print(f"\nKayit: {out_file}")
