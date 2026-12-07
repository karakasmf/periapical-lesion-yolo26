"""
Pascal VOC XML -> YOLO format converter.
Orijinal Mendeley annotasyonlari (XML) -> YOLO txt formatina ceviri.

Kaynak : PANORAMIC_DATASET_DIR / original_annots   (XML dosyalari)
Hedef  : PANORAMIC_DATASET_DIR / original_annots_yolo  (txt dosyalari)

Kullanim:
    python convert_to_yolo.py
    python convert_to_yolo.py --src <xml_klasoru> --dst <cikti_klasoru>

YOLO satir formati: <class_id> <x_center> <y_center> <width> <height>  (normalize 0-1)
Siniflar: 3, 4, 5 (orijinal haliyle saklanir; remap icin main.py --only-remap kullan)
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import paths


def convert(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped   = 0

    xml_files = list(src_dir.glob("*.xml"))
    if not xml_files:
        print(f"[!] {src_dir} icinde XML dosyasi bulunamadi.")
        return

    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size  = root.find("size")
        img_w = float(size.find("width").text)
        img_h = float(size.find("height").text)

        objects = root.findall("object")
        if not objects:
            skipped += 1
            continue

        lines = []
        for obj in objects:
            class_id = obj.find("name").text.strip()
            bb       = obj.find("bndbox")
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)

            x_center = (xmin + xmax) / 2.0 / img_w
            y_center = (ymin + ymax) / 2.0 / img_h
            width    = (xmax - xmin) / img_w
            height   = (ymax - ymin) / img_h

            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        out_path = dst_dir / (xml_path.stem + ".txt")
        with open(out_path, "w") as f:
            f.write("\n".join(lines))
        converted += 1

    print(f"Tamamlandi: {converted} dosya donusturuldu, {skipped} dosya atlandi (nesnesiz).")
    print(f"Cikti: {dst_dir}")


def main():
    parser = argparse.ArgumentParser(description="Pascal VOC XML -> YOLO txt converter")
    parser.add_argument("--src", default=None,
                        help="XML kaynak klasoru (varsayilan: PANORAMIC_DATASET_DIR/original_annots)")
    parser.add_argument("--dst", default=None,
                        help="YOLO cikti klasoru (varsayilan: PANORAMIC_DATASET_DIR/original_annots_yolo)")
    args = parser.parse_args()

    src = Path(args.src) if args.src else paths._DATASET_BASE / "original_annots"
    dst = Path(args.dst) if args.dst else paths.ANNOTS_DIR   # original_annots_yolo

    print(f"Kaynak: {src}")
    print(f"Hedef : {dst}")

    if not src.exists():
        print(f"[HATA] Kaynak klasor bulunamadi: {src}")
        print("PANORAMIC_DATASET_DIR ortam degiskenini kontrol et ya da --src ile belirt.")
        return

    convert(src, dst)


if __name__ == "__main__":
    main()
