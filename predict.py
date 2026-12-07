import cv2
from pathlib import Path
from ultralytics import YOLO

import config
from image_augmentation import apply_clahe, crop_image_and_labels


def _preprocess(image_path):
    """Eğitimle tutarlı ön işleme: kenar kırpma → CLAHE."""
    img = cv2.imread(str(image_path))
    img, _ = crop_image_and_labels(img, [], **config.CROP)
    return apply_clahe(img, **config.CLAHE)


def predict_single(model_path, image_path, output_dir, conf=0.25):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    img = _preprocess(image_path)
    results = model.predict(
        source=img,
        conf=conf,
        save=True,
        project=str(output_dir),
        name="predict",
    )
    return results


def predict_directory(model_path, images_dir, output_dir, conf=0.25):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    img_paths = sorted(Path(images_dir).glob("*.jpg"))
    all_results = []
    for img_path in img_paths:
        img = _preprocess(img_path)
        results = model.predict(
            source=img,
            conf=conf,
            save=True,
            project=str(output_dir),
            name="predict_batch",
        )
        all_results.extend(results)

    print(f"Tahmin tamamlandi: {len(all_results)} goruntu islendi.")
    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO26 periapical lesion inference")
    parser.add_argument("--model", required=True, help="best.pt yolu")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="Tek bir panoramik goruntu")
    src.add_argument("--dir", help="Goruntu klasoru (*.jpg)")
    parser.add_argument("--out", default="results/predict", help="Cikti klasoru")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    if args.image:
        predict_single(args.model, args.image, args.out, conf=args.conf)
    else:
        predict_directory(args.model, args.dir, args.out, conf=args.conf)
