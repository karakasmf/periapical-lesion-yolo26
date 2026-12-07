import argparse
from pathlib import Path

import config
import paths
from ablation import run_summary
from dataset import (
    copy_to_split_dirs,
    create_dataset_yaml,
    get_valid_pairs,
    remap_labels,
    split_dataset,
)
from evaluate import evaluate
from image_augmentation import augment_dataset
from predict import predict_directory
from train import train


def parse_args():
    parser = argparse.ArgumentParser(description="Panoramic periapical lezyon YOLO26 pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-remap",    action="store_true")
    group.add_argument("--only-augment",  action="store_true")
    group.add_argument("--only-split",    action="store_true")
    group.add_argument("--only-train",    action="store_true")
    group.add_argument("--only-eval",     action="store_true")
    group.add_argument("--only-predict",  action="store_true")
    group.add_argument("--summary",       action="store_true",
                       help="Tum results/ dizinlerini karsilastirma tablosu olarak goster")
    parser.add_argument("--skip-augment", action="store_true")
    parser.add_argument("--conf",         type=float, default=0.25)
    parser.add_argument("--model",        type=str,   default=None,
                        help="Config'deki modeli gecer (orn. yolo26m.pt)")
    parser.add_argument("--tta",          action="store_true",
                        help="--only-eval ile kullan: TTA ile degerlendirme")
    parser.add_argument("--aug-run",      action="store_true",
                        help="Augmentation ile egitim; modeli models/<stem>_aug/ altina kaydeder")
    parser.add_argument("--multiclass",   action="store_true",
                        help="PAI 3/4/5 siniflarini birlestirmeden (nc=3) calistirir; "
                             "ayri data_multiclass/ ve models/<stem>_multiclass/ dizini kullanir")
    return parser.parse_args()


def _find_best_pt(models_dir):
    p = Path(models_dir) / "best.pt"
    if p.exists():
        return p
    candidates = list(Path(models_dir).glob("**/best.pt"))
    if not candidates:
        raise FileNotFoundError(f"best.pt bulunamadi: {models_dir}")
    return candidates[0]


def step_remap():
    mapping = ", ".join(f"{k}->{v}" for k, v in config.CLASS_MAP.items())
    print(f"\n[1/5] Class ID remap ({mapping})...")
    remap_labels(paths.ANNOTS_DIR, paths.REMAPPED_ANNOTS_DIR, config.CLASS_MAP)


def step_split():
    print("\n[2/5] Dataset split (train/val/test) + CLAHE preprocessing...")
    pairs     = get_valid_pairs(paths.IMAGES_DIR, paths.REMAPPED_ANNOTS_DIR)
    split     = split_dataset(pairs, config.SPLIT, seed=config.SPLIT_SEED)
    copy_to_split_dirs(split, paths.DATA_DIR, crop_cfg=config.CROP, clahe_cfg=config.CLAHE)
    yaml_path = create_dataset_yaml(paths.DATA_DIR, config.CLASS_NAMES)
    return yaml_path


def step_augment():
    print("\n[3/5] Augmentation (yalnizca train seti)...")
    train_img_dir = paths.DATA_DIR / "images" / "train"
    train_lbl_dir = paths.DATA_DIR / "labels" / "train"
    augment_dataset(
        images_dir=train_img_dir,
        annots_dir=train_lbl_dir,
        out_img_dir=train_img_dir,
        out_lbl_dir=train_lbl_dir,
        cfg=config.AUG,
    )


def step_train(yaml_path):
    print(f"\n[4/5] Egitim ({config.TRAIN['model']})...")
    train(config.TRAIN, yaml_path, paths.BASELINE_MODELS_DIR)


_TTA_DIRS = {
    "yolo26s": paths.RESULTS_DIR / "08_yolo26s_tta",
    "yolo26m": paths.RESULTS_DIR / "09_yolo26m_tta",
}


def step_evaluate(yaml_path, tta=False):
    stem       = Path(config.TRAIN["model"]).stem
    results_dir = _TTA_DIRS.get(stem, paths.RESULTS_DIR / f"{stem}_tta") if tta \
                  else paths.BASELINE_RESULTS_DIR
    label = f"TTA — {stem}" if tta else stem
    print(f"\nDegerlendirme ({label})...")
    model_path = _find_best_pt(paths.BASELINE_MODELS_DIR)
    evaluate(model_path, yaml_path, results_dir, split="test", tta=tta)


def step_predict(conf):
    print("\nTahmin...")
    model_path   = _find_best_pt(paths.BASELINE_MODELS_DIR)
    test_img_dir = paths.DATA_DIR / "images" / "test"
    predict_directory(model_path, test_img_dir, paths.RESULTS_DIR, conf=conf)


def main():
    args = parse_args()

    if args.model:
        config.TRAIN["model"] = args.model
        _stem = Path(args.model).stem
        paths.BASELINE_MODELS_DIR  = paths.MODELS_DIR  / _stem
        paths.BASELINE_RESULTS_DIR = paths.RESULTS_DIR / f"01_{_stem}_baseline"
        print(f"[Model override] {args.model}  →  {paths.BASELINE_MODELS_DIR}")

    # Augmentation ile eğitimde ayrı kayıt dizini (ör. --aug-run)
    if getattr(args, 'aug_run', False):
        _stem = Path(config.TRAIN["model"]).stem
        paths.BASELINE_MODELS_DIR  = paths.MODELS_DIR  / f"{_stem}_aug"
        paths.BASELINE_RESULTS_DIR = paths.RESULTS_DIR / f"01_{_stem}_aug_baseline"
        print(f"[Aug run] Model kaydedilecek: {paths.BASELINE_MODELS_DIR}")

    # PAI 3/4/5 siniflarini birlestirmeden (nc=3) calistirmak icin ayri profil (ör. --multiclass)
    if args.multiclass:
        config.CLASS_MAP   = config.MULTICLASS["class_map"]
        config.CLASS_NAMES = config.MULTICLASS["class_names"]
        _stem = Path(config.TRAIN["model"]).stem
        paths.REMAPPED_ANNOTS_DIR  = paths._DATASET_BASE / "original_annots_yolo_multiclass"
        paths.DATA_DIR             = paths.PROJECT_DIR / "data_multiclass"
        paths.BASELINE_MODELS_DIR  = paths.MODELS_DIR  / f"{_stem}_multiclass"
        paths.BASELINE_RESULTS_DIR = paths.RESULTS_DIR / f"{_stem}_multiclass"
        print(f"[Multiclass run] Siniflar birlestirilmeden egitilecek: {config.CLASS_NAMES}")
        print(f"[Multiclass run] Veri: {paths.DATA_DIR}  Model: {paths.BASELINE_MODELS_DIR}  Sonuc: {paths.BASELINE_RESULTS_DIR}")

    yaml_path = paths.DATA_DIR / "dataset.yaml"

    if args.summary:
        run_summary()
    elif args.only_remap:
        step_remap()
    elif args.only_split:
        step_split()
    elif args.only_augment:
        step_augment()
    elif args.only_train:
        step_train(yaml_path)
    elif args.only_eval:
        step_evaluate(yaml_path, tta=args.tta)
    elif args.only_predict:
        step_predict(args.conf)
    else:
        step_remap()
        yaml_path = step_split()
        if not args.skip_augment:
            step_augment()
        step_train(yaml_path)
        step_evaluate(yaml_path)


if __name__ == "__main__":
    main()
