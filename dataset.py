import random
import shutil
import yaml
import cv2
from pathlib import Path

from image_augmentation import apply_clahe, crop_image_and_labels


def remap_labels(src_dir, dst_dir, class_map):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for lbl_file in src_dir.glob("*.txt"):
        lines = []
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    old_id = int(parts[0])
                    new_id = class_map.get(old_id, old_id)
                    lines.append(f"{new_id} {' '.join(parts[1:])}")
        with open(dst_dir / lbl_file.name, "w") as f:
            f.write("\n".join(lines))
        count += 1

    print(f"Remap tamamlandi: {count} etiket dosyasi -> {dst_dir}")
    return count


def get_valid_pairs(images_dir, annots_dir):
    images_dir = Path(images_dir)
    annots_dir = Path(annots_dir)

    pairs = []
    for lbl in sorted(annots_dir.glob("*.txt")):
        img = images_dir / lbl.name.replace(".txt", ".jpg")
        if img.exists():
            pairs.append((img, lbl))

    print(f"Gecerli cift sayisi: {len(pairs)}")
    return pairs


def split_dataset(pairs, ratios, seed=42):
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_val  = int(n * ratios["val"])
    n_test = int(n * ratios["test"])

    split = {
        "val":   shuffled[:n_val],
        "test":  shuffled[n_val:n_val + n_test],
        "train": shuffled[n_val + n_test:],
    }
    for name, p in split.items():
        print(f"  {name}: {len(p)} goruntu")
    return split


def copy_to_split_dirs(split_dict, data_dir, crop_cfg=None, clahe_cfg=None):
    data_dir = Path(data_dir)
    for split_name, pairs in split_dict.items():
        img_out = data_dir / "images" / split_name
        lbl_out = data_dir / "labels" / split_name
        if img_out.exists():
            shutil.rmtree(img_out)
        if lbl_out.exists():
            shutil.rmtree(lbl_out)
        img_out.mkdir(parents=True)
        lbl_out.mkdir(parents=True)
        for img_path, lbl_path in pairs:
            img = cv2.imread(str(img_path))
            labels = []
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        labels.append([int(parts[0])] + [float(x) for x in parts[1:]])

            if crop_cfg:
                img, labels = crop_image_and_labels(img, labels, **crop_cfg)
            if clahe_cfg:
                img = apply_clahe(img, **clahe_cfg)

            cv2.imwrite(str(img_out / img_path.name), img)
            with open(lbl_out / lbl_path.name, "w") as f:
                for lbl in labels:
                    f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")

    print(f"Dosyalar {data_dir} altina kopyalandi "
          f"(crop: {'evet' if crop_cfg else 'hayir'}, CLAHE: {'evet' if clahe_cfg else 'hayir'}).")


def create_dataset_yaml(data_dir, class_names):
    data_dir = Path(data_dir).resolve()
    cfg = {
        "path": str(data_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": class_names,
    }
    yaml_path = data_dir / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"dataset.yaml olusturuldu: {yaml_path}")
    return yaml_path
