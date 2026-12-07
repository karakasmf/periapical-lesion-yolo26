import random
import numpy as np
import cv2
from pathlib import Path


def crop_image_and_labels(img, labels, top=0.10, bottom=0.10, left=0.10, right=0.10):
    h, w = img.shape[:2]
    t = int(h * top)
    b = int(h * (1 - bottom))
    l = int(w * left)
    r = int(w * (1 - right))

    cropped = img[t:b, l:r]
    new_h, new_w = cropped.shape[:2]

    new_labels = []
    for lbl in labels:
        cls, xc, yc, bw, bh = lbl
        x1 = xc * w - bw * w / 2
        y1 = yc * h - bh * h / 2
        x2 = xc * w + bw * w / 2
        y2 = yc * h + bh * h / 2

        x1c = max(x1, l) - l
        y1c = max(y1, t) - t
        x2c = min(x2, r) - l
        y2c = min(y2, b) - t

        if x2c <= x1c or y2c <= y1c:
            continue

        new_labels.append([
            cls,
            (x1c + x2c) / 2 / new_w,
            (y1c + y2c) / 2 / new_h,
            (x2c - x1c) / new_w,
            (y2c - y1c) / new_h,
        ])

    return cropped, new_labels


def apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if len(img.shape) == 2:
        return clahe_obj.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe_obj.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _read_labels(lbl_path):
    labels = []
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                labels.append([int(parts[0])] + [float(x) for x in parts[1:]])
    return labels


def _write_labels(labels, lbl_path):
    with open(lbl_path, "w") as f:
        for lbl in labels:
            f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")


def rotate_image_and_labels(img, labels, angle):
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

    rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    new_labels = []
    for lbl in labels:
        cls, xc, yc, bw, bh = lbl
        x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
        x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        ones = np.ones((4, 1), dtype=np.float32)
        corners_h = np.hstack([corners, ones])
        rotated_corners = (M @ corners_h.T).T
        rx1, ry1 = rotated_corners[:, 0].min(), rotated_corners[:, 1].min()
        rx2, ry2 = rotated_corners[:, 0].max(), rotated_corners[:, 1].max()
        nxc = np.clip((rx1 + rx2) / 2 / w, 0, 1)
        nyc = np.clip((ry1 + ry2) / 2 / h, 0, 1)
        nbw = np.clip((rx2 - rx1) / w, 0, 1)
        nbh = np.clip((ry2 - ry1) / h, 0, 1)
        if nbw > 0 and nbh > 0:
            new_labels.append([cls, nxc, nyc, nbw, nbh])

    return rotated, new_labels


def scale_image_and_labels(img, labels, factor):
    h, w = img.shape[:2]
    new_w, new_h = int(w * factor), int(h * factor)
    scaled = cv2.resize(img, (new_w, new_h))

    canvas = np.zeros_like(img)
    ox = (w - new_w) // 2
    oy = (h - new_h) // 2

    if factor < 1.0:
        canvas[max(oy, 0):max(oy, 0) + new_h, max(ox, 0):max(ox, 0) + new_w] = scaled
    else:
        sx = max(-ox, 0)
        sy = max(-oy, 0)
        canvas = scaled[sy:sy + h, sx:sx + w]

    new_labels = []
    for lbl in labels:
        cls, xc, yc, bw, bh = lbl
        nxc = np.clip(xc * factor + (1 - factor) / 2, 0, 1)
        nyc = np.clip(yc * factor + (1 - factor) / 2, 0, 1)
        nbw = np.clip(bw * factor, 0, 1)
        nbh = np.clip(bh * factor, 0, 1)
        if nbw > 0 and nbh > 0:
            new_labels.append([cls, nxc, nyc, nbw, nbh])

    return canvas, new_labels


def flip_image_and_labels(img, labels):
    flipped = cv2.flip(img, 1)  # 1 = yatay flip
    new_labels = []
    for lbl in labels:
        cls, xc, yc, bw, bh = lbl
        new_labels.append([cls, 1.0 - xc, yc, bw, bh])
    return flipped, new_labels


def add_gaussian_noise(img, std):
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def augment_sample(img_path, lbl_path, cfg, out_img_dir, out_lbl_dir, copy_index):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    labels = _read_labels(lbl_path)

    angle = random.uniform(-cfg["rotation_range"], cfg["rotation_range"])
    img, labels = rotate_image_and_labels(img, labels, angle)

    factor = random.uniform(*cfg["scale_range"])
    img, labels = scale_image_and_labels(img, labels, factor)

    if random.random() < cfg.get("flip_prob", 0.0):
        img, labels = flip_image_and_labels(img, labels)

    if random.random() < cfg["noise_prob"]:
        img = add_gaussian_noise(img, cfg["noise_std"])

    stem = Path(img_path).stem
    out_stem = f"{stem}_aug{copy_index}"
    cv2.imwrite(str(out_img_dir / f"{out_stem}.jpg"), img)
    _write_labels(labels, out_lbl_dir / f"{out_stem}.txt")


def augment_dataset(images_dir, annots_dir, out_img_dir, out_lbl_dir, cfg):
    out_img_dir = Path(out_img_dir)
    out_lbl_dir = Path(out_lbl_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    images_dir = Path(images_dir)
    annots_dir = Path(annots_dir)

    pairs = [
        (images_dir / f.name.replace(".txt", ".jpg"), f)
        for f in annots_dir.glob("*.txt")
        if (images_dir / f.name.replace(".txt", ".jpg")).exists()
    ]

    total = 0
    for img_path, lbl_path in pairs:
        for i in range(cfg["augment_copies"]):
            augment_sample(img_path, lbl_path, cfg, out_img_dir, out_lbl_dir, i)
            total += 1

    print(f"Augmentation tamamlandi: {total} yeni goruntu olusturuldu.")
    return total
