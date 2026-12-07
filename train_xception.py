"""
İki aşamalı hibrit detector: YOLO proposal → Xception re-ranking → Öğrenilmiş Fusion.

Crop hazırlığı:
    YOLO (düşük conf) tüm görüntüleri tarar.
    Her prediction için GT ile IoU:
        IoU >= 0.5  →  pozitif crop (gerçek lezyon)
        IoU <  0.5  →  negatif crop (false positive)

Eğitim:
    1. Xception binary sınıflandırıcı: "bu crop gerçekten lezyon mu?"
    2. FusionMLP: [yolo_score, xc_prob] → final_score (öğrenilmiş füzyon)

Değerlendirme:
    YOLO (düşük conf) → crop → Xception → FusionMLP → pycocotools mAP@0.5

Ön koşul: python main.py ile YOLO eğitimini tamamlayın.

Kullanım:
    python train_xception.py                # hazırla + eğit + değerlendir
    python train_xception.py --prepare      # crop dataset yeniden oluştur
    python train_xception.py --only-train   # sadece eğit (xception + fusion)
    python train_xception.py --only-eval    # sadece değerlendir
    python train_xception.py --only-fusion  # sadece fusion MLP eğit
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from ultralytics import YOLO as UltralyticsYOLO

import paths

# ── Dizinler ───────────────────────────────────────────────────────────────────
XCEPTION_DATA_DIR    = paths.PROJECT_DIR / "data_xception"
XCEPTION_MODELS_DIR  = paths.MODELS_DIR  / "xception"

RESULTS_MULTIPLY  = paths.RESULTS_DIR / "02_hybrid_multiply"
RESULTS_MLP       = paths.RESULTS_DIR / "03_hybrid_mlp"
RESULTS_SPATIAL   = paths.RESULTS_DIR / "04_hybrid_mlp_spatial"
RESULTS_MCDROPOUT = paths.RESULTS_DIR / "05_hybrid_mlp_mcdropout"
RESULTS_FULL      = paths.RESULTS_DIR / "06_hybrid_full"

# Geriye dönük uyumluluk için (train_fusion varsayılanı)
XCEPTION_RESULTS_DIR = RESULTS_MLP

# ── Hiperparametreler ──────────────────────────────────────────────────────────
TRAIN_CFG = {
    "imgsz":         299,
    "batch_size":    16,
    "epochs_head":   10,
    "epochs_ft":     30,
    "lr_head":       1e-3,
    "lr_ft":         1e-5,
    "patience":      8,
    "iou_thresh":    0.5,
    "yolo_conf":     0.10,
    "crop_padding":  0.15,
}


# ── Yardımcı fonksiyonlar ──────────────────────────────────────────────────────

def _iou(a, b):
    """Her iki kutu [x1,y1,x2,y2] formatında."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _read_gt(lbl_path, img_w, img_h):
    """YOLO txt → piksel [x1,y1,x2,y2] listesi."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, xc, yc, bw, bh = map(float, parts)
            x1 = (xc - bw / 2) * img_w
            y1 = (yc - bh / 2) * img_h
            x2 = (xc + bw / 2) * img_w
            y2 = (yc + bh / 2) * img_h
            boxes.append([x1, y1, x2, y2])
    return boxes


def _extract_crop(img_bgr, box, padding, size):
    """Kutu etrafına padding ekleyip kırp, PIL RGB döndür."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    pw = (x2 - x1) * padding
    ph = (y2 - y1) * padding
    x1c = max(0, int(x1 - pw))
    y1c = max(0, int(y1 - ph))
    x2c = min(w, int(x2 + pw))
    y2c = min(h, int(y2 + ph))
    crop = img_bgr[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        crop = img_bgr
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb).resize((size, size))


def _find_yolo_model():
    p = paths.BASELINE_MODELS_DIR / "best.pt"
    if not p.exists():
        raise FileNotFoundError(
            f"YOLO modeli bulunamadi: {p}\n"
            "Once  python main.py  ile YOLO egitimini tamamlayin."
        )
    return p


# ── Crop dataset hazırlığı ─────────────────────────────────────────────────────

def prepare_crops(data_dir: Path = paths.DATA_DIR,
                  crops_dir: Path = XCEPTION_DATA_DIR,
                  yolo_path: Path = None,
                  cfg: dict = TRAIN_CFG):
    if yolo_path is None:
        yolo_path = _find_yolo_model()

    sentinel = crops_dir / "train" / "pos"
    if sentinel.exists():
        print(f"Crop dataset zaten mevcut: {crops_dir}")
        return

    print(f"\nYOLO modeli yukleniyor: {yolo_path.name}")
    model = UltralyticsYOLO(str(yolo_path))

    for split in ("train", "val", "test"):
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        if not img_dir.exists():
            print(f"  [!] {img_dir} bulunamadi, atlaniyor")
            continue

        pos_dir = crops_dir / split / "pos"
        neg_dir = crops_dir / split / "neg"
        pos_dir.mkdir(parents=True, exist_ok=True)
        neg_dir.mkdir(parents=True, exist_ok=True)

        pos_n = neg_n = 0
        img_paths = sorted(img_dir.glob("*.jpg"))

        for img_path in img_paths:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]

            gt_boxes  = _read_gt(lbl_dir / img_path.with_suffix(".txt").name, w, h)
            preds     = model.predict(str(img_path), conf=cfg["yolo_conf"],
                                      verbose=False)[0]
            pred_boxes = preds.boxes.xyxy.cpu().numpy() if len(preds.boxes) else []

            # Sadece YOLO tahminleri: GT crop yok — inference dağılımıyla tutarlı
            for j, pred in enumerate(pred_boxes):
                max_iou = max((_iou(pred, gt) for gt in gt_boxes), default=0.0)
                crop = _extract_crop(img_bgr, pred, cfg["crop_padding"], cfg["imgsz"])
                if max_iou >= cfg["iou_thresh"]:
                    crop.save(pos_dir / f"{img_path.stem}_tp{j}.jpg")
                    pos_n += 1
                else:
                    crop.save(neg_dir / f"{img_path.stem}_fp{j}.jpg")
                    neg_n += 1

        print(f"  [{split:5s}]  pozitif: {pos_n:4d}  negatif: {neg_n:4d}")

    print(f"Crop dataset hazir: {crops_dir}")


# ── Dataset ────────────────────────────────────────────────────────────────────

class CropDataset(Dataset):
    def __init__(self, crops_dir: Path, split: str, transform=None):
        pos = list((crops_dir / split / "pos").glob("*.jpg"))
        neg = list((crops_dir / split / "neg").glob("*.jpg"))
        self.samples  = [(p, 1) for p in pos] + [(p, 0) for p in neg]
        self.transform = transform
        print(f"  [{split:5s}]  pozitif: {len(pos):4d}  negatif: {len(neg):4d}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def _make_transform(train: bool) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    ops  = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if train:
        ops = [transforms.RandomHorizontalFlip(),
               transforms.ColorJitter(brightness=0.2, contrast=0.2)] + ops
    return transforms.Compose(ops)


def _make_loaders(crops_dir: Path, cfg: dict):
    bs = cfg["batch_size"]

    def _loader(split, train):
        ds = CropDataset(crops_dir, split, _make_transform(train))
        if train:
            labels  = [lbl for _, lbl in ds.samples]
            pos_w   = 1.0 / max(labels.count(1), 1)
            neg_w   = 1.0 / max(labels.count(0), 1)
            weights = [pos_w if l == 1 else neg_w for l in labels]
            sampler = WeightedRandomSampler(weights, len(weights))
            return DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=0)
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

    def _noaug_loader(split):
        ds = CropDataset(crops_dir, split, _make_transform(train=False))
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

    train_loader = _loader("train", True)
    val_loader   = _loader("val",   False)
    test_loader  = _loader("test",  False)
    # augmentationsiz loader sadece feature extraction icin
    train_noaug  = _noaug_loader("train")
    val_noaug    = _noaug_loader("val")
    return train_loader, val_loader, test_loader, train_noaug, val_noaug


# ── Model ──────────────────────────────────────────────────────────────────────

class XceptionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            import timm
        except ImportError:
            raise ImportError("timm kurulu degil: pip install timm")
        self.backbone = timm.create_model(
            "legacy_xception", pretrained=True, num_classes=0
        )
        self.head = nn.Sequential(
            nn.Linear(self.backbone.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.head.parameters():
            p.requires_grad_(True)

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad_(True)


# ── Fusion MLP ─────────────────────────────────────────────────────────────────

class FusionMLP(nn.Module):
    """Öğrenilmiş skor füzyonu: [yolo_score, xc_prob] → final_score."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)


# ── Eğitim ─────────────────────────────────────────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs).squeeze(1)
            loss   = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            preds   = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds == labels.long()).sum().item()
            n       += len(labels)
    return total_loss / n, correct / n


def _extract_features(backbone, loader, device):
    """Backbone'u bir kez çalıştırıp tüm feature'ları ve label'ları döndürür."""
    backbone.eval()
    all_feats, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            feats = backbone(imgs.to(device)).cpu()
            all_feats.append(feats)
            all_labels.append(labels)
    return torch.cat(all_feats), torch.cat(all_labels)


def _run_head_epoch(head, feats, labels, criterion, optimizer, device, train):
    head.train(train)
    dataset  = torch.utils.data.TensorDataset(feats, labels)
    loader   = DataLoader(dataset, batch_size=256, shuffle=train)
    total_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for f, l in loader:
            f, l = f.to(device), l.to(device)
            logits = head(f).squeeze(1)
            loss   = criterion(logits, l)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(l)
            correct    += ((torch.sigmoid(logits) >= 0.5).long() == l.long()).sum().item()
            n          += len(l)
    return total_loss / n, correct / n


def train(crops_dir: Path = XCEPTION_DATA_DIR,
          models_dir: Path = XCEPTION_MODELS_DIR,
          cfg: dict = TRAIN_CFG):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nCihaz: {device}")
    models_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, train_noaug, val_noaug = _make_loaders(crops_dir, cfg)
    model     = XceptionClassifier().to(device)
    criterion = nn.BCEWithLogitsLoss()
    best_ckpt = models_dir / "best.pt"
    best_val  = float("inf")

    # ── Phase 1: feature cache → sadece head ──────────────────────────────────
    # Augmentationsiz loader kullaniliyor: sabit feature'lar tutarli olmali
    print(f"\n[Phase 1] Feature extraction (bir kez, augmentation yok)...")
    tr_feats, tr_labels = _extract_features(model.backbone, train_noaug, device)
    vl_feats, vl_labels = _extract_features(model.backbone, val_noaug,   device)
    print(f"  Train: {tr_feats.shape}  Val: {vl_feats.shape}")

    print(f"\n[Phase 1] Head egitimi ({cfg['epochs_head']} epoch)...")
    optimizer = torch.optim.Adam(model.head.parameters(), lr=cfg["lr_head"])
    for ep in range(1, cfg["epochs_head"] + 1):
        tl, ta = _run_head_epoch(model.head, tr_feats, tr_labels, criterion, optimizer, device, True)
        vl, va = _run_head_epoch(model.head, vl_feats, vl_labels, criterion, None,      device, False)
        print(f"  Ep {ep:3d}  train {tl:.4f}/{ta:.3f}  val {vl:.4f}/{va:.3f}")
        if vl < best_val:
            best_val = vl
            torch.save(model.state_dict(), best_ckpt)

    # ── Phase 2: fine-tune ─────────────────────────────────────────────────────
    print(f"\n[Phase 2] Fine-tune ({cfg['epochs_ft']} epoch)...")
    model.unfreeze_all()
    optimizer  = torch.optim.Adam(model.parameters(), lr=cfg["lr_ft"])
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs_ft"]
    )
    no_improve = 0

    for ep in range(1, cfg["epochs_ft"] + 1):
        tl, ta = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        vl, va = _run_epoch(model, val_loader,   criterion, None,      device, False)
        print(f"  Ep {ep:3d}  train {tl:.4f}/{ta:.3f}  val {vl:.4f}/{va:.3f}")
        scheduler.step()
        if vl < best_val:
            best_val   = vl
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                print(f"  Early stopping (patience={cfg['patience']})")
                break

    print(f"\nEn iyi model: {best_ckpt}")
    train_fusion(models_dir=models_dir, results_dir=XCEPTION_RESULTS_DIR, cfg=cfg)


# ── Fusion MLP eğitimi ────────────────────────────────────────────────────────

def _collect_fusion_data(splits, data_dir, yolo, xception, transform, cfg, device):
    """Her split için (yolo_score, xc_prob, label) üçlülerini toplar."""
    pairs, labels = [], []
    for split in splits:
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w     = img_bgr.shape[:2]
            gt_boxes = _read_gt(lbl_dir / img_path.with_suffix(".txt").name, w, h)
            preds    = yolo.predict(str(img_path), conf=cfg["yolo_conf"], verbose=False)[0]
            if not len(preds.boxes):
                continue
            boxes  = preds.boxes.xyxy.cpu().numpy()
            scores = preds.boxes.conf.cpu().numpy()
            crops  = [_extract_crop(img_bgr, b, cfg["crop_padding"], cfg["imgsz"]) for b in boxes]
            tensor = torch.stack([transform(c) for c in crops]).to(device)
            with torch.no_grad():
                xc_probs = torch.sigmoid(xception(tensor).squeeze(1)).cpu().numpy()
            for box, ys, xp in zip(boxes, scores, xc_probs):
                max_iou = max((_iou(box, gt) for gt in gt_boxes), default=0.0)
                pairs.append([float(ys), float(xp)])
                labels.append(1.0 if max_iou >= cfg["iou_thresh"] else 0.0)
    return pairs, labels


def train_fusion(data_dir: Path = paths.DATA_DIR,
                 models_dir: Path = XCEPTION_MODELS_DIR,
                 results_dir: Path = XCEPTION_RESULTS_DIR,
                 cfg: dict = TRAIN_CFG):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_xception = models_dir / "best.pt"
    if not best_xception.exists():
        raise FileNotFoundError(f"Xception checkpoint bulunamadi: {best_xception}")

    yolo     = UltralyticsYOLO(str(_find_yolo_model()))
    xception = XceptionClassifier().to(device)
    xception.load_state_dict(
        torch.load(best_xception, map_location=device, weights_only=True)
    )
    xception.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("\n[Fusion MLP] Veri toplaniyor (train + val)...")
    pairs, labels = _collect_fusion_data(
        ["train", "val"], data_dir, yolo, xception, transform, cfg, device
    )
    n_pos = int(sum(labels))
    print(f"  Toplam: {len(pairs)}  pozitif: {n_pos}  negatif: {len(labels) - n_pos}")

    X = torch.tensor(pairs,  dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    pos_w   = 1.0 / max(y.sum().item(), 1)
    neg_w   = 1.0 / max((1 - y).sum().item(), 1)
    weights = torch.where(y == 1, torch.tensor(pos_w), torch.tensor(neg_w))
    sampler = WeightedRandomSampler(weights, len(weights))
    dataset = torch.utils.data.TensorDataset(X, y)
    loader  = DataLoader(dataset, batch_size=64, sampler=sampler)

    fusion    = FusionMLP().to(device)
    optimizer = torch.optim.Adam(fusion.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    print("[Fusion MLP] Egitim (50 epoch)...")
    epoch_log = []
    for ep in range(1, 51):
        fusion.train()
        total_loss = correct = n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = fusion(xb).squeeze(1)
            loss   = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct    += ((torch.sigmoid(logits) >= 0.5).long() == yb.long()).sum().item()
            n          += len(yb)
        ep_loss = total_loss / n
        ep_acc  = correct / n
        epoch_log.append({"epoch": ep, "loss": round(ep_loss, 6), "acc": round(ep_acc, 6)})
        if ep % 10 == 0:
            print(f"  Ep {ep:3d}  loss {ep_loss:.4f}  acc {ep_acc:.3f}")

    fusion_ckpt = models_dir / "fusion_mlp.pt"
    torch.save(fusion.state_dict(), fusion_ckpt)
    print(f"Fusion MLP kaydedildi: {fusion_ckpt}")

    results_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "fusion_train_log.json"
    with open(log_file, "w") as f:
        json.dump({
            "n_samples": len(pairs),
            "n_pos": n_pos,
            "n_neg": len(labels) - n_pos,
            "epochs": epoch_log,
        }, f, indent=2)
    print(f"Egitim logu kaydedildi: {log_file}")


# ── Spatial Prior ─────────────────────────────────────────────────────────────

def _build_spatial_prior(data_dir: Path, grid_size: int = 64) -> np.ndarray:
    """Eğitim annotationlarından normalize edilmiş 2D yoğunluk haritası üretir."""
    lbl_dir = data_dir / "labels" / "train"
    heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, xc, yc, _, _ = map(float, parts)
                xi = min(int(xc * grid_size), grid_size - 1)
                yi = min(int(yc * grid_size), grid_size - 1)
                heatmap[yi, xi] += 1.0
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=4)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()
    return heatmap


def _lookup_spatial(heatmap: np.ndarray, x1: float, y1: float,
                    x2: float, y2: float, img_w: int, img_h: int,
                    floor: float = 0.3) -> float:
    """Bbox merkezinin spatial prior ağırlığını döndürür; [floor, 1.0] aralığında."""
    grid = heatmap.shape[0]
    xi   = min(int(((x1 + x2) / 2 / img_w) * grid), grid - 1)
    yi   = min(int(((y1 + y2) / 2 / img_h) * grid), grid - 1)
    raw  = float(heatmap[yi, xi])
    return floor + (1.0 - floor) * raw


# ── MC Dropout ─────────────────────────────────────────────────────────────────

def _mc_forward(xception: "XceptionClassifier", tensor: torch.Tensor,
                n_passes: int, device: torch.device):
    """Dropout açık tutularak N forward pass; (mean_probs, std_probs) döndürür."""
    xception.eval()
    for m in xception.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    probs = []
    with torch.no_grad():
        for _ in range(n_passes):
            logits = xception(tensor).squeeze(1)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    xception.eval()
    probs = np.stack(probs)          # (n_passes, batch)
    return probs.mean(axis=0), probs.std(axis=0)


# ── Değerlendirme ──────────────────────────────────────────────────────────────

def evaluate(data_dir: Path = paths.DATA_DIR,
             models_dir: Path = XCEPTION_MODELS_DIR,
             results_dir: Path = RESULTS_MLP,
             yolo_path: Path = None,
             cfg: dict = TRAIN_CFG,
             use_mlp: bool = True,
             use_spatial: bool = False,
             use_mcdropout: bool = False,
             n_mc_passes: int = 20) -> dict:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        raise ImportError("pip install pycocotools")

    if yolo_path is None:
        yolo_path = _find_yolo_model()

    best_ckpt = models_dir / "best.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Xception checkpoint bulunamadi: {best_ckpt}")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo      = UltralyticsYOLO(str(yolo_path))
    xception  = XceptionClassifier().to(device)
    xception.load_state_dict(
        torch.load(best_ckpt, map_location=device, weights_only=True)
    )
    xception.eval()

    fusion_ckpt = models_dir / "fusion_mlp.pt"
    fusion_mlp  = None
    if use_mlp and fusion_ckpt.exists():
        fusion_mlp = FusionMLP().to(device)
        fusion_mlp.load_state_dict(
            torch.load(fusion_ckpt, map_location=device, weights_only=True)
        )
        fusion_mlp.eval()
        print("Fusion MLP yuklendi (ogrenilmis fuzyon).")
    elif not use_mlp:
        print("Carpim fuzyon kullaniliyor (use_mlp=False).")
    else:
        print("Fusion MLP bulunamadi, carpim fuzyon kullaniliyor.")

    spatial_prior = None
    if use_spatial:
        spatial_prior = _build_spatial_prior(data_dir)
        print("Spatial prior haritasi olusturuldu.")

    if use_mcdropout:
        print(f"MC Dropout aktif (n={n_mc_passes} pass).")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_img_dir = data_dir / "images" / "test"
    test_lbl_dir = data_dir / "labels" / "test"
    img_paths    = sorted(test_img_dir.glob("*.jpg"))
    print(f"\nTest goruntu sayisi: {len(img_paths)}")

    # COCO GT oluştur
    coco_images, coco_anns, ann_id = [], [], 1
    for img_id, img_path in enumerate(img_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  [!] Okunamadi, atlaniyor: {img_path.name}")
            continue
        h, w    = img_bgr.shape[:2]
        coco_images.append({"id": img_id, "file_name": img_path.name,
                             "width": w, "height": h})
        for box in _read_gt(test_lbl_dir / img_path.with_suffix(".txt").name, w, h):
            x1, y1, x2, y2 = box
            coco_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
            })
            ann_id += 1

    gt_dict = {
        "images": coco_images,
        "annotations": coco_anns,
        "categories": [{"id": 1, "name": "periapical"}],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    gt_file = results_dir / "gt_coco.json"
    with open(gt_file, "w") as f:
        json.dump(gt_dict, f)

    # GPU ısınması — zamana dahil değil
    _warmup_paths = img_paths[:5]
    for wp in _warmup_paths:
        _img = cv2.imread(str(wp))
        if _img is None:
            continue
        _preds = yolo.predict(str(wp), conf=cfg["yolo_conf"], verbose=False)[0]
        if len(_preds.boxes):
            _crops = [_extract_crop(_img, b, cfg["crop_padding"], cfg["imgsz"])
                      for b in _preds.boxes.xyxy.cpu().numpy()[:3]]
            if _crops:
                _t = torch.stack([transform(c) for c in _crops]).to(device)
                with torch.no_grad():
                    xception(_t)

    # Hibrit tahmin
    coco_results = []
    _t_inference_start = time.perf_counter()
    for img_id, img_path in enumerate(img_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w    = img_bgr.shape[:2]

        preds = yolo.predict(str(img_path), conf=cfg["yolo_conf"], verbose=False)[0]
        if not len(preds.boxes):
            continue

        boxes  = preds.boxes.xyxy.cpu().numpy()
        scores = preds.boxes.conf.cpu().numpy()

        # Xception batch
        crops = [
            _extract_crop(img_bgr, b, cfg["crop_padding"], cfg["imgsz"])
            for b in boxes
        ]
        tensor = torch.stack([transform(c) for c in crops]).to(device)

        if use_mcdropout:
            xc_probs, xc_stds = _mc_forward(xception, tensor, n_mc_passes, device)
        else:
            with torch.no_grad():
                xc_probs = torch.sigmoid(xception(tensor).squeeze(1)).cpu().numpy()
            xc_stds = np.zeros_like(xc_probs)

        # Skor füzyonu: öğrenilmiş MLP veya çarpım + spatial prior
        for box, yolo_score, xc_prob, xc_std in zip(boxes, scores, xc_probs, xc_stds):
            x1, y1, x2, y2 = (float(v) for v in box)
            if fusion_mlp is not None:
                inp   = torch.tensor([[float(yolo_score), float(xc_prob)]],
                                     dtype=torch.float32).to(device)
                with torch.no_grad():
                    base_score = torch.sigmoid(fusion_mlp(inp)).item()
            else:
                base_score = float(yolo_score) * float(xc_prob)

            if spatial_prior is not None:
                sp_w       = _lookup_spatial(spatial_prior, x1, y1, x2, y2, w, h)
                final_score = base_score * sp_w
            else:
                final_score = base_score

            entry = {
                "image_id":    img_id,
                "category_id": 1,
                "bbox":        [x1, y1, x2 - x1, y2 - y1],
                "score":       final_score,
            }
            if use_mcdropout:
                entry["uncertainty"] = float(xc_std)
            coco_results.append(entry)

    eval_time_s = time.perf_counter() - _t_inference_start
    n_imgs = len(img_paths)

    if not coco_results:
        print("[!] Hic tespit yok.")
        result = {"map50": 0.0, "map": 0.0, "mp": 0.0, "mr": 0.0}
    else:
        pred_file = results_dir / "predictions_coco.json"
        with open(pred_file, "w") as f:
            json.dump(coco_results, f)

        coco_gt   = COCO(str(gt_file))
        coco_dt   = coco_gt.loadRes(str(pred_file))
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        pr    = coco_eval.eval["precision"]
        pr50  = pr[0, :, :, 0, 2].mean(axis=1)
        rc    = np.linspace(0, 1, 101)
        valid = pr50 > -1
        if valid.any():
            f1   = 2 * pr50[valid] * rc[valid] / (pr50[valid] + rc[valid] + 1e-8)
            best = int(np.argmax(f1))
            mp, mr = float(pr50[valid][best]), float(rc[valid][best])
        else:
            mp = mr = 0.0

        result = {
            "map50": float(stats[1]),
            "map":   float(stats[0]),
            "mp":    mp,
            "mr":    mr,
        }

    if use_mcdropout and coco_results:
        uncertainties = [e["uncertainty"] for e in coco_results if "uncertainty" in e]
        if uncertainties:
            result["uncertainty_mean"] = float(np.mean(uncertainties))
            result["uncertainty_std"]  = float(np.std(uncertainties))

    result["eval_time_s"]            = round(eval_time_s, 3)
    result["inference_ms_per_image"] = round(eval_time_s * 1000 / max(n_imgs, 1), 3)

    with open(results_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n--- TEST Metrikleri (YOLO + Xception) ---")
    print(f"mAP@0.5:      {result['map50']:.4f}")
    print(f"mAP@0.5:0.95: {result['map']:.4f}")
    print(f"Precision:    {result['mp']:.4f}")
    print(f"Recall:       {result['mr']:.4f}")
    print(f"Süre:         {eval_time_s:.1f}s  ({result['inference_ms_per_image']:.1f} ms/görüntü)")
    return result


# ── Ablation ──────────────────────────────────────────────────────────────────

def ablation(data_dir: Path = paths.DATA_DIR,
             models_dir: Path = XCEPTION_MODELS_DIR,
             cfg: dict = TRAIN_CFG):
    # (results_dir, use_mlp, use_spatial, use_mcdropout, name)
    experiments = [
        (RESULTS_MULTIPLY,  False, False, False, "02 — YOLO × Xception"),
        (RESULTS_MLP,       True,  False, False, "03 — FusionMLP"),
        (RESULTS_SPATIAL,   True,  True,  False, "04 — FusionMLP + Spatial Prior"),
        (RESULTS_MCDROPOUT, True,  False, True,  "05 — FusionMLP + MC Dropout"),
        (RESULTS_FULL,      True,  True,  True,  "06 — FusionMLP + Spatial + MC Dropout"),
    ]

    all_results = {}
    for results_dir, use_mlp, use_spatial, use_mcdropout, name in experiments:
        print(f"\n{'='*60}\n{name}\n{'='*60}")
        r = evaluate(
            data_dir=data_dir, models_dir=models_dir, results_dir=results_dir,
            cfg=cfg, use_mlp=use_mlp, use_spatial=use_spatial,
            use_mcdropout=use_mcdropout,
        )
        all_results[name] = r

    print(f"\n{'='*60}")
    print("ABLATION OZET")
    print(f"{'Model':<46} {'mAP@0.5':>8} {'mAP':>8} {'P':>7} {'R':>7} {'ms/img':>8}")
    print("-" * 70)
    for name, r in all_results.items():
        unc = f"  unc={r['uncertainty_mean']:.4f}" if "uncertainty_mean" in r else ""
        ms  = r.get("inference_ms_per_image", 0.0)
        print(f"{name:<46} {r['map50']:>8.4f} {r['map']:>8.4f} "
              f"{r['mp']:>7.4f} {r['mr']:>7.4f} {ms:>8.1f}{unc}")

    return all_results


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="YOLO + Xception + FusionMLP hibrit detector")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-train",  action="store_true",
                       help="Sadece Xception + FusionMLP egit")
    group.add_argument("--only-eval",   action="store_true",
                       help="Sadece 03_hybrid_mlp degerlendirmesi")
    group.add_argument("--only-fusion", action="store_true",
                       help="Sadece FusionMLP egit (Xception hazir olmali)")
    group.add_argument("--ablation",    action="store_true",
                       help="02-06 arasi tum ablation deneyleri")
    parser.add_argument("--prepare", action="store_true",
                        help="Crop dataset'i yeniden olustur")
    args = parser.parse_args()

    if args.prepare and XCEPTION_DATA_DIR.exists():
        shutil.rmtree(XCEPTION_DATA_DIR)

    if args.only_train:
        prepare_crops()
        train()
    elif args.only_eval:
        evaluate()
    elif args.only_fusion:
        train_fusion()
    elif args.ablation:
        ablation()
    else:
        prepare_crops()
        train()
        evaluate()


if __name__ == "__main__":
    main()
