# Periapical Lesion Detection on Panoramic Radiographs with YOLO26

Code for two related works:

1. **IDAP'26 conference paper** (main reference):
   > M. F. Karakaş and B. Karakaş, "Comparative Analysis of YOLO26-Based Detection Strategies for
   > Periapical Lesion Detection on Panoramic Dental Radiographs: Single-Model, Hybrid, and Ensemble
   > Approaches," in *10th International Artificial Intelligence and Data Processing Symposium
   > (IDAP'26)*, Malatya, Türkiye, 2026.
2. **BILTEK abstract** (oral presentation):
   > M. F. Karakaş and B. Karakaş, "Comparative Evaluation of Modern YOLO Architectures for Automated
   > Periapical Lesion Detection: Unveiling the Data Augmentation Paradox," *BILTEK 15th International
   > Congress on Current Developments in Science, Technology and Social Sciences*, Paris, France,
   > June 19–21, 2026 (abstract).

| Work | What it covers | Scripts |
|---|---|---|
| BILTEK abstract | YOLO26s / YOLO26m baselines evaluated with the Ultralytics validator (`model.val`, GPU inference time), and the effect of offline data augmentation | `main.py` (`--only-eval`, `--only-augment`, `--aug-run`), `evaluate.py` |
| IDAP'26 paper | single models, hybrid and ensembles, all re-evaluated with pycocotools COCOeval and end-to-end wall-clock timing; bootstrap tests; DENTEX check | everything below, in particular `unified_eval.py` |

The two works report the baselines under these two different evaluation protocols, so their
numbers are not directly comparable.

In the IDAP'26 paper, three YOLO26-based strategies are compared under one evaluation protocol (pycocotools COCOeval,
post-warmup end-to-end timing):

1. **Single models**: YOLO26s and YOLO26m.
2. **Two-stage hybrid**: YOLO26s proposals (conf = 0.10) → crops → ImageNet-pretrained Xception
   re-scoring → score fusion (product or a learned FusionMLP), with optional spatial prior and
   MC Dropout variants.
3. **Ensembles** of YOLO26s + YOLO26m: Weighted Boxes Fusion (WBF) and greedy NMS.

Significance is assessed with image-level bootstrap confidence intervals and a paired bootstrap test.
A zero-shot check on DENTEX probes cross-institutional generalization.

This repository contains code only. No data, model weights or results are included.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Download the dataset (optional) | `python mendeley_data_downloader.py --out <dir>` | Mendeley Data archive, extracted |
| Pascal VOC XML → YOLO txt | `python convert_to_yolo.py` | `original_annots_yolo/` |
| Merge PAI 3/4/5 into one class | `python main.py --only-remap` | `original_annots_yolo_remapped/` |
| 70/15/15 split (seed 42), 10 % edge crop, CLAHE (L channel, clip 2.0, 8 × 8) | `python main.py --only-split` | `data/` + `dataset.yaml` |
| Train + evaluate YOLO26s | `python main.py --only-train` then `python main.py --only-eval` | `models/yolo26s/`, `results/01_yolo26s_baseline/` |
| Train + evaluate YOLO26m | `python main.py --only-train --model yolo26m.pt` then `python main.py --only-eval --model yolo26m.pt` | `models/yolo26m/`, `results/01_yolo26m_baseline/` |
| Hybrid: crops, Xception (2-phase), FusionMLP, experiments 02–06 | `python train_xception.py --only-train` then `python train_xception.py --ablation` | `models/xception/`, `results/02_…`–`06_…` |
| Ensembles | `python ensemble_wbf.py` and `python ensemble_wbf.py --mode nms` | `results/07_ensemble_wbf/`, `results/08_ensemble_nms/` |
| Unified table (re-evaluates 01s/01m with pycocotools + wall-clock timing) | `python unified_eval.py` | `results/unified_metrics.json` |
| Bootstrap CIs (n = 1000) | `python bootstrap_ci.py` | `results/bootstrap_ci.json` |
| Paired bootstrap, NMS ensemble vs YOLO26m | `python paired_bootstrap.py` | `results/paired_bootstrap_*.json` |
| DENTEX zero-shot check | `python external_eval_dentex.py` | `results/external_dentex/` |
| Figures | `python make_figures.py` and `python make_extra_figures.py` | `results/figures/` |

Run the steps in this order: the figure scripts read their values from the `results/` JSON files.
`python main.py --summary` prints all `results/*/metrics.json` side by side.

Data augmentation (BILTEK abstract; also reported in the IDAP'26 paper):
- `python main.py --only-augment` then `python main.py --only-train --aug-run` (add `--model yolo26m.pt`
  for the medium model) trains with offline augmentation: 3 copies per training image with ±10°
  rotation, ×0.9–1.1 scale, 50 % horizontal flip and 50 % Gaussian noise (std 10). The augmented
  models are saved under `models/<model>_aug/`. `python main.py --only-eval --aug-run` evaluates
  them with the Ultralytics validator, and `python unified_eval.py --aug` adds the YOLO26s augmented
  model to the unified table. Augmentation lowered mAP@0.5, so all other results are without it.
  Note: `--only-augment` writes the augmented copies into `data/images/train`; run
  `python main.py --only-split` again before training the non-augmented baselines.

Optional, not part of either work:
- `--multiclass` keeps the PAI 3/4/5 labels as three classes (separate `data_multiclass/` and model
  folders).

## Training settings

| | Value |
|---|---|
| YOLO26s / YOLO26m | 100 epochs, batch 16, 640 × 640, early stopping 20, lr0 0.01, `optimizer=auto` (MuSGD) |
| Xception | 299 × 299 crops with 15 % padding; phase 1: head only, 10 epochs (lr 1e-3); phase 2: full fine-tuning, 30 epochs (lr 1e-5, cosine), early stopping 8; best checkpoint by validation loss |
| FusionMLP | 2 → 16 → 1, 50 epochs, trained on train + validation proposals |
| Ensembles | WBF iou_thr 0.5, skip_box_thr 0.0001; greedy NMS IoU > 0.5; conf ≥ 0.01 |

The Xception and FusionMLP models never see the test split; the test split is used only for the
final evaluation.

## Repository structure

```
periapical-lesion-yolo26/
├── config.py                  # preprocessing, split and training settings; dataset path from env
├── paths.py                   # all input/output paths
├── mendeley_data_downloader.py
├── convert_to_yolo.py         # Pascal VOC XML -> YOLO txt
├── dataset.py                 # remap, split, crop + CLAHE, dataset.yaml
├── image_augmentation.py      # crop, CLAHE and (optional) augmentation
├── main.py                    # YOLO26 pipeline (CLI)
├── train.py / evaluate.py / predict.py
├── train_xception.py          # hybrid YOLO + Xception + FusionMLP (experiments 02-06)
├── ensemble_wbf.py            # WBF / NMS ensembles (experiments 07-08)
├── unified_eval.py            # common pycocotools protocol + timing for all experiments
├── ablation.py                # summary table (python main.py --summary)
├── bootstrap_ci.py            # image-level bootstrap CIs
├── paired_bootstrap.py        # paired bootstrap difference test
├── external_eval_dentex.py    # zero-shot DENTEX evaluation
├── make_figures.py            # pipeline diagram, mAP with CIs, sample detections
├── make_extra_figures.py      # accuracy-latency, PR curves, AP vs IoU, lesion maps, ...
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

Python 3.10 and an NVIDIA GPU were used.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA build of PyTorch first (https://pytorch.org/get-started/locally/). The YOLO26
weights (`yolo26s.pt`, `yolo26m.pt`) and the ImageNet Xception weights are downloaded automatically
on first use.

## Data

| Dataset | Source | Environment variable |
|---|---|---|
| Panoramic radiographs with periapical lesions (Mendeley Data, Viet Do) | https://data.mendeley.com/datasets/kx52tk2ddj/3 | `PANORAMIC_DATASET_DIR`: the folder containing `Original JPG Images/` and `original_annots/` |
| DENTEX (Hamamci et al.), quadrant-enumeration-disease subset | https://huggingface.co/datasets/ibrahimhamamci/DENTEX | `DENTEX_ROOT` (folder with `training_data/` and `validation_data/`), `DENTEX_VAL_JSON` (validation labels, default `<DENTEX_ROOT>/validation_triple.json`) |

```powershell
# Windows (PowerShell)
$env:PANORAMIC_DATASET_DIR = "D:\data\Periapical Lesions"
$env:DENTEX_ROOT = "D:\data\DENTEX\extracted"
```

```bash
# Linux / macOS
export PANORAMIC_DATASET_DIR=/data/periapical_lesions
export DENTEX_ROOT=/data/DENTEX/extracted
```

The split is done at the image level. In this dataset each image belongs to a different patient.

## Inference

```bash
python predict.py --model models/yolo26s/best.pt --image radiograph.jpg
python predict.py --model models/yolo26s/best.pt --dir path/to/images
```

Images are cropped and CLAHE-processed the same way as in training before prediction.

## Citation

If you use this code, please cite the IDAP'26 paper (see `CITATION.cff`); for the data augmentation
analysis, also cite the BILTEK abstract. Please also cite the datasets and methods it builds on:

- V. Do, "Panoramic radiographs with periapical lesions Dataset," Mendeley Data, v3.
  https://data.mendeley.com/datasets/kx52tk2ddj/3
- I. E. Hamamci et al., "DENTEX: An abnormal tooth detection with dental enumeration and diagnosis
  benchmark for panoramic X-rays," arXiv:2305.19112, 2023.
- G. Jocher et al., "Ultralytics YOLO26," https://github.com/ultralytics/ultralytics
- F. Chollet, "Xception: Deep learning with depthwise separable convolutions," CVPR, 2017.
- R. Solovyev, W. Wang, and T. Gabruseva, "Weighted boxes fusion: Ensembling boxes from different
  object detection models," Image and Vision Computing, 107, 104117, 2021.

## License

AGPL-3.0, see `LICENSE`. The code is built on Ultralytics YOLO, which is distributed under AGPL-3.0.
The datasets are distributed under their own terms.
