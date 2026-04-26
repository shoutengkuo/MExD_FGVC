# Implementation Reference and Modifications

This document centralizes:
1) which source code parts were referenced, and  
2) what was modified/added in `MExD_FGVC`.

---

## A. Referenced source code

### 1) Original MExD project

Referenced files:
- `MExD/train_moe.py`
- `MExD/MOE_v3_2.py`
- `MExD/MOE_v3_3.py`
- `MExD/MOE_v3_4.py`
- `MExD/Models/TransMIL/net.py`
- `MExD/Models/TransMIL/net_frequency.py`
- `MExD/Models/TransMIL/net_agg.py`

What was referenced:
- Bag-style feature loading and training loop structure (`train_moe.py`)
- MoE routing idea (gate -> expert selection -> fused prediction) (`MOE_v3_*`)
- MIL/aggregation-style classification interface and output conventions (`TransMIL/*`)

---

### 2) bilinear-cnn-master (traditional FGVC baseline)

Referenced files:
- `bilinear-cnn-master/src/cub200.py`
- `bilinear-cnn-master/src/bilinear_cnn_fc.py`
- `bilinear-cnn-master/src/bilinear_cnn_all.py`
- `bilinear-cnn-master/README.txt`

What was referenced:
- Official CUB split handling with:
  - `images.txt`
  - `train_test_split.txt`
  - `image_class_labels.txt`
- Train/eval loader behavior (`shuffle`, `pin_memory`, worker setup)
- Image preprocessing conventions for FGVC (resize/crop/normalize)

---

### 2.1) bilinear-cnn-master (additional BCNN implementation reference)

Referenced files:
- `bilinear-cnn-master/src/bilinear_cnn_fc.py`
- `bilinear-cnn-master/src/bilinear_cnn_all.py`
- `bilinear-cnn-master/src/cub200.py`

What was referenced:
- Bilinear pooling formula using `torch.bmm`.
- Signed sqrt + L2 normalization before classifier.
- Two-stage training setup (fc-only, then all-layer fine-tune).
- CUB official split dataset handling.

---

### 2.2) resnet_finetune_cub-master (ResNet baseline reference)

Referenced files:
- `resnet_finetune_cub-master/models/models_for_cub.py`
- `resnet_finetune_cub-master/cub.py`

What was referenced:
- ResNet50 fine-tune baseline setup for 200-way CUB.
- CUB official split handling and dataset class structure.

---

### 3) ddpm-segmentation-master (U-Net feature extraction)

Referenced files:
- `ddpm-segmentation-master/src/feature_extractors.py`
- `ddpm-segmentation-master/src/datasets.py`
- `ddpm-segmentation-master/src/data_util.py`
- `ddpm-segmentation-master/generate_dataset.py`
- `ddpm-segmentation-master/README.md`

What was referenced:
- Hook-based U-Net decoder/middle block activation extraction
- Diffusion step control (`steps`) and block index selection (`blocks`)
- DDPM input normalization convention (image tensor in `[-1, 1]`)
- Multi-layer feature collection and feature map resizing/concatenation pattern

---

### 4) vmoe-main (standard MoE gating/top-k patterns)

Referenced files:
- `vmoe-main/vmoe/nn/routing.py`

What was referenced:
- Standard gating flow:
  - dense router logits
  - softmax over expert dimension
  - top-k based sparse dispatch concept
- Auxiliary load/importance balancing motivation used in V-MoE style routing.

---

## B. Modifications and additions in this project

### 1) Offline-feature FGVC training skeleton

Added files:
- `MExD_FGVC/fgvc_dataset.py`
- `MExD_FGVC/moe_fgvc.py`
- `MExD_FGVC/train_fgvc.py`

Changes made:
- Implemented offline feature dataset (`.pt/.npy`) for CUB labels.
- Implemented lightweight MoE classifier with routing gate and expert heads.
- Added **MHSA contextual adapter** before routing in `moe_fgvc.py` using
  `torch.nn.TransformerEncoderLayer`.
- Replaced argmax-only routing with **true Top-K per-expert token filtering**
  (low-score tokens are dropped as background/noise).
- Implemented train/validation loop for 200-way FGVC classification.
- Added new training arguments in `train_fgvc.py`:
  - `--adapter_heads`
  - `--adapter_dropout`
  - `--top_k_tokens_per_expert`

---

### 2) CUB official split to CSV pipeline

Added file:
- `MExD_FGVC/build_cub_split_csv.py`

Changes made:
- Reads official CUB metadata files from `data/CUB_200_2011/`.
- Generates deterministic `train.csv` and `val.csv`.
- Outputs 0-based labels and feature paths expected by `fgvc_dataset.py`.

---

### 3) DDPM offline feature extraction pipeline

Added files:
- `MExD_FGVC/cub_image_loader.py`
- `MExD_FGVC/extract_offline_features_ddpm.py`

Changes made:
- Added CUB image DataLoader with official split support (`all/train/val`).
- Added basic preprocessing for DDPM feature extraction:
  - `Resize((image_size, image_size))`
  - `ToTensor()`
  - normalization to `[-1, 1]`
- Reused DDPM hook-based extraction to collect selected U-Net block features.
- Added feature postprocess to MIL tokens:
  - upsample to `token_grid x token_grid`
  - concatenate channels across selected blocks/steps
  - flatten to `[num_tokens, feature_dim]`
- Saves per-image offline features as `.pt` or `.npy`.

---

### 4) Documentation updates

Updated files:
- `MExD_FGVC/RUN_EXAMPLE.md`
- `MExD_FGVC/BILINEAR_CNN_CUB_NOTES.md`

Changes made:
- Added full run flow:
  1. extract DDPM offline features
  2. build train/val CSV from official CUB split
  3. train MoE on offline features
- Added traceability notes describing which external code sections were reused and how they were adapted.

---

### 5) Baseline scripts and experiment management updates

Added files:
- `MExD_FGVC/baselines/cub_image_dataset.py`
- `MExD_FGVC/baselines/train_resnet_baseline.py`
- `MExD_FGVC/baselines/train_bilinear_baseline.py`

Changes made:
- Added ResNet baseline training script for CUB official split.
- Added Bilinear CNN baseline training script (VGG features + bilinear pooling).
- Added baseline CUB image dataset class for train/val split loading.

Updated file:
- `MExD_FGVC/train_fgvc.py`

Experiment-management changes:
- Added TensorBoard logging (`SummaryWriter`) for loss/acc/F1.
- Added optional Weights & Biases integration (`--use_wandb`).
- Added structured experiment directories under `--exp_root/--exp_name`.
- Added checkpointing policy:
  - best by accuracy
  - best by F1
  - periodic checkpoints (`--save_every`)
  - final `last.pt`

Metric changes:
- Added F1 support with priority order:
  1. `torchmetrics.classification.MulticlassF1Score` (GPU-friendly)
  2. fallback to `sklearn.metrics.f1_score`
- Added `--average_f1` argument (`macro` / `weighted`).

---

## C. Scope note

Current implementation provides:
- CUB image loading
- DDPM offline feature extraction
- official split CSV generation
- lightweight MoE training on offline features
- MHSA contextual adaptation before routing
- Top-K token filtering per expert for sparse routing

Not yet implemented:
- Hydra/OmegaConf config system integration (optional future enhancement).
