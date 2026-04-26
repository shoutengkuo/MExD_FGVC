# MExD_FGVC

Fine-grained visual classification (FGVC) research scaffold that adapts MExD-style expert routing to CUB-200-2011 using diffusion-based offline features.

## Overview

This project is designed for resource-constrained GPUs (e.g., RTX 3060 Ti 8GB) by splitting training into two stages:

1. **Offline feature extraction**
   - Extract diffusion-informed features from CUB images and save tensors to disk.
2. **Online lightweight training**
   - Train a compact MoE classifier using only pre-extracted feature files.

This avoids end-to-end diffusion training during classification.

## Key Features

- CUB official split handling (`images.txt`, `train_test_split.txt`, `image_class_labels.txt`)
- Offline feature extraction from:
  - DDPM-style extractor wrapper (`extract_offline_features_ddpm.py`)
  - Stable Diffusion v1.5 (VAE + UNet hooks) (`extract_offline_features_sd15.py`)
- Lightweight MoE training with:
  - MHSA contextual adapter
  - softmax routing
  - Top-K token filtering per expert
- Experiment tracking:
  - TensorBoard
  - optional Weights & Biases
  - best/periodic checkpoints
- Baselines:
  - ResNet50
  - Bilinear CNN

## Project Structure

```text
MExD_FGVC/
├── data/                        # local datasets/features (ignored by git)
├── baselines/                   # ResNet/Bilinear baseline scripts
├── reference_docs/              # reference and architecture docs
├── build_cub_split_csv.py       # build train/val CSV from CUB official split
├── extract_offline_features_sd15.py
├── extract_offline_features_ddpm.py
├── fgvc_dataset.py              # offline feature dataset
├── moe_fgvc.py                  # MHSA + Top-K MoE
├── train_fgvc.py                # training/eval + F1 + logging
├── RUN_EXAMPLE.md               # command examples
└── REFERENCE_DOCS_INDEX.md      # doc navigation
```

## Quick Start

### 1) Install dependencies

```bash
py -3 -m pip install torch torchvision pandas numpy torchmetrics scikit-learn tensorboard
py -3 -m pip install diffusers transformers accelerate
```

### 2) Prepare CUB dataset

Place CUB-200-2011 under:

```text
data/CUB_200_2011/
```

Required files include:
- `images/`
- `images.txt`
- `train_test_split.txt`
- `image_class_labels.txt`

### 3) Extract offline features (smoke test)

```bash
py -3 extract_offline_features_sd15.py --cub_root data/CUB_200_2011 --output_root data/CUB_200_2011/offline_features_sd15 --split train --image_size 256 --timestep 100 --hook_targets mid,up0,up1 --token_grid 16 --save_ext .pt --max_images 10
```

### 4) Build train/val CSV

```bash
py -3 build_cub_split_csv.py --cub_root data/CUB_200_2011 --train_csv train.csv --val_csv val.csv --feature_ext .pt
```

### 5) Train MoE classifier

```bash
py -3 train_fgvc.py --train_csv train.csv --val_csv val.csv --root_dir . --num_classes 200 --feat_dim 512 --num_experts 2 --hidden_dim 128 --adapter_heads 8 --top_k_tokens_per_expert 16 --epochs 2 --num_workers 2 --average_f1 macro
```

## Baselines

- ResNet baseline:
  - `baselines/train_resnet_baseline.py`
- Bilinear CNN baseline:
  - `baselines/train_bilinear_baseline.py`

Both use the same official CUB split protocol for fair comparison.

## Documentation

See `REFERENCE_DOCS_INDEX.md` for full navigation, including:
- paper-style workflow document
- engineering architecture guide
- detailed reference attribution

## Notes

- Large assets (datasets, extracted features, checkpoints) are intentionally excluded from git tracking.
- First run of diffusion scripts may download model weights from Hugging Face.
