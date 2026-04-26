# Engineering Architecture Guide

This document is an implementation-focused guide with a structural map, module responsibilities, and reference attribution.

## 1) Project Structure (Graph View)

```text
MExD_FGVC/
├── data/
│   └── CUB_200_2011/
│       ├── images/
│       ├── images.txt
│       ├── train_test_split.txt
│       ├── image_class_labels.txt
│       └── offline_features*/        # generated feature tensors
├── baselines/
│   ├── cub_image_dataset.py
│   ├── train_resnet_baseline.py
│   └── train_bilinear_baseline.py
├── reference_docs/
│   ├── IMPLEMENTATION_REFERENCE_AND_MODIFICATIONS.md
│   ├── REFERENCE_AND_CHANGES.md
│   ├── BILINEAR_CNN_CUB_NOTES.md
│   ├── DDPM_REFERENCE_DETAILS.md
│   ├── VMOE_REFERENCE_DETAILS.md
│   └── (this file + paper workflow file)
├── build_cub_split_csv.py
├── cub_image_loader.py
├── extract_features.py
├── extract_offline_features_ddpm.py
├── extract_offline_features_sd15.py
├── fgvc_dataset.py
├── moe_fgvc.py
├── train_fgvc.py
├── RUN_EXAMPLE.md
└── REFERENCE_DOCS_INDEX.md
```

## 2) Pipeline Graph (Runtime)

```text
CUB images
   │
   ├── Stage A: Offline extraction
   │     cub_image_loader.py
   │     extract_offline_features_sd15.py / extract_offline_features_ddpm.py
   │     └── outputs .pt/.npy features
   │
   ├── Stage B: Metadata generation
   │     build_cub_split_csv.py
   │     └── train.csv / val.csv
   │
   └── Stage C: Online training
         fgvc_dataset.py -> moe_fgvc.py -> train_fgvc.py
         └── logs/checkpoints/metrics
```

## 3) Module-Level Breakdown

## 3.1 Core training modules (custom / modified in this project)

- `fgvc_dataset.py`
  - **Role:** load offline features from `.pt/.npy` and labels from CSV.
  - **Detail:** enforces shape normalization to `[N, D]`.

- `moe_fgvc.py`
  - **Role:** lightweight MoE classifier for offline token bags.
  - **Detailed custom logic:**
    - MHSA contextual adapter via `TransformerEncoderLayer`.
    - Router logits + softmax.
    - Top-K token filtering per expert.
    - Weighted token pooling per expert and fused final logits.
    - Auxiliary load-balance term.

- `train_fgvc.py`
  - **Role:** full training/eval driver.
  - **Detailed custom logic:**
    - CE + auxiliary routing loss.
    - F1 metrics (torchmetrics first, sklearn fallback).
    - TensorBoard + optional W&B.
    - structured checkpointing and experiment folders.

## 3.2 Feature extraction modules (custom wrappers over referenced backbones)

- `extract_features.py`
  - **Role:** minimal SD1.5 loader bootstrap (VAE/UNet freeze check).

- `cub_image_loader.py`
  - **Role:** CUB image dataloader with official split handling (`train/val/all`).

- `extract_offline_features_sd15.py`
  - **Role:** SD1.5 latent noising + UNet hook feature extraction pipeline.
  - **Detailed custom logic:**
    - VAE encode image -> latent
    - manual noising at timestep `t`
    - hook middle/up blocks
    - reshape to MIL tokens and save to disk.

- `extract_offline_features_ddpm.py`
  - **Role:** extraction wrapper around `ddpm-segmentation` style feature extractor API.

## 3.3 Baseline modules (custom scripts; logic inspired by referenced repos)

- `baselines/cub_image_dataset.py`
  - CUB official split image dataset for baseline training.
- `baselines/train_resnet_baseline.py`
  - ResNet50 baseline for CUB.
- `baselines/train_bilinear_baseline.py`
  - Bilinear CNN baseline (VGG features + bilinear pooling).

## 4) Reference Attribution by Component

## 4.1 Referenced components (high-level only)

- **MExD**
  - MoE routing motivation and bag-style training framing.
- **bilinear-cnn-master**
  - CUB split handling style, transform conventions, bilinear baseline setup.
- **ddpm-segmentation-master**
  - hook-based U-Net feature extraction pattern, diffusion-step/block selection.
- **vmoe-main**
  - standard softmax gating and sparse top-k routing concepts.
- **resnet_finetune_cub-master**
  - ResNet CUB baseline framing.

## 4.2 Custom/modified components (detailed ownership)

Detailed custom implementations in this project include:
- full SD1.5 offline extraction script integrated with CUB split loader
- MHSA + per-expert Top-K routing MoE in PyTorch
- unified experiment management (F1, logs, checkpoints)
- baseline scripts adapted to the same CUB split protocol
- documentation system and reference indexing.

## 5) Execution Checklist (Engineering)

1. Run offline extraction (small smoke test first).
2. Generate `train.csv` / `val.csv`.
3. Verify feature dimension (`D`) from saved tensor.
4. Train `train_fgvc.py` with conservative settings.
5. Run baseline scripts.
6. Compare metrics and inspect logs/checkpoints.

## 6) Known Gaps / Optional Extensions

- Hydra/OmegaConf-based config orchestration (currently optional, not integrated).
- More advanced router auxiliary losses (importance/load variants).
- Stronger baseline parity protocol (shared augmentation sweep, fixed seed grid, etc.).
