# MExD_FGVC Skeleton: Reference and Modifications (Synced)

This document records:
1) which original `MExD` files were referenced, and  
2) what was changed or newly added in `MExD_FGVC`.

## A. Referenced source files

### A1) From original MExD

- `MExD/train_moe.py`
  - Referenced for training loop structure (`train()`, `test()`), argument style, and bag-based dataset idea (`BagDataset`).
- `MExD/MOE_v3_2.py`
  - Referenced for MoE routing design:
    - linear gate over patch/token features
    - per-expert token selection
    - per-expert classification then fused prediction
- `MExD/MOE_v3_3.py`
  - Referenced for multi-gate / multi-expert extension patterns.
- `MExD/MOE_v3_4.py`
  - Referenced for 4-expert variant and scaling pattern.
- `MExD/Models/TransMIL/net.py`
  - Referenced for feature-shape conventions (`[N, D]` / bag-style handling) and class prediction output dictionary style.
- `MExD/Models/TransMIL/net_frequency.py`
  - Referenced for lightweight feature aggregation alternatives and modular head decomposition.
- `MExD/Models/TransMIL/net_agg.py`
  - Referenced for aggregator-style classification head pattern.

### A2) From ddpm-segmentation-master

- `ddpm-segmentation-master/src/feature_extractors.py`
  - Referenced for hook-based U-Net feature extraction from selected output blocks.
- `ddpm-segmentation-master/src/datasets.py`
  - Referenced for DDPM input transform convention.
- `ddpm-segmentation-master/generate_dataset.py`
  - Referenced for extraction flow organization and feature collection steps.
- `ddpm-segmentation-master/README.md`
  - Referenced for practical step/block defaults and extraction rationale.

### A3) From vmoe-main

- `vmoe-main/vmoe/nn/routing.py`
  - Referenced for standard router formulation:
    - dense logits -> softmax over experts
    - top-k sparse dispatch concept
    - auxiliary balancing motivation.

### A4) From resnet_finetune_cub-master

- `resnet_finetune_cub-master/models/models_for_cub.py`
  - Referenced for ResNet baseline setup on CUB-200.
- `resnet_finetune_cub-master/cub.py`
  - Referenced for CUB split/data handling pattern.

### A5) From bilinear-cnn-master (baseline detail source)

- `bilinear-cnn-master/src/bilinear_cnn_fc.py`
  - Referenced for fc-only stage and bilinear pooling details.
- `bilinear-cnn-master/src/bilinear_cnn_all.py`
  - Referenced for all-layer fine-tuning stage.
- `bilinear-cnn-master/src/cub200.py`
  - Referenced for CUB split-based dataset structure.

## B. New files created in MExD_FGVC

### 1) `MExD_FGVC/fgvc_dataset.py`

Purpose:
- New dataset class for offline diffusion features on FGVC/CUB task.

Key modifications (vs original `BagDataset` in `train_moe.py`):
- Replaced CSV-row -> feature-csv loading with direct file loading of:
  - `.pt` via `torch.load`
  - `.npy` via `numpy.load`
- Standardized sample output:
  - label: `torch.long` class id
  - feature tensor shape: `[N, D]` (auto reshape if needed)
- Added strict CSV schema check:
  - required columns: `feature_path`, `label`

### 2) `MExD_FGVC/moe_fgvc.py`

Purpose:
- New lightweight MoE model for offline features, suitable for limited VRAM.

Key modifications (vs `MOE_v3_*`):
- Removed heavyweight WSI components (e.g., internal `TransMIL` stacks in MoE block).
- Retained core MoE concepts:
  - linear router/gate over tokens
  - token-to-expert sparse assignment
  - per-expert pooling + per-expert classifier
  - fused final logits
- Added **MHSA contextual adapter** before routing:
  - `torch.nn.TransformerEncoderLayer(d_model=feat_dim, nhead=...)`
- Implemented **true Top-K per-expert token filtering**:
  - each expert keeps only top-k scoring tokens
  - low-score tokens are dropped as background/noise
- Kept simple load-balance auxiliary loss to reduce routing collapse.
- Unified output dictionary keys with MExD-style naming:
  - `Y_logits`, `Y_prob`, `Y_hat`, `router_logits`, `routing_probs`

### 3) `MExD_FGVC/train_fgvc.py`

Purpose:
- New training entry point for CUB-200 offline feature classification.

Key modifications (vs `train_moe.py`):
- Changed task default to FGVC:
  - `num_classes=200`
- Changed input setting:
  - explicit `--feat_dim` argument (no hard-coded `vit/ctrans` switch)
- Added MoE router/adapter controls:
  - `--adapter_heads`
  - `--adapter_dropout`
  - `--top_k_tokens_per_expert`
- Changed data pipeline:
  - reads offline feature metadata CSV for train/val
  - default `batch_size=1` to support variable token count per sample
- Simplified objective:
  - `CrossEntropyLoss + balance_loss_weight * aux_balance_loss`
- Added F1 metrics:
  - torchmetrics `MulticlassF1Score` (preferred)
  - sklearn `f1_score` fallback
- Added experiment management:
  - TensorBoard logging
  - optional W&B logging
  - structured checkpoints (best by acc/F1, periodic, last)
  - configurable run directory (`--exp_root`, `--exp_name`)

## C. Expected metadata CSV format

Both `--train_csv` and `--val_csv` should include:

- `feature_path`: path to a `.pt` or `.npy` offline feature file
- `label`: integer in `[0, 199]` for CUB-200

Example:

```csv
feature_path,label
features/train/000001.pt,12
features/train/000002.npy,145
```

### 4) `MExD_FGVC/cub_image_loader.py` and `MExD_FGVC/extract_offline_features_ddpm.py`

Purpose:
- Build an offline DDPM feature extraction pipeline from real CUB images.

Key modifications:
- Added CUB image DataLoader using official split files.
- Added basic preprocessing:
  - `Resize`
  - `ToTensor`
  - normalize to `[-1, 1]`
- Reused DDPM hook extraction from selected blocks/steps.
- Added feature map upsample + concat + flatten into MIL-style tokens.
- Saved one offline feature file per image (`.pt/.npy`).

### 5) Baseline scripts for fair comparison

Added files:
- `MExD_FGVC/baselines/cub_image_dataset.py`
- `MExD_FGVC/baselines/train_resnet_baseline.py`
- `MExD_FGVC/baselines/train_bilinear_baseline.py`

Purpose:
- Provide direct ResNet and Bilinear CNN baselines on CUB official split.

## D. Current scope and gaps

Implemented:
- Official CUB split -> CSV generation
- DDPM offline feature extraction
- MHSA contextual adapter
- Top-K per-expert sparse routing
- FGVC offline-feature training loop

Remaining gap:
- Optional Hydra/OmegaConf configuration management integration.

## E. Notes for next integration step

- If you want stronger alignment with original MExD, you can swap `OfflineFeatureMoE` internals with selected blocks from `MOE_v3_2.py` while keeping this FGVC data interface unchanged.
- If feature dimension is large, keep `hidden_dim` small (e.g., 128/256) to stay within 8GB VRAM budget.
