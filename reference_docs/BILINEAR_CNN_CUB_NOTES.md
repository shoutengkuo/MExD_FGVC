# Bilinear CNN on CUB-200: Reuse Notes for MExD_FGVC

This note summarizes what was referenced from `bilinear-cnn-master`, how CUB-200 is handled there, and what can be reused/adapted in this project.

Status:
- This file is synchronized with current implementation state.
- MHSA contextual adapter and Top-K routing are already implemented in `MExD_FGVC/moe_fgvc.py`.
- Detailed external-reference breakdowns are provided in:
  - `DDPM_REFERENCE_DETAILS.md`
  - `VMOE_REFERENCE_DETAILS.md`

## 1) Referenced source files

- `bilinear-cnn-master/src/cub200.py`
- `bilinear-cnn-master/src/bilinear_cnn_fc.py`
- `bilinear-cnn-master/src/bilinear_cnn_all.py`
- `bilinear-cnn-master/README.txt`

## 2) How traditional FGVC pipeline handles CUB-200 in Bilinear CNN

### A. Data loader design (`cub200.py`)

Key behavior:
- Implements `torch.utils.data.Dataset` class `CUB200`.
- Uses official CUB metadata files:
  - `images.txt`
  - `train_test_split.txt`
  - class inferred from filename prefix in this implementation.
- Produces train/test split according to official split file.
- Converts grayscale image to RGB if needed.
- Saves processed arrays into:
  - `processed/train.pkl`
  - `processed/test.pkl`

Main takeaway:
- CUB split is deterministic and follows official split, not random split.
- Dataset class returns `(image, target)` with optional transforms.

### B. Data augmentation and normalization

Both `bilinear_cnn_fc.py` and `bilinear_cnn_all.py` use:
- Train transforms:
  - `Resize(448)`
  - `RandomHorizontalFlip()`
  - `RandomCrop(448)`
  - `ToTensor()`
  - `Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))`
- Test transforms:
  - `Resize(448)`
  - `CenterCrop(448)`
  - `ToTensor()`
  - same ImageNet normalization

Main takeaway:
- FGVC baseline uses light but standard augmentations.
- Eval uses deterministic center crop.

### C. DataLoader settings

In both scripts:
- train loader:
  - `shuffle=True`
  - `num_workers=4`
  - `pin_memory=True`
- test loader:
  - `shuffle=False`
  - `num_workers=4`
  - `pin_memory=True`

Main takeaway:
- Conventional supervised image pipeline values, easy to transfer where memory permits.

## 3) What can be reused in MExD_FGVC

Your current project is offline-feature training (`.pt/.npy`) rather than raw-image end-to-end training. So reuse should be selective:

### Directly reusable concepts

1. **Official split logic from CUB metadata**
- Reuse the idea of building split from `train_test_split.txt` rather than manual split.
- This is recommended for reproducibility.

2. **Label convention**
- Keep labels as `0..199`.
- Bilinear code also uses zero-based labels.

3. **Loader behavior**
- Train: shuffle on, eval: shuffle off.
- Keep `pin_memory=True` when training on CUDA.

4. **If you later train an image encoder end-to-end**
- Reuse the train/test transform template from bilinear code as a strong baseline.

### Not directly reusable in your current setup

1. **Image augmentations during MoE training**
- Current `MExD_FGVC` pipeline consumes offline features, not images.
- `RandomCrop/Flip` cannot be applied at MoE training stage unless augmentation is done before feature extraction.

2. **Pickle caching strategy (`processed/train.pkl`, `processed/test.pkl`)**
- Bilinear code caches full image arrays in memory-oriented pickle format.
- For your constrained hardware and feature pipeline, file-path metadata CSV is more flexible and lighter.

3. **Legacy PyTorch idioms**
- Repo targets old PyTorch (0.3-era patterns such as `Variable`, `cuda(async=True)`), should not be copied as-is.

## 4) Suggested modifications for this project

This section maps bilinear-cnn references to changes for `MExD_FGVC`.

### A. Add official CUB split generation step (recommended)

Reference source:
- `bilinear-cnn-master/src/cub200.py` split logic based on `train_test_split.txt`.

Suggested change in your project:
- Add a small preprocessing script to read:
  - `data/CUB_200_2011/images.txt`
  - `data/CUB_200_2011/train_test_split.txt`
  - `data/CUB_200_2011/image_class_labels.txt`
- Emit:
  - `train.csv`
  - `val.csv`
  with columns `feature_path,label`.

### B. Keep current offline-feature dataset, but align with CUB metadata

Reference source:
- `CUB200.__getitem__` style in `cub200.py` (strict per-sample image-label mapping).

Suggested change in your project:
- Ensure each offline feature file corresponds to one exact image ID from CUB metadata.
- Keep mapping deterministic and traceable (same split every run).

### C. Optional: augmentation before feature extraction

Reference source:
- augmentation pipeline in `bilinear_cnn_fc.py` and `bilinear_cnn_all.py`.

Suggested change in your project:
- If you want augmentation benefits, apply augmentations when extracting offline features (image -> augmentation -> diffusion feature), not during MoE training.

## 5) Concrete code references (for quick lookup)

- CUB dataset class:
  - `bilinear-cnn-master/src/cub200.py` -> `class CUB200`
- Official split extraction:
  - `bilinear-cnn-master/src/cub200.py` -> `_extract()`
- Train transforms:
  - `bilinear-cnn-master/src/bilinear_cnn_fc.py` -> `train_transforms`
  - `bilinear-cnn-master/src/bilinear_cnn_all.py` -> `train_transforms`
- Test transforms:
  - `bilinear-cnn-master/src/bilinear_cnn_fc.py` -> `test_transforms`
  - `bilinear-cnn-master/src/bilinear_cnn_all.py` -> `test_transforms`

## 6) Final recommendation for MExD_FGVC

For your current objective (offline diffusion features + lightweight MoE):
- Keep `MExD_FGVC/fgvc_dataset.py` style loader.
- Borrow **split discipline** from bilinear-cnn (`train_test_split.txt`).
- Borrow **augmentation policy** only for the offline feature extraction stage.
- Do not directly port old training code from bilinear-cnn due to framework age and mismatched training target.

## 7) Implemented in this project

The following changes have now been applied to `MExD_FGVC`:

- Added `build_cub_split_csv.py`
  - Reads official CUB files:
    - `images.txt`
    - `train_test_split.txt`
    - `image_class_labels.txt`
  - Generates:
    - `train.csv`
    - `val.csv`
  - Output format: `feature_path,label` with 0-based labels.
- Updated `RUN_EXAMPLE.md`
  - Added a one-command step to generate CSV from official split.
  - Training command now points to generated `train.csv`/`val.csv`.

## 8) DDPM extraction implementation update

To close the offline-feature extraction gap, the following has been added:

- `cub_image_loader.py`
  - New CUB image DataLoader with official split support (`all/train/val`).
  - Applies basic preprocessing (`Resize`, tensor conversion, normalization to [-1, 1]).
- `extract_offline_features_ddpm.py`
  - Reuses `ddpm-segmentation-master/src/feature_extractors.py` to hook U-Net output blocks.
  - Supports configurable diffusion steps and block indices.
  - Upsamples and concatenates selected block activations.
  - Flattens to MIL tokens and saves per-image tensors as `.pt` or `.npy`.

## 9) Baseline and metric updates

The following comparison and evaluation updates have been added:

- Added F1 metrics in `train_fgvc.py`
  - `torchmetrics.MulticlassF1Score` first
  - `sklearn.metrics.f1_score` fallback
- Added experiment tracking utilities in `train_fgvc.py`
  - TensorBoard logging
  - optional W&B logging
  - structured checkpointing (best-by-acc, best-by-f1, periodic, last)
- Added baseline scripts:
  - `baselines/train_resnet_baseline.py`
  - `baselines/train_bilinear_baseline.py`
  - `baselines/cub_image_dataset.py`

Reference sources used for these baseline additions:
- `resnet_finetune_cub-master/models/models_for_cub.py`
- `resnet_finetune_cub-master/cub.py`
- `bilinear-cnn-master/src/bilinear_cnn_fc.py`
- `bilinear-cnn-master/src/bilinear_cnn_all.py`
- `bilinear-cnn-master/src/cub200.py`
