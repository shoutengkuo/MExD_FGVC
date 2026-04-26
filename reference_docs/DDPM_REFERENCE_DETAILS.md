# DDPM Reference Details

This document explains in detail what was referenced from `ddpm-segmentation-master` and how each part was adapted in `MExD_FGVC`.

## 1) Referenced files

- `ddpm-segmentation-master/src/feature_extractors.py`
- `ddpm-segmentation-master/src/datasets.py`
- `ddpm-segmentation-master/generate_dataset.py`
- `ddpm-segmentation-master/README.md`

## 2) Referenced concepts and adaptation mapping

### A. Hook-based U-Net block feature extraction

Reference:
- `FeatureExtractorDDPM` in `src/feature_extractors.py`
- Registers forward hooks on `model.output_blocks[idx]`.

Adaptation in this project:
- `MExD_FGVC/extract_offline_features_ddpm.py`
  - imports `create_feature_extractor(model_type="ddpm", steps, blocks, ...)`
  - uses same block-index based extraction interface.

Why reused:
- This is the most direct and reliable way to get intermediate DDPM U-Net features without modifying model internals.

---

### B. Diffusion step control

Reference:
- DDPM extractor loops over configured `steps` and extracts activations per step.

Adaptation in this project:
- CLI parameters:
  - `--steps` (e.g., `50,150,250`)
  - `--blocks` (e.g., `5,6,7,8,12`)
- This enables quick ablations under limited VRAM.

---

### C. Input transform convention

Reference:
- `make_transform('ddpm', resolution)` in `src/datasets.py`:
  - resize
  - to tensor
  - map to `[-1, 1]`

Adaptation in this project:
- `MExD_FGVC/cub_image_loader.py`
  - `Resize((image_size, image_size))`
  - `ToTensor()`
  - `Normalize([0.5]*3, [0.5]*3)` to get `[-1, 1]`

Reason:
- Keep compatibility with DDPM model expectations.

---

### D. Feature post-processing pattern

Reference:
- `collect_features(...)` in `src/feature_extractors.py`:
  - upsample each layer activation
  - concatenate channels.

Adaptation in this project:
- `flatten_activations_to_tokens(...)` in `extract_offline_features_ddpm.py`:
  - upsample each activation to `token_grid x token_grid`
  - concat channels
  - flatten spatial grid to `[num_tokens, feature_dim]`

Result:
- Generates MIL-style token bags for MoE training.

---

## 3) Files modified/added in this project due to DDPM reference

- Added `MExD_FGVC/cub_image_loader.py`
- Added `MExD_FGVC/extract_offline_features_ddpm.py`
- Updated `MExD_FGVC/RUN_EXAMPLE.md` (extraction step before training)

## 4) What was intentionally NOT copied

- Distributed synthetic sampling loop logic from `generate_dataset.py`
- Segmentation-specific label prediction pipeline
- Large-scale experiment orchestration scripts

Reason:
- Current task is image-level FGVC with offline features, not segmentation sample generation.

## 5) Remaining caveats

- DDPM checkpoint architecture must match expected guided-diffusion defaults.
- `steps/blocks/token_grid` must be tuned for accuracy vs. storage/runtime trade-off.
- Feature dimension depends on selected blocks and upsample strategy; verify before training (`--feat_dim`).
