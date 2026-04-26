# Run Example (MExD_FGVC)

Use this as a minimal start command for offline feature training.

## 1) Extract offline DDPM features from CUB images

```bash
py -3 extract_offline_features_ddpm.py ^
  --ddpm_repo ..\ddpm-segmentation-master ^
  --cub_root data/CUB_200_2011 ^
  --output_root data/CUB_200_2011/offline_features ^
  --split all ^
  --image_size 256 ^
  --token_grid 16 ^
  --steps 50,150,250 ^
  --blocks 5,6,7,8,12 ^
  --model_path <your_ddpm_checkpoint.pt> ^
  --save_ext .pt
```

Notes:
- `token_grid=16` means each image is converted into `16*16=256` MIL tokens.
- The script applies basic `Resize + Normalize` and saves one feature tensor per image.
- For quick smoke test, append `--max_images 20`.

## 2) Build metadata CSV from official CUB split

```bash
py -3 build_cub_split_csv.py ^
  --cub_root data/CUB_200_2011 ^
  --train_csv train.csv ^
  --val_csv val.csv ^
  --feature_ext .pt
```

This reads:
- `data/CUB_200_2011/images.txt`
- `data/CUB_200_2011/train_test_split.txt`
- `data/CUB_200_2011/image_class_labels.txt`

and writes:
- `train.csv`
- `val.csv`

## 3) Prepare feature paths

- Copy `sample_train.csv` and `sample_val.csv`
- Replace `feature_path` with your real offline feature file paths (`.pt` or `.npy`)
- Keep `label` as integer class id (CUB-200: `0~199`)
- Your real dataset root is now under `data/CUB_200_2011/`
- Put extracted offline features under:
  - `data/CUB_200_2011/offline_features/train/...`
  - `data/CUB_200_2011/offline_features/val/...`

## 4) Determine feature dimension

`--feat_dim` must match your offline feature tensor last dimension `D`.

Examples:
- feature shape `[N, 512]` -> `--feat_dim 512`
- feature shape `[N, 768]` -> `--feat_dim 768`
- feature shape `[N, 1024]` -> `--feat_dim 1024`

## 5) Run training

```bash
py -3 train_fgvc.py ^
  --train_csv train.csv ^
  --val_csv val.csv ^
  --root_dir . ^
  --num_classes 200 ^
  --feat_dim 512 ^
  --num_experts 2 ^
  --hidden_dim 256 ^
  --epochs 30 ^
  --lr 2e-4 ^
  --weight_decay 1e-4 ^
  --num_workers 2
```

Notes:
- This skeleton assumes variable token count per sample, so it uses `batch_size=1`.
- Best checkpoint is saved as `best_moe_fgvc.pt`.
- `feature_path` must point to offline feature files (`.pt/.npy`), not raw image files (`.jpg`).
- For 8GB VRAM, start with:
  - `--num_experts 2`
  - `--hidden_dim 128` or `256`
  - `--num_workers 2`
