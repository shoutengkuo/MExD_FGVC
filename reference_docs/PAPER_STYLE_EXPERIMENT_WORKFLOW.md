# Paper-Style Experiment Workflow

This document describes the current experimental pipeline in a paper-friendly style, focusing on method logic, execution stages, and evaluation protocol.

## 1. Task and Objective

We adapt the core idea of MExD (expert routing over diffusion-informed representations) to fine-grained visual classification on CUB-200-2011 under limited hardware (RTX 3060 Ti, 8GB VRAM).

The pipeline is split into:
- **Stage A: Offline diffusion feature extraction**
- **Stage B: Online lightweight MoE training**

This separation avoids training heavy diffusion backbones jointly with the classifier.

## 2. Dataset and Split Protocol

Dataset:
- CUB-200-2011 (11,788 images, 200 classes).

Split:
- We use the official CUB split metadata (`images.txt`, `train_test_split.txt`, `image_class_labels.txt`) to build deterministic `train.csv` and `val.csv`.
- Labels are mapped to 0-based indexing `[0, 199]`.

## 3. Stage A: Offline Diffusion Feature Extraction

### 3.1 Input preparation
- Input images are resized to a fixed resolution (typically `256x256`).
- Pixel values are normalized to the diffusion model expected range.

### 3.2 Latent-space conversion
- A pretrained Stable Diffusion v1.5 VAE encodes each image into latent code `x0`.

### 3.3 Forward noising
- A fixed timestep `t` is selected (e.g., `t=100`).
- Gaussian noise is added via the scheduler to obtain noisy latent `xt`.

### 3.4 U-Net feature interception
- `xt` and `t` are passed into the frozen SD U-Net.
- We register forward hooks on selected internal blocks (e.g., `mid`, `up0`, `up1`) and capture intermediate maps.
- Captured feature maps are upsampled to a common spatial grid and converted into tokenized MIL-style representations.

### 3.5 Storage
- Per-image features are saved as `.pt` or `.npy`.
- Typical tokenization target is `16x16 = 256` tokens per image.

## 4. Stage B: Online MoE Training

### 4.1 Data interface
- Training reads only offline feature files listed in metadata CSV.
- No diffusion model forward pass is required during classifier training.

### 4.2 Contextual adaptation
- Token sequences are first processed by a lightweight MHSA adapter (`TransformerEncoderLayer`) to exchange local/global context.

### 4.3 Sparse expert routing
- A routing layer produces token-to-expert logits.
- Softmax scores are computed over experts.
- For each expert, only Top-K highest-scoring tokens are retained; lower-score tokens are treated as background/noise and dropped.

### 4.4 Expert prediction and fusion
- Each expert pools its selected tokens to obtain an expert-specific representation.
- Expert heads produce class logits.
- Expert logits are fused into final prediction logits.

### 4.5 Optimization
- Objective: Cross-Entropy classification + routing balance regularization.
- Optimizer: AdamW.

## 5. Metrics and Logging

Primary metrics:
- Top-1 Accuracy
- F1 score (`macro` or `weighted`)

Experiment tracking:
- TensorBoard logging for train/val loss, accuracy, and F1.
- Optional Weights & Biases integration.
- Checkpointing strategy includes:
  - best by validation accuracy
  - best by validation F1
  - periodic checkpoints
  - last checkpoint

## 6. Baseline Comparison Setup

For fair comparison on the same CUB split:
- ResNet50 fine-tuning baseline
- Bilinear CNN baseline (VGG features + bilinear pooling)

Both baselines use image-space training and standard FGVC preprocessing conventions.

## 7. Practical Constraints and Design Rationale

The two-stage pipeline is explicitly designed for low-memory environments:
- heavy diffusion computation moved offline
- online model remains lightweight
- sparse routing further reduces noisy token usage

This enables iterative experimentation on consumer-grade GPUs while preserving diffusion-informed representation benefits.
