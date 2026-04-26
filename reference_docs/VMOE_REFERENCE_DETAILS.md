# VMOE Reference Details

This document explains in detail what was referenced from `vmoe-main` and how those ideas were adapted in `MExD_FGVC`.

## 1) Referenced file

- `vmoe-main/vmoe/nn/routing.py`

## 2) Referenced concepts and adaptation mapping

### A. Router logits + softmax over experts

Reference:
- V-MoE router computes dense logits per (token, expert), then applies softmax over expert dimension.

Adaptation in this project:
- `MExD_FGVC/moe_fgvc.py`
  - `router_logits = self.gate(tokens)`
  - `routing_probs = F.softmax(router_logits, dim=-1)`

Why reused:
- This is the standard MoE gating formulation and provides stable score normalization.

---

### B. Sparse routing via Top-K

Reference:
- V-MoE uses top-k style sparse dispatch mechanisms (per-item or per-expert variants).

Adaptation in this project:
- Implemented **per-expert top-k token filtering**:
  - for each expert, compute token scores from `routing_probs[:, expert_idx]`
  - keep only `torch.topk(..., k=top_k_tokens_per_expert)`
  - drop low-score tokens as background/noise

Reason:
- Matches project requirement to suppress noisy/background tokens for FGVC.

---

### C. Balancing motivation

Reference:
- V-MoE discusses auxiliary losses (importance/load style) to prevent routing collapse.

Adaptation in this project:
- Kept a lightweight balance regularization term based on token fractions per expert.
- This is a simplified approximation suitable for current PyTorch baseline.

---

## 3) Files modified due to V-MoE reference

- Updated `MExD_FGVC/moe_fgvc.py`
  - Added MHSA contextual adapter before routing.
  - Switched from argmax-only dispatch to Top-K per-expert sparse routing.
  - Added routing diagnostics in output dict (`routing_probs`, kept token counts).

- Updated `MExD_FGVC/train_fgvc.py`
  - Added arguments:
    - `--adapter_heads`
    - `--adapter_dropout`
    - `--top_k_tokens_per_expert`

## 4) What was intentionally NOT copied

- JAX/Flax dispatcher implementation and distributed router internals
- Noisy router and full load/importance auxiliary objectives
- Complex capacity-constrained dispatch operators

Reason:
- Current pipeline is single-GPU PyTorch and designed for lightweight reproducible FGVC experiments.

## 5) Current status and next optional upgrades

Already implemented:
- softmax router + sparse top-k filtering
- contextual MHSA before routing

Optional future upgrades:
- stronger auxiliary routing losses (importance/load-style)
- capacity constraints per expert
- top-2 (or top-n) experts per token with weighted combination
