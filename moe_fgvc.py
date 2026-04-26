from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleExpert(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OfflineFeatureMoE(nn.Module):
    """
    Lightweight MoE for offline feature bags.
    Input: [B, N, D] or [N, D]
    Output: dict with logits/prob/pred + routing diagnostics.
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        num_experts: int = 2,
        hidden_dim: int = 256,
        adapter_heads: int = 8,
        adapter_dropout: float = 0.1,
        top_k_tokens_per_expert: int = 32,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.num_experts = num_experts
        self.top_k_tokens_per_expert = top_k_tokens_per_expert

        if feat_dim % adapter_heads != 0:
            raise ValueError(
                f"feat_dim ({feat_dim}) must be divisible by adapter_heads ({adapter_heads})."
            )

        # Contextual adapter: single-layer MHSA before routing.
        self.adapter = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=adapter_heads,
            dim_feedforward=feat_dim * 2,
            dropout=adapter_dropout,
            batch_first=True,
            activation="gelu",
        )

        # MExD-inspired token routing.
        self.gate = nn.Linear(feat_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SimpleExpert(feat_dim, hidden_dim, num_classes) for _ in range(num_experts)]
        )

    def _ensure_3d(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(f"Expected [B,N,D] or [N,D], got {tuple(x.shape)}")
        return x

    def forward(self, feats: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        feats = self._ensure_3d(feats)  # [B, N, D]

        # For low-resource setup, keep batch size 1.
        if feats.shape[0] != 1:
            raise ValueError("Current skeleton expects batch size = 1 for variable token length.")

        # Apply MHSA contextualization before routing.
        tokens = self.adapter(feats)[0]  # [N, D]
        router_logits = self.gate(tokens)  # [N, E]
        routing_probs = F.softmax(router_logits, dim=-1)  # V-MoE style softmax gating

        expert_logits = []
        aux_balance_loss = torch.tensor(0.0, device=tokens.device)
        expert_kept_counts = []

        for expert_idx, expert in enumerate(self.experts):
            # True Top-K routing per expert:
            # keep only top-k scoring tokens for this expert and drop the rest.
            expert_scores = routing_probs[:, expert_idx]  # [N]
            k = min(max(self.top_k_tokens_per_expert, 1), expert_scores.shape[0])
            topk_vals, topk_idx = torch.topk(expert_scores, k=k, dim=0, largest=True, sorted=False)

            # Drop low-score tokens (background/noise) by not dispatching them.
            keep_mask = topk_vals > 0
            if keep_mask.any():
                selected_idx = topk_idx[keep_mask]
                selected_weights = topk_vals[keep_mask]
                expert_tokens = tokens[selected_idx] * selected_weights.unsqueeze(-1)
                pooled = expert_tokens.sum(dim=0, keepdim=True) / (selected_weights.sum() + 1e-8)
                logits = expert(pooled)  # [1, C]
                fraction = keep_mask.float().mean()
                expert_kept_counts.append(int(selected_idx.numel()))
            else:
                logits = torch.zeros((1, self.num_classes), device=tokens.device)
                fraction = torch.tensor(0.0, device=tokens.device)
                expert_kept_counts.append(0)

            # Encourage non-collapsed routing.
            target_fraction = 1.0 / self.num_experts
            aux_balance_loss = aux_balance_loss + (fraction - target_fraction).pow(2)
            expert_logits.append(logits)

        # Uniform merge across expert heads (simple baseline).
        stacked = torch.stack(expert_logits, dim=0)  # [E, 1, C]
        fused_logits = stacked.mean(dim=0)  # [1, C]
        y_prob = torch.softmax(fused_logits, dim=-1)
        y_hat = torch.argmax(fused_logits, dim=-1)

        out = {
            "Y_logits": fused_logits,
            "Y_prob": y_prob,
            "Y_hat": y_hat,
            "router_logits": router_logits,
            "routing_probs": routing_probs,
            "top_k_tokens_per_expert": self.top_k_tokens_per_expert,
            "expert_kept_counts": torch.tensor(expert_kept_counts, device=tokens.device),
        }
        return out, aux_balance_loss
