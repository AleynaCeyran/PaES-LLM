"""
gated_transformer.py — PaES-LLM Full-Stack Gated Transformer
=============================================================
Hocanın teorik yapısına göre güncellenmiş versiyon (v3).

Yeni özellikler:
- FullStackPaESTransformer: L katman boyunca gating
- Layer-indexed projector desteği (shared vs layer-specific)
- Epistemic trajectory T_i takibi
- Epistemic persistence P_i, effective depth D_eff_i
- Cumulative savings hesabı
- Semantic preservation bound ||e^(L)||

Referanslar:
    Hoca Dosya 1: PaES-LLM Architecture (full-stack formülasyon)
    Hoca Dosya 2: Theoretical Foundations (Theorem 1-2)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from src.gating.paes_llm_core import (
    PaESLLMCore,
    compute_epistemic_persistence,
    compute_effective_depth,
    compute_cumulative_savings,
    compute_semantic_preservation_bound,
)


# ── Tek Blok (mevcut kod, geriye dönük uyumlu) ───────────────────────────────

class GatedMultiHeadAttention(nn.Module):
    """
    Epistemic MHA with Belnap L4 gating.
    ã^(l)_i = c^(l)_i · a^(l)_i
    """
    def __init__(
        self,
        embed_dim:  int,
        num_heads:  int,
        threshold:  float = 0.5,
        mode:       str   = "projector",
        layer_idx:  Optional[int] = None,
    ):
        super().__init__()
        self.mha  = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.gate = PaESLLMCore(
            embed_dim=embed_dim, threshold=threshold,
            mode=mode, layer_idx=layer_idx
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        coeff, state_map, stats = self.gate(x)
        attn_out, _ = self.mha(x, x, x)
        return attn_out * coeff.unsqueeze(-1), state_map, stats


class GatedTransformerBlock(nn.Module):
    """
    Single-block PaES-LLM (proof-of-concept, Theorem 7 special case).

    x̃^(l+1) = x̃^(l) + c^(l)(a^(l) + f^(l))

    Bu sınıf FullStackPaESTransformer'ın özel hali (Hoca Dosya 1, Theorem 7):
    L=1 ve tek bloğa gating uygulandığında tam bu formülasyona karşılık gelir.
    """
    def __init__(
        self,
        embed_dim:  int,
        num_heads:  int,
        ff_dim:     int,
        threshold:  float = 0.5,
        mode:       str   = "projector",
        layer_idx:  Optional[int] = None,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.gated_attn = GatedMultiHeadAttention(
            embed_dim, num_heads, threshold, mode, layer_idx
        )
        self.gate_ffn = PaESLLMCore(
            embed_dim=embed_dim, threshold=threshold,
            mode=mode, layer_idx=layer_idx
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict]:
        orig_dtype = x.dtype
        if x.dtype != torch.float32:
            x = x.to(torch.float32)

        # Sublayer 1: Gated Attention
        residual = x
        x_norm   = self.ln1(x)
        attn_out, _, attn_stats = self.gated_attn(x_norm)
        x = residual + attn_out

        # Sublayer 2: Gated FFN
        residual  = x
        x_norm    = self.ln2(x)
        ffn_coeff, _, ffn_stats = self.gate_ffn(x_norm)
        ffn_out   = self.ffn(x_norm) * ffn_coeff.unsqueeze(-1)
        x = residual + ffn_out

        stats = {
            "attn_savings":   attn_stats["savings"],
            "ffn_savings":    ffn_stats["savings"],
            "mean_savings":   (attn_stats["savings"] + ffn_stats["savings"]) / 2,
            "attn_pct_false": attn_stats["pct_false"],
            "ffn_pct_false":  ffn_stats["pct_false"],
            "attn_pct_true":  attn_stats["pct_true"],
            "ffn_pct_true":   ffn_stats["pct_true"],
            # Layer-level mu/lambda/coeff for trajectory tracking
            "mu":     attn_stats["mu"],
            "lambda": attn_stats["lambda"],
            "coeff":  attn_stats["coeff"],
        }
        return x.to(orig_dtype), stats


# ── Full-Stack (yeni, hocanın teorisiyle tam uyumlu) ─────────────────────────

class FullStackPaESTransformer(nn.Module):
    """
    Full-stack PaES-LLM: L katman boyunca epistemic gating.

    Hoca Dosya 1'deki tam formülasyon:
        x̃^(l+1) = x̃^(l) + c^(l)(a^(l) + f^(l)),  l = 1,...,L

    Desteklenen projector tipleri:
        "shared"         — tek W ∈ R^{2×D} tüm katmanlarda
        "layer_specific" — W^(l) ∈ R^{2×D} her katman için ayrı

    Hesaplanan metrikler (Hoca Dosya 1):
        - Epistemic trajectory  T_i = {(mu^(l), lam^(l))}
        - Epistemic persistence P_i (Theorem 5)
        - Effective depth       D_eff_i (Theorem 4)
        - Cumulative savings    Save_tot (Section D)
        - Semantic preservation ||e^(L)|| (Dosya 2, Theorem 1)
    """

    def __init__(
        self,
        embed_dim:        int,
        num_heads:        int,
        ff_dim:           int,
        n_layers:         int,
        threshold:        float = 0.5,
        mode:             str   = "projector",
        projector_type:   str   = "shared",  # "shared" | "layer_specific"
    ):
        super().__init__()
        self.n_layers       = n_layers
        self.projector_type = projector_type
        self.threshold      = threshold

        # L adet GatedTransformerBlock oluştur
        self.blocks = nn.ModuleList([
            GatedTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                threshold=threshold,
                mode=mode,
                layer_idx=l,
            )
            for l in range(n_layers)
        ])

        # Shared projector: W^(l) = W for all l
        if projector_type == "shared" and mode == "projector":
            shared_proj = nn.Linear(embed_dim, 2)
            nn.init.xavier_uniform_(shared_proj.weight)
            nn.init.zeros_(shared_proj.bias)
            for block in self.blocks:
                block.gated_attn.gate.projector = shared_proj
                block.gate_ffn.projector        = shared_proj

    def forward(
        self,
        x: torch.Tensor,
        compute_bounds: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: token embeddings (B, S, D)
            compute_bounds: semantic preservation bound hesapla (yavaş)

        Returns:
            x_out:       gated output (B, S, D)
            full_stats:  tüm multi-layer metrikler
        """
        layer_coeffs   = []   # c^(l) per layer
        layer_updates  = []   # u^(l) = a^(l) + f^(l) per layer
        layer_mu       = []   # mu^(l) per layer
        layer_lam      = []   # lam^(l) per layer
        layer_savings  = []

        x_prev = x
        for l, block in enumerate(self.blocks):
            x_out, stats = block(x_prev)

            # u^(l) = x_out - x_prev  (gated update, residual dahil)
            # Gerçek u^(l) = a^(l) + f^(l) (gated kısım)
            u_l = x_out - x_prev

            layer_coeffs.append(stats["coeff"])
            layer_updates.append(u_l.detach())
            layer_mu.append(stats["mu"])
            layer_lam.append(stats["lambda"])
            layer_savings.append(stats["mean_savings"])

            x_prev = x_out

        # ── Hocanın Teoremleri ─────────────────────────────────────────────

        # Theorem 5: Epistemic persistence P_i = (1/L) * Σ 1[c^(l)_i > 0]
        persistence = compute_epistemic_persistence(layer_coeffs)  # (B, S)

        # Theorem 4: Effective depth D_eff_i = Σ c^(l)_i
        eff_depth = compute_effective_depth(layer_coeffs)           # (B, S)

        # Section D: Cumulative savings
        cum_savings = compute_cumulative_savings(layer_coeffs)

        # Epistemic trajectory T_i (Dosya 1, Section C)
        trajectory = {
            "mu":    [m.cpu() for m in layer_mu],
            "lambda":[l.cpu() for l in layer_lam],
            "coeff": [c.cpu() for c in layer_coeffs],
        }

        full_stats = {
            # Layer-level
            "layer_savings":       layer_savings,
            "mean_layer_savings":  sum(layer_savings) / len(layer_savings),

            # Full-stack metrics (Hoca Dosya 1)
            "cumulative_savings":  cum_savings,
            "epistemic_persistence_mean": persistence.mean().item(),
            "effective_depth_mean":       eff_depth.mean().item(),
            "effective_depth_max":        eff_depth.max().item(),

            # Trajectory (per-token, per-layer)
            "trajectory": trajectory,

            # Per-token tensors
            "persistence": persistence,  # (B, S)
            "eff_depth":   eff_depth,    # (B, S)
        }

        # Theorem 1 bound (opsiyonel — yavaş)
        if compute_bounds:
            bound = compute_semantic_preservation_bound(
                layer_coeffs, layer_updates, K=1.0
            )
            full_stats["semantic_preservation_bound_mean"] = bound.mean().item()
            full_stats["semantic_preservation_bound"]      = bound

        return x_prev, full_stats
