"""
paes/models/transformer.py — PaES-LLM Gated Transformer Blocks

Provides single-block and full-stack implementations of the
PaES-LLM epistemic gating scheme as formalised in:

    Abe & Ceyran (2026). PaES-LLM: Paraconsistent Energy-Saving
    Inference via Belnap L4 Epistemic Gating.

References

Architecture document, Theorems 1–8.
Justification document, Sections 1–3.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from paes.core.projector import (
    PaESLLMCore,
    compute_epistemic_persistence,
    compute_effective_depth,
    compute_cumulative_savings,
    compute_semantic_preservation_bound,
)


class GatedMultiHeadAttention(nn.Module):
    """Multi-head attention with Belnap L4 epistemic gating.

    Implements the gated attention sublayer:
        a_tilde^(l)_i = c^(l)_i * a^(l)_i

    Parameters
    
    embed_dim : int
    num_heads : int
    threshold : float
        Decision threshold tau.
    mode : str
        Projection mode passed to PaESLLMCore.
    layer_idx : int or None
    """

    def __init__(
        self,
        embed_dim:  int,
        num_heads:  int,
        threshold:  float = 0.5,
        mode:       str   = "projector",
        layer_idx:  Optional[int] = None,
    ) -> None:
        super().__init__()
        self.mha  = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.gate = PaESLLMCore(
            embed_dim=embed_dim,
            threshold=threshold,
            mode=mode,
            layer_idx=layer_idx,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        coeff, state_map, stats = self.gate(x)
        attn_out, _ = self.mha(x, x, x)
        return attn_out * coeff.unsqueeze(-1), state_map, stats


class GatedTransformerBlock(nn.Module):
    """Single-block PaES-LLM (Architecture document, Theorem 7, L=1 case).

    Implements the residual update rule:
        x_tilde^(l+1) = x_tilde^(l) + c^(l) * ( a^(l) + f^(l) )

    Parameters
    
    embed_dim : int
    num_heads : int
    ff_dim    : int
        Feed-forward hidden dimension.
    threshold : float
    mode      : str
    layer_idx : int or None
    """

    def __init__(
        self,
        embed_dim:  int,
        num_heads:  int,
        ff_dim:     int,
        threshold:  float = 0.5,
        mode:       str   = "projector",
        layer_idx:  Optional[int] = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.gated_attn = GatedMultiHeadAttention(
            embed_dim, num_heads, threshold, mode, layer_idx
        )
        self.gate_ffn = PaESLLMCore(
            embed_dim=embed_dim,
            threshold=threshold,
            mode=mode,
            layer_idx=layer_idx,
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
            x = x.float()

        residual = x
        attn_out, _, attn_stats = self.gated_attn(self.ln1(x))
        x = residual + attn_out

        residual = x
        ffn_coeff, _, ffn_stats = self.gate_ffn(self.ln2(x))
        x = residual + self.ffn(self.ln2(x)) * ffn_coeff.unsqueeze(-1)

        stats: Dict = {
            "attn_savings":   attn_stats["savings"],
            "ffn_savings":    ffn_stats["savings"],
            "mean_savings":   (attn_stats["savings"] + ffn_stats["savings"]) / 2,
            "attn_pct_false": attn_stats["pct_false"],
            "ffn_pct_false":  ffn_stats["pct_false"],
            "attn_pct_true":  attn_stats["pct_true"],
            "ffn_pct_true":   ffn_stats["pct_true"],
            "mu":             attn_stats["mu"],
            "lambda":         attn_stats["lambda"],
            "coeff":          attn_stats["coeff"],
        }
        return x.to(orig_dtype), stats


class FullStackPaESTransformer(nn.Module):
    """Full-stack PaES-LLM over L transformer layers.

    Implements the complete gating formulation from the Architecture
    document:

        x_tilde^(l+1) = x_tilde^(l) + c^(l) * ( a^(l) + f^(l) ),
            for l = 1, ..., L

    Computes multi-layer epistemic metrics per inference call:

        - Epistemic trajectory  T_i  (Architecture document, Section C)
        - Epistemic persistence P_i  (Theorem 5)
        - Effective depth       D_eff_i  (Theorem 4)
        - Cumulative savings    Save_tot  (Section D)
        - Semantic preservation bound ||e^(L)||  (Justification, Theorem 1)

    Parameters
    
    embed_dim      : int
    num_heads      : int
    ff_dim         : int
    n_layers       : int
        Number of transformer layers L.
    threshold      : float
    mode           : str
    projector_type : str
        "shared"         — single W shared across all layers.
        "layer_specific" — independent W^(l) per layer.
    """

    def __init__(
        self,
        embed_dim:        int,
        num_heads:        int,
        ff_dim:           int,
        n_layers:         int,
        threshold:        float = 0.5,
        mode:             str   = "projector",
        projector_type:   str   = "shared",
    ) -> None:
        super().__init__()
        self.n_layers       = n_layers
        self.projector_type = projector_type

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
        """Apply full-stack epistemic gating.

        Parameters
        
        x : torch.Tensor, shape (B, S, D)
            Input token representations.
        compute_bounds : bool
            Whether to compute the semantic preservation bound
            (Justification document, Theorem 1). Adds one norm
            computation per layer; disabled by default.

        Returns
        
        x_out      : torch.Tensor, shape (B, S, D)
        full_stats : dict
            Multi-layer metrics (savings, persistence, depth, trajectory).
        """
        layer_coeffs:  List[torch.Tensor] = []
        layer_updates: List[torch.Tensor] = []
        layer_mu:      List[torch.Tensor] = []
        layer_lam:     List[torch.Tensor] = []
        layer_savings: List[float]        = []

        x_prev = x
        for block in self.blocks:
            x_out, stats = block(x_prev)
            layer_coeffs.append(stats["coeff"])
            layer_updates.append((x_out - x_prev).detach())
            layer_mu.append(stats["mu"])
            layer_lam.append(stats["lambda"])
            layer_savings.append(stats["mean_savings"])
            x_prev = x_out

        persistence  = compute_epistemic_persistence(layer_coeffs)
        eff_depth    = compute_effective_depth(layer_coeffs)
        cum_savings  = compute_cumulative_savings(layer_coeffs)

        full_stats: Dict = {
            "layer_savings":              layer_savings,
            "mean_layer_savings":         sum(layer_savings) / len(layer_savings),
            "cumulative_savings":         cum_savings,
            "epistemic_persistence_mean": persistence.mean().item(),
            "effective_depth_mean":       eff_depth.mean().item(),
            "effective_depth_max":        eff_depth.max().item(),
            "trajectory": {
                "mu":     [m.cpu() for m in layer_mu],
                "lambda": [l.cpu() for l in layer_lam],
                "coeff":  [c.cpu() for c in layer_coeffs],
            },
            "persistence": persistence,
            "eff_depth":   eff_depth,
        }

        if compute_bounds:
            bound = compute_semantic_preservation_bound(
                layer_coeffs, layer_updates, K=1.0
            )
            full_stats["semantic_preservation_bound_mean"] = bound.mean().item()
            full_stats["semantic_preservation_bound"]      = bound

        return x_prev, full_stats
