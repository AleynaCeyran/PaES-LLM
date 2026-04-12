"""
paes_llm_core.py — PaES-LLM Epistemic Projector
================================================
Hocanın teorik yapısına göre güncellenmiş versiyon (v3).

Yeni özellikler:
- Layer-indexed projector W^(l): shared veya layer-specific
- Information-theoretic mu/lambda yorumu (Dosya 2, Section 2)
- Epistemic trajectory takibi T_i
- Epistemic persistence P_i (Dosya 1, Theorem 5)
- Effective depth D_eff_i (Dosya 1, Theorem 4)
- Semantic preservation error norm ||e^(L)|| (Dosya 2, Theorem 1)
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional, List


class PaESLLMCore(nn.Module):
    """
    Belnap L4 Epistemic Projector.

    Maps token embeddings x_i ∈ R^D into epistemic space (μ_i, λ_i) ∈ [0,1]²,
    where:
        μ_i ∝ I(Z_i; x_i)  — mutual information (signal strength)
        λ_i ∝ H(x_i | Z_i) — conditional entropy (uncertainty/dispersion)

    Classification follows the Belnap L4 lattice:
        TRUE  : μ ≥ τ, λ < τ  → c_i = 1.00
        FALSE : μ < τ, λ ≥ τ  → c_i = 0.00 (bypass)
        BOTH  : μ ≥ τ, λ ≥ τ  → c_i = 0.15 (contradiction)
        NONE  : μ < τ, λ < τ  → c_i = 0.25 (indeterminate)

    References:
        - Hoca Dosya 2, Section 2: Information-theoretic interpretation
        - Hoca Dosya 2, Section 3: Optimality criterion
        - Hoca Dosya 1, Theorem 4-5: Effective depth & persistence
    """

    STATE_TRUE  = 0
    STATE_FALSE = 1
    STATE_BOTH  = 2
    STATE_NONE  = 3

    COEFF = {
        STATE_TRUE:  1.00,
        STATE_FALSE: 0.00,
        STATE_BOTH:  0.15,
        STATE_NONE:  0.25,
    }

    def __init__(
        self,
        embed_dim:  int   = 256,
        threshold:  float = 0.5,
        mode:       str   = "projector",
        layer_idx:  Optional[int] = None,   # l ∈ {0,...,L-1}, None = single-block
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.threshold = threshold
        self.mode      = mode.lower()
        self.layer_idx = layer_idx  # Hoca Dosya 1: layer-indexed g^(l)

        if self.mode == "projector":
            # W^(l) ∈ R^{2×D}: layer-specific or shared projector
            self.projector = nn.Linear(embed_dim, 2)
            self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.projector.weight)
        nn.init.zeros_(self.projector.bias)

    def _heuristic_projection(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        PaES-Lite: parameter-free projection.

        μ_i = σ(mean(|x_i|))           ← proportional to signal strength
        λ_i = σ(std(x_i) / mean(|x_i|)) ← proportional to dispersion/uncertainty

        Information-theoretic interpretation (Hoca Dosya 2, Section 2):
            μ_i ∝ I(Z_i; x_i)   [mean activation ~ signal-to-noise]
            λ_i ∝ H(x_i | Z_i)  [coefficient of variation ~ conditional entropy]
        """
        abs_mean = torch.mean(torch.abs(x), dim=-1)
        mu  = torch.sigmoid(abs_mean)
        lam = torch.sigmoid(torch.std(x, dim=-1) / (abs_mean + 1e-6))
        return mu, lam

    def _learned_projection(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        PaES-Full: W^(l) linear projector.
        [μ_i, λ_i] = σ(W^(l) x_i + b^(l))
        Enables independent evidence/uncertainty channels (Hoca Dosya 2, Note).
        """
        latent = self.projector(x)
        mu  = torch.sigmoid(latent[..., 0])
        lam = torch.sigmoid(latent[..., 1])
        return mu, lam

    def _classify(
        self, mu: torch.Tensor, lam: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Belnap L4 classification + energy coefficient assignment.
        Greedy optimal under information-maximization (Hoca Dosya 2, Section 3).
        """
        tau = self.threshold
        state_map = torch.full(mu.shape, self.STATE_TRUE,
                               dtype=torch.long, device=mu.device)
        state_map[~(mu >= tau) &  (lam >= tau)] = self.STATE_FALSE
        state_map[ (mu >= tau) &  (lam >= tau)] = self.STATE_BOTH
        state_map[~(mu >= tau) & ~(lam >= tau)] = self.STATE_NONE

        coeff = torch.ones_like(mu)
        coeff[state_map == self.STATE_FALSE] = self.COEFF[self.STATE_FALSE]
        coeff[state_map == self.STATE_BOTH]  = self.COEFF[self.STATE_BOTH]
        coeff[state_map == self.STATE_NONE]  = self.COEFF[self.STATE_NONE]

        n       = mu.numel()
        n_true  = (state_map == self.STATE_TRUE).sum().item()
        n_false = (state_map == self.STATE_FALSE).sum().item()
        n_both  = (state_map == self.STATE_BOTH).sum().item()
        n_none  = (state_map == self.STATE_NONE).sum().item()

        compute_used  = n_true*1.0 + n_both*0.15 + n_none*0.25
        savings_ratio = 1.0 - (compute_used / n) if n > 0 else 0.0

        stats = {
            "layer_idx":    self.layer_idx,
            "savings":      savings_ratio,
            "pct_true":     n_true  / n,
            "pct_false":    n_false / n,
            "pct_both":     n_both  / n,
            "pct_none":     n_none  / n,
            "mean_mu":      mu.mean().item(),
            "mean_lambda":  lam.mean().item(),
            # Raw tensors for trajectory/persistence/depth computation
            "mu":           mu.detach(),
            "lambda":       lam.detach(),
            "coeff":        coeff.detach(),
            "state_map":    state_map.detach(),
        }
        return coeff, state_map, stats

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        if self.mode == "off":
            shape = x.shape[:-1]
            coeff = torch.ones(shape, device=x.device, dtype=x.dtype)
            smap  = torch.zeros(shape, dtype=torch.long, device=x.device)
            stats = {
                "layer_idx": self.layer_idx,
                "savings": 0.0,
                "pct_true": 1.0, "pct_false": 0.0,
                "pct_both": 0.0, "pct_none":  0.0,
                "mean_mu": 1.0,  "mean_lambda": 0.0,
                "mu": coeff, "lambda": torch.zeros_like(coeff),
                "coeff": coeff, "state_map": smap,
            }
            return coeff, smap, stats

        if self.mode == "projector":
            mu, lam = self._learned_projection(x)
        else:
            mu, lam = self._heuristic_projection(x)

        return self._classify(mu, lam)


# ── Multi-layer epistemic metrics ────────────────────────────────────────────

def compute_epistemic_persistence(
    layer_coeffs: List[torch.Tensor]
) -> torch.Tensor:
    """
    Epistemic persistence (Hoca Dosya 1, Theorem 5):
        P_i = (1/L) * Σ_l 1[c^(l)_i > 0]

    Args:
        layer_coeffs: list of c^(l) tensors, each shape (B, S)
    Returns:
        P: tensor of shape (B, S), values in [0, 1]
    """
    L = len(layer_coeffs)
    active = torch.stack(
        [c > 0 for c in layer_coeffs], dim=0
    ).float()  # (L, B, S)
    return active.mean(dim=0)  # (B, S)


def compute_effective_depth(
    layer_coeffs: List[torch.Tensor]
) -> torch.Tensor:
    """
    Effective depth (Hoca Dosya 1, Theorem 4):
        D_eff_i = Σ_l c^(l)_i

    Args:
        layer_coeffs: list of c^(l) tensors, each shape (B, S)
    Returns:
        D_eff: tensor of shape (B, S), values in [0, L]
    """
    return torch.stack(layer_coeffs, dim=0).sum(dim=0)  # (B, S)


def compute_cumulative_savings(
    layer_coeffs: List[torch.Tensor]
) -> float:
    """
    Full-stack cumulative savings (Hoca Dosya 1, Section D):
        Cost    = (1/LS) * Σ_l Σ_i c^(l)_i
        Savings = 1 - Cost

    Args:
        layer_coeffs: list of c^(l) tensors, each shape (B, S)
    Returns:
        savings: float in [0, 1]
    """
    L  = len(layer_coeffs)
    S  = layer_coeffs[0].numel()
    total = sum(c.sum().item() for c in layer_coeffs)
    return 1.0 - total / (L * S)


def compute_semantic_preservation_bound(
    layer_coeffs:  List[torch.Tensor],
    layer_updates: List[torch.Tensor],
    K: float = 1.0,
) -> torch.Tensor:
    """
    Semantic preservation error bound (Hoca Dosya 2, Theorem 1):
        |R^(L)_i - R̃^(L)_i| ≤ K * Σ_l (1 - c^(l)_i) * ||u^(l)_i||

    Args:
        layer_coeffs:  list of c^(l), shape (B, S)
        layer_updates: list of u^(l) = a^(l) + f^(l), shape (B, S, D)
        K: Lipschitz constant of readout map h
    Returns:
        bound: tensor of shape (B, S)
    """
    bound = torch.zeros_like(layer_coeffs[0])
    for c, u in zip(layer_coeffs, layer_updates):
        # ||(1 - c^(l)) * u^(l)||  per token
        suppressed = (1.0 - c).unsqueeze(-1) * u  # (B, S, D)
        bound += suppressed.norm(dim=-1)           # (B, S)
    return K * bound
