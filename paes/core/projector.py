"""
paes/core/projector.py — PaES-LLM Epistemic Projector
Implements the Belnap L4 epistemic projector W^(l) and associated
multi-layer metrics as formalised in:

    Abe & Ceyran (2026). PaES-LLM: Paraconsistent Energy-Saving
    Inference via Belnap L4 Epistemic Gating.

References
Architecture document, Theorems 1–8 (epistemic persistence,
effective depth, semantic preservation bound).
Justification document, Sections 1–3 (information-theoretic
interpretation of mu/lambda, optimality criterion).
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


class PaESLLMCore(nn.Module):
    """Belnap L4 epistemic projector for a single transformer layer.

    Maps token representations x_i in R^D into epistemic coordinates
    (mu_i, lambda_i) in [0, 1]^2, where:

        mu_i     ~ I(Z_i; x_i)      mutual information  (signal strength)
        lambda_i ~ H(x_i | Z_i)     conditional entropy (dispersion)

    Belnap L4 classification (Architecture document, Section 2):

        TRUE  : mu >= tau, lambda <  tau  ->  c_i = 1.00
        FALSE : mu <  tau, lambda >= tau  ->  c_i = 0.00
        BOTH  : mu >= tau, lambda >= tau  ->  c_i = 0.15
        NONE  : mu <  tau, lambda <  tau  ->  c_i = 0.25

    Parameters
    
    embed_dim : int
        Dimensionality of the token representation space D.
    threshold : float
        Decision threshold tau for mu/lambda classification.
    mode : str
        "heuristic"  — parameter-free PaES-Lite projection.
        "projector"  — learned linear projection W^(l) (PaES-Full).
        "off"        — identity pass-through (baseline).
    layer_idx : int or None
        Layer index l in {0, ..., L-1}; None for single-block usage.
    """

    STATE_TRUE  = 0
    STATE_FALSE = 1
    STATE_BOTH  = 2
    STATE_NONE  = 3

    COEFF: Dict[int, float] = {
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
        layer_idx:  Optional[int] = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.threshold = threshold
        self.mode      = mode.lower()
        self.layer_idx = layer_idx

        if self.mode == "projector":
            self.projector = nn.Linear(embed_dim, 2)
            nn.init.xavier_uniform_(self.projector.weight)
            nn.init.zeros_(self.projector.bias)

    def _heuristic_projection(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parameter-free projection (PaES-Lite).

        mu_i     = sigma( mean(|x_i|) )
        lambda_i = sigma( std(x_i) / mean(|x_i|) )

        Justification document, Section 2: mean activation is
        proportional to I(Z_i; x_i); the coefficient of variation
        approximates H(x_i | Z_i).
        """
        abs_mean = torch.mean(torch.abs(x), dim=-1)
        mu  = torch.sigmoid(abs_mean)
        lam = torch.sigmoid(torch.std(x, dim=-1) / (abs_mean + 1e-6))
        return mu, lam

    def _learned_projection(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Learned linear projection (PaES-Full).

        [mu_i, lambda_i] = sigma( W^(l) x_i + b^(l) )

        Allows independent parameterisation of evidence and uncertainty
        channels (Justification document, Section 3, Note).
        """
        latent = self.projector(x)
        return torch.sigmoid(latent[..., 0]), torch.sigmoid(latent[..., 1])

    def _classify(
        self, mu: torch.Tensor, lam: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Assign Belnap L4 states and energy coefficients.

        The assignment is greedy-optimal under the information-
        maximisation criterion (Justification document, Section 3).
        """
        tau = self.threshold

        state_map = torch.full(
            mu.shape, self.STATE_TRUE, dtype=torch.long, device=mu.device
        )
        state_map[~(mu >= tau) &  (lam >= tau)] = self.STATE_FALSE
        state_map[ (mu >= tau) &  (lam >= tau)] = self.STATE_BOTH
        state_map[~(mu >= tau) & ~(lam >= tau)] = self.STATE_NONE

        coeff = torch.ones_like(mu)
        coeff[state_map == self.STATE_FALSE] = self.COEFF[self.STATE_FALSE]
        coeff[state_map == self.STATE_BOTH]  = self.COEFF[self.STATE_BOTH]
        coeff[state_map == self.STATE_NONE]  = self.COEFF[self.STATE_NONE]

        n = mu.numel()
        n_true  = (state_map == self.STATE_TRUE).sum().item()
        n_false = (state_map == self.STATE_FALSE).sum().item()
        n_both  = (state_map == self.STATE_BOTH).sum().item()
        n_none  = (state_map == self.STATE_NONE).sum().item()

        compute_used  = n_true * 1.0 + n_both * 0.15 + n_none * 0.25
        savings_ratio = 1.0 - (compute_used / n) if n > 0 else 0.0

        stats: Dict = {
            "layer_idx":   self.layer_idx,
            "savings":     savings_ratio,
            "pct_true":    n_true  / n,
            "pct_false":   n_false / n,
            "pct_both":    n_both  / n,
            "pct_none":    n_none  / n,
            "mean_mu":     mu.mean().item(),
            "mean_lambda": lam.mean().item(),
            "mu":          mu.detach(),
            "lambda":      lam.detach(),
            "coeff":       coeff.detach(),
            "state_map":   state_map.detach(),
        }
        return coeff, state_map, stats

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Compute epistemic coefficients for input representations x.

        Parameters
        
        x : torch.Tensor, shape (B, S, D)
            Token representations at the current layer.

        Returns
        
        coeff : torch.Tensor, shape (B, S)
            Per-token energy coefficients c_i in {0.00, 0.15, 0.25, 1.00}.
        state_map : torch.Tensor, shape (B, S), dtype long
            Per-token Belnap L4 state indices.
        stats : dict
            Layer-level statistics and intermediate tensors.
        """
        if self.mode == "off":
            shape = x.shape[:-1]
            coeff = torch.ones(shape, device=x.device, dtype=x.dtype)
            smap  = torch.zeros(shape, dtype=torch.long, device=x.device)
            stats: Dict = {
                "layer_idx": self.layer_idx,
                "savings": 0.0,
                "pct_true": 1.0, "pct_false": 0.0,
                "pct_both": 0.0, "pct_none":  0.0,
                "mean_mu": 1.0,  "mean_lambda": 0.0,
                "mu": coeff, "lambda": torch.zeros_like(coeff),
                "coeff": coeff, "state_map": smap,
            }
            return coeff, smap, stats

        mu, lam = (
            self._learned_projection(x)
            if self.mode == "projector"
            else self._heuristic_projection(x)
        )
        return self._classify(mu, lam)


def compute_epistemic_persistence(
    layer_coeffs: List[torch.Tensor],
) -> torch.Tensor:
    """Compute per-token epistemic persistence across layers.

    Architecture document, Theorem 5:
        P_i = (1/L) * sum_l  1[ c^(l)_i > 0 ]

    Parameters
    
    layer_coeffs : list of tensors, each shape (B, S)

    Returns
    
    P : torch.Tensor, shape (B, S), values in [0, 1]
    """
    active = torch.stack([c > 0 for c in layer_coeffs], dim=0).float()
    return active.mean(dim=0)


def compute_effective_depth(
    layer_coeffs: List[torch.Tensor],
) -> torch.Tensor:
    """Compute per-token effective depth.

    Architecture document, Theorem 4:
        D_eff_i = sum_l  c^(l)_i

    Parameters
    
    layer_coeffs : list of tensors, each shape (B, S)

    Returns
    
    D_eff : torch.Tensor, shape (B, S), values in [0, L]
    """
    return torch.stack(layer_coeffs, dim=0).sum(dim=0)


def compute_cumulative_savings(
    layer_coeffs: List[torch.Tensor],
) -> float:
    """Compute full-stack cumulative compute savings.

    Architecture document, Section D:
        Cost    = (1 / L*S) * sum_l sum_i  c^(l)_i
        Savings = 1 - Cost

    Parameters
    
    layer_coeffs : list of tensors, each shape (B, S)

    Returns
    
    savings : float in [0, 1]
    """
    L = len(layer_coeffs)
    S = layer_coeffs[0].numel()
    total = sum(c.sum().item() for c in layer_coeffs)
    return 1.0 - total / (L * S)


def compute_semantic_preservation_bound(
    layer_coeffs:  List[torch.Tensor],
    layer_updates: List[torch.Tensor],
    K: float = 1.0,
) -> torch.Tensor:
    """Compute the per-token semantic preservation error bound.

    Justification document, Theorem 1:
        |R^(L)_i - R_tilde^(L)_i| <= K * sum_l (1 - c^(l)_i) * ||u^(l)_i||

    Parameters
    
    layer_coeffs  : list of c^(l), each shape (B, S)
    layer_updates : list of u^(l) = a^(l) + f^(l), each shape (B, S, D)
    K             : Lipschitz constant of the readout map h.

    Returns
    
    bound : torch.Tensor, shape (B, S)
    """
    bound = torch.zeros_like(layer_coeffs[0])
    for c, u in zip(layer_coeffs, layer_updates):
        suppressed = (1.0 - c).unsqueeze(-1) * u
        bound += suppressed.norm(dim=-1)
    return K * bound
