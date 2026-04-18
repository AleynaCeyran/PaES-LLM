"""
experiments/12_scaling_analysis.py
=====================================
Scaling analysis of PaES-Full (soft gating) across three model scales.

Each model is evaluated with its corresponding trained projector
checkpoint. The script reports baseline perplexity, PaES-Full
perplexity, delta PPL, and compute savings for each scale point,
enabling the construction of a scaling curve spanning two orders of
magnitude in parameter count.

Models
------
SmolLM-135M  :  135M parameters, 30 layers, D=576
SmolLM2-1.7B : 1700M parameters, 24 layers, D=2048
Mistral-7B   : 7248M parameters, 32 layers, D=4096

Output
------
results/tables/scaling_final_results.json

Usage
-----
    python experiments/12_scaling_analysis.py
"""

import json
import math
import os
from typing import Dict, List

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT_DIR  = "results/checkpoints"
TABLE_DIR = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

CONFIGS: List[Dict] = [
    {
        "name":         "SmolLM-135M",
        "path":         "HuggingFaceTB/SmolLM-135M",
        "n_params_M":   135,
        "n_layers":     30,
        "gated_layers": list(range(15, 30)),
        "proj_path":    os.path.join(CKPT_DIR, "smollm135m_projectors.pt"),
        "embed_dim":    576,
    },
    {
        "name":         "SmolLM2-1.7B",
        "path":         "/workspace/SmolLM2-1.7B",
        "n_params_M":   1700,
        "n_layers":     24,
        "gated_layers": list(range(12, 24)),
        "proj_path":    os.path.join(CKPT_DIR, "smollm2_projectors_v2.pt"),
        "embed_dim":    2048,
    },
    {
        "name":         "Mistral-7B",
        "path":         "/workspace/Mistral-7B",
        "n_params_M":   7248,
        "n_layers":     32,
        "gated_layers": list(range(16, 32)),
        "proj_path":    os.path.join(CKPT_DIR, "paes_full_projectors_v4.pt"),
        "embed_dim":    4096,
    },
]

N_SAMPLES  = 200
MAX_LENGTH = 128


class SoftProjector(nn.Module):
    """Differentiable epistemic projector for a single transformer layer.

    Parameters
    ----------
    D : int
        Token representation dimensionality.
    beta_init : float
        Initial value for the learnable sharpness parameter beta.
    """

    def __init__(self, D: int, beta_init: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out     = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta    = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))


def evaluate_model(cfg: Dict, texts: List[str]) -> Dict:
    """Load one model+projector pair and compute baseline and PaES PPL.

    Parameters
    ----------
    cfg   : model configuration dict from CONFIGS.
    texts : pre-filtered WikiText-2 test sentences.

    Returns
    -------
    result : dict with baseline_ppl, paes_full_ppl, delta_ppl, savings_pct.
    """
    print(f"\nModel : {cfg['name']}  ({cfg['n_params_M']}M parameters)")

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"],
        dtype=torch.float16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()
    device = next(model.parameters()).device

    projectors = nn.ModuleList([
        SoftProjector(cfg["embed_dim"]).to(device)
        for _ in range(len(cfg["gated_layers"]))
    ])
    projectors.load_state_dict(torch.load(cfg["proj_path"], map_location=device))
    projectors.eval()

    # Baseline perplexity
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss / total_tok)
    print(f"  Baseline PPL : {baseline_ppl:.4f}")

    # PaES-Full perplexity
    proj_idx_map = {l: i for i, l in enumerate(cfg["gated_layers"])}
    savings_acc: List[float] = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            pidx  = proj_idx_map[layer_idx]
            out_t = output if not isinstance(output, tuple) else output[0]
            c     = projectors[pidx](out_t.float())
            savings_acc.append(1.0 - c.mean().item())
            gated = out_t * c.to(out_t.dtype).unsqueeze(-1)
            return (gated,) + output[1:] if isinstance(output, tuple) else gated
        return hook

    hooks = []
    for l in cfg["gated_layers"]:
        layer = model.model.layers[l]
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(l)))

    paes_loss, paes_tok = 0.0, 0
    all_savings: List[float] = []

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            savings_acc.clear()
            out = model(ids, labels=ids)
            paes_loss += out.loss.item() * ids.shape[1]
            paes_tok  += ids.shape[1]
            if savings_acc:
                all_savings.append(sum(savings_acc) / len(savings_acc))

    for h in hooks:
        h.remove()

    paes_ppl  = math.exp(paes_loss / paes_tok)
    mean_sav  = sum(all_savings) / len(all_savings) if all_savings else 0.0
    delta_ppl = paes_ppl - baseline_ppl
    print(f"  PaES-Full PPL: {paes_ppl:.4f}")
    print(f"  delta_PPL    : {delta_ppl:+.4f}")
    print(f"  Savings      : {mean_sav * 100:.2f}%")

    del model, projectors
    torch.cuda.empty_cache()

    return {
        "model":          cfg["name"],
        "n_params_M":     cfg["n_params_M"],
        "baseline_ppl":   round(baseline_ppl, 4),
        "paes_full_ppl":  round(paes_ppl, 4),
        "delta_ppl":      round(delta_ppl, 4),
        "savings_pct":    round(mean_sav * 100, 2),
    }


def main() -> None:
    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts: {len(texts)}\n")

    results = [evaluate_model(cfg, texts) for cfg in CONFIGS]

    print(f"\nScaling analysis summary — PaES-Full soft gating")
    print(f"{'Model':20s} {'Params':>7} {'PPL':>8} {'dPPL':>8} {'Savings':>9}")
    print(f"  " + "-" * 55)
    for r in results:
        print(
            f"  {r['model']:20s} {r['n_params_M']:>6}M"
            f" {r['baseline_ppl']:>8.2f} {r['delta_ppl']:>+8.2f}"
            f" {r['savings_pct']:>8.2f}%"
        )

    out_path = os.path.join(TABLE_DIR, "scaling_final_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
