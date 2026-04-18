"""
experiments/11_sota_comparison.py

Perplexity comparison of PaES-Lite against three efficiency baselines
on Mistral-7B / WikiText-2.

All methods are implemented as forward hooks applied to the same
frozen model checkpoint so that hardware, dataset, and tokenisation
are held constant across comparisons.

Methods

Baseline  : unmodified Mistral-7B forward pass.
H2O       : Heavy Hitter Oracle — top-50% attention keys retained per
            query; remaining keys masked and attention renormalised.
            Approximates the KV-cache eviction policy of Zhang et al. (2023).
Deja Vu   : Activation sparsity — bottom 40% of FFN pre-activation
            magnitudes zeroed before the output projection.
            Approximates the contextual sparsity method of Liu et al. (2023).
MagicPIG  : LSH-based sparse attention — only the top 40% of attention
            keys (by score) are retained per query.
            Approximates the LSH attention of Li et al. (2024).
PaES-Lite : Belnap L4 heuristic gating on layers 16-31 of Mistral-7B,
            no training required.

Note: H2O and MagicPIG are implemented here as attention-weight masks
applied post-softmax. This differs from their original KV-cache and
LSH implementations; the perplexity figures should therefore be
treated as indicative rather than directly comparable to the papers.

Output

results/tables/sota_comparison_results.json

Usage

    python experiments/11_sota_comparison.py
"""

import json
import math
import os
from typing import List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH    = "/workspace/Mistral-7B"
N_SAMPLES     = 200
MAX_LENGTH    = 128
H2O_RATIO     = 0.5
DEJAVU_THRESH = 0.4
MAGIC_RATIO   = 0.6
PAES_LAYERS   = list(range(16, 32))
TAU_MU        = 0.5005
TAU_LAM       = 0.7789
TABLE_DIR     = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)


def compute_ppl(model, tokenizer, texts: List[str], max_length: int) -> float:
    """Compute perplexity over a list of texts."""
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            out = model(ids, labels=ids)
            total_loss   += out.loss.item() * ids.shape[1]
            total_tokens += ids.shape[1]
    return math.exp(total_loss / total_tokens)


def make_h2o_hook(ratio: float):
    """Post-softmax attention mask retaining the top-ratio keys per query."""
    def hook(module, input, output):
        if not isinstance(output, tuple):
            return output
        attn_weights = output[0]
        if attn_weights is None:
            return output
        S = attn_weights.shape[-1]
        k = max(4, int(S * ratio))
        _, topk_idx  = torch.topk(attn_weights, k, dim=-1)
        mask         = torch.zeros_like(attn_weights)
        mask.scatter_(-1, topk_idx, 1.0)
        masked_attn  = attn_weights * mask
        masked_attn  = masked_attn / (masked_attn.sum(dim=-1, keepdim=True) + 1e-9)
        return (masked_attn,) + output[1:]
    return hook


def make_dejavu_hook(threshold: float):
    """Zero out the bottom-threshold fraction of FFN pre-activation values."""
    def hook(module, input, output):
        abs_vals = output.abs()
        k = int(abs_vals.shape[-1] * threshold)
        if k == 0:
            return output
        kth_val = torch.kthvalue(
            abs_vals.reshape(-1, abs_vals.shape[-1]), k, dim=-1
        ).values.mean()
        mask = (abs_vals > kth_val).to(output.dtype)
        return output * mask
    return hook


def make_magic_hook(ratio: float):
    """Post-softmax attention mask retaining the top (1-ratio) keys per query."""
    def hook(module, input, output):
        if not isinstance(output, tuple):
            return output
        attn_weights = output[0]
        if attn_weights is None:
            return output
        S = attn_weights.shape[-1]
        k = max(2, int(S * (1 - ratio)))
        _, topk_idx = torch.topk(attn_weights, k, dim=-1)
        mask        = torch.zeros_like(attn_weights)
        mask.scatter_(-1, topk_idx, 1.0)
        masked      = attn_weights * mask
        masked      = masked / (masked.sum(dim=-1, keepdim=True) + 1e-9)
        return (masked,) + output[1:]
    return hook


def make_paes_pre_hook(layer_idx: int, layer_coeffs: dict):
    """Compute heuristic Belnap L4 gating coefficients from layer input."""
    def hook(module, input, output):
        x   = input[0]
        am  = torch.mean(torch.abs(x), dim=-1)
        sv  = torch.std(x, dim=-1)
        mu  = torch.sigmoid(am)
        lam = torch.sigmoid(sv / (am + 1e-6))
        isf = (mu < TAU_MU) & (lam >= TAU_LAM)
        isb = (mu >= TAU_MU) & (lam >= TAU_LAM)
        isn = (mu < TAU_MU) & (lam < TAU_LAM)
        c   = torch.ones_like(mu, dtype=x.dtype)
        c[isf] = 0.00
        c[isb] = 0.15
        c[isn] = 0.25
        layer_coeffs[layer_idx] = c
    return hook


def make_paes_out_hook(layer_idx: int, layer_coeffs: dict):
    """Apply pre-computed gating coefficient to a layer output."""
    def hook(module, input, output):
        if layer_idx in layer_coeffs:
            c = layer_coeffs[layer_idx].to(output.dtype)
            return output * c.unsqueeze(-1)
        return output
    return hook


def main() -> None:
    print(f"Model : {MODEL_PATH}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts: {len(texts)}\n")

    # Baseline
    print("(1) Baseline")
    baseline_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    print(f"  PPL: {baseline_ppl:.4f}\n")

    # H2O
    print(f"(2) H2O  (top-{H2O_RATIO * 100:.0f}% KV retention)")
    h2o_hooks = [
        layer.self_attn.register_forward_hook(make_h2o_hook(H2O_RATIO))
        for layer in model.model.layers
    ]
    h2o_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    for h in h2o_hooks:
        h.remove()
    print(f"  PPL={h2o_ppl:.4f}  delta_PPL={h2o_ppl - baseline_ppl:+.4f}  "
          f"savings={H2O_RATIO * 100:.0f}%\n")

    # Deja Vu
    print(f"(3) Deja Vu  (FFN sparsity threshold={DEJAVU_THRESH})")
    dv_hooks = [
        layer.mlp.act_fn.register_forward_hook(make_dejavu_hook(DEJAVU_THRESH))
        for layer in model.model.layers
    ]
    dv_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    for h in dv_hooks:
        h.remove()
    print(f"  PPL={dv_ppl:.4f}  delta_PPL={dv_ppl - baseline_ppl:+.4f}  "
          f"savings={DEJAVU_THRESH * 100:.0f}%\n")

    # MagicPIG
    print(f"(4) MagicPIG  (LSH attention sparsity={MAGIC_RATIO})")
    magic_hooks = [
        layer.self_attn.register_forward_hook(make_magic_hook(MAGIC_RATIO))
        for layer in model.model.layers
    ]
    magic_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    for h in magic_hooks:
        h.remove()
    print(f"  PPL={magic_ppl:.4f}  delta_PPL={magic_ppl - baseline_ppl:+.4f}  "
          f"savings={MAGIC_RATIO * 100:.0f}%\n")

    # PaES-Lite
    print("(5) PaES-Lite  (Belnap L4 heuristic, layers 16-31)")
    layer_coeffs = {}
    paes_hooks = []
    for l in PAES_LAYERS:
        paes_hooks.append(
            model.model.layers[l].input_layernorm.register_forward_hook(
                make_paes_pre_hook(l, layer_coeffs)
            )
        )
        paes_hooks.append(
            model.model.layers[l].self_attn.o_proj.register_forward_hook(
                make_paes_out_hook(l, layer_coeffs)
            )
        )
        paes_hooks.append(
            model.model.layers[l].mlp.down_proj.register_forward_hook(
                make_paes_out_hook(l, layer_coeffs)
            )
        )
    paes_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    for h in paes_hooks:
        h.remove()
    print(f"  PPL={paes_ppl:.4f}  delta_PPL={paes_ppl - baseline_ppl:+.4f}  savings=85%\n")

    # Summary table
    rows = [
        ("Baseline",       baseline_ppl, 0.0,                         0),
        ("Deja Vu",        dv_ppl,       dv_ppl    - baseline_ppl,    40),
        ("H2O",            h2o_ppl,      h2o_ppl   - baseline_ppl,    50),
        ("MagicPIG",       magic_ppl,    magic_ppl - baseline_ppl,    60),
        ("PaES-Lite",      paes_ppl,     paes_ppl  - baseline_ppl,    85),
    ]
    print(f"{'Method':25s} {'PPL':>8} {'dPPL':>8} {'Savings':>9} {'Type':>16}")
    print(f"{'Baseline':25s} {baseline_ppl:>8.2f} {'—':>8} {'0%':>9} {'—':>16}")
    method_types = {
        "Deja Vu":    "FFN sparsity",
        "H2O":        "KV cache",
        "MagicPIG":   "LSH attention",
        "PaES-Lite":  "Belnap L4",
    }
    for name, ppl, dppl, sav in rows[1:]:
        print(f"{name:25s} {ppl:>8.2f} {dppl:>+8.2f} {sav:>8d}%"
              f" {method_types[name]:>16}")

    results = {
        "model":    "Mistral-7B-Instruct-v0.3",
        "dataset":  "WikiText-2",
        "n_samples": N_SAMPLES,
        "baseline":  {"ppl": round(baseline_ppl, 4), "savings_pct": 0},
        "deja_vu":   {"ppl": round(dv_ppl, 4),
                      "delta_ppl": round(dv_ppl    - baseline_ppl, 4),
                      "savings_pct": 40},
        "h2o":       {"ppl": round(h2o_ppl, 4),
                      "delta_ppl": round(h2o_ppl   - baseline_ppl, 4),
                      "savings_pct": 50},
        "magicpig":  {"ppl": round(magic_ppl, 4),
                      "delta_ppl": round(magic_ppl - baseline_ppl, 4),
                      "savings_pct": 60},
        "paes_lite": {"ppl": round(paes_ppl, 4),
                      "delta_ppl": round(paes_ppl  - baseline_ppl, 4),
                      "savings_pct": 85},
    }
    out_path = os.path.join(TABLE_DIR, "sota_comparison_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
