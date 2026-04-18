"""
experiments/04_multilayer_gating.py

Layer-wise heuristic gating analysis for Mistral-7B.

For each of the 32 transformer layers, token representations are
projected into (mu, lambda) epistemic coordinates and classified
according to the Belnap L4 lattice. The following metrics are
computed across the full stack:

- Per-layer Belnap state distribution (TRUE / FALSE / BOTH / NONE)
- Per-layer compute savings estimate
- Epistemic persistence P_i (Architecture document, Theorem 5)
- Effective depth D_eff_i (Architecture document, Theorem 4)
- Cumulative full-stack savings (Architecture document, Section D)

Output

results/tables/multilayer_gating_results.json

Usage

    python experiments/04_multilayer_gating.py
"""

import json
import math
import os
from collections import defaultdict
from typing import Dict, List

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/workspace/Mistral-7B"
TAU_MU     = 0.5005
TAU_LAM    = 0.7789
N_SAMPLES  = 50
MAX_LENGTH = 128
OUTPUT_DIR = "results/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


def compute_mu_lam(emb: torch.Tensor):
    """Compute heuristic (mu, lambda) from a single token embedding."""
    abs_mean = torch.mean(torch.abs(emb)).item()
    std_val  = torch.std(emb).item()
    return sigmoid(abs_mean), sigmoid(std_val / (abs_mean + 1e-6))


def classify(mu: float, lam: float) -> str:
    """Assign a Belnap L4 state from (mu, lambda) coordinates."""
    if mu >= TAU_MU and lam <  TAU_LAM:
        return "TRUE"
    if mu <  TAU_MU and lam >= TAU_LAM:
        return "FALSE"
    if mu >= TAU_MU and lam >= TAU_LAM:
        return "BOTH"
    return "NONE"


def main() -> None:
    print(f"Model : {MODEL_PATH}")
    print(f"tau_mu={TAU_MU}  tau_lam={TAU_LAM}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
        output_hidden_states=True,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    print(f"Layers    : {n_layers}")

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts     : {len(texts)}\n")

    layer_stats: Dict      = {l: defaultdict(int) for l in range(n_layers)}
    token_active_layers: List[List[bool]] = []

    print(f"Running layer-wise analysis ({N_SAMPLES} texts × {n_layers} layers)...")
    with torch.no_grad():
        for text_idx, text in enumerate(texts):
            enc = tokenizer(
                text, return_tensors="pt",
                max_length=MAX_LENGTH, truncation=True,
            )
            input_ids = enc["input_ids"].to(model.device)

            out           = model(input_ids, output_hidden_states=True)
            hidden_states = out.hidden_states
            seq_len       = input_ids.shape[1]

            token_activations = [[False] * n_layers for _ in range(seq_len)]

            for layer_idx in range(n_layers):
                layer_hidden = hidden_states[layer_idx + 1][0]
                for tok_idx in range(seq_len):
                    mu, lam = compute_mu_lam(layer_hidden[tok_idx])
                    state   = classify(mu, lam)
                    layer_stats[layer_idx][state] += 1
                    if state != "FALSE":
                        token_activations[tok_idx][layer_idx] = True

            token_active_layers.extend(token_activations)

            if (text_idx + 1) % 10 == 0:
                print(f"  [{text_idx + 1}/{N_SAMPLES}]")

    # Per-layer savings
    print("\n(A) Per-layer savings")
    header = (
        f"  {'Layer':>6} {'TRUE':>7} {'FALSE':>7} {'BOTH':>7} {'NONE':>7} {'Savings':>9}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    layer_savings_list: List[float] = []
    for l in range(n_layers):
        stats = layer_stats[l]
        n = sum(stats.values())
        if n == 0:
            continue
        p_t = stats["TRUE"]  / n
        p_f = stats["FALSE"] / n
        p_b = stats["BOTH"]  / n
        p_n = stats["NONE"]  / n
        savings = 1.0 - (p_t * 1.0 + p_f * 0.0 + p_b * 0.15 + p_n * 0.25)
        layer_savings_list.append(savings)

        if l % 4 == 0 or l == n_layers - 1:
            print(
                f"  {l:>6}   {p_t * 100:>7.1f} {p_f * 100:>7.1f} "
                f"{p_b * 100:>7.1f} {p_n * 100:>7.1f} {savings * 100:>9.1f}%"
            )

    top3 = sorted(range(len(layer_savings_list)),
                  key=lambda i: layer_savings_list[i], reverse=True)[:3]
    bot3 = sorted(range(len(layer_savings_list)),
                  key=lambda i: layer_savings_list[i])[:3]
    print(f"\n  Highest savings: {[f'L{l}={layer_savings_list[l]*100:.1f}%' for l in top3]}")
    print(f"  Lowest savings : {[f'L{l}={layer_savings_list[l]*100:.1f}%' for l in bot3]}")

    # Cumulative savings
    cumulative_savings = sum(layer_savings_list) / len(layer_savings_list)
    print(f"\n(B) Cumulative savings")
    print(f"  Mean per-layer savings : {cumulative_savings * 100:.2f}%")
    print(f"  Full-stack estimate    : {cumulative_savings * 100:.2f}%")

    # Epistemic persistence (Architecture document, Theorem 5)
    persistence_values = [
        sum(active) / n_layers for active in token_active_layers
    ]
    mean_persistence  = sum(persistence_values) / len(persistence_values)
    core_tokens       = sum(1 for p in persistence_values if p >= 0.8)
    peripheral_tokens = sum(1 for p in persistence_values if p <= 0.2)
    fluctuating       = len(persistence_values) - core_tokens - peripheral_tokens

    print(f"\n(C) Epistemic persistence  (Theorem 5)")
    print(f"  Mean P_i          : {mean_persistence:.4f}")
    print(f"  Core     (P>=0.8) : {core_tokens}  "
          f"({core_tokens / len(persistence_values) * 100:.1f}%)")
    print(f"  Peripheral (P<=0.2): {peripheral_tokens}  "
          f"({peripheral_tokens / len(persistence_values) * 100:.1f}%)")
    print(f"  Fluctuating       : {fluctuating}  "
          f"({fluctuating / len(persistence_values) * 100:.1f}%)")

    # Effective depth (Architecture document, Theorem 4)
    eff_depth_values = [sum(active) for active in token_active_layers]
    mean_eff_depth   = sum(eff_depth_values) / len(eff_depth_values)
    max_eff_depth    = max(eff_depth_values)
    min_eff_depth    = min(eff_depth_values)

    print(f"\n(D) Effective depth  (Theorem 4)")
    print(f"  Mean D_eff : {mean_eff_depth:.2f} / {n_layers}")
    print(f"  Max  D_eff : {max_eff_depth} / {n_layers}")
    print(f"  Min  D_eff : {min_eff_depth} / {n_layers}")
    print(f"  D_eff / L  : {mean_eff_depth / n_layers:.4f}")

    results = {
        "model":                  "Mistral-7B-Instruct-v0.3",
        "n_layers":               n_layers,
        "n_samples":              N_SAMPLES,
        "tau_mu":                 TAU_MU,
        "tau_lam":                TAU_LAM,
        "cumulative_savings_pct": round(cumulative_savings * 100, 4),
        "mean_persistence":       round(mean_persistence, 4),
        "mean_effective_depth":   round(mean_eff_depth, 4),
        "max_effective_depth":    int(max_eff_depth),
        "core_tokens_pct":        round(core_tokens / len(persistence_values) * 100, 2),
        "peripheral_tokens_pct":  round(peripheral_tokens / len(persistence_values) * 100, 2),
        "top3_savings_layers":    top3,
        "bot3_savings_layers":    bot3,
        "layer_savings_pct":      [round(s * 100, 4) for s in layer_savings_list],
        "layer_state_distribution": {
            str(l): {
                "TRUE":  layer_stats[l]["TRUE"],
                "FALSE": layer_stats[l]["FALSE"],
                "BOTH":  layer_stats[l]["BOTH"],
                "NONE":  layer_stats[l]["NONE"],
            }
            for l in range(n_layers)
        },
    }

    out_path = os.path.join(OUTPUT_DIR, "multilayer_gating_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
