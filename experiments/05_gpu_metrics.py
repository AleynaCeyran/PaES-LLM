"""
experiments/05_gpu_metrics.py

Wall-clock latency and GPU memory profiling for Mistral-7B.

Metrics collected

- Baseline ms/token and tokens/second (CUDA event timer)
- GPU VRAM allocation and reservation
- PaES-Lite gating overhead relative to baseline
- Theoretical compute savings and speedup estimate

Note: the theoretical speedup assumes a sparse CUDA kernel that skips
FALSE-classified token computations entirely. In the dense execution
environment used here, the gating coefficient is computed but the
underlying matrix multiplications are not skipped; hence the measured
wall-clock speedup is zero. The theoretical figure is reported
separately to distinguish algorithmic savings from hardware-realised
gains.

Output

results/tables/gpu_metrics_results.json

Usage

    python experiments/05_gpu_metrics.py
"""

import json
import math
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/workspace/Mistral-7B"
N_SAMPLES  = 100
MAX_LENGTH = 128
TAU_MU     = 0.5005
TAU_LAM    = 0.7789
OUTPUT_DIR = "results/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def compute_gating(embeddings: torch.Tensor) -> torch.Tensor:
    """Apply heuristic PaES-Lite gating to a batch of token embeddings.

    Parameters
    
    embeddings : torch.Tensor, shape (S, D)
        Token embeddings for a single sequence.

    Returns
   
    coeff : torch.Tensor, shape (S,)
        Per-token energy coefficients in {0.00, 0.15, 0.25, 1.00}.
    """
    abs_mean = torch.mean(torch.abs(embeddings), dim=-1)
    std_val  = torch.std(embeddings, dim=-1)
    mu  = torch.sigmoid(abs_mean)
    lam = torch.sigmoid(std_val / (abs_mean + 1e-6))

    is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
    is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
    is_none  = (mu < TAU_MU) & (lam < TAU_LAM)

    coeff = torch.ones_like(mu)
    coeff[is_false] = 0.00
    coeff[is_both]  = 0.15
    coeff[is_none]  = 0.25
    return coeff


def timed_forward(model, input_ids: torch.Tensor) -> float:
    """Run one forward pass and return elapsed time in milliseconds.

    Uses CUDA events for sub-millisecond accuracy.
    """
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.no_grad():
        model(input_ids)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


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

    # GPU warmup
    for text in texts[:5]:
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        with torch.no_grad():
            model(enc["input_ids"].to(model.device))
    torch.cuda.synchronize()

    # (1) Baseline latency
    print("(1) Baseline latency")
    baseline_times, baseline_tokens = [], []
    torch.cuda.synchronize()
    for text in texts:
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        input_ids = enc["input_ids"].to(model.device)
        elapsed   = timed_forward(model, input_ids)
        baseline_times.append(elapsed)
        baseline_tokens.append(input_ids.shape[1])

    total_tokens     = sum(baseline_tokens)
    baseline_ms_tok  = sum(baseline_times) / total_tokens
    baseline_tok_sec = 1000.0 / baseline_ms_tok
    print(f"  ms/token   : {baseline_ms_tok:.4f}")
    print(f"  tokens/sec : {baseline_tok_sec:.2f}")
    print(f"  Total time : {sum(baseline_times) / 1000:.2f} s "
          f"({total_tokens} tokens)\n")

    # (2) GPU memory
    print("(2) GPU memory")
    vram_total    = torch.cuda.get_device_properties(0).total_memory / 1e9
    vram_used     = torch.cuda.memory_allocated() / 1e9
    vram_reserved = torch.cuda.memory_reserved() / 1e9
    print(f"  Total    : {vram_total:.2f} GB")
    print(f"  Allocated: {vram_used:.2f} GB")
    print(f"  Reserved : {vram_reserved:.2f} GB")
    print(f"  Free     : {vram_total - vram_reserved:.2f} GB\n")

    # (3) PaES-Lite gating overhead
    print("(3) PaES-Lite gating overhead")
    embed_layer  = model.get_input_embeddings()
    paes_times   = []
    paes_savings = []

    torch.cuda.synchronize()
    for text in texts:
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        input_ids = enc["input_ids"].to(model.device)

        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            embs    = embed_layer(input_ids)
            coeff   = compute_gating(embs[0])
            savings = 1.0 - coeff.sum().item() / coeff.numel()
            paes_savings.append(savings)
            model(input_ids)
        end.record()
        torch.cuda.synchronize()
        paes_times.append(start.elapsed_time(end))

    paes_ms_tok     = sum(paes_times) / total_tokens
    paes_tok_sec    = 1000.0 / paes_ms_tok
    mean_savings    = sum(paes_savings) / len(paes_savings)
    gating_overhead = (paes_ms_tok - baseline_ms_tok) / baseline_ms_tok * 100

    print(f"  ms/token        : {paes_ms_tok:.4f}")
    print(f"  tokens/sec      : {paes_tok_sec:.2f}")
    print(f"  Gating overhead : {gating_overhead:+.2f}%")
    print(f"  Compute savings : {mean_savings * 100:.2f}%\n")

    # (4) Theoretical speedup
    theoretical_speedup = 1.0 / (1.0 - mean_savings)
    print("(4) Theoretical speedup (sparse kernel assumed)")
    print(f"  Savings           : {mean_savings * 100:.2f}%")
    print(f"  Theoretical       : {theoretical_speedup:.2f}x")
    print(f"  Note: realised speedup requires a sparse CUDA kernel.")

    results = {
        "gpu":                      torch.cuda.get_device_name(0),
        "model":                    "Mistral-7B-Instruct-v0.3",
        "n_samples":                N_SAMPLES,
        "baseline_ms_per_token":    round(baseline_ms_tok, 6),
        "baseline_tokens_per_sec":  round(baseline_tok_sec, 2),
        "paes_ms_per_token":        round(paes_ms_tok, 6),
        "paes_tokens_per_sec":      round(paes_tok_sec, 2),
        "gating_overhead_pct":      round(gating_overhead, 4),
        "compute_savings_pct":      round(mean_savings * 100, 4),
        "theoretical_speedup":      round(theoretical_speedup, 4),
        "vram_used_gb":             round(vram_used, 2),
        "vram_total_gb":            round(vram_total, 2),
    }

    out_path = os.path.join(OUTPUT_DIR, "gpu_metrics_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
