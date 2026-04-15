"""
PaES-LLM — GPU Metric Measurement
===================================
Faz 1, Görev 4: Wall-clock latency ve enerji ölçümü.

Ölçülenler:
- ms/token latency (baseline vs PaES-Lite)
- tokens/sec throughput
- GPU memory kullanımı
- CUDA event timer ile kesin ölçüm
- PaES gating overhead
"""

import torch
import json
import os
import time
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH = "/workspace/Mistral-7B"
N_SAMPLES  = 100
MAX_LENGTH = 128
OUTPUT_DIR = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — GPU Metric Measurement")
print("=" * 70)

# ── Model yükle ───────────────────────────────────────────────────────────
print("\nModel yükleniyor...")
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
print(f"  ✓ Model yüklendi")

# ── Veri ─────────────────────────────────────────────────────────────────
ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
print(f"  ✓ {len(texts)} metin")

# ── GPU ısınma ────────────────────────────────────────────────────────────
print("\nGPU ısınıyor (warmup)...")
for text in texts[:5]:
    enc = tokenizer(text, return_tensors="pt",
                    max_length=MAX_LENGTH, truncation=True)
    input_ids = enc["input_ids"].to("cuda")
    with torch.no_grad():
        _ = model(input_ids)
torch.cuda.synchronize()
print("  ✓ Warmup tamamlandı")

# ── 1. BASELINE LATENCY ───────────────────────────────────────────────────
print("\n[1] Baseline Latency (PaES olmadan)")
print("-" * 50)

baseline_times = []
baseline_tokens = []

torch.cuda.synchronize()
for text in texts:
    enc = tokenizer(text, return_tensors="pt",
                    max_length=MAX_LENGTH, truncation=True)
    input_ids = enc["input_ids"].to("cuda")
    n_tok = input_ids.shape[1]

    # CUDA event timer — en kesin ölçüm yöntemi
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    start_event.record()
    with torch.no_grad():
        _ = model(input_ids)
    end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event)
    baseline_times.append(elapsed_ms)
    baseline_tokens.append(n_tok)

total_time_ms    = sum(baseline_times)
total_tokens     = sum(baseline_tokens)
baseline_ms_tok  = total_time_ms / total_tokens
baseline_tok_sec = 1000 / baseline_ms_tok

print(f"  ms/token:    {baseline_ms_tok:.4f} ms")
print(f"  tokens/sec:  {baseline_tok_sec:.2f}")
print(f"  Toplam süre: {total_time_ms/1000:.2f} sn ({total_tokens} token)")

# ── 2. GPU MEMORY ─────────────────────────────────────────────────────────
print("\n[2] GPU Memory")
print("-" * 50)

vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
vram_used  = torch.cuda.memory_allocated() / 1e9
vram_reserved = torch.cuda.memory_reserved() / 1e9

print(f"  VRAM toplam:    {vram_total:.2f} GB")
print(f"  VRAM kullanılan: {vram_used:.2f} GB")
print(f"  VRAM reserved:  {vram_reserved:.2f} GB")
print(f"  VRAM boş:       {vram_total - vram_reserved:.2f} GB")

# ── 3. PaES-Lite LATENCY (simüle) ────────────────────────────────────────
print("\n[3] PaES-Lite Latency (gating overhead ölçümü)")
print("-" * 50)

TAU_MU, TAU_LAM = 0.5005, 0.7789

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, float(x)))))

def compute_gating(embeddings):
    """Heuristic gating — PaES-Lite."""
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

embed_layer = model.get_input_embeddings()
paes_times  = []
paes_savings = []

torch.cuda.synchronize()
for text in texts:
    enc = tokenizer(text, return_tensors="pt",
                    max_length=MAX_LENGTH, truncation=True)
    input_ids = enc["input_ids"].to("cuda")

    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    start_event.record()
    with torch.no_grad():
        # Gating hesapla
        embs  = embed_layer(input_ids)
        coeff = compute_gating(embs[0])

        # Savings hesapla
        n = coeff.numel()
        savings = 1.0 - (coeff.sum().item() / n)
        paes_savings.append(savings)

        # Model forward (tam — VAST AI'da sparse kernel yok)
        out = model(input_ids)

    end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event)
    paes_times.append(elapsed_ms)

paes_total_ms   = sum(paes_times)
paes_ms_tok     = paes_total_ms / total_tokens
paes_tok_sec    = 1000 / paes_ms_tok
mean_savings    = sum(paes_savings) / len(paes_savings)
gating_overhead = (paes_ms_tok - baseline_ms_tok) / baseline_ms_tok * 100

print(f"  ms/token (PaES): {paes_ms_tok:.4f} ms")
print(f"  tokens/sec:      {paes_tok_sec:.2f}")
print(f"  Gating overhead: {gating_overhead:+.2f}%")
print(f"  Ortalama savings: {mean_savings*100:.2f}%")

# ── 4. THEORETICAL SPEEDUP ────────────────────────────────────────────────
print("\n[4] Teorik Hızlanma")
print("-" * 50)

theoretical_speedup = 1.0 / (1.0 - mean_savings)
print(f"  Savings:            {mean_savings*100:.2f}%")
print(f"  Teorik speedup:     {theoretical_speedup:.2f}x")
print(f"  (Gerçek speedup için sparse CUDA kernel gerekir)")
print(f"  (VAST AI'da dense execution — overhead minimal)")

# ── Özet ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("GPU METRİK ÖZET")
print(f"{'='*70}")
print(f"  GPU:                {torch.cuda.get_device_name(0)}")
print(f"  Baseline ms/token:  {baseline_ms_tok:.4f} ms")
print(f"  Baseline tok/sec:   {baseline_tok_sec:.2f}")
print(f"  PaES ms/token:      {paes_ms_tok:.4f} ms")
print(f"  Gating overhead:    {gating_overhead:+.2f}%")
print(f"  Compute savings:    {mean_savings*100:.2f}%")
print(f"  Teorik speedup:     {theoretical_speedup:.2f}x")
print(f"  VRAM kullanım:      {vram_used:.2f}/{vram_total:.2f} GB")

results = {
    "gpu": torch.cuda.get_device_name(0),
    "model": "Mistral-7B-Instruct-v0.3",
    "n_samples": N_SAMPLES,
    "baseline_ms_per_token": round(baseline_ms_tok, 6),
    "baseline_tokens_per_sec": round(baseline_tok_sec, 2),
    "paes_ms_per_token": round(paes_ms_tok, 6),
    "paes_tokens_per_sec": round(paes_tok_sec, 2),
    "gating_overhead_pct": round(gating_overhead, 4),
    "compute_savings_pct": round(mean_savings * 100, 4),
    "theoretical_speedup": round(theoretical_speedup, 4),
    "vram_used_gb": round(vram_used, 2),
    "vram_total_gb": round(vram_total, 2),
}

out_path = os.path.join(OUTPUT_DIR, "gpu_metrics_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar: {out_path}")
print("=" * 70)
