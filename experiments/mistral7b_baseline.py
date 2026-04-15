"""
PaES-LLM — Mistral-7B Baseline Measurement
===========================================
Faz 1, Görev 1: PaES olmadan saf Mistral-7B metrikleri.

Ölçülenler:
- WikiText-2 Perplexity (PPL)
- Tokens/saniye throughput
- ms/token latency
- MMLU accuracy (ilk 200 soru, hızlı)
- HellaSwag accuracy (ilk 200 soru, hızlı)

Kullanım:
    python3 experiments/mistral7b_baseline.py

Çıktı: results/checkpoints/mistral7b_baseline_results.json
"""

import torch
import json
import time
import math
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

# ── Konfigürasyon ─────────────────────────────────────────────────────────
MODEL_NAME   = "/workspace/Mistral-7B"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"  # RTX 3050 4GB VRAM — 7B model için yetersiz
N_PPL        = 200    # WikiText-2 PPL için örnek sayısı
N_MMLU       = 200    # MMLU soru sayısı (hızlı ön test)
N_HELLASWAG  = 200    # HellaSwag örnek sayısı
MAX_LENGTH   = 128
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — Mistral-7B Baseline Measurement")
print(f"Device: {DEVICE}")
print("=" * 70)

# ── Model yükle ───────────────────────────────────────────────────────────
print("\nModel yükleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if DEVICE == "cuda":
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
model.eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"  ✓ Model yüklendi: {n_params:,} parametre")

# ── 1. WikiText-2 PPL ─────────────────────────────────────────────────────
print("\n[1] WikiText-2 Perplexity")
print("-" * 40)

ds_wt2 = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts   = [t for t in ds_wt2["text"] if len(t.strip()) > 50][:N_PPL]

total_loss   = 0.0
total_tokens = 0
latencies    = []

with torch.no_grad():
    for i, text in enumerate(texts):
        enc = tokenizer(
            text, return_tensors="pt",
            max_length=MAX_LENGTH, truncation=True
        )
        input_ids = enc["input_ids"].to(model.device)

        t0  = time.perf_counter()
        out = model(input_ids, labels=input_ids)
        t1  = time.perf_counter()

        n_tok = input_ids.shape[1]
        total_loss   += out.loss.item() * n_tok
        total_tokens += n_tok
        latencies.append((t1 - t0) / n_tok * 1000)  # ms/token

        if (i + 1) % 50 == 0:
            ppl_so_far = math.exp(total_loss / total_tokens)
            print(f"  [{i+1}/{N_PPL}] PPL={ppl_so_far:.2f}")

ppl       = math.exp(total_loss / total_tokens)
ms_token  = sum(latencies) / len(latencies)
tok_sec   = 1000 / ms_token

print(f"  Baseline PPL:      {ppl:.4f}")
print(f"  ms/token:          {ms_token:.3f}")
print(f"  tokens/sec:        {tok_sec:.2f}")

# ── 2. MMLU Accuracy ─────────────────────────────────────────────────────
print("\n[2] MMLU Accuracy (ilk 200 soru)")
print("-" * 40)

ds_mmlu  = load_dataset("cais/mmlu", "all", split="test")
choices  = ["A", "B", "C", "D"]
correct  = 0
total_q  = 0

with torch.no_grad():
    for item in list(ds_mmlu)[:N_MMLU]:
        q    = item["question"]
        opts = item["choices"]
        ans  = item["answer"]  # 0-3 arası int

        # Her seçenek için log-likelihood hesapla
        scores = []
        for i, opt in enumerate(opts):
            prompt = f"Question: {q}\nAnswer: {choices[i]}) {opt}"
            enc    = tokenizer(prompt, return_tensors="pt",
                               max_length=MAX_LENGTH, truncation=True)
            input_ids = enc["input_ids"].to(model.device)
            out    = model(input_ids, labels=input_ids)
            scores.append(-out.loss.item())

        pred = scores.index(max(scores))
        if pred == ans:
            correct += 1
        total_q += 1

mmlu_acc = correct / total_q * 100
print(f"  MMLU Accuracy:     {mmlu_acc:.2f}% ({correct}/{total_q})")

# ── 3. HellaSwag Accuracy ────────────────────────────────────────────────
print("\n[3] HellaSwag Accuracy (ilk 200 örnek)")
print("-" * 40)

ds_hella = load_dataset("Rowan/hellaswag", split="validation")
correct  = 0
total_q  = 0

with torch.no_grad():
    for item in list(ds_hella)[:N_HELLASWAG]:
        ctx      = item["ctx"]
        endings  = item["endings"]
        ans      = int(item["label"])

        scores = []
        for ending in endings:
            prompt = ctx + " " + ending
            enc    = tokenizer(prompt, return_tensors="pt",
                               max_length=MAX_LENGTH, truncation=True)
            input_ids = enc["input_ids"].to(model.device)
            out    = model(input_ids, labels=input_ids)
            scores.append(-out.loss.item())

        pred = scores.index(max(scores))
        if pred == ans:
            correct += 1
        total_q += 1

hellaswag_acc = correct / total_q * 100
print(f"  HellaSwag Accuracy: {hellaswag_acc:.2f}% ({correct}/{total_q})")

# ── Özet ve kaydet ────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("BASELINE ÖZET")
print("=" * 70)
print(f"  Model:              {MODEL_NAME}")
print(f"  Device:             {DEVICE}")
print(f"  WikiText-2 PPL:     {ppl:.4f}")
print(f"  ms/token:           {ms_token:.3f}")
print(f"  tokens/sec:         {tok_sec:.2f}")
print(f"  MMLU Accuracy:      {mmlu_acc:.2f}%")
print(f"  HellaSwag Accuracy: {hellaswag_acc:.2f}%")

results = {
    "model": MODEL_NAME,
    "device": DEVICE,
    "n_params": n_params,
    "wikitext2_ppl": round(ppl, 4),
    "ms_per_token": round(ms_token, 4),
    "tokens_per_sec": round(tok_sec, 4),
    "mmlu_accuracy_pct": round(mmlu_acc, 2),
    "mmlu_n": total_q,
    "hellaswag_accuracy_pct": round(hellaswag_acc, 2),
    "hellaswag_n": N_HELLASWAG,
}

out_path = os.path.join(OUTPUT_DIR, "mistral7b_baseline_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar: {out_path}")
print("=" * 70)
