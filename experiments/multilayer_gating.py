"""
PaES-LLM — Multi-Layer Gating Analysis
=======================================
Faz 1, Görev 3: Mistral-7B'nin 32 katmanı boyunca gating davranışı.

Ölçülenler:
- Her katman için FALSE/TRUE/BOTH/NONE dağılımı
- Katman başına savings oranı
- Epistemic persistence P_i (Hoca Dosya 1, Theorem 5)
- Effective depth D_eff_i (Hoca Dosya 1, Theorem 4)
- Cumulative savings (Section D)
- Hangi katmanlar en çok tasarruf sağlıyor?
"""

import torch
import json
import os
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from collections import defaultdict

MODEL_PATH  = "/workspace/Mistral-7B"
TAU_MU      = 0.5005
TAU_LAM     = 0.7789
N_SAMPLES   = 50
MAX_LENGTH  = 128
OUTPUT_DIR  = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — Multi-Layer Gating Analysis")
print(f"Model: Mistral-7B-Instruct-v0.3 | tau_mu={TAU_MU} | tau_lam={TAU_LAM}")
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
    output_hidden_states=True,
)
model.eval()
n_layers = model.config.num_hidden_layers
print(f"  ✓ Model yüklendi: {n_layers} katman")

# ── Veri yükle ────────────────────────────────────────────────────────────
ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
print(f"  ✓ {len(texts)} metin yüklendi")

# ── Yardımcı fonksiyonlar ─────────────────────────────────────────────────
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))

def compute_mu_lam(emb: torch.Tensor):
    """μ ve λ hesapla (heuristic mode)."""
    abs_mean = torch.mean(torch.abs(emb)).item()
    std_val  = torch.std(emb).item()
    mu  = sigmoid(abs_mean)
    lam = sigmoid(std_val / (abs_mean + 1e-6))
    return mu, lam

def classify(mu, lam):
    if mu >= TAU_MU and lam <  TAU_LAM: return "TRUE"
    if mu <  TAU_MU and lam >= TAU_LAM: return "FALSE"
    if mu >= TAU_MU and lam >= TAU_LAM: return "BOTH"
    return "NONE"

COEFF = {"TRUE": 1.00, "FALSE": 0.00, "BOTH": 0.15, "NONE": 0.25}

# ── Katman bazlı analiz ───────────────────────────────────────────────────
print(f"\nKatman bazlı gating analizi ({N_SAMPLES} metin × {n_layers} katman)...")

# Her katman için istatistikler
layer_stats = {l: defaultdict(int) for l in range(n_layers)}
layer_savings = []

# Token bazlı persistence ve effective depth için
token_active_layers = []  # Her token için kaç katmanda aktif

with torch.no_grad():
    for text_idx, text in enumerate(texts):
        enc = tokenizer(
            text, return_tensors="pt",
            max_length=MAX_LENGTH, truncation=True
        )
        input_ids = enc["input_ids"].to("cuda")

        # Tüm hidden states al
        out = model(input_ids, output_hidden_states=True)
        hidden_states = out.hidden_states  # (n_layers+1, batch, seq, D)

        seq_len = input_ids.shape[1]
        # Her token için katman aktivasyon vektörü
        token_activations = [[False]*n_layers for _ in range(seq_len)]

        for layer_idx in range(n_layers):
            layer_hidden = hidden_states[layer_idx + 1][0]  # (seq, D)
            n_true = n_false = n_both = n_none = 0

            for tok_idx in range(seq_len):
                emb = layer_hidden[tok_idx]
                mu, lam = compute_mu_lam(emb)
                state = classify(mu, lam)
                layer_stats[layer_idx][state] += 1
                if state != "FALSE":
                    token_activations[tok_idx][layer_idx] = True
                if state == "TRUE":  n_true  += 1
                elif state == "FALSE": n_false += 1
                elif state == "BOTH":  n_both  += 1
                else:                  n_none  += 1

        token_active_layers.extend(token_activations)

        if (text_idx + 1) % 10 == 0:
            print(f"  [{text_idx+1}/{N_SAMPLES}] metin işlendi")

# ── Katman istatistikleri hesapla ─────────────────────────────────────────
print("\n[A] KATMAN BAZLI SAVINGS")
print("-" * 60)
print(f"{'Katman':>7} {'TRUE%':>7} {'FALSE%':>7} {'BOTH%':>7} {'NONE%':>7} {'Savings%':>9}")
print("-" * 60)

layer_savings_list = []
for l in range(n_layers):
    stats = layer_stats[l]
    n = sum(stats.values())
    if n == 0:
        continue
    p_t = stats["TRUE"]  / n
    p_f = stats["FALSE"] / n
    p_b = stats["BOTH"]  / n
    p_n = stats["NONE"]  / n
    savings = 1.0 - (p_t*1.0 + p_f*0.0 + p_b*0.15 + p_n*0.25)
    layer_savings_list.append(savings)

    if l % 4 == 0 or l == n_layers-1:  # Her 4 katmanda bir yazdır
        print(f"  {l:>5}   {p_t*100:>7.1f} {p_f*100:>7.1f} "
              f"{p_b*100:>7.1f} {p_n*100:>7.1f} {savings*100:>9.1f}%")

# En yüksek ve düşük savings katmanları
top3_layers = sorted(range(len(layer_savings_list)),
                     key=lambda i: layer_savings_list[i], reverse=True)[:3]
bot3_layers = sorted(range(len(layer_savings_list)),
                     key=lambda i: layer_savings_list[i])[:3]

print(f"\n  En yüksek savings katmanları: {[f'L{l}={layer_savings_list[l]*100:.1f}%' for l in top3_layers]}")
print(f"  En düşük savings katmanları:  {[f'L{l}={layer_savings_list[l]*100:.1f}%' for l in bot3_layers]}")

# ── Cumulative savings ────────────────────────────────────────────────────
cumulative_savings = sum(layer_savings_list) / len(layer_savings_list)
print(f"\n[B] KÜMÜLATIF SAVINGS")
print("-" * 60)
print(f"  Ortalama katman savings: {cumulative_savings*100:.2f}%")
print(f"  Full-stack savings tahmini: {cumulative_savings*100:.2f}%")

# ── Epistemic Persistence ─────────────────────────────────────────────────
print(f"\n[C] EPİSTEMİK PERSISTENCE (Theorem 5)")
print("-" * 60)

persistence_values = [
    sum(active) / n_layers
    for active in token_active_layers
]
mean_persistence = sum(persistence_values) / len(persistence_values)

# Dağılım
core_tokens     = sum(1 for p in persistence_values if p >= 0.8)
peripheral_tokens = sum(1 for p in persistence_values if p <= 0.2)
fluctuating     = len(persistence_values) - core_tokens - peripheral_tokens

print(f"  Ortalama persistence P_i:  {mean_persistence:.4f}")
print(f"  Core tokens (P≥0.8):       {core_tokens} ({core_tokens/len(persistence_values)*100:.1f}%)")
print(f"  Peripheral tokens (P≤0.2): {peripheral_tokens} ({peripheral_tokens/len(persistence_values)*100:.1f}%)")
print(f"  Fluctuating tokens:        {fluctuating} ({fluctuating/len(persistence_values)*100:.1f}%)")

# ── Effective Depth ───────────────────────────────────────────────────────
print(f"\n[D] EFFECTİVE DEPTH (Theorem 4)")
print("-" * 60)

eff_depth_values = [
    sum(active)  # sum of c^(l) where c=1 if active
    for active in token_active_layers
]
mean_eff_depth = sum(eff_depth_values) / len(eff_depth_values)
max_eff_depth  = max(eff_depth_values)
min_eff_depth  = min(eff_depth_values)

print(f"  Ortalama D_eff:  {mean_eff_depth:.2f} / {n_layers}")
print(f"  Max D_eff:       {max_eff_depth} / {n_layers}")
print(f"  Min D_eff:       {min_eff_depth} / {n_layers}")
print(f"  D_eff / L:       {mean_eff_depth/n_layers:.4f} (normalized)")

# ── Özet ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("ÖZET")
print(f"{'='*70}")
print(f"  Model:                Mistral-7B-Instruct-v0.3 ({n_layers} katman)")
print(f"  Kümülatif savings:    {cumulative_savings*100:.2f}%")
print(f"  Ortalama persistence: {mean_persistence:.4f}")
print(f"  Ortalama D_eff:       {mean_eff_depth:.2f}/{n_layers}")
print(f"  Core tokens:          {core_tokens/len(persistence_values)*100:.1f}%")

# ── Kaydet ────────────────────────────────────────────────────────────────
results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "n_layers": n_layers,
    "n_samples": N_SAMPLES,
    "tau_mu": TAU_MU,
    "tau_lam": TAU_LAM,
    "cumulative_savings_pct": round(cumulative_savings * 100, 4),
    "mean_persistence": round(mean_persistence, 4),
    "mean_effective_depth": round(mean_eff_depth, 4),
    "max_effective_depth": int(max_eff_depth),
    "core_tokens_pct": round(core_tokens/len(persistence_values)*100, 2),
    "peripheral_tokens_pct": round(peripheral_tokens/len(persistence_values)*100, 2),
    "top3_savings_layers": top3_layers,
    "bot3_savings_layers": bot3_layers,
    "layer_savings_pct": [round(s*100, 4) for s in layer_savings_list],
    "layer_state_distribution": {
        str(l): {
            "TRUE":  layer_stats[l]["TRUE"],
            "FALSE": layer_stats[l]["FALSE"],
            "BOTH":  layer_stats[l]["BOTH"],
            "NONE":  layer_stats[l]["NONE"],
        }
        for l in range(n_layers)
    }
}

out_path = os.path.join(OUTPUT_DIR, "multilayer_gating_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar kaydedildi: {out_path}")
print("=" * 70)
