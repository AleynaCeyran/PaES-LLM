"""
PaES-LLM — PaES-Lite Mistral-7B Full Integration
==================================================
Faz 2, Görev 1: PaES-Lite'ı Mistral-7B'ye tam entegre et.

Yöntem:
- Her transformer bloğunda embedding'den mu/lambda hesapla
- Energy coefficient ile attention + FFN output'unu ölçekle
- Residual stream korunur (x = x + c * (attn + ffn))
- Baseline PPL ile karşılaştır → delta PPL

Ölçülenler:
- PaES-Lite PPL (WikiText-2)
- ΔPPL = PaES PPL - Baseline PPL
- Token başına savings
- Katman başına gating dağılımı
"""

import torch
import torch.nn as nn
import json
import os
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH = "/workspace/Mistral-7B"
TAU_MU     = 0.5005
TAU_LAM    = 0.7789
N_SAMPLES  = 200
MAX_LENGTH = 128
OUTPUT_DIR = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASELINE_PPL = 14.7217  # Faz 1'den

print("=" * 70)
print("PaES-LLM — PaES-Lite Mistral-7B Full Integration")
print(f"tau_mu={TAU_MU}, tau_lam={TAU_LAM}")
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
n_layers = model.config.num_hidden_layers
print(f"  ✓ {n_layers} katman yüklendi")

# ── PaES Gating Hook ──────────────────────────────────────────────────────

class PaESGatingHook:
    """
    Mistral transformer bloğuna PaES-Lite gating uygula.
    Hook olarak her bloğun output'una bağlanır.

    Hocanın formülasyonu (Dosya 1):
        x̃^(l+1) = x̃^(l) + c^(l) * (a^(l) + f^(l))
    """
    def __init__(self, tau_mu, tau_lam):
        self.tau_mu  = tau_mu
        self.tau_lam = tau_lam
        self.last_stats = {}

    def __call__(self, module, input, output):
        # output: tuple, ilk eleman hidden state (B, S, D)
        if isinstance(output, tuple):
            hidden = output[0]
        else:
            hidden = output

        x_in = input[0]  # residual öncesi input

        # mu/lambda hesapla
        abs_mean = torch.mean(torch.abs(x_in), dim=-1)  # (B, S)
        std_val  = torch.std(x_in, dim=-1)               # (B, S)
        mu  = torch.sigmoid(abs_mean)
        lam = torch.sigmoid(std_val / (abs_mean + 1e-6))

        # Belnap L4 sınıflandırma
        is_false = (mu < self.tau_mu) & (lam >= self.tau_lam)
        is_both  = (mu >= self.tau_mu) & (lam >= self.tau_lam)
        is_none  = (mu < self.tau_mu) & (lam < self.tau_lam)

        coeff = torch.ones_like(mu, dtype=hidden.dtype)
        coeff[is_false] = 0.00
        coeff[is_both]  = 0.15
        coeff[is_none]  = 0.25

        # Gating uygula: residual korunur, transformation ölçeklenir
        # x̃^(l+1) = x_in + c^(l) * (hidden - x_in)
        delta = hidden - x_in  # a^(l) + f^(l)
        gated = x_in + coeff.unsqueeze(-1) * delta

        # İstatistikler
        n = mu.numel()
        self.last_stats = {
            "savings": 1.0 - coeff.mean().item(),
            "pct_false": is_false.float().mean().item(),
            "pct_both":  is_both.float().mean().item(),
            "pct_none":  is_none.float().mean().item(),
            "pct_true":  (~is_false & ~is_both & ~is_none).float().mean().item(),
        }

        if isinstance(output, tuple):
            return (gated,) + output[1:]
        return gated


# Hook'ları kaydet
hooks = []
gating_hooks = []

for layer_idx, layer in enumerate(model.model.layers):
    hook_fn = PaESGatingHook(TAU_MU, TAU_LAM)
    gating_hooks.append(hook_fn)
    h = layer.register_forward_hook(hook_fn)
    hooks.append(h)

print(f"  ✓ PaES-Lite hook'ları {n_layers} katmana bağlandı")

# ── WikiText-2 PPL ────────────────────────────────────────────────────────
print(f"\n[1] PaES-Lite PPL ölçümü ({N_SAMPLES} metin)")
print("-" * 50)

ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

total_loss   = 0.0
total_tokens = 0
all_savings  = []

with torch.no_grad():
    for i, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        input_ids = enc["input_ids"].to("cuda")

        out  = model(input_ids, labels=input_ids)
        loss = out.loss.item()
        n    = input_ids.shape[1]

        total_loss   += loss * n
        total_tokens += n

        # Ortalama savings bu metin için
        batch_savings = [h.last_stats.get("savings", 0) for h in gating_hooks]
        all_savings.append(sum(batch_savings) / len(batch_savings))

        if (i + 1) % 50 == 0:
            ppl_so_far = math.exp(total_loss / total_tokens)
            avg_sav    = sum(all_savings) / len(all_savings)
            print(f"  [{i+1}/{N_SAMPLES}] PPL={ppl_so_far:.2f}, Savings={avg_sav*100:.1f}%")

paes_ppl      = math.exp(total_loss / total_tokens)
delta_ppl     = paes_ppl - BASELINE_PPL
mean_savings  = sum(all_savings) / len(all_savings)

print(f"\n  Baseline PPL:   {BASELINE_PPL:.4f}")
print(f"  PaES-Lite PPL:  {paes_ppl:.4f}")
print(f"  ΔPPL:           {delta_ppl:+.4f}")
print(f"  Savings:        {mean_savings*100:.2f}%")

# ── Hook'ları kaldır ──────────────────────────────────────────────────────
for h in hooks:
    h.remove()

# ── Son katman istatistikleri ─────────────────────────────────────────────
print(f"\n[2] Son forward pass katman istatistikleri")
print("-" * 50)
print(f"  {'Katman':>6} {'Savings%':>9} {'TRUE%':>7} {'FALSE%':>7} {'BOTH%':>7} {'NONE%':>7}")
print(f"  {'-'*50}")
for l, h in enumerate(gating_hooks):
    if h.last_stats and l % 8 == 0:
        s = h.last_stats
        print(f"  {l:>6} {s['savings']*100:>9.1f} "
              f"{s['pct_true']*100:>7.1f} {s['pct_false']*100:>7.1f} "
              f"{s['pct_both']*100:>7.1f} {s['pct_none']*100:>7.1f}")

# ── Özet ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("PAES-LITE MISTRAL-7B ÖZET")
print(f"{'='*70}")
print(f"  Baseline PPL:    {BASELINE_PPL:.4f}")
print(f"  PaES-Lite PPL:   {paes_ppl:.4f}")
print(f"  ΔPPL:            {delta_ppl:+.4f}")
print(f"  Savings:         {mean_savings*100:.2f}%")
print(f"  Fidelity:        {(1 - delta_ppl/BASELINE_PPL)*100:.2f}%")

# SmolLM karşılaştırması
print(f"\n  Karşılaştırma:")
print(f"  {'Model':20s} {'Savings%':>9} {'ΔPPL':>8} {'Fidelity%':>11}")
print(f"  {'-'*52}")
print(f"  {'SmolLM-135M':20s} {'85.00%':>9} {'+1.98':>8} {'94.5%':>11}")
print(f"  {'Mistral-7B':20s} {mean_savings*100:>9.2f}% {delta_ppl:>+8.4f} "
      f"{(1-delta_ppl/BASELINE_PPL)*100:>11.2f}%")

# Rakip karşılaştırması
print(f"\n  Rakip savings karşılaştırması:")
print(f"    H2O:      %50  | MagicPIG: %60  | Deja Vu: %40")
print(f"    PaES:     {mean_savings*100:.1f}%")

# ── Kaydet ────────────────────────────────────────────────────────────────
results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "mode": "PaES-Lite (heuristic)",
    "tau_mu": TAU_MU,
    "tau_lam": TAU_LAM,
    "n_samples": N_SAMPLES,
    "baseline_ppl": BASELINE_PPL,
    "paes_lite_ppl": round(paes_ppl, 6),
    "delta_ppl": round(delta_ppl, 6),
    "savings_pct": round(mean_savings * 100, 4),
    "fidelity_pct": round((1 - delta_ppl/BASELINE_PPL)*100, 4),
    "competitor_comparison": {
        "H2O": 50, "MagicPIG": 60, "DejaVu": 40,
        "PaES_Lite": round(mean_savings*100, 2)
    }
}

out_path = os.path.join(OUTPUT_DIR, "paes_lite_mistral7b_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar: {out_path}")
print("=" * 70)
