"""
PaES-LLM — PaES-Lite Mistral-7B (v2, düzeltilmiş)
===================================================
Hook yerine embedding-level gating kullanır.
Embedding çıktısını ölçekleyerek gating uygular.
Bu yaklaşım daha güvenli — model iç yapısına dokunmaz.
"""

import torch
import json
import os
import math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
N_SAMPLES    = 200
MAX_LENGTH   = 128
OUTPUT_DIR   = "results/checkpoints"
BASELINE_PPL = 14.7217
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — PaES-Lite Mistral-7B (v2)")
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

# ── Gating fonksiyonu ────────────────────────────────────────────────────

def compute_gating_mask(embeddings: torch.Tensor) -> torch.Tensor:
    """
    Embedding'den energy coefficient hesapla.
    embeddings: (B, S, D)
    returns: coeff (B, S) — her token için [0, 0.15, 0.25, 1.0]
    """
    abs_mean = torch.mean(torch.abs(embeddings), dim=-1)  # (B, S)
    std_val  = torch.std(embeddings, dim=-1)               # (B, S)

    mu  = torch.sigmoid(abs_mean)
    lam = torch.sigmoid(std_val / (abs_mean + 1e-6))

    is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
    is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
    is_none  = (mu < TAU_MU) & (lam < TAU_LAM)

    coeff = torch.ones_like(mu)
    coeff[is_false] = 0.00
    coeff[is_both]  = 0.15
    coeff[is_none]  = 0.25

    # İstatistikler
    n = mu.numel()
    stats = {
        "savings":   1.0 - coeff.mean().item(),
        "pct_true":  (~is_false & ~is_both & ~is_none).float().mean().item(),
        "pct_false": is_false.float().mean().item(),
        "pct_both":  is_both.float().mean().item(),
        "pct_none":  is_none.float().mean().item(),
    }
    return coeff, stats


# ── Embedding hook ────────────────────────────────────────────────────────
# Embedding output'unu gating ile ölçekle
# Bu yaklaşım: token embedding'ini bypass etmek yerine ölçekler
# Residual stream korunur, FFN/Attention contribution azalır

embed_layer = model.get_input_embeddings()
gating_stats_global = {"savings": [], "pct_false": []}

def embedding_hook(module, input, output):
    """
    Embedding çıktısına gating uygula.
    output: (B, S, D)
    """
    coeff, stats = compute_gating_mask(output)
    gating_stats_global["savings"].append(stats["savings"])
    gating_stats_global["pct_false"].append(stats["pct_false"])
    # Embedding'i coefficient ile ölçekle
    # TRUE tokenlar tam, FALSE tokenlar sıfır, BOTH/NONE kısmi
    gated = output * coeff.unsqueeze(-1)
    return gated

hook = embed_layer.register_forward_hook(embedding_hook)
print(f"  ✓ Embedding gating hook bağlandı")

# ── PPL ölçümü ────────────────────────────────────────────────────────────
print(f"\n[1] PaES-Lite PPL (embedding gating)")
print("-" * 50)

ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

total_loss, total_tokens = 0.0, 0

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

        if (i + 1) % 50 == 0:
            ppl_so_far   = math.exp(total_loss / total_tokens)
            mean_savings = sum(gating_stats_global["savings"]) / len(gating_stats_global["savings"])
            print(f"  [{i+1}/{N_SAMPLES}] PPL={ppl_so_far:.2f}, Savings={mean_savings*100:.1f}%")

hook.remove()

paes_ppl     = math.exp(total_loss / total_tokens)
delta_ppl    = paes_ppl - BASELINE_PPL
mean_savings = sum(gating_stats_global["savings"]) / len(gating_stats_global["savings"])
mean_false   = sum(gating_stats_global["pct_false"]) / len(gating_stats_global["pct_false"])

print(f"\n  Baseline PPL:   {BASELINE_PPL:.4f}")
print(f"  PaES-Lite PPL:  {paes_ppl:.4f}")
print(f"  ΔPPL:           {delta_ppl:+.4f}")
print(f"  Savings:        {mean_savings*100:.2f}%")
print(f"  FALSE fraksiyon: {mean_false*100:.2f}%")

# ── Threshold ablasyon ────────────────────────────────────────────────────
print(f"\n[2] Threshold ablasyon (tau_mu × tau_lam)")
print("-" * 50)
print(f"  {'tau_mu':>8} {'tau_lam':>8} {'PPL':>8} {'ΔPPL':>8} {'Savings%':>10}")
print(f"  {'-'*50}")

ablation_results = []
test_texts = texts[:50]  # Hızlı ablasyon için

for tau_mu_t in [0.48, 0.50, 0.52]:
    for tau_lam_t in [0.75, 0.78, 0.80]:

        abl_stats = {"savings": []}

        def make_hook(tmu, tlam, stats):
            def hook_fn(module, input, output):
                abs_mean = torch.mean(torch.abs(output), dim=-1)
                std_val  = torch.std(output, dim=-1)
                mu  = torch.sigmoid(abs_mean)
                lam = torch.sigmoid(std_val / (abs_mean + 1e-6))
                is_false = (mu < tmu) & (lam >= tlam)
                is_both  = (mu >= tmu) & (lam >= tlam)
                is_none  = (mu < tmu) & (lam < tlam)
                coeff = torch.ones_like(mu)
                coeff[is_false] = 0.00
                coeff[is_both]  = 0.15
                coeff[is_none]  = 0.25
                stats["savings"].append(1.0 - coeff.mean().item())
                return output * coeff.unsqueeze(-1)
            return hook_fn

        h = embed_layer.register_forward_hook(make_hook(tau_mu_t, tau_lam_t, abl_stats))

        abl_loss, abl_tok = 0.0, 0
        with torch.no_grad():
            for text in test_texts:
                enc = tokenizer(text, return_tensors="pt",
                                max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to("cuda")
                out = model(ids, labels=ids)
                abl_loss += out.loss.item() * ids.shape[1]
                abl_tok  += ids.shape[1]

        h.remove()

        abl_ppl  = math.exp(abl_loss / abl_tok)
        abl_dppl = abl_ppl - BASELINE_PPL
        abl_sav  = sum(abl_stats["savings"]) / len(abl_stats["savings"])

        print(f"  {tau_mu_t:>8.2f} {tau_lam_t:>8.2f} {abl_ppl:>8.2f} "
              f"{abl_dppl:>+8.2f} {abl_sav*100:>10.1f}%")

        ablation_results.append({
            "tau_mu": tau_mu_t, "tau_lam": tau_lam_t,
            "ppl": round(abl_ppl, 4), "delta_ppl": round(abl_dppl, 4),
            "savings_pct": round(abl_sav*100, 2)
        })

# ── Özet ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("PAES-LITE MISTRAL-7B ÖZET (v2)")
print(f"{'='*70}")
print(f"  Baseline PPL:    {BASELINE_PPL:.4f}")
print(f"  PaES-Lite PPL:   {paes_ppl:.4f}")
print(f"  ΔPPL:            {delta_ppl:+.4f}")
print(f"  Savings:         {mean_savings*100:.2f}%")

# ── Kaydet ────────────────────────────────────────────────────────────────
results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "mode": "PaES-Lite v2 (embedding gating)",
    "tau_mu": TAU_MU, "tau_lam": TAU_LAM,
    "n_samples": N_SAMPLES,
    "baseline_ppl": BASELINE_PPL,
    "paes_lite_ppl": round(paes_ppl, 6),
    "delta_ppl": round(delta_ppl, 6),
    "savings_pct": round(mean_savings * 100, 4),
    "false_pct": round(mean_false * 100, 4),
    "ablation": ablation_results,
}

out_path = os.path.join(OUTPUT_DIR, "paes_lite_mistral7b_v2_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar: {out_path}")
print("=" * 70)
