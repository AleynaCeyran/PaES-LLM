import torch
import torch.nn as nn
import json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

OUTPUT_DIR = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = [
    {"name": "SmolLM-135M",   "path": "HuggingFaceTB/SmolLM-135M",      "n_params": 135e6,  "baseline_ppl": 36.08},
    {"name": "SmolLM2-1.7B",  "path": "/workspace/SmolLM2-1.7B",         "n_params": 1700e6, "baseline_ppl": None},
    {"name": "Mistral-7B",    "path": "/workspace/Mistral-7B",            "n_params": 7248e6, "baseline_ppl": 14.72},
]

TAU_MU  = 0.5005
TAU_LAM = 0.7789
N_SAMPLES = 200
MAX_LENGTH = 128

print("=" * 70)
print("PaES-LLM — Scaling Analysis (135M → 1.7B → 7B)")
print("=" * 70)

ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

results = []

for cfg in MODELS:
    print(f"\n{'='*50}")
    print(f"Model: {cfg['name']} ({cfg['n_params']/1e6:.0f}M parametre)")
    print(f"{'='*50}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], dtype=torch.float16,
        device_map="auto", attn_implementation="eager"
    )
    model.eval()
    n_layers  = model.config.num_hidden_layers
    embed_dim = model.config.hidden_size
    gated_layers = list(range(n_layers // 2, n_layers))  # Son yarı katman
    print(f"  Katman: {n_layers}, D={embed_dim}, Gated: {len(gated_layers)} katman")

    # ── Baseline PPL ─────────────────────────────────────────────────────
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to("cuda")
            out = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss / total_tok)
    print(f"  Baseline PPL: {baseline_ppl:.4f}")

    # ── PaES-Lite Gating ─────────────────────────────────────────────────
    layer_coeffs = {}

    def make_pre(l):
        def hook(module, input, output):
            x = input[0]
            am = torch.mean(torch.abs(x), dim=-1)
            sv = torch.std(x, dim=-1)
            mu  = torch.sigmoid(am)
            lam = torch.sigmoid(sv / (am + 1e-6))
            isf = (mu < TAU_MU) & (lam >= TAU_LAM)
            isb = (mu >= TAU_MU) & (lam >= TAU_LAM)
            isn = (mu < TAU_MU) & (lam < TAU_LAM)
            c = torch.ones_like(mu, dtype=x.dtype)
            c[isf]=0.; c[isb]=0.15; c[isn]=0.25
            layer_coeffs[l] = c.to(output.device if hasattr(output, "device") else "cuda:0")
        return hook

    def make_out(l):
        def hook(module, input, output):
            if l in layer_coeffs:
                return output * layer_coeffs[l].to(output.device).to(output.dtype).unsqueeze(-1)
            return output
        return hook

    # Mistral vs LlamaForCausalLM yapısına göre hook noktası
    hooks = []
    try:
        for l in gated_layers:
            layer = model.model.layers[l]
            hooks.append(layer.input_layernorm.register_forward_hook(make_pre(l)))
            hooks.append(layer.self_attn.o_proj.register_forward_hook(make_out(l)))
            hooks.append(layer.mlp.down_proj.register_forward_hook(make_out(l)))
    except AttributeError:
        # Farklı mimari — SmolLM için
        for l in gated_layers:
            layer = model.model.layers[l]
            hooks.append(layer.input_layernorm.register_forward_hook(make_pre(l)))
            try:
                hooks.append(layer.self_attn.o_proj.register_forward_hook(make_out(l)))
            except: pass
            try:
                hooks.append(layer.mlp.down_proj.register_forward_hook(make_out(l)))
            except: pass

    paes_loss, paes_tok = 0.0, 0
    all_savings = []
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to("cuda")
            layer_coeffs.clear()
            out = model(ids, labels=ids)
            paes_loss += out.loss.item() * ids.shape[1]
            paes_tok  += ids.shape[1]
            sav = [1.0 - layer_coeffs[l].mean().item()
                   for l in gated_layers if l in layer_coeffs]
            if sav: all_savings.append(sum(sav)/len(sav))

    for h in hooks: h.remove()

    paes_ppl   = math.exp(paes_loss / paes_tok)
    mean_sav   = sum(all_savings)/len(all_savings) if all_savings else 0
    delta_ppl  = paes_ppl - baseline_ppl

    print(f"  PaES-Lite PPL: {paes_ppl:.4f}")
    print(f"  ΔPPL:          {delta_ppl:+.4f}")
    print(f"  Savings:       {mean_sav*100:.2f}%")

    results.append({
        "model": cfg["name"],
        "n_params_M": round(cfg["n_params"]/1e6),
        "n_layers": n_layers,
        "embed_dim": embed_dim,
        "n_gated_layers": len(gated_layers),
        "baseline_ppl": round(baseline_ppl, 4),
        "paes_lite_ppl": round(paes_ppl, 4),
        "delta_ppl": round(delta_ppl, 4),
        "savings_pct": round(mean_sav*100, 2),
    })

    del model
    torch.cuda.empty_cache()

print(f"\n{'='*70}")
print("SCALING ANALİZİ ÖZET")
print(f"{'='*70}")
print(f"  {'Model':20s} {'Params':>8} {'PPL':>8} {'ΔPPL':>8} {'Savings%':>10}")
print(f"  {'-'*60}")
for r in results:
    print(f"  {r['model']:20s} {r['n_params_M']:>7}M "
          f"{r['baseline_ppl']:>8.2f} {r['delta_ppl']:>+8.2f} {r['savings_pct']:>10.1f}%")

with open(f"{OUTPUT_DIR}/scaling_analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n  Sonuçlar kaydedildi.")
print("="*70)
