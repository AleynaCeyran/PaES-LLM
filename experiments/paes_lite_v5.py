import torch, json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
N_SAMPLES    = 200
MAX_LENGTH   = 128
BASELINE_PPL = 14.7217
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)
model.eval()
n_layers = model.config.num_hidden_layers

ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

def run_paes(gated_layers, tau_mu, tau_lam, label):
    layer_coeffs = [None] * n_layers

    def make_pre_hook(l):
        def hook(module, input, output):
            x = input[0]
            abs_mean = torch.mean(torch.abs(x), dim=-1)
            std_val  = torch.std(x, dim=-1)
            mu  = torch.sigmoid(abs_mean)
            lam = torch.sigmoid(std_val / (abs_mean + 1e-6))
            is_false = (mu < tau_mu) & (lam >= tau_lam)
            is_both  = (mu >= tau_mu) & (lam >= tau_lam)
            is_none  = (mu < tau_mu) & (lam < tau_lam)
            coeff = torch.ones_like(mu, dtype=x.dtype)
            coeff[is_false] = 0.00
            coeff[is_both]  = 0.15
            coeff[is_none]  = 0.25
            layer_coeffs[l] = coeff
        return hook

    def make_out_hook(l):
        def hook(module, input, output):
            coeff = layer_coeffs[l]
            if coeff is None: return output
            return output * coeff.unsqueeze(-1)
        return hook

    hooks = []
    for l in gated_layers:
        layer = model.model.layers[l]
        hooks.append(layer.input_layernorm.register_forward_hook(make_pre_hook(l)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_out_hook(l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_out_hook(l)))

    total_loss, total_tokens = 0.0, 0
    all_savings = []

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to("cuda")
            out = model(ids, labels=ids)
            total_loss   += out.loss.item() * ids.shape[1]
            total_tokens += ids.shape[1]
            sav = [1.0 - layer_coeffs[l].mean().item()
                   for l in gated_layers if layer_coeffs[l] is not None]
            if sav: all_savings.append(sum(sav)/len(sav))

    for h in hooks: h.remove()

    ppl  = math.exp(total_loss/total_tokens)
    dppl = ppl - BASELINE_PPL
    msav = sum(all_savings)/len(all_savings) if all_savings else 0
    print(f"  {label:35s} PPL={ppl:7.2f} ΔPPL={dppl:+7.2f} Sav={msav*100:.1f}%")
    return ppl, dppl, msav

print("=" * 70)
print("PaES-Lite Mistral-7B v5 — Son 16 katman threshold optimizasyonu")
print("=" * 70)
print(f"  {'Konfigürasyon':35s} {'PPL':>7} {'ΔPPL':>8} {'Sav':>6}")
print(f"  {'-'*60}")

last16 = list(range(16, 32))
results = []

configs = [
    (last16, 0.5005, 0.7789, "Son16 tau=0.5005/0.7789 (mevcut)"),
    (last16, 0.4900, 0.7900, "Son16 tau=0.49/0.79"),
    (last16, 0.4800, 0.8000, "Son16 tau=0.48/0.80"),
    (last16, 0.4700, 0.8100, "Son16 tau=0.47/0.81"),
    (last16, 0.4600, 0.8200, "Son16 tau=0.46/0.82"),
    (last16, 0.4500, 0.8300, "Son16 tau=0.45/0.83"),
    (last16, 0.4000, 0.8500, "Son16 tau=0.40/0.85"),
    (list(range(20,32)), 0.5005, 0.7789, "Son12 tau=0.5005/0.7789"),
    (list(range(24,32)), 0.5005, 0.7789, "Son8 tau=0.5005/0.7789"),
]

for gated, tmu, tlam, label in configs:
    ppl, dppl, sav = run_paes(gated, tmu, tlam, label)
    results.append({"config": label, "tau_mu": tmu, "tau_lam": tlam,
                    "ppl": round(ppl,4), "delta_ppl": round(dppl,4),
                    "savings_pct": round(sav*100,2)})

print(f"\n  Baseline PPL: {BASELINE_PPL}")

# En iyi sonucu bul
best = min(results, key=lambda x: abs(x["delta_ppl"]))
print(f"  En düşük ΔPPL: {best['config']} → ΔPPL={best['delta_ppl']:+.2f}, Savings={best['savings_pct']:.1f}%")

with open(f"{OUTPUT_DIR}/paes_lite_v5_threshold_ablation.json","w") as f:
    json.dump(results, f, indent=2)
print("  Sonuçlar kaydedildi.")
