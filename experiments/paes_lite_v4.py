import torch, json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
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

def run_paes(gated_layers, label):
    layer_coeffs = [None] * n_layers

    def make_pre_hook(l):
        def hook(module, input, output):
            x = input[0]
            abs_mean = torch.mean(torch.abs(x), dim=-1)
            std_val  = torch.std(x, dim=-1)
            mu  = torch.sigmoid(abs_mean)
            lam = torch.sigmoid(std_val / (abs_mean + 1e-6))
            is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
            is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
            is_none  = (mu < TAU_MU) & (lam < TAU_LAM)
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

    ppl   = math.exp(total_loss/total_tokens)
    dppl  = ppl - BASELINE_PPL
    msav  = sum(all_savings)/len(all_savings) if all_savings else 0
    print(f"  {label:30s} PPL={ppl:8.2f} ΔPPL={dppl:+8.2f} Savings={msav*100:.1f}%")
    return ppl, dppl, msav

print("=" * 70)
print("PaES-Lite Mistral-7B v4 — Katman seçimi ablasyonu")
print("=" * 70)
print(f"  {'Konfigürasyon':30s} {'PPL':>8} {'ΔPPL':>9} {'Savings':>9}")
print(f"  {'-'*60}")

results = []
configs = [
    (list(range(0, 8)),   "İlk 8 katman"),
    (list(range(0, 16)),  "İlk 16 katman"),
    (list(range(16, 32)), "Son 16 katman"),
    (list(range(0, 32, 2)), "Çift katmanlar (0,2,4...)"),
    (list(range(1, 32, 4)), "Her 4'te 1 katman"),
    (list(range(0, 32)),  "Tüm 32 katman"),
]

for gated, label in configs:
    ppl, dppl, sav = run_paes(gated, label)
    results.append({"config": label, "n_layers_gated": len(gated),
                    "ppl": round(ppl,4), "delta_ppl": round(dppl,4),
                    "savings_pct": round(sav*100,2)})

print(f"\n  Baseline PPL: {BASELINE_PPL}")

with open(f"{OUTPUT_DIR}/paes_lite_v4_layer_ablation.json","w") as f:
    json.dump(results, f, indent=2)
print("  Sonuçlar kaydedildi.")
