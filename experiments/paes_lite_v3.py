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

print("=" * 70)
print("PaES-LLM — PaES-Lite Mistral-7B v3 (o_proj + down_proj gating)")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)
model.eval()
n_layers = model.config.num_hidden_layers
print(f"  ✓ {n_layers} katman yüklendi")

# Her katman için gating coefficient — forward sırasında güncellenir
layer_coeffs = [None] * n_layers

def make_pre_hook(layer_idx):
    """input_layernorm input'undan mu/lam hesapla."""
    def hook(module, input, output):
        x = input[0]  # (B, S, D)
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
        layer_coeffs[layer_idx] = coeff
    return hook

def make_attn_hook(layer_idx):
    """o_proj output'unu c^(l) ile ölçekle."""
    def hook(module, input, output):
        coeff = layer_coeffs[layer_idx]
        if coeff is None:
            return output
        return output * coeff.unsqueeze(-1)
    return hook

def make_ffn_hook(layer_idx):
    """down_proj output'unu c^(l) ile ölçekle."""
    def hook(module, input, output):
        coeff = layer_coeffs[layer_idx]
        if coeff is None:
            return output
        return output * coeff.unsqueeze(-1)
    return hook

hooks = []
for l, layer in enumerate(model.model.layers):
    hooks.append(layer.input_layernorm.register_forward_hook(make_pre_hook(l)))
    hooks.append(layer.self_attn.o_proj.register_forward_hook(make_attn_hook(l)))
    hooks.append(layer.mlp.down_proj.register_forward_hook(make_ffn_hook(l)))

print(f"  ✓ Hook'lar {n_layers} katmana bağlandı (input_layernorm → o_proj + down_proj)")

ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

total_loss, total_tokens = 0.0, 0
all_savings = []

print(f"\nPPL ölçümü ({N_SAMPLES} metin)...")
with torch.no_grad():
    for i, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        ids = enc["input_ids"].to("cuda")
        out = model(ids, labels=ids)
        total_loss   += out.loss.item() * ids.shape[1]
        total_tokens += ids.shape[1]

        # Savings hesapla
        sav = [1.0 - layer_coeffs[l].mean().item()
               for l in range(n_layers) if layer_coeffs[l] is not None]
        if sav:
            all_savings.append(sum(sav)/len(sav))

        if (i+1) % 50 == 0:
            ppl = math.exp(total_loss/total_tokens)
            ms  = sum(all_savings)/len(all_savings) if all_savings else 0
            print(f"  [{i+1}/{N_SAMPLES}] PPL={ppl:.2f}, Savings={ms*100:.1f}%")

for h in hooks:
    h.remove()

paes_ppl    = math.exp(total_loss/total_tokens)
delta_ppl   = paes_ppl - BASELINE_PPL
mean_savings= sum(all_savings)/len(all_savings) if all_savings else 0

print(f"\n{'='*70}")
print(f"  Baseline PPL:   {BASELINE_PPL:.4f}")
print(f"  PaES-Lite PPL:  {paes_ppl:.4f}")
print(f"  ΔPPL:           {delta_ppl:+.4f}")
print(f"  Savings:        {mean_savings*100:.2f}%")
print(f"  Fidelity:       {(1-delta_ppl/BASELINE_PPL)*100:.2f}%")
print(f"{'='*70}")

results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "mode": "PaES-Lite v3 (o_proj+down_proj gating)",
    "tau_mu": TAU_MU, "tau_lam": TAU_LAM,
    "baseline_ppl": BASELINE_PPL,
    "paes_lite_ppl": round(paes_ppl,6),
    "delta_ppl": round(delta_ppl,6),
    "savings_pct": round(mean_savings*100,4),
    "fidelity_pct": round((1-delta_ppl/BASELINE_PPL)*100,4),
}
with open(f"{OUTPUT_DIR}/paes_lite_v3_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuçlar kaydedildi.")
