import torch
import torch.nn as nn
import json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

OUTPUT_DIR = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIGS = [
    {
        "name": "SmolLM-135M",
        "path": "HuggingFaceTB/SmolLM-135M",
        "n_params": 135,
        "n_layers": 30,
        "gated_layers": list(range(15, 30)),
        "proj_path": f"{OUTPUT_DIR}/smollm135m_projectors.pt",
        "embed_dim": 576,
    },
    {
        "name": "SmolLM2-1.7B",
        "path": "/workspace/SmolLM2-1.7B",
        "n_params": 1700,
        "n_layers": 24,
        "gated_layers": list(range(12, 24)),
        "proj_path": f"{OUTPUT_DIR}/smollm2_projectors_v2.pt",
        "embed_dim": 2048,
    },
    {
        "name": "Mistral-7B",
        "path": "/workspace/Mistral-7B",
        "n_params": 7248,
        "n_layers": 32,
        "gated_layers": list(range(16, 32)),
        "proj_path": f"{OUTPUT_DIR}/paes_full_projectors_v4.pt",
        "embed_dim": 4096,
    },
]

N_SAMPLES  = 200
MAX_LENGTH = 128

ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

class SoftProjector(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.proj = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(5.0)))
    def forward(self, x):
        out = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[...,0], out[...,1]
        beta = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta*(mu-lam))

print("="*70)
print("PaES-LLM — Final Scaling Analysis (Soft Gating)")
print("="*70)

results = []

for cfg in CONFIGS:
    print(f"\n{'='*50}")
    print(f"Model: {cfg['name']} ({cfg['n_params']}M)")

    tokenizer = AutoTokenizer.from_pretrained(cfg["path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], dtype=torch.float16,
        device_map="cuda", attn_implementation="eager"
    )
    model.eval()
    DEVICE = next(model.parameters()).device

    # Projector yükle
    projectors = nn.ModuleList([
        SoftProjector(cfg["embed_dim"]).to(DEVICE)
        for _ in range(len(cfg["gated_layers"]))
    ])
    projectors.load_state_dict(torch.load(cfg["proj_path"], map_location=DEVICE))
    projectors.eval()
    print(f"  ✓ Projector yüklendi")

    # Baseline PPL
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(DEVICE)
            out = model(ids, labels=ids)
            total_loss += out.loss.item()*ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss/total_tok)
    print(f"  Baseline PPL: {baseline_ppl:.4f}")

    # PaES-Full PPL
    proj_idx_map = {l: i for i, l in enumerate(cfg["gated_layers"])}
    savings_acc  = []

    def make_hook(l):
        def hook(module, input, output):
            pidx = proj_idx_map[l]
            out_t = output if not isinstance(output, tuple) else output[0]
            c = projectors[pidx](out_t.float())
            savings_acc.append(1.0 - c.mean().item())
            gated = out_t * c.to(out_t.dtype).unsqueeze(-1)
            return (gated,)+output[1:] if isinstance(output,tuple) else gated
        return hook

    hooks = []
    for l in cfg["gated_layers"]:
        layer = model.model.layers[l]
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(l)))

    paes_loss, paes_tok = 0.0, 0
    all_savings = []
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(DEVICE)
            savings_acc.clear()
            out = model(ids, labels=ids)
            paes_loss += out.loss.item()*ids.shape[1]
            paes_tok  += ids.shape[1]
            if savings_acc: all_savings.append(sum(savings_acc)/len(savings_acc))

    for h in hooks: h.remove()

    paes_ppl  = math.exp(paes_loss/paes_tok)
    mean_sav  = sum(all_savings)/len(all_savings) if all_savings else 0
    delta_ppl = paes_ppl - baseline_ppl
    print(f"  PaES-Full PPL: {paes_ppl:.4f}")
    print(f"  ΔPPL: {delta_ppl:+.4f}")
    print(f"  Savings: {mean_sav*100:.2f}%")

    results.append({
        "model": cfg["name"],
        "n_params_M": cfg["n_params"],
        "baseline_ppl": round(baseline_ppl,4),
        "paes_full_ppl": round(paes_ppl,4),
        "delta_ppl": round(delta_ppl,4),
        "savings_pct": round(mean_sav*100,2),
    })

    del model, projectors
    torch.cuda.empty_cache()

print(f"\n{'='*70}")
print("SCALING ANALİZİ ÖZET — PaES-Full Soft Gating")
print(f"{'='*70}")
print(f"  {'Model':20s} {'Params':>7} {'PPL':>8} {'ΔPPL':>8} {'Savings%':>10}")
print(f"  {'-'*57}")
for r in results:
    print(f"  {r['model']:20s} {r['n_params_M']:>6}M "
          f"{r['baseline_ppl']:>8.2f} {r['delta_ppl']:>+8.2f} {r['savings_pct']:>10.2f}%")

with open(f"{OUTPUT_DIR}/scaling_final_results.json","w") as f:
    json.dump(results,f,indent=2)
print("\n  Sonuçlar kaydedildi.")
print("="*70)
