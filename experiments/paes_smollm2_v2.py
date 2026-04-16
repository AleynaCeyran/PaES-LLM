import torch
import torch.nn as nn
import json, os, math, random
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from datasets import load_dataset

MODEL_PATH   = "/workspace/SmolLM2-1.7B"
GATED_LAYERS = list(range(12, 24))
N_TRAIN      = 2000
N_EVAL       = 200
MAX_LENGTH   = 128
LR           = 1e-3
N_EPOCHS     = 5
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("PaES-LLM — SmolLM2-1.7B Soft Gating v2 (single forward)")
print("="*70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float32,
    device_map="cuda", attn_implementation="eager"
)
model.eval()
for param in model.parameters():
    param.requires_grad = False

embed_dim = model.config.hidden_size
DEVICE = next(model.parameters()).device
print(f"  ✓ Model: D={embed_dim}, device={DEVICE}")

# Baseline
ds = load_dataset("wikitext", "wikitext-2-raw-v1")
train_texts = [t for t in ds["train"]["text"] if len(t.strip())>50][:N_TRAIN]
eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip())>50][:N_EVAL]

total_loss, total_tok = 0.0, 0
with torch.no_grad():
    for text in eval_texts:
        enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
        ids = enc["input_ids"].to(DEVICE)
        out = model(ids, labels=ids)
        total_loss += out.loss.item()*ids.shape[1]
        total_tok  += ids.shape[1]
BASELINE_PPL = math.exp(total_loss/total_tok)
print(f"  Baseline PPL: {BASELINE_PPL:.4f}")

class SoftProjector(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.proj = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(5.0)))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        out = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[...,0], out[...,1]
        beta = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta*(mu-lam))

projectors = nn.ModuleList([
    SoftProjector(embed_dim).to(DEVICE)
    for _ in range(len(GATED_LAYERS))
])
print(f"  ✓ {len(GATED_LAYERS)} projector")

optimizer = torch.optim.AdamW(projectors.parameters(), lr=LR, weight_decay=1e-4)
total_steps = len(train_texts)*N_EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)

# Single-forward hook: hidden state'i yakala VE gating uygula aynı anda
proj_idx_map = {l: i for i, l in enumerate(GATED_LAYERS)}
savings_accumulator = []

def make_combined_hook(l):
    def hook(module, input, output):
        x = input[0]
        pidx = proj_idx_map[l]
        proj = projectors[pidx]
        c = proj(output.float() if not isinstance(output, tuple) else output[0].float())
        savings_accumulator.append(1.0 - c.mean())
        # output = (attn_out, ...) veya tensor
        if isinstance(output, tuple):
            gated = output[0] * c.to(output[0].dtype).unsqueeze(-1)
            return (gated,) + output[1:]
        return output * c.to(output.dtype).unsqueeze(-1)
    return hook

# input_layernorm output'una hook — burası attention girişi
def make_ln_hook(l):
    def hook(module, input, output):
        x = output  # layernorm çıktısı
        pidx = proj_idx_map[l]
        proj = projectors[pidx]
        c = proj(output.float() if not isinstance(output, tuple) else output[0].float())
        savings_accumulator.append(1.0 - c.mean())
        return output * c.to(output.dtype).unsqueeze(-1)
    return hook

hooks = []
for l in GATED_LAYERS:
    layer = model.model.layers[l]
    hooks.append(layer.self_attn.o_proj.register_forward_hook(make_combined_hook(l)))
    hooks.append(layer.mlp.down_proj.register_forward_hook(make_combined_hook(l)))

print("\nEgitim basliyor (single-forward)...")
print(f"{'Ep':>3} {'Step':>6} {'PPL':>8} {'Sav%':>6}")
print("-"*30)

train_log, best_ppl, best_state = [], float("inf"), None

for epoch in range(N_EPOCHS):
    projectors.train()
    random.shuffle(train_texts)
    epoch_losses = []

    for step, text in enumerate(train_texts):
        enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
        ids = enc["input_ids"].to(DEVICE)
        savings_accumulator.clear()
        optimizer.zero_grad()

        with torch.enable_grad():
            out = model(ids, labels=ids)
            proj_reg = sum((p*0).sum() for p in projectors.parameters())
            loss = out.loss + proj_reg
            loss.backward()

        torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        epoch_losses.append(out.loss.item())

        if (step+1) % 200 == 0:
            avg = sum(epoch_losses[-200:])/min(200,len(epoch_losses))
            sav = sum(s.item() for s in savings_accumulator)/len(savings_accumulator) if savings_accumulator else 0
            print(f"  {epoch+1:>3} {step+1:>6} {math.exp(avg):>8.2f} {sav*100:>6.1f}%")

    # Eval
    projectors.eval()
    eval_loss, eval_tok = 0.0, 0
    eval_savings = []
    with torch.no_grad():
        for text in eval_texts:
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids2 = enc["input_ids"].to(DEVICE)
            savings_accumulator.clear()
            out2 = model(ids2, labels=ids2)
            eval_loss += out2.loss.item()*ids2.shape[1]
            eval_tok  += ids2.shape[1]
            if savings_accumulator:
                eval_savings.append(sum(s.item() for s in savings_accumulator)/len(savings_accumulator))

    eval_ppl = math.exp(eval_loss/eval_tok)
    eval_sav = sum(eval_savings)/len(eval_savings) if eval_savings else 0
    dppl     = eval_ppl - BASELINE_PPL
    print(f"\n  Epoch {epoch+1} → PPL={eval_ppl:.4f}, ΔPPL={dppl:+.4f}, Savings={eval_sav*100:.1f}%\n")

    train_log.append({"epoch":epoch+1,"eval_ppl":round(eval_ppl,4),
                      "delta_ppl":round(dppl,4),"savings_pct":round(eval_sav*100,2)})

    if eval_ppl < best_ppl:
        best_ppl   = eval_ppl
        best_state = {k:v.clone() for k,v in projectors.state_dict().items()}
        torch.save(best_state, f"{OUTPUT_DIR}/smollm2_projectors_v2.pt")
        print(f"  ✓ Kaydedildi (PPL={best_ppl:.4f})\n")

for h in hooks: h.remove()
if best_state: projectors.load_state_dict(best_state)

best = min(train_log, key=lambda x: x["eval_ppl"])
print("="*70)
print(f"  Baseline: {BASELINE_PPL:.4f}")
print(f"  Best:     {best['eval_ppl']:.4f} (ΔPPL={best['delta_ppl']:+.4f}, Sav={best['savings_pct']:.1f}%)")

results = {"model":"SmolLM2-1.7B","baseline_ppl":BASELINE_PPL,
           "best_ppl":best["eval_ppl"],"best_delta_ppl":best["delta_ppl"],
           "best_savings_pct":best["savings_pct"],"train_log":train_log}
with open(f"{OUTPUT_DIR}/smollm2_v2_training_results.json","w") as f:
    json.dump(results,f,indent=2)
print("  Kaydedildi.")
print("="*70)
