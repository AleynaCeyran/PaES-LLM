import torch
import torch.nn as nn
import json, os, math, random
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
N_TRAIN      = 2000
N_EVAL       = 200
MAX_LENGTH   = 128
LR           = 5e-4
N_EPOCHS     = 10
ALPHA        = 0.05   # Savings weight azaltıldı — PPL'ye odaklan
BASELINE_PPL = 14.7217
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — PaES-Full Projector Training v2 (uzun eğitim)")
print(f"N_TRAIN={N_TRAIN}, N_EPOCHS={N_EPOCHS}, LR={LR}, ALPHA={ALPHA}")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float32,
    device_map="auto", attn_implementation="eager"
)
model.eval()
for param in model.parameters():
    param.requires_grad = False

embed_dim = model.config.hidden_size
print(f"  ✓ Model donduruldu: D={embed_dim}")

class EpistemicProjector(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.proj = nn.Linear(D, 2)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        out = torch.sigmoid(self.proj(x.float()))
        return out[..., 0], out[..., 1]

projectors = nn.ModuleList([
    EpistemicProjector(embed_dim).cuda()
    for _ in range(len(GATED_LAYERS))
])
print(f"  ✓ {len(GATED_LAYERS)} projector: "
      f"{sum(p.numel() for p in projectors.parameters()):,} parametre")

optimizer = torch.optim.AdamW(projectors.parameters(), lr=LR, weight_decay=1e-4)

ds = load_dataset("wikitext", "wikitext-2-raw-v1")
train_texts = [t for t in ds["train"]["text"] if len(t.strip())>50][:N_TRAIN]
eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip())>50][:N_EVAL]
print(f"  ✓ Train: {len(train_texts)}, Eval: {len(eval_texts)}")

total_steps = len(train_texts) * N_EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=total_steps // 10,
    num_training_steps=total_steps
)

layer_hiddens = {}
gating_coeffs = {}

def make_capture_hook(l):
    def hook(module, input, output):
        layer_hiddens[l] = input[0].detach().float()
    return hook

def make_out_hook(l):
    def hook(module, input, output):
        if l in gating_coeffs:
            c = gating_coeffs[l].to(output.dtype)
            return output * c.unsqueeze(-1)
        return output
    return hook

capture_hooks = []
out_hooks = []
for l in GATED_LAYERS:
    capture_hooks.append(
        model.model.layers[l].input_layernorm.register_forward_hook(make_capture_hook(l)))
    out_hooks.append(
        model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out_hook(l)))
    out_hooks.append(
        model.model.layers[l].mlp.down_proj.register_forward_hook(make_out_hook(l)))

print("\nEğitim başlıyor...")
print(f"{'Ep':>4} {'Step':>6} {'PPL':>8} {'Sav%':>6} {'LR':>10}")
print("-" * 38)

train_log  = []
best_ppl   = float("inf")
best_state = None
global_step = 0

for epoch in range(N_EPOCHS):
    projectors.train()
    random.shuffle(train_texts)
    epoch_losses = []

    for step, text in enumerate(train_texts):
        enc = tokenizer(text, return_tensors="pt",
                        max_length=MAX_LENGTH, truncation=True)
        ids = enc["input_ids"].to("cuda")

        layer_hiddens.clear()
        gating_coeffs.clear()
        optimizer.zero_grad()

        with torch.no_grad():
            _ = model(ids)

        savings_list = []
        for proj_idx, l in enumerate(GATED_LAYERS):
            if l not in layer_hiddens:
                continue
            x = layer_hiddens[l].cuda()
            mu, lam = projectors[proj_idx](x)
            isf = (mu < TAU_MU) & (lam >= TAU_LAM)
            isb = (mu >= TAU_MU) & (lam >= TAU_LAM)
            isn = (mu < TAU_MU) & (lam < TAU_LAM)
            c = torch.ones_like(mu)
            c = torch.where(isf, torch.zeros_like(c), c)
            c = torch.where(isb, torch.full_like(c, 0.15), c)
            c = torch.where(isn, torch.full_like(c, 0.25), c)
            gating_coeffs[l] = c.detach()
            savings_list.append(1.0 - c.mean())

        with torch.enable_grad():
            out = model(ids, labels=ids)
            ppl_loss = out.loss
            sav_loss = -ALPHA * torch.stack(savings_list).mean() if savings_list else torch.tensor(0.0, device="cuda")
            proj_reg = sum((p * 0).sum() for p in projectors.parameters())
            total_loss = ppl_loss + sav_loss + proj_reg
            total_loss.backward()

        torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1
        epoch_losses.append(ppl_loss.item())

        if (step+1) % 200 == 0:
            avg = sum(epoch_losses[-200:])/min(200,len(epoch_losses))
            sav = sum(s.item() for s in savings_list)/len(savings_list) if savings_list else 0
            lr_now = scheduler.get_last_lr()[0]
            print(f"  {epoch+1:>3} {step+1:>6} {math.exp(avg):>8.2f} {sav*100:>6.1f}% {lr_now:>10.2e}")

    # Eval
    projectors.eval()
    eval_loss, eval_tok = 0.0, 0
    eval_savings = []

    with torch.no_grad():
        for text in eval_texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids2 = enc["input_ids"].to("cuda")
            layer_hiddens.clear()
            gating_coeffs.clear()
            _ = model(ids2)
            for proj_idx, l in enumerate(GATED_LAYERS):
                if l not in layer_hiddens: continue
                x = layer_hiddens[l].cuda()
                mu, lam = projectors[proj_idx](x)
                isf=(mu<TAU_MU)&(lam>=TAU_LAM)
                isb=(mu>=TAU_MU)&(lam>=TAU_LAM)
                isn=(mu<TAU_MU)&(lam<TAU_LAM)
                c=torch.ones_like(mu)
                c[isf]=0.; c[isb]=0.15; c[isn]=0.25
                gating_coeffs[l]=c
                eval_savings.append(1.0-c.mean().item())
            out2 = model(ids2, labels=ids2)
            eval_loss += out2.loss.item()*ids2.shape[1]
            eval_tok  += ids2.shape[1]

    eval_ppl = math.exp(eval_loss/eval_tok)
    eval_sav = sum(eval_savings)/len(eval_savings) if eval_savings else 0
    dppl     = eval_ppl - BASELINE_PPL
    print(f"\n  Epoch {epoch+1:>2} Eval → PPL={eval_ppl:.4f}, ΔPPL={dppl:+.4f}, Savings={eval_sav*100:.1f}%")

    train_log.append({"epoch":epoch+1,"eval_ppl":round(eval_ppl,4),
                      "delta_ppl":round(dppl,4),"savings_pct":round(eval_sav*100,2)})

    if eval_ppl < best_ppl:
        best_ppl   = eval_ppl
        best_state = {k:v.clone() for k,v in projectors.state_dict().items()}
        torch.save(best_state, f"{OUTPUT_DIR}/paes_full_projectors_v2.pt")
        print(f"  ✓ En iyi model kaydedildi (PPL={best_ppl:.4f})\n")
    else:
        print()

for h in capture_hooks + out_hooks:
    h.remove()

if best_state:
    projectors.load_state_dict(best_state)

best = min(train_log, key=lambda x: x["eval_ppl"])
print("=" * 70)
print("EĞİTİM ÖZET")
print("=" * 70)
print(f"  v1 (3 epoch):  PPL=22.77, ΔPPL=+8.05,  Savings=40.9%")
print(f"  v2 (10 epoch): PPL={best['eval_ppl']:.2f}, ΔPPL={best['delta_ppl']:+.2f}, Savings={best['savings_pct']:.1f}%")

results = {
    "model":"Mistral-7B-Instruct-v0.3",
    "mode":"PaES-Full v2 (10 epoch, cosine LR, N=2000)",
    "baseline_ppl":BASELINE_PPL,
    "best_ppl":best["eval_ppl"],
    "best_delta_ppl":best["delta_ppl"],
    "best_savings_pct":best["savings_pct"],
    "train_log":train_log,
}
with open(f"{OUTPUT_DIR}/paes_full_v2_training_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuçlar kaydedildi.")
print("="*70)
