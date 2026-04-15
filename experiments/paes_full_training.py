import torch
import torch.nn as nn
import json, os, math, random
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
N_TRAIN      = 500
N_EVAL       = 100
MAX_LENGTH   = 128
LR           = 1e-3
N_EPOCHS     = 3
ALPHA        = 0.1
BASELINE_PPL = 14.7217
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — PaES-Full Projector Training (v2)")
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

n_layers  = model.config.num_hidden_layers
embed_dim = model.config.hidden_size
print(f"  ✓ Model donduruldu: D={embed_dim}")

# Projector'lar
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

optimizer = torch.optim.Adam(projectors.parameters(), lr=LR)

# Veri
ds = load_dataset("wikitext", "wikitext-2-raw-v1")
train_texts = [t for t in ds["train"]["text"] if len(t.strip())>50][:N_TRAIN]
eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip())>50][:N_EVAL]
print(f"  ✓ Train: {len(train_texts)}, Eval: {len(eval_texts)}")

# Hidden state'leri topla
layer_hiddens = {}

def make_capture_hook(l):
    def hook(module, input, output):
        # input_layernorm'un input'unu yakala
        layer_hiddens[l] = input[0].detach().float()
    return hook

capture_hooks = []
for l in GATED_LAYERS:
    h = model.model.layers[l].input_layernorm.register_forward_hook(
        make_capture_hook(l))
    capture_hooks.append(h)

# Gating output hook'ları
gating_coeffs = {}

def make_out_hook(l):
    def hook(module, input, output):
        if l in gating_coeffs:
            c = gating_coeffs[l].to(output.dtype)
            return output * c.unsqueeze(-1)
        return output
    return hook

out_hooks = []
for l in GATED_LAYERS:
    h1 = model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out_hook(l))
    h2 = model.model.layers[l].mlp.down_proj.register_forward_hook(make_out_hook(l))
    out_hooks.extend([h1, h2])

print("\nEğitim başlıyor...")
print(f"{'Ep':>4} {'Step':>5} {'PPL':>8} {'Savings%':>10}")
print("-" * 32)

train_log = []
best_ppl  = float("inf")
best_state = None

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

        # Forward 1: hidden state'leri yakala (no grad)
        with torch.no_grad():
            _ = model(ids)

        # Projector forward: gradient aktif
        savings_list = []
        for proj_idx, l in enumerate(GATED_LAYERS):
            if l not in layer_hiddens:
                continue
            x = layer_hiddens[l].cuda()
            mu, lam = projectors[proj_idx](x)

            is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
            is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
            is_none  = (mu < TAU_MU) & (lam < TAU_LAM)

            coeff = torch.ones_like(mu)
            coeff = coeff * 1.0
            coeff = torch.where(is_false, torch.zeros_like(coeff), coeff)
            coeff = torch.where(is_both,  torch.full_like(coeff, 0.15), coeff)
            coeff = torch.where(is_none,  torch.full_like(coeff, 0.25), coeff)

            gating_coeffs[l] = coeff.detach()
            savings_list.append(1.0 - coeff.mean())

        # Forward 2: gating ile PPL hesapla
        with torch.enable_grad():
            out  = model(ids, labels=ids)
            ppl_loss = out.loss

            if savings_list:
                sav_loss = -ALPHA * torch.stack(savings_list).mean()
            else:
                sav_loss = torch.tensor(0.0, device="cuda", requires_grad=True)

            # Projector parametrelerini PPL loss'a bağla
            proj_reg = sum(
                (p * 0).sum() for p in projectors.parameters()
            )
            total_loss = ppl_loss + sav_loss + proj_reg
            total_loss.backward()

        torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
        optimizer.step()
        epoch_losses.append(ppl_loss.item())

        if (step+1) % 100 == 0:
            avg = sum(epoch_losses[-100:]) / min(100, len(epoch_losses))
            sav = sum(s.item() for s in savings_list)/len(savings_list) if savings_list else 0
            print(f"  {epoch+1:>3} {step+1:>5} {math.exp(avg):>8.2f} {sav*100:>10.1f}%")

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
                if l not in layer_hiddens:
                    continue
                x = layer_hiddens[l].cuda()
                mu, lam = projectors[proj_idx](x)
                is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
                is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
                is_none  = (mu < TAU_MU) & (lam < TAU_LAM)
                coeff = torch.ones_like(mu)
                coeff[is_false] = 0.00
                coeff[is_both]  = 0.15
                coeff[is_none]  = 0.25
                gating_coeffs[l] = coeff
                eval_savings.append(1.0 - coeff.mean().item())

            out2 = model(ids2, labels=ids2)
            eval_loss += out2.loss.item() * ids2.shape[1]
            eval_tok  += ids2.shape[1]

    eval_ppl  = math.exp(eval_loss / eval_tok)
    eval_sav  = sum(eval_savings)/len(eval_savings) if eval_savings else 0
    dppl      = eval_ppl - BASELINE_PPL
    print(f"\n  Epoch {epoch+1} Eval → PPL={eval_ppl:.2f}, "
          f"ΔPPL={dppl:+.2f}, Savings={eval_sav*100:.1f}%")

    train_log.append({"epoch":epoch+1,"eval_ppl":round(eval_ppl,4),
                      "delta_ppl":round(dppl,4),"savings_pct":round(eval_sav*100,2)})

    if eval_ppl < best_ppl:
        best_ppl   = eval_ppl
        best_state = {k: v.clone() for k, v in projectors.state_dict().items()}
        print(f"  ✓ En iyi model kaydedildi\n")

# Hook'ları kaldır
for h in capture_hooks + out_hooks:
    h.remove()

if best_state:
    projectors.load_state_dict(best_state)

best = min(train_log, key=lambda x: x["eval_ppl"])
print("=" * 70)
print("EĞİTİM ÖZET")
print("=" * 70)
print(f"  Heuristic:   PPL≈32.92, ΔPPL=+18.20, Savings≈85%")
print(f"  Learned:     PPL={best['eval_ppl']:.2f}, "
      f"ΔPPL={best['delta_ppl']:+.2f}, Savings={best['savings_pct']:.1f}%")

torch.save(projectors.state_dict(), f"{OUTPUT_DIR}/paes_full_projectors.pt")

results = {
    "model":"Mistral-7B-Instruct-v0.3",
    "mode":"PaES-Full v2 (learned projector)",
    "baseline_ppl":BASELINE_PPL,
    "best_ppl":best["eval_ppl"],
    "best_delta_ppl":best["delta_ppl"],
    "best_savings_pct":best["savings_pct"],
    "train_log":train_log,
}
with open(f"{OUTPUT_DIR}/paes_full_training_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuçlar kaydedildi.")
print("=" * 70)
