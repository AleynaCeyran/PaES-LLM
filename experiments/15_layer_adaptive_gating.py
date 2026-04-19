"""
experiments/15_layer_adaptive_gating.py
=========================================
Layer-Adaptive Soft Gating for PaES-Lite.

Each transformer layer gets its own learnable beta^(l) parameter.
Early layers (0-15): larger beta -> sharper gating -> more selective
Late layers (16-31): smaller beta -> softer gating -> more conservative

Training objective: minimise PPL while keeping mean savings >= target.
Only 32 scalar beta parameters are trained (one per layer).
No W matrix — pure heuristic mu/lambda, but with learned sharpness.

This bridges PaES-Lite (heuristic) and PaES-Full (learned projector):
  PaES-Lite      : fixed tau, fixed beta -> 85% savings, high dPPL
  PaES-Adaptive  : fixed tau, learned beta^(l) -> ~85% savings, low dPPL
  PaES-Full      : learned W^(l), learned beta^(l) -> 51% savings, dPPL=+1.07

Output
------
results/checkpoints/paes_adaptive_betas.pt
results/tables/paes_adaptive_results.json
"""
import json, math, os, random
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_PATH    = "/workspace/Mistral-7B"
N_LAYERS      = 32
TAU_MU        = 0.5005
TAU_LAM       = 0.7789
SAVINGS_TARGET = 0.80
N_TRAIN       = 1000
N_EVAL        = 200
MAX_LENGTH    = 128
LR            = 5e-2
N_EPOCHS      = 3
LAMBDA_SAV    = 0.5
CKPT_DIR      = "results/checkpoints"
TABLE_DIR     = "results/tables"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

def main():
    print(f"Model: {MODEL_PATH}")
    print(f"Savings target: {SAVINGS_TARGET*100:.0f}%\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float32,
        device_map="auto", attn_implementation="eager"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    device = next(model.parameters()).device

    # Layer-specific beta parameters
    # Early layers: high beta (sharp) -> selectively bypass clear FALSE tokens
    # Late layers: low beta (soft) -> conservative, protect reasoning layers
    beta_init = torch.linspace(8.0, 3.0, N_LAYERS)
    log_betas = nn.Parameter(torch.log(beta_init).to(device))
    optimizer = torch.optim.Adam([log_betas], lr=LR)

    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in ds["train"]["text"] if len(t.strip())>50][:N_TRAIN]
    eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip())>50][:N_EVAL]

    # Baseline PPL
    total_loss, total_tok = 0., 0
    with torch.no_grad():
        for text in eval_texts:
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item()*ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss/total_tok)
    print(f"Baseline PPL: {baseline_ppl:.4f}\n")

    # Hook system
    layer_coeffs = {}

    def make_pre(l):
        def hook(module, input, output):
            x   = input[0]
            am  = torch.mean(torch.abs(x), dim=-1)
            sv  = torch.std(x, dim=-1)
            mu  = torch.sigmoid(am)
            lam = torch.sigmoid(sv / (am + 1e-6))
            beta = torch.exp(log_betas[l]).clamp(0.5, 50.0).to(x.device)
            c   = torch.sigmoid(beta * (mu - lam))
            layer_coeffs[l] = c.to("cuda:0")
        return hook

    def make_out(l):
        def hook(module, input, output):
            if l in layer_coeffs:
                c = layer_coeffs[l].to(output.device).to(output.dtype)
                return output * c.unsqueeze(-1)
            return output
        return hook

    hooks = []
    for l in range(N_LAYERS):
        hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(make_pre(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out(l)))
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_out(l)))

    total_steps = len(train_texts) * N_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps//10,
        num_training_steps=total_steps)

    print(f"{'Ep':>3} {'Step':>5} {'PPL':>8} {'Savings':>8} {'Beta[0]':>8} {'Beta[31]':>9}")
    print("-"*48)

    train_log = []
    best_ppl, best_state = float("inf"), None

    for epoch in range(N_EPOCHS):
        random.shuffle(train_texts)
        epoch_losses = []

        for step, text in enumerate(train_texts):
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            layer_coeffs.clear()
            optimizer.zero_grad()

            with torch.enable_grad():
                out = model(ids, labels=ids)
                ppl_loss = out.loss

                # Savings constraint loss
                if layer_coeffs:
                    mean_c   = torch.stack([layer_coeffs[l].mean()
                                            for l in range(N_LAYERS) if l in layer_coeffs]).mean()
                    mean_sav = 1.0 - mean_c
                    # Penalise if savings < target
                    sav_loss = LAMBDA_SAV * torch.relu(
                        torch.tensor(SAVINGS_TARGET, device=device) - mean_sav
                    )
                else:
                    sav_loss = torch.tensor(0., device=device)

                # Gradient connection through log_betas
                beta_reg = sum(lb * 0 for lb in log_betas.unbind())
                total_loss_t = ppl_loss + sav_loss + beta_reg
                total_loss_t.backward()

            torch.nn.utils.clip_grad_norm_([log_betas], 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(ppl_loss.item())

            if (step+1) % 200 == 0:
                avg = sum(epoch_losses[-200:])/min(200,len(epoch_losses))
                sav = layer_coeffs and (1.-torch.stack([
                    layer_coeffs[l].mean() for l in range(N_LAYERS) if l in layer_coeffs
                ]).mean().item())
                b0  = torch.exp(log_betas[0]).item()
                b31 = torch.exp(log_betas[31]).item()
                print(f"  {epoch+1:>3} {step+1:>5} {math.exp(avg):>8.2f}"
                      f" {(sav or 0)*100:>7.1f}% {b0:>8.2f} {b31:>9.2f}")

        # Eval
        eval_loss, eval_tok = 0., 0
        eval_savings = []
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to(device)
                layer_coeffs.clear()
                out = model(ids, labels=ids)
                eval_loss += out.loss.item()*ids.shape[1]
                eval_tok  += ids.shape[1]
                if layer_coeffs:
                    s = [1.-layer_coeffs[l].mean().item()
                         for l in range(N_LAYERS) if l in layer_coeffs]
                    eval_savings.append(sum(s)/len(s))

        eval_ppl = math.exp(eval_loss/eval_tok)
        eval_sav = sum(eval_savings)/len(eval_savings) if eval_savings else 0.
        dppl     = eval_ppl - baseline_ppl
        betas    = torch.exp(log_betas).tolist()
        print(f"\n  Epoch {epoch+1} -> PPL={eval_ppl:.4f}  "
              f"delta_PPL={dppl:+.4f}  savings={eval_sav*100:.1f}%")
        print(f"  Beta range: [{min(betas):.2f}, {max(betas):.2f}]\n")

        train_log.append({"epoch":epoch+1,"eval_ppl":round(eval_ppl,4),
                          "delta_ppl":round(dppl,4),"savings_pct":round(eval_sav*100,2),
                          "beta_min":round(min(betas),4),"beta_max":round(max(betas),4)})

        if eval_ppl < best_ppl:
            best_ppl   = eval_ppl
            best_state = log_betas.detach().clone()
            torch.save(best_state, os.path.join(CKPT_DIR, "paes_adaptive_betas.pt"))
            print(f"  Checkpoint saved (PPL={best_ppl:.4f})\n")

    for h in hooks: h.remove()
    if best_state is not None:
        log_betas.data.copy_(best_state)

    best = min(train_log, key=lambda x: x["eval_ppl"])
    print("="*60)
    print(f"Baseline PPL    : {baseline_ppl:.4f}")
    print(f"Adaptive PPL    : {best['eval_ppl']:.4f}")
    print(f"delta_PPL       : {best['delta_ppl']:+.4f}")
    print(f"Savings         : {best['savings_pct']:.1f}%")

    results = {
        "model": "Mistral-7B-Instruct-v0.3",
        "mode":  "PaES-Adaptive (layer-wise beta, heuristic mu/lam)",
        "baseline_ppl":  baseline_ppl,
        "best_ppl":      best["eval_ppl"],
        "best_delta_ppl":best["delta_ppl"],
        "best_savings_pct": best["savings_pct"],
        "train_log": train_log,
        "final_betas": torch.exp(log_betas).tolist(),
    }
    out_path = os.path.join(TABLE_DIR, "paes_adaptive_results.json")
    with open(out_path, "w") as f: json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")

if __name__=="__main__":
    main()
