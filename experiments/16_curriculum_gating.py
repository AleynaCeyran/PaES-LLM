"""
experiments/16_curriculum_gating.py
=====================================
Top-K Hard Constraint Curriculum Gating for PaES-LLM.

Instead of a soft savings penalty in the loss, we enforce a hard
architectural constraint: only the top-K% scoring tokens are kept
active; the rest are bypassed. Savings = 1 - K, guaranteed.

Curriculum schedule (K = fraction of tokens kept ACTIVE):
  Epoch 1-3 : K = 0.50  (keep 50%, bypass 50%)
  Epoch 4-7 : K = 0.30  (keep 30%, bypass 70%)
  Epoch 8-10: K = 0.15  (keep 15%, bypass 85%)

Loss = PPL only. No sparsity penalty.
The projector learns to score tokens correctly under the hard budget.
"""
import json, math, os, random
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
N_TRAIN      = 500
N_EVAL       = 200
MAX_LENGTH   = 128
LR           = 1e-3
N_EPOCHS     = 10
CKPT_DIR     = "results/checkpoints"
TABLE_DIR    = "results/tables"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

# K = fraction of tokens KEPT active (1-K = savings)
CURRICULUM_K = {
    1: 0.50, 2: 0.50, 3: 0.50,
    4: 0.30, 5: 0.30, 6: 0.30, 7: 0.30,
    8: 0.15, 9: 0.15, 10: 0.15,
}

class SoftProjector(nn.Module):
    def __init__(self, D: int, beta_init: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out     = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta    = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))


def topk_gate(scores: torch.Tensor, k_frac: float) -> torch.Tensor:
    """Hard Top-K gating: keep top k_frac tokens active, zero the rest.
    
    Uses straight-through estimator so gradients flow through
    the scores of kept tokens.
    
    Parameters
    ----------
    scores  : (S,) continuous scores in [0, 1]
    k_frac  : fraction of tokens to keep active
    
    Returns
    -------
    c : (S,) binary-like gate (1.0 for top-K, 0.0 for rest)
        with straight-through gradient for kept tokens.
    """
    S = scores.shape[0]
    k = max(1, int(S * k_frac))
    
    # Get top-k indices
    topk_vals, topk_idx = torch.topk(scores, k, dim=0)
    
    # Hard binary mask
    mask = torch.zeros_like(scores)
    mask.scatter_(0, topk_idx, 1.0)
    
    # Straight-through estimator:
    # Forward: binary mask
    # Backward: gradient flows through continuous scores
    c = mask + scores - scores.detach()
    return c


def main():
    print(f"Model: {MODEL_PATH}")
    print(f"Curriculum K: {CURRICULUM_K}\n")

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

    embed_dim = model.config.hidden_size
    device    = next(model.parameters()).device

    # Load pretrained projector as warm start
    projectors = nn.ModuleList([
        SoftProjector(embed_dim).to("cuda:0")
        for _ in range(len(GATED_LAYERS))
    ])
    proj_path = os.path.join(CKPT_DIR, "paes_full_projectors_v4.pt")
    if os.path.exists(proj_path):
        projectors.load_state_dict(torch.load(proj_path, map_location="cuda:0"))
        print(f"Loaded pretrained projector: {proj_path}")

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

    optimizer   = torch.optim.AdamW(projectors.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = N_TRAIN * N_EPOCHS
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps//10,
        num_training_steps=total_steps)

    layer_hiddens = {}
    gating_coeffs = {}
    current_k     = [0.50]  # mutable for hook access

    def make_capture(l):
        def hook(module, input, output):
            layer_hiddens[l] = input[0].detach().float()
        return hook

    def make_out(l):
        def hook(module, input, output):
            if l in gating_coeffs:
                c = gating_coeffs[l].to(output.device).to(output.dtype)
                return output * c.unsqueeze(-1)
            return output
        return hook

    hooks = []
    for l in GATED_LAYERS:
        hooks.append(model.model.layers[l].input_layernorm
                     .register_forward_hook(make_capture(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj
                     .register_forward_hook(make_out(l)))
        hooks.append(model.model.layers[l].mlp.down_proj
                     .register_forward_hook(make_out(l)))

    proj_idx_map = {l: i for i, l in enumerate(GATED_LAYERS)}

    print(f"{'Ep':>3} {'K':>5} {'Sav':>5} {'Step':>5} {'PPL':>8} {'Savings':>8}")
    print("-"*42)

    train_log, best_ppl, best_state = [], float("inf"), None

    for epoch in range(1, N_EPOCHS+1):
        k_frac = CURRICULUM_K[epoch]
        target_savings = 1.0 - k_frac
        current_k[0]  = k_frac
        projectors.train()
        random.shuffle(train_texts)
        epoch_losses = []

        for step, text in enumerate(train_texts):
            enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            layer_hiddens.clear()
            gating_coeffs.clear()
            optimizer.zero_grad()

            # Forward pass 1: capture hidden states
            with torch.no_grad():
                _ = model(ids)

            # Compute Top-K gating coefficients with gradient
            for proj_idx, l in enumerate(GATED_LAYERS):
                if l not in layer_hiddens:
                    continue
                x = layer_hiddens[l].to("cuda:0")
                scores = projectors[proj_idx](x)  # (S,)
                # Apply Top-K hard constraint
                scores_1d = scores.reshape(-1)
                c = topk_gate(scores_1d, k_frac)
                gating_coeffs[l] = c.reshape(scores.shape[0], -1).mean(-1).to(device)

            # Forward pass 2: compute PPL with gating applied
            with torch.enable_grad():
                out      = model(ids, labels=ids)
                ppl_loss = out.loss
                proj_reg = sum((p*0).sum() for p in projectors.parameters())
                (ppl_loss + proj_reg).backward()

            torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(ppl_loss.item())

            if (step+1) % 100 == 0:
                avg = sum(epoch_losses[-100:])/min(100,len(epoch_losses))
                actual_sav = sum(
                    1.0 - gating_coeffs[l].mean().item()
                    for l in GATED_LAYERS if l in gating_coeffs
                ) / len(GATED_LAYERS)
                print(f"  {epoch:>3} {k_frac:>5.2f} "
                      f"{target_savings:>5.2f} {step+1:>5}"
                      f" {math.exp(avg):>8.2f} {actual_sav*100:>7.1f}%")

        # Evaluation with Top-K gating
        projectors.eval()
        eval_loss, eval_tok = 0., 0
        eval_savings = []

        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to(device)
                layer_hiddens.clear()
                gating_coeffs.clear()
                _ = model(ids)

                sav_list = []
                for proj_idx, l in enumerate(GATED_LAYERS):
                    if l not in layer_hiddens: continue
                    x = layer_hiddens[l].to("cuda:0")
                    scores = projectors[proj_idx](x)
                    scores_1d = scores.reshape(-1)
                    c = topk_gate(scores_1d, k_frac)
                    gating_coeffs[l] = c.reshape(scores.shape[0], -1).mean(-1).to(device)
                    sav_list.append(1.0 - c.mean().item())

                out2 = model(ids, labels=ids)
                eval_loss += out2.loss.item()*ids.shape[1]
                eval_tok  += ids.shape[1]
                if sav_list:
                    eval_savings.append(sum(sav_list)/len(sav_list))

        eval_ppl = math.exp(eval_loss/eval_tok)
        eval_sav = sum(eval_savings)/len(eval_savings) if eval_savings else 0.
        dppl     = eval_ppl - baseline_ppl

        print(f"\n  Epoch {epoch:>2} [K={k_frac:.2f}, target_savings={target_savings:.0%}] "
              f"PPL={eval_ppl:.4f}  delta_PPL={dppl:+.4f}  "
              f"savings={eval_sav*100:.1f}%\n")

        train_log.append({
            "epoch": epoch, "k_frac": k_frac,
            "target_savings": target_savings,
            "eval_ppl":    round(eval_ppl, 4),
            "delta_ppl":   round(dppl, 4),
            "savings_pct": round(eval_sav*100, 2),
        })

        if eval_ppl < best_ppl:
            best_ppl   = eval_ppl
            best_state = {k: v.clone() for k, v in projectors.state_dict().items()}
            torch.save(best_state,
                       os.path.join(CKPT_DIR, "paes_topk_projectors.pt"))
            print(f"  Checkpoint saved (PPL={best_ppl:.4f})\n")

    for h in hooks:
        h.remove()
    if best_state:
        projectors.load_state_dict(best_state)

    best = min(train_log, key=lambda x: x["eval_ppl"])
    print("="*60)
    print(f"Baseline PPL    : {baseline_ppl:.4f}")
    print(f"Best PPL        : {best['eval_ppl']:.4f}")
    print(f"delta_PPL       : {best['delta_ppl']:+.4f}")
    print(f"Savings         : {best['savings_pct']:.1f}%")
    print(f"Target savings  : {best['target_savings']:.0%}")

    results = {
        "model":       "Mistral-7B-Instruct-v0.3",
        "mode":        "PaES-TopK Curriculum (hard constraint)",
        "curriculum_k": CURRICULUM_K,
        "baseline_ppl":     baseline_ppl,
        "best_ppl":         best["eval_ppl"],
        "best_delta_ppl":   best["delta_ppl"],
        "best_savings_pct": best["savings_pct"],
        "train_log":        train_log,
    }
    out_path = os.path.join(TABLE_DIR, "paes_topk_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
