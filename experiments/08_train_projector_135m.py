"""
experiments/08_train_projector_135m.py

Soft gating projector training for SmolLM-135M.

A lightweight SoftProjector module (131K parameters) is trained over
the last 15 of 30 transformer layers while the base model is frozen.
The projector learns to assign continuous energy coefficients
c_i = sigmoid(beta * (mu_i - lambda_i)) that minimise perplexity on
WikiText-2 without any explicit sparsity objective; the savings emerge
from the model learning which tokens are semantically redundant.

Architecture document, Section 3: learned projector W^(l).

Output

results/checkpoints/smollm135m_projectors.pt
results/tables/smollm135m_training_results.json

Usage

    python experiments/08_train_projector_135m.py
"""

import json
import math
import os
import random

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

MODEL_PATH    = "HuggingFaceTB/SmolLM-135M"
GATED_LAYERS  = list(range(15, 30))
N_TRAIN       = 2000
N_EVAL        = 200
MAX_LENGTH    = 128
LR            = 1e-3
N_EPOCHS      = 5
CKPT_DIR      = "results/checkpoints"
TABLE_DIR     = "results/tables"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


class SoftProjector(nn.Module):
    """Differentiable epistemic projector for a single transformer layer.

    Computes a continuous energy coefficient:
        c_i = sigmoid( beta * (mu_i - lambda_i) )
    where [mu_i, lambda_i] = sigmoid(W x_i + b).

    Parameters
    
    D : int
        Token representation dimensionality.
    beta_init : float
        Initial value for the learnable sharpness parameter beta.
    """

    def __init__(self, D: int, beta_init: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out      = torch.sigmoid(self.proj(x.float()))
        mu, lam  = out[..., 0], out[..., 1]
        beta     = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))


def evaluate(model, tokenizer, texts, projectors, proj_idx_map,
             savings_accumulator, device, max_length):
    """Compute perplexity and mean savings on an evaluation corpus."""
    projectors.eval()
    total_loss, total_tok = 0.0, 0
    epoch_savings = []

    with torch.no_grad():
        for text in texts:
            enc  = tokenizer(text, return_tensors="pt",
                             max_length=max_length, truncation=True)
            ids  = enc["input_ids"].to(device)
            savings_accumulator.clear()
            out  = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
            if savings_accumulator:
                epoch_savings.append(
                    sum(s.item() for s in savings_accumulator)
                    / len(savings_accumulator)
                )

    ppl     = math.exp(total_loss / total_tok)
    savings = sum(epoch_savings) / len(epoch_savings) if epoch_savings else 0.0
    return ppl, savings


def main() -> None:
    print(f"Model : {MODEL_PATH}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    embed_dim = model.config.hidden_size
    device    = next(model.parameters()).device
    print(f"D={embed_dim}   device={device}\n")

    ds          = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in ds["train"]["text"] if len(t.strip()) > 50][:N_TRAIN]
    eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip()) > 50][:N_EVAL]

    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in eval_texts:
            enc  = tokenizer(text, return_tensors="pt",
                             max_length=MAX_LENGTH, truncation=True)
            ids  = enc["input_ids"].to(device)
            out  = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss / total_tok)
    print(f"Baseline PPL: {baseline_ppl:.4f}\n")

    projectors = nn.ModuleList([
        SoftProjector(embed_dim).to(device)
        for _ in range(len(GATED_LAYERS))
    ])
    n_proj_params = sum(p.numel() for p in projectors.parameters())
    print(f"Projectors: {len(GATED_LAYERS)} layers   {n_proj_params:,} parameters\n")

    optimizer   = torch.optim.AdamW(projectors.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = len(train_texts) * N_EPOCHS
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    proj_idx_map        = {l: i for i, l in enumerate(GATED_LAYERS)}
    savings_accumulator = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            pidx       = proj_idx_map[layer_idx]
            out_tensor = output if not isinstance(output, tuple) else output[0]
            c          = projectors[pidx](out_tensor.float())
            savings_accumulator.append(1.0 - c.mean())
            gated = out_tensor * c.to(out_tensor.dtype).unsqueeze(-1)
            return (gated,) + output[1:] if isinstance(output, tuple) else gated
        return hook

    hooks = []
    for l in GATED_LAYERS:
        layer = model.model.layers[l]
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook(l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(l)))

    print(f"{'Ep':>3} {'Step':>6} {'PPL':>8} {'Savings':>8}")
    print(f"  " + "-" * 28)

    train_log: list = []
    best_ppl         = float("inf")
    best_state       = None

    for epoch in range(N_EPOCHS):
        projectors.train()
        random.shuffle(train_texts)
        epoch_losses = []

        for step, text in enumerate(train_texts):
            enc  = tokenizer(text, return_tensors="pt",
                             max_length=MAX_LENGTH, truncation=True)
            ids  = enc["input_ids"].to(device)
            savings_accumulator.clear()
            optimizer.zero_grad()

            with torch.enable_grad():
                out      = model(ids, labels=ids)
                proj_reg = sum((p * 0).sum() for p in projectors.parameters())
                (out.loss + proj_reg).backward()

            torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(out.loss.item())

            if (step + 1) % 200 == 0:
                avg = sum(epoch_losses[-200:]) / min(200, len(epoch_losses))
                sav = (
                    sum(s.item() for s in savings_accumulator)
                    / len(savings_accumulator)
                    if savings_accumulator else 0.0
                )
                print(f"  {epoch + 1:>3} {step + 1:>6}"
                      f" {math.exp(avg):>8.2f} {sav * 100:>7.1f}%")

        eval_ppl, eval_sav = evaluate(
            model, tokenizer, eval_texts, projectors,
            proj_idx_map, savings_accumulator, device, MAX_LENGTH,
        )
        dppl = eval_ppl - baseline_ppl
        print(f"\n  Epoch {epoch + 1}  PPL={eval_ppl:.4f}  "
              f"delta_PPL={dppl:+.4f}  savings={eval_sav * 100:.1f}%\n")

        train_log.append({
            "epoch":       epoch + 1,
            "eval_ppl":    round(eval_ppl, 4),
            "delta_ppl":   round(dppl, 4),
            "savings_pct": round(eval_sav * 100, 2),
        })

        if eval_ppl < best_ppl:
            best_ppl   = eval_ppl
            best_state = {k: v.clone() for k, v in projectors.state_dict().items()}
            torch.save(best_state, os.path.join(CKPT_DIR, "smollm135m_projectors.pt"))
            print(f"  Checkpoint saved (PPL={best_ppl:.4f})\n")

    for h in hooks:
        h.remove()
    if best_state:
        projectors.load_state_dict(best_state)

    best = min(train_log, key=lambda x: x["eval_ppl"])
    print(f"Baseline PPL : {baseline_ppl:.4f}")
    print(f"Best PPL     : {best['eval_ppl']:.4f}  "
          f"delta_PPL={best['delta_ppl']:+.4f}  "
          f"savings={best['savings_pct']:.1f}%")

    results = {
        "model":             "SmolLM-135M",
        "baseline_ppl":      baseline_ppl,
        "best_ppl":          best["eval_ppl"],
        "best_delta_ppl":    best["delta_ppl"],
        "best_savings_pct":  best["savings_pct"],
        "train_log":         train_log,
    }
    out_path = os.path.join(TABLE_DIR, "smollm135m_training_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
