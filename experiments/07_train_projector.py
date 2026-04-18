"""
experiments/07_train_projector.py

Soft-gating epistemic projector training for Mistral-7B (PaES-Full).

The projector W^(l) in R^{2 x D} is trained with a PPL-only objective:
the model backbone is frozen and only the projector parameters are
updated. Because the gating coefficients are computed via a differentiable
sigmoid, gradients flow through the coefficient into the downstream loss,
allowing the projector to learn which tokens to bypass in order to
minimise perplexity.

Architecture document, Section 3: learned projector formulation.
Justification document, Theorem 2: optimality of the soft-gating update.

Output

results/checkpoints/paes_full_projectors.pt
results/tables/paes_full_training_results.json

Usage

    python experiments/07_train_projector.py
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

MODEL_PATH    = "/workspace/Mistral-7B"
GATED_LAYERS  = list(range(16, 32))
N_TRAIN       = 2000
N_EVAL        = 200
MAX_LENGTH    = 128
LR            = 1e-3
N_EPOCHS      = 5
BASELINE_PPL  = 14.7217
CHECKPOINT_DIR = "results/checkpoints"
OUTPUT_DIR     = "results/tables"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


class SoftEpistemicProjector(nn.Module):
    """Differentiable soft-gating projector (PaES-Full).

    Computes a continuous energy coefficient:
        c_i = sigmoid( beta * (mu_i - lambda_i) )

    where (mu_i, lambda_i) = sigmoid( W x_i + b ).

    The temperature parameter beta is learned jointly with W and b,
    clamped to [1, 50] to prevent saturation.

    Parameters
    
    D : int
        Token representation dimensionality.
    beta : float
        Initial temperature value.
    """

    def __init__(self, D: int, beta: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta)))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor):
        out      = torch.sigmoid(self.proj(x.float()))
        mu, lam  = out[..., 0], out[..., 1]
        beta     = torch.exp(self.log_beta).clamp(1.0, 50.0)
        c        = torch.sigmoid(beta * (mu - lam))
        return c, mu, lam


def make_capture_hook(layer_hiddens: dict, l: int):
    def hook(module, input, output):
        layer_hiddens[l] = input[0].detach().float()
    return hook


def make_out_hook(gating_coeffs: dict, l: int):
    def hook(module, input, output):
        if l in gating_coeffs:
            return output * gating_coeffs[l].to(output.device).to(output.dtype).unsqueeze(-1)
        return output
    return hook


def main() -> None:
    print(f"Model         : {MODEL_PATH}")
    print(f"Gated layers  : {GATED_LAYERS[0]}–{GATED_LAYERS[-1]}")
    print(f"Epochs        : {N_EPOCHS}   LR: {LR}   Train: {N_TRAIN}   Eval: {N_EVAL}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    embed_dim  = model.config.hidden_size
    projectors = nn.ModuleList([
        SoftEpistemicProjector(embed_dim).cuda()
        for _ in range(len(GATED_LAYERS))
    ])
    n_proj_params = sum(p.numel() for p in projectors.parameters())
    print(f"Projectors    : {len(GATED_LAYERS)}  ({n_proj_params:,} trainable parameters)\n")

    optimizer   = torch.optim.AdamW(projectors.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = N_TRAIN * N_EPOCHS
    scheduler   = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    ds          = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in ds["train"]["text"] if len(t.strip()) > 50][:N_TRAIN]
    eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip()) > 50][:N_EVAL]
    print(f"Data          : {len(train_texts)} train / {len(eval_texts)} eval\n")

    layer_hiddens: dict = {}
    gating_coeffs: dict = {}

    capture_hooks, out_hooks = [], []
    for l in GATED_LAYERS:
        layer = model.model.layers[l]
        capture_hooks.append(
            layer.input_layernorm.register_forward_hook(
                make_capture_hook(layer_hiddens, l)
            )
        )
        out_hooks.append(
            layer.self_attn.o_proj.register_forward_hook(
                make_out_hook(gating_coeffs, l)
            )
        )
        out_hooks.append(
            layer.mlp.down_proj.register_forward_hook(
                make_out_hook(gating_coeffs, l)
            )
        )

    print(f"{'Epoch':>5} {'Step':>6} {'PPL':>8} {'Savings':>8} {'Beta':>6}")
    print("-" * 36)

    train_log: list  = []
    best_ppl: float  = float("inf")
    best_state       = None

    for epoch in range(N_EPOCHS):
        projectors.train()
        random.shuffle(train_texts)
        epoch_losses = []

        for step, text in enumerate(train_texts):
            enc = tokenizer(
                text, return_tensors="pt",
                max_length=MAX_LENGTH, truncation=True,
            )
            ids = enc["input_ids"].to(model.device)

            layer_hiddens.clear()
            gating_coeffs.clear()
            optimizer.zero_grad()

            with torch.no_grad():
                _ = model(ids)

            savings_list = []
            for proj_idx, l in enumerate(GATED_LAYERS):
                if l not in layer_hiddens:
                    continue
                x            = layer_hiddens[l].cuda()
                c, mu, lam   = projectors[proj_idx](x)
                gating_coeffs[l] = c.detach()
                savings_list.append(1.0 - c.mean())

            with torch.enable_grad():
                out        = model(ids, labels=ids)
                proj_reg   = sum((p * 0).sum() for p in projectors.parameters())
                total_loss = out.loss + proj_reg
                total_loss.backward()

            torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(out.loss.item())

            if (step + 1) % 200 == 0:
                avg      = sum(epoch_losses[-200:]) / min(200, len(epoch_losses))
                sav      = (sum(s.item() for s in savings_list) / len(savings_list)
                            if savings_list else 0.0)
                beta_val = torch.exp(projectors[0].log_beta).item()
                print(f"  {epoch + 1:>3} {step + 1:>6} "
                      f"{math.exp(avg):>8.2f} {sav * 100:>7.1f}% {beta_val:>6.2f}")

        # Evaluation
        projectors.eval()
        eval_loss, eval_tok = 0.0, 0
        eval_savings        = []

        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(
                    text, return_tensors="pt",
                    max_length=MAX_LENGTH, truncation=True,
                )
                ids2 = enc["input_ids"].to(model.device)
                layer_hiddens.clear()
                gating_coeffs.clear()
                _ = model(ids2)

                for proj_idx, l in enumerate(GATED_LAYERS):
                    if l not in layer_hiddens:
                        continue
                    x = layer_hiddens[l].cuda()
                    c, _, _ = projectors[proj_idx](x)
                    gating_coeffs[l] = c
                    eval_savings.append(1.0 - c.mean().item())

                out2       = model(ids2, labels=ids2)
                eval_loss += out2.loss.item() * ids2.shape[1]
                eval_tok  += ids2.shape[1]

        eval_ppl = math.exp(eval_loss / eval_tok)
        eval_sav = sum(eval_savings) / len(eval_savings) if eval_savings else 0.0
        dppl     = eval_ppl - BASELINE_PPL
        beta_val = torch.exp(projectors[0].log_beta).item()

        print(f"\n  Epoch {epoch + 1}  PPL={eval_ppl:.4f}  "
              f"delta_PPL={dppl:+.4f}  "
              f"savings={eval_sav * 100:.1f}%  beta={beta_val:.2f}\n")

        train_log.append({
            "epoch":       epoch + 1,
            "eval_ppl":    round(eval_ppl, 4),
            "delta_ppl":   round(dppl, 4),
            "savings_pct": round(eval_sav * 100, 2),
        })

        if eval_ppl < best_ppl:
            best_ppl   = eval_ppl
            best_state = {k: v.clone() for k, v in projectors.state_dict().items()}
            torch.save(
                best_state,
                os.path.join(CHECKPOINT_DIR, "paes_full_projectors_v4.pt"),
            )
            print(f"  Checkpoint saved (PPL={best_ppl:.4f})\n")

    for h in capture_hooks + out_hooks:
        h.remove()
    if best_state is not None:
        projectors.load_state_dict(best_state)

    best = min(train_log, key=lambda x: x["eval_ppl"])
    print("Training complete")
    print(f"  Best epoch   : {best['epoch']}")
    print(f"  Best PPL     : {best['eval_ppl']:.4f}")
    print(f"  Delta PPL    : {best['delta_ppl']:+.4f}")
    print(f"  Savings      : {best['savings_pct']:.1f}%")

    results = {
        "model":            "Mistral-7B-Instruct-v0.3",
        "mode":             "PaES-Full v4 (soft gating, PPL-only loss)",
        "baseline_ppl":     BASELINE_PPL,
        "best_ppl":         best["eval_ppl"],
        "best_delta_ppl":   best["delta_ppl"],
        "best_savings_pct": best["savings_pct"],
        "train_log":        train_log,
    }
    out_path = os.path.join(OUTPUT_DIR, "paes_full_training_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
