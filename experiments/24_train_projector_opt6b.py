"""
experiments/24_train_projector_opt6b.py
=========================================
Soft gating projector training for OPT-6.7B.
Same architecture as Mistral-7B training (07_train_projector.py).

Output
------
results/checkpoints/opt6b_projectors.pt
results/tables/opt6b_training_results.json
"""
import json, math, os, random
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_PATH   = "/workspace/OPT-6.7B"
GATED_LAYERS = list(range(16, 32))
N_TRAIN      = 2000
N_EVAL       = 200
MAX_LENGTH   = 128
LR           = 1e-3
N_EPOCHS     = 5
CKPT_DIR     = "results/checkpoints"
TABLE_DIR    = "results/tables"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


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


def main():
    print(f"Model : {MODEL_PATH}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float16,
        device_map="auto", attn_implementation="eager"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # OPT katman yapısını kontrol et
    layer = model.model.decoder.layers[0]
    print(f"D={model.config.hidden_size}")
    print(f"Layers: {model.config.num_hidden_layers}\n")

    embed_dim = model.config.hidden_size
    device    = next(model.parameters()).device

    projectors = nn.ModuleList([
        SoftProjector(embed_dim).to("cuda:0")
        for _ in range(len(GATED_LAYERS))
    ])
    n_params = sum(p.numel() for p in projectors.parameters())
    print(f"Projectors: {len(GATED_LAYERS)} layers  {n_params:,} parameters\n")

    ds          = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in ds["train"]["text"] if len(t.strip())>50][:N_TRAIN]
    eval_texts  = [t for t in ds["test"]["text"]  if len(t.strip())>50][:N_EVAL]

    # Baseline PPL
    total_loss, total_tok = 0., 0
    with torch.no_grad():
        for text in eval_texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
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

    proj_idx_map        = {l: i for i, l in enumerate(GATED_LAYERS)}
    savings_accumulator = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            out_t = output if not isinstance(output, tuple) else output[0]
            pidx  = proj_idx_map[layer_idx]
            c     = projectors[pidx](out_t.float().to("cuda:0"))
            savings_accumulator.append(1.0 - c.mean())
            gated = out_t * c.to(out_t.device).to(out_t.dtype).unsqueeze(-1)
            return (gated,) + output[1:] if isinstance(output, tuple) else gated
        return hook

    hooks = []
    for l in GATED_LAYERS:
        layer = model.model.decoder.layers[l]
        hooks.append(layer.self_attn.out_proj.register_forward_hook(make_hook(l)))
        hooks.append(layer.fc2.register_forward_hook(make_hook(l)))

    print(f"{'Ep':>3} {'Step':>6} {'PPL':>8} {'Savings':>8}")
    print("  " + "-"*28)

    train_log, best_ppl, best_state = [], float("inf"), None

    for epoch in range(N_EPOCHS):
        projectors.train()
        random.shuffle(train_texts)
        epoch_losses = []

        for step, text in enumerate(train_texts):
            enc = tokenizer(text, return_tensors="pt",
                            max_length=MAX_LENGTH, truncation=True)
            ids = enc["input_ids"].to(device)
            savings_accumulator.clear()
            optimizer.zero_grad()

            with torch.enable_grad():
                out      = model(ids, labels=ids)
                proj_reg = sum((p*0).sum() for p in projectors.parameters())
                (out.loss + proj_reg).backward()

            torch.nn.utils.clip_grad_norm_(projectors.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(out.loss.item())

            if (step+1) % 200 == 0:
                avg = sum(epoch_losses[-200:])/min(200,len(epoch_losses))
                sav = (sum(s.item() for s in savings_accumulator)
                       /len(savings_accumulator)) if savings_accumulator else 0.
                print(f"  {epoch+1:>3} {step+1:>6}"
                      f" {math.exp(avg):>8.2f} {sav*100:>7.1f}%")

        # Eval
        projectors.eval()
        eval_loss, eval_tok = 0., 0
        epoch_savings = []
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, return_tensors="pt",
                                max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to(device)
                savings_accumulator.clear()
                out2 = model(ids, labels=ids)
                eval_loss += out2.loss.item()*ids.shape[1]
                eval_tok  += ids.shape[1]
                if savings_accumulator:
                    epoch_savings.append(
                        sum(s.item() for s in savings_accumulator)
                        /len(savings_accumulator))

        eval_ppl = math.exp(eval_loss/eval_tok)
        eval_sav = sum(epoch_savings)/len(epoch_savings) if epoch_savings else 0.
        dppl     = eval_ppl - baseline_ppl
        print(f"\n  Epoch {epoch+1}  PPL={eval_ppl:.4f}  "
              f"delta_PPL={dppl:+.4f}  savings={eval_sav*100:.1f}%\n")

        train_log.append({"epoch":epoch+1,"eval_ppl":round(eval_ppl,4),
                          "delta_ppl":round(dppl,4),"savings_pct":round(eval_sav*100,2)})

        if eval_ppl < best_ppl:
            best_ppl   = eval_ppl
            best_state = {k:v.clone() for k,v in projectors.state_dict().items()}
            torch.save(best_state, os.path.join(CKPT_DIR,"opt6b_projectors.pt"))
            print(f"  Checkpoint saved (PPL={best_ppl:.4f})\n")

    for h in hooks: h.remove()
    if best_state: projectors.load_state_dict(best_state)

    best = min(train_log, key=lambda x: x["eval_ppl"])
    print(f"Baseline PPL : {baseline_ppl:.4f}")
    print(f"Best PPL     : {best['eval_ppl']:.4f}")
    print(f"delta_PPL    : {best['delta_ppl']:+.4f}")
    print(f"Savings      : {best['savings_pct']:.1f}%")

    results = {"model":"OPT-6.7B","baseline_ppl":baseline_ppl,
               "best_ppl":best["eval_ppl"],"best_delta_ppl":best["delta_ppl"],
               "best_savings_pct":best["savings_pct"],"train_log":train_log}
    out_path = os.path.join(TABLE_DIR,"opt6b_training_results.json")
    with open(out_path,"w") as f: json.dump(results,f,indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
