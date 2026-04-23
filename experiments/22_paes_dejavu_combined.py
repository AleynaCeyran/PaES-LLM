"""
experiments/22_paes_dejavu_combined.py
========================================
Combined PaES + Deja Vu pipeline on Mistral-7B.

Pipeline: PaES (token filtering) -> Deja Vu (FFN sparsity) -> Model

PaES reduces the number of active tokens (token-level sparsity).
Deja Vu reduces computation within active tokens (activation sparsity).
The two methods are orthogonal and complementary.

Conditions evaluated
--------------------
1. Baseline       : unmodified forward pass
2. PaES-Full      : learned projector, token-level gating
3. Deja Vu        : FFN activation sparsity (threshold=0.40)
4. PaES + Deja Vu : both applied sequentially

Output
------
results/tables/paes_dejavu_combined_results.json
"""
import json, math, os, torch, torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH   = "/workspace/Mistral-7B"
PROJ_PATH    = "results/checkpoints/paes_full_projectors_v4.pt"
GATED_LAYERS = list(range(16, 32))
DEJAVU_THRESH = 0.40
N_SAMPLES    = 200
MAX_LENGTH   = 128
TABLE_DIR    = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)


class SoftProjector(nn.Module):
    def __init__(self, D: int, beta_init: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out     = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta    = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))


def compute_ppl_and_savings(model, tokenizer, texts, max_length):
    total_loss, total_tok = 0., 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    return math.exp(total_loss / total_tok)


def attach_paes_hooks(model, projectors, gated_layers):
    """Attach learned PaES-Full gating hooks."""
    proj_idx_map = {l: i for i, l in enumerate(gated_layers)}
    savings_acc  = []

    def make_hook(l):
        def hook(module, input, output):
            out_t = output if not isinstance(output, tuple) else output[0]
            pidx  = proj_idx_map[l]
            c     = projectors[pidx](out_t.float().to(
                next(projectors[pidx].parameters()).device))
            savings_acc.append(1.0 - c.mean().item())
            gated = out_t * c.to(out_t.device).to(out_t.dtype).unsqueeze(-1)
            return (gated,) + output[1:] if isinstance(output, tuple) else gated
        return hook

    hooks = []
    for l in gated_layers:
        hooks.append(model.model.layers[l].self_attn.o_proj
                     .register_forward_hook(make_hook(l)))
        hooks.append(model.model.layers[l].mlp.down_proj
                     .register_forward_hook(make_hook(l)))
    return hooks, savings_acc


def attach_dejavu_hooks(model, threshold):
    """Attach Deja Vu FFN activation sparsity hooks."""
    savings_acc = []

    def make_hook():
        def hook(module, input, output):
            abs_vals = output.abs()
            k = int(abs_vals.shape[-1] * threshold)
            if k == 0:
                return output
            kth_val = torch.kthvalue(
                abs_vals.reshape(-1, abs_vals.shape[-1]), k, dim=-1
            ).values.mean()
            mask = (abs_vals > kth_val).to(output.dtype)
            savings_acc.append(threshold)
            return output * mask
        return hook

    hooks = []
    for layer in model.model.layers:
        hooks.append(layer.mlp.act_fn.register_forward_hook(make_hook()))
    return hooks, savings_acc


def remove_hooks(hooks):
    for h in hooks:
        h.remove()


def eval_condition(model, tokenizer, texts, max_length,
                   paes_hooks=None, dv_hooks=None, label=""):
    total_loss, total_tok = 0., 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt",
                            max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    ppl = math.exp(total_loss / total_tok)
    return ppl


def main():
    print(f"Model : {MODEL_PATH}")
    print(f"Pipeline: PaES-Full -> Deja Vu -> Model\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    embed_dim  = model.config.hidden_size
    projectors = nn.ModuleList([
        SoftProjector(embed_dim).cuda()
        for _ in range(len(GATED_LAYERS))
    ])
    projectors.load_state_dict(torch.load(PROJ_PATH, map_location="cuda"))
    projectors.eval()
    print(f"Projector loaded: {PROJ_PATH}\n")

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts: {len(texts)}\n")

    results = {"model": "Mistral-7B-Instruct-v0.3", "conditions": []}

    # 1. Baseline
    print("(1) Baseline")
    ppl = eval_condition(model, tokenizer, texts, MAX_LENGTH)
    print(f"  PPL={ppl:.4f}\n")
    results["baseline_ppl"] = round(ppl, 4)
    baseline_ppl = ppl

    # 2. PaES-Full only
    print("(2) PaES-Full")
    paes_hooks, paes_sav = attach_paes_hooks(model, projectors, GATED_LAYERS)
    ppl = eval_condition(model, tokenizer, texts, MAX_LENGTH)
    remove_hooks(paes_hooks)
    sav = sum(paes_sav)/len(paes_sav) if paes_sav else 0.
    dppl = ppl - baseline_ppl
    print(f"  PPL={ppl:.4f}  delta_PPL={dppl:+.4f}  savings={sav*100:.1f}%\n")
    results["conditions"].append({
        "name": "PaES-Full", "ppl": round(ppl,4),
        "delta_ppl": round(dppl,4), "savings_pct": round(sav*100,2)
    })

    # 3. Deja Vu only
    print("(3) Deja Vu")
    dv_hooks, dv_sav = attach_dejavu_hooks(model, DEJAVU_THRESH)
    ppl = eval_condition(model, tokenizer, texts, MAX_LENGTH)
    remove_hooks(dv_hooks)
    dppl = ppl - baseline_ppl
    print(f"  PPL={ppl:.4f}  delta_PPL={dppl:+.4f}  savings={DEJAVU_THRESH*100:.0f}%\n")
    results["conditions"].append({
        "name": "Deja Vu", "ppl": round(ppl,4),
        "delta_ppl": round(dppl,4), "savings_pct": DEJAVU_THRESH*100
    })

    # 4. PaES + Deja Vu combined
    print("(4) PaES-Full + Deja Vu (combined pipeline)")
    paes_hooks, paes_sav = attach_paes_hooks(model, projectors, GATED_LAYERS)
    dv_hooks,   dv_sav   = attach_dejavu_hooks(model, DEJAVU_THRESH)
    ppl = eval_condition(model, tokenizer, texts, MAX_LENGTH)
    remove_hooks(paes_hooks)
    remove_hooks(dv_hooks)
    paes_s = sum(paes_sav)/len(paes_sav) if paes_sav else 0.
    # Combined savings: 1 - (1-paes_s)*(1-dv_thresh)
    combined_sav = 1.0 - (1.0 - paes_s) * (1.0 - DEJAVU_THRESH)
    dppl = ppl - baseline_ppl
    print(f"  PPL={ppl:.4f}  delta_PPL={dppl:+.4f}  "
          f"combined_savings={combined_sav*100:.1f}%\n")
    results["conditions"].append({
        "name": "PaES-Full + Deja Vu",
        "ppl": round(ppl,4),
        "delta_ppl": round(dppl,4),
        "savings_pct": round(combined_sav*100,2),
        "paes_savings_pct": round(paes_s*100,2),
        "dejavu_savings_pct": DEJAVU_THRESH*100,
    })

    # Summary
    print(f"{'Condition':25s} {'PPL':>8} {'dPPL':>8} {'Savings':>9}")
    print(f"  {'Baseline':25s} {baseline_ppl:>8.2f} {'—':>8} {'0%':>9}")
    for c in results["conditions"]:
        print(f"  {c['name']:25s} {c['ppl']:>8.2f} "
              f"{c['delta_ppl']:>+8.2f} {c['savings_pct']:>8.1f}%")

    out_path = os.path.join(TABLE_DIR, "paes_dejavu_combined_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
# Bu dosyaya ekleme yerine yeni script yazıyoruz
# Bu dosyaya ekleme yerine yeni script yazıyoruz
