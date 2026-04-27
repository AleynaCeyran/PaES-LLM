"""
experiments/27_paes_dejavu_sparsity.py
========================================
PaES-Full (soft gating, natural sparsity) vs Deja Vu at matched
sparsity levels {40%, 50%, 60%}.

PaES-Full runs with its trained projector — no sparsity forcing.
Deja Vu is swept across thresholds to find the closest savings match.

Output: results/tables/paes_dejavu_sparsity.json
"""
import json, math, os, torch, torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH   = "/workspace/Mistral-7B"
PROJ_PATH    = "results/checkpoints/paes_full_projectors_v4.pt"
GATED_LAYERS = list(range(16, 32))
N_SAMPLES    = 200
MAX_LENGTH   = 128
DV_THRESHOLDS = [0.40, 0.50, 0.60]
TABLE_DIR    = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

class SoftProjector(nn.Module):
    def __init__(self, D, beta_init=5.0):
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))

    def forward(self, x):
        out     = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta    = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))

def compute_ppl(model, tokenizer, texts, max_length):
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

def attach_paes_full_hooks(model, projectors, gated_layers):
    """PaES-Full: learned soft gating, natural sparsity."""
    proj_idx = {l: i for i, l in enumerate(gated_layers)}
    sav_acc  = []

    def make_hook(l):
        def hook(module, input, output):
            out_t = output if not isinstance(output, tuple) else output[0]
            pidx  = proj_idx[l]
            dev   = next(projectors[pidx].parameters()).device
            c     = projectors[pidx](out_t.float().to(dev))
            sav_acc.append(1.0 - c.mean().item())
            gated = out_t * c.to(out_t.device).to(out_t.dtype).unsqueeze(-1)
            return (gated,) + output[1:] if isinstance(output, tuple) else gated
        return hook

    hooks = []
    for l in gated_layers:
        hooks.append(model.model.layers[l].self_attn.o_proj
                     .register_forward_hook(make_hook(l)))
        hooks.append(model.model.layers[l].mlp.down_proj
                     .register_forward_hook(make_hook(l)))
    return hooks, sav_acc

def attach_dejavu_hooks(model, threshold):
    """Deja Vu: FFN activation sparsity at given threshold."""
    sav_acc = []
    def make_hook():
        def hook(module, input, output):
            abs_v = output.abs()
            k = int(abs_v.shape[-1] * threshold)
            if k == 0: return output
            kth = torch.kthvalue(
                abs_v.reshape(-1, abs_v.shape[-1]), k, dim=-1
            ).values.mean()
            mask = (abs_v > kth).to(output.dtype)
            sav_acc.append(threshold)
            return output * mask
        return hook
    hooks = [layer.mlp.act_fn.register_forward_hook(make_hook())
             for layer in model.model.layers]
    return hooks, sav_acc

def main():
    print(f"Model: {MODEL_PATH}\n")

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

    embed_dim  = model.config.hidden_size
    projectors = nn.ModuleList([
        SoftProjector(embed_dim).cuda()
        for _ in range(len(GATED_LAYERS))
    ])
    projectors.load_state_dict(
        torch.load(PROJ_PATH, map_location="cuda"))
    projectors.eval()

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts: {len(texts)}\n")

    baseline_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    print(f"Baseline PPL: {baseline_ppl:.4f}\n")

    results = {
        "model": "Mistral-7B-Instruct-v0.3",
        "baseline_ppl": round(baseline_ppl, 4),
        "paes_full": None,
        "deja_vu": []
    }

    print(f"{'Method':25s} {'PPL':>8} {'dPPL':>8} {'Savings':>9}")
    print("-" * 55)

    # PaES-Full — soft gating, natural sparsity
    hooks, sav = attach_paes_full_hooks(model, projectors, GATED_LAYERS)
    ppl_paes   = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    actual_sav = sum(sav)/len(sav) if sav else 0.
    for h in hooks: h.remove()
    dppl_paes  = ppl_paes - baseline_ppl
    print(f"  {'PaES-Full (soft gating)':25s} "
          f"{ppl_paes:>8.2f} {dppl_paes:>+8.2f} "
          f"{actual_sav*100:>8.1f}%")
    results["paes_full"] = {
        "ppl": round(ppl_paes, 4),
        "delta_ppl": round(dppl_paes, 4),
        "savings_pct": round(actual_sav * 100, 2)
    }

    print()

    # Deja Vu — swept across thresholds
    for thresh in DV_THRESHOLDS:
        hooks, _ = attach_dejavu_hooks(model, thresh)
        ppl_dv   = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
        for h in hooks: h.remove()
        dppl_dv  = ppl_dv - baseline_ppl
        label    = f"Deja Vu (thresh={thresh:.2f})"
        print(f"  {label:25s} "
              f"{ppl_dv:>8.2f} {dppl_dv:>+8.2f} "
              f"{thresh*100:>8.1f}%")
        results["deja_vu"].append({
            "threshold": thresh,
            "savings_pct": thresh * 100,
            "ppl": round(ppl_dv, 4),
            "delta_ppl": round(dppl_dv, 4)
        })

    out = os.path.join(TABLE_DIR, "paes_dejavu_sparsity.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"\nResults written to {out}")

if __name__ == "__main__":
    main()
