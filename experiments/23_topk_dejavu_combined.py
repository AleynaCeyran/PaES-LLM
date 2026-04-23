"""
experiments/23_topk_dejavu_combined.py
========================================
PaES-TopK + Deja Vu combined pipeline on Mistral-7B.

Tests:
1. Baseline
2. PaES-TopK K=0.50
3. PaES-TopK K=0.30
4. PaES-TopK K=0.50 + Deja Vu
5. PaES-TopK K=0.30 + Deja Vu
"""
import json, math, os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH    = "/workspace/Mistral-7B"
GATED_LAYERS  = list(range(16, 32))
DEJAVU_THRESH = 0.40
N_SAMPLES     = 200
MAX_LENGTH    = 128
TABLE_DIR     = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

def topk_gate(scores, k_frac):
    S = scores.shape[0]
    k = max(1, int(S * k_frac))
    _, idx = torch.topk(scores, k, dim=0, largest=True)
    mask = torch.zeros_like(scores)
    mask.scatter_(0, idx, 1.0)
    return mask + scores - scores.detach()

def attach_topk_hooks(model, gated_layers, k_frac):
    layer_coeffs = {}
    savings_acc  = []

    def make_pre(l):
        def hook(module, input, output):
            x      = input[0]
            am     = torch.mean(torch.abs(x), dim=-1)
            sv     = torch.std(x, dim=-1)
            mu     = torch.sigmoid(am)
            lam    = torch.sigmoid(sv / (am + 1e-6))
            scores = (mu - lam).reshape(-1)
            c      = topk_gate(scores, k_frac).reshape(mu.shape)
            layer_coeffs[l] = c
            savings_acc.append(1.0 - c.mean().item())
        return hook

    def make_out(l):
        def hook(module, input, output):
            if l in layer_coeffs:
                c = layer_coeffs[l].to(output.device).to(output.dtype)
                return output * c.unsqueeze(-1)
            return output
        return hook

    hooks = []
    for l in gated_layers:
        hooks.append(model.model.layers[l].input_layernorm
                     .register_forward_hook(make_pre(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj
                     .register_forward_hook(make_out(l)))
        hooks.append(model.model.layers[l].mlp.down_proj
                     .register_forward_hook(make_out(l)))
    return hooks, savings_acc

def attach_dejavu_hooks(model, threshold):
    savings_acc = []
    def make_hook():
        def hook(module, input, output):
            abs_vals = output.abs()
            k = int(abs_vals.shape[-1] * threshold)
            if k == 0: return output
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
    for h in hooks: h.remove()

def eval_ppl(model, tokenizer, texts, max_length):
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

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    print(f"Texts: {len(texts)}\n")

    results = {"model": "Mistral-7B-Instruct-v0.3", "conditions": []}

    # Baseline
    print("(1) Baseline")
    baseline_ppl = eval_ppl(model, tokenizer, texts, MAX_LENGTH)
    print(f"  PPL={baseline_ppl:.4f}\n")
    results["baseline_ppl"] = round(baseline_ppl, 4)

    for k_frac, label in [(0.50, "K=0.50"), (0.30, "K=0.30")]:
        # TopK only
        print(f"({label}) PaES-TopK {label}")
        hooks, sav_acc = attach_topk_hooks(model, GATED_LAYERS, k_frac)
        ppl  = eval_ppl(model, tokenizer, texts, MAX_LENGTH)
        sav  = sum(sav_acc)/len(sav_acc) if sav_acc else 0.
        remove_hooks(hooks)
        dppl = ppl - baseline_ppl
        print(f"  PPL={ppl:.4f}  delta_PPL={dppl:+.4f}  savings={sav*100:.1f}%")
        results["conditions"].append({
            "name": f"PaES-TopK {label}",
            "ppl": round(ppl,4), "delta_ppl": round(dppl,4),
            "savings_pct": round(sav*100,2)
        })

        # TopK + Deja Vu
        print(f"({label}+DV) PaES-TopK {label} + Deja Vu")
        hooks_tk, sav_tk = attach_topk_hooks(model, GATED_LAYERS, k_frac)
        hooks_dv, _      = attach_dejavu_hooks(model, DEJAVU_THRESH)
        ppl  = eval_ppl(model, tokenizer, texts, MAX_LENGTH)
        sav  = sum(sav_tk)/len(sav_tk) if sav_tk else 0.
        remove_hooks(hooks_tk)
        remove_hooks(hooks_dv)
        combined_sav = 1.0 - (1.0 - sav) * (1.0 - DEJAVU_THRESH)
        dppl = ppl - baseline_ppl
        print(f"  PPL={ppl:.4f}  delta_PPL={dppl:+.4f}  combined_savings={combined_sav*100:.1f}%\n")
        results["conditions"].append({
            "name": f"PaES-TopK {label} + Deja Vu",
            "ppl": round(ppl,4), "delta_ppl": round(dppl,4),
            "savings_pct": round(combined_sav*100,2)
        })

    print(f"\n{'Condition':30s} {'PPL':>8} {'dPPL':>8} {'Savings':>9}")
    print(f"  {'Baseline':30s} {baseline_ppl:>8.2f} {'—':>8} {'0%':>9}")
    for c in results["conditions"]:
        print(f"  {c['name']:30s} {c['ppl']:>8.2f} "
              f"{c['delta_ppl']:>+8.2f} {c['savings_pct']:>8.1f}%")

    out_path = os.path.join(TABLE_DIR, "topk_dejavu_combined_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")

if __name__ == "__main__":
    main()
