"""
experiments/13_ablation_study.py
Comprehensive ablation study for PaES-LLM (Phase 3).
"""
import json, math, os
from typing import Dict, List, Tuple
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/workspace/Mistral-7B"
N_SAMPLES  = 200
MAX_LENGTH = 128
N_LAYERS   = 32
TABLE_DIR  = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

def compute_ppl(model, tokenizer, texts, max_length):
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item() * ids.shape[1]
            total_tok  += ids.shape[1]
    return math.exp(total_loss / total_tok)

def heuristic_hooks(model, gated_layers, tau_mu, tau_lam, c_both=0.15, c_none=0.25):
    layer_coeffs = {}
    def make_pre(l):
        def hook(module, input, output):
            x = input[0]
            am  = torch.mean(torch.abs(x), dim=-1)
            sv  = torch.std(x, dim=-1)
            mu  = torch.sigmoid(am)
            lam = torch.sigmoid(sv / (am + 1e-6))
            isf = (mu < tau_mu) & (lam >= tau_lam)
            isb = (mu >= tau_mu) & (lam >= tau_lam)
            isn = (mu < tau_mu) & (lam < tau_lam)
            c   = torch.ones_like(mu, dtype=x.dtype)
            c[isf]=0.00; c[isb]=c_both; c[isn]=c_none
            layer_coeffs[l] = c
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
        hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(make_pre(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out(l)))
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_out(l)))
    return hooks, layer_coeffs

def mean_sav(layer_coeffs, gated):
    vals = [1.0-layer_coeffs[l].mean().item() for l in gated if l in layer_coeffs]
    return sum(vals)/len(vals) if vals else 0.0

def remove_hooks(hooks):
    for h in hooks: h.remove()

def main():
    print(f"Model : {MODEL_PATH}\n")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float16, device_map="auto", attn_implementation="eager")
    model.eval()

    ds    = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
    texts = [t for t in ds["text"] if len(t.strip())>50][:N_SAMPLES]
    baseline_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    print(f"Baseline PPL: {baseline_ppl:.4f}\n")
    results = {"baseline_ppl": baseline_ppl}

    # (A) Threshold ablation
    print("(A) Threshold ablation")
    tau_mu_grid  = [0.480, 0.490, 0.500, 0.505, 0.510, 0.520]
    tau_lam_grid = [0.760, 0.770, 0.779, 0.790, 0.800, 0.810]
    gated = list(range(16,32))
    threshold_results = []
    for tau_mu in tau_mu_grid:
        for tau_lam in tau_lam_grid:
            hooks, lc = heuristic_hooks(model, gated, tau_mu, tau_lam)
            ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
            sav = mean_sav(lc, gated)
            remove_hooks(hooks)
            dppl = ppl - baseline_ppl
            threshold_results.append({"tau_mu":tau_mu,"tau_lam":tau_lam,
                "ppl":round(ppl,4),"delta_ppl":round(dppl,4),"savings_pct":round(sav*100,2)})
            print(f"  tau_mu={tau_mu:.3f} tau_lam={tau_lam:.3f} PPL={ppl:.2f} dPPL={dppl:+.2f} sav={sav*100:.1f}%")
    results["threshold_ablation"] = threshold_results

    # (B) Layer selection ablation
    print("\n(B) Layer selection ablation")
    layer_configs = {
        "last_8":   list(range(24,32)), "last_16":  list(range(16,32)),
        "last_24":  list(range(8,32)),  "first_8":  list(range(0,8)),
        "first_16": list(range(0,16)),  "every_2nd":list(range(0,32,2)),
        "every_4th":list(range(0,32,4)),"all_32":   list(range(0,32)),
    }
    layer_results = []
    for name, gated in layer_configs.items():
        hooks, lc = heuristic_hooks(model, gated, 0.5005, 0.7789)
        ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
        sav = mean_sav(lc, gated)
        remove_hooks(hooks)
        dppl = ppl - baseline_ppl
        layer_results.append({"config":name,"n_layers":len(gated),
            "ppl":round(ppl,4),"delta_ppl":round(dppl,4),"savings_pct":round(sav*100,2)})
        print(f"  {name:15s} n={len(gated):2d} PPL={ppl:.2f} dPPL={dppl:+.2f} sav={sav*100:.1f}%")
    results["layer_selection_ablation"] = layer_results

    # (C) Coefficient ablation
    print("\n(C) Coefficient ablation")
    c_both_grid = [0.00,0.05,0.10,0.15,0.20,0.25,0.30]
    c_none_grid = [0.10,0.15,0.20,0.25,0.30,0.35,0.40]
    gated = list(range(16,32))
    coeff_results = []
    for c_b in c_both_grid:
        for c_n in c_none_grid:
            if c_n < c_b: continue
            hooks, lc = heuristic_hooks(model, gated, 0.5005, 0.7789, c_both=c_b, c_none=c_n)
            ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
            sav = mean_sav(lc, gated)
            remove_hooks(hooks)
            dppl = ppl - baseline_ppl
            is_default = abs(c_b-0.15)<1e-3 and abs(c_n-0.25)<1e-3
            coeff_results.append({"c_both":c_b,"c_none":c_n,"ppl":round(ppl,4),
                "delta_ppl":round(dppl,4),"savings_pct":round(sav*100,2),"is_default":is_default})
            tag=" <- default" if is_default else ""
            print(f"  c_B={c_b:.2f} c_N={c_n:.2f} PPL={ppl:.2f} dPPL={dppl:+.2f} sav={sav*100:.1f}%{tag}")
    results["coefficient_ablation"] = coeff_results

    best_thresh = min(threshold_results, key=lambda x: abs(x["delta_ppl"]))
    best_layer  = min(layer_results,    key=lambda x: abs(x["delta_ppl"]))
    best_coeff  = min(coeff_results,    key=lambda x: abs(x["delta_ppl"]))
    print(f"\nBest threshold : tau_mu={best_thresh['tau_mu']} tau_lam={best_thresh['tau_lam']} dPPL={best_thresh['delta_ppl']:+.4f} sav={best_thresh['savings_pct']:.1f}%")
    print(f"Best layer cfg : {best_layer['config']} dPPL={best_layer['delta_ppl']:+.4f} sav={best_layer['savings_pct']:.1f}%")
    print(f"Best coeff     : c_B={best_coeff['c_both']} c_N={best_coeff['c_none']} dPPL={best_coeff['delta_ppl']:+.4f} sav={best_coeff['savings_pct']:.1f}%")

    results["summary"] = {"best_threshold":best_thresh,"best_layer_config":best_layer,"best_coefficient":best_coeff}
    out_path = os.path.join(TABLE_DIR,"ablation_study_results.json")
    with open(out_path,"w") as f: json.dump(results,f,indent=2)
    print(f"\nResults written to {out_path}")

if __name__=="__main__":
    main()
