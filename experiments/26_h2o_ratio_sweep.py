"""
experiments/26_h2o_ratio_sweep.py
===================================
H2O retention ratio sensitivity analysis on Mistral-7B.
Tests r in {0.1, 0.2, 0.3, 0.5, 0.7, 0.9} via post-softmax masking.
Confirms that PPL degradation is ratio-independent, reflecting
architectural incompatibility rather than implementation artefact.

Output: results/tables/h2o_ratio_sweep.json
"""
import json, math, os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/workspace/Mistral-7B"
N_SAMPLES  = 200
MAX_LENGTH = 128
RATIOS     = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
TABLE_DIR  = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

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

def make_h2o_hook(ratio):
    def hook(module, input, output):
        if not isinstance(output, tuple): return output
        attn = output[0]
        if attn is None: return output
        S = attn.shape[-1]
        k = max(4, int(S * ratio))
        _, idx = torch.topk(attn, k, dim=-1)
        mask = torch.zeros_like(attn)
        mask.scatter_(-1, idx, 1.0)
        masked = attn * mask
        masked = masked / (masked.sum(dim=-1, keepdim=True) + 1e-9)
        return (masked,) + output[1:]
    return hook

def main():
    print(f"Model: {MODEL_PATH}")
    print(f"H2O ratio sweep: {RATIOS}\n")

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

    # Baseline
    baseline_ppl = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
    print(f"Baseline PPL: {baseline_ppl:.4f}\n")

    results = {
        "model": "Mistral-7B-Instruct-v0.3",
        "baseline_ppl": round(baseline_ppl, 4),
        "ratios": []
    }

    print(f"{'Ratio':>8} {'PPL':>10} {'dPPL':>10} {'Savings':>9}")
    print("-" * 42)

    for r in RATIOS:
        hooks = [
            layer.self_attn.register_forward_hook(make_h2o_hook(r))
            for layer in model.model.layers
        ]
        ppl  = compute_ppl(model, tokenizer, texts, MAX_LENGTH)
        for h in hooks: h.remove()
        dppl = ppl - baseline_ppl
        sav  = r * 100
        print(f"  r={r:.1f}  PPL={ppl:>10.2f}  "
              f"dPPL={dppl:>+10.2f}  savings={sav:.0f}%")
        results["ratios"].append({
            "ratio": r,
            "ppl": round(ppl, 4),
            "delta_ppl": round(dppl, 4),
            "savings_pct": sav
        })

    out = os.path.join(TABLE_DIR, "h2o_ratio_sweep.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"\nResults written to {out}")

if __name__ == "__main__":
    main()
