"""
experiments/14_robustness_domain.py
Cross-domain and robustness analysis for PaES-LLM (Phase 3).
"""
import json, math, os, random
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/workspace/Mistral-7B"
N_SAMPLES  = 100
MAX_LENGTH = 128
GATED      = list(range(16, 32))
TAU_MU     = 0.5005
TAU_LAM    = 0.7789
TABLE_DIR  = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

def attach_hooks(model, gated, tau_mu, tau_lam):
    layer_coeffs = {}
    def make_pre(l):
        def hook(module, input, output):
            x = input[0]
            am  = torch.mean(torch.abs(x), dim=-1)
            sv  = torch.std(x, dim=-1)
            mu  = torch.sigmoid(am)
            lam = torch.sigmoid(sv/(am+1e-6))
            isf = (mu<tau_mu)&(lam>=tau_lam)
            isb = (mu>=tau_mu)&(lam>=tau_lam)
            isn = (mu<tau_mu)&(lam<tau_lam)
            c   = torch.ones_like(mu, dtype=x.dtype)
            c[isf]=0.00; c[isb]=0.15; c[isn]=0.25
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
    for l in gated:
        hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(make_pre(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out(l)))
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_out(l)))
    return hooks, layer_coeffs

def remove_hooks(hooks):
    for h in hooks: h.remove()

def eval_domain(model, tokenizer, texts, max_length, gated, tau_mu, tau_lam):
    total_loss, total_tok = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            if ids.shape[1] < 4: continue
            out = model(ids, labels=ids)
            total_loss += out.loss.item()*ids.shape[1]
            total_tok  += ids.shape[1]
    baseline_ppl = math.exp(total_loss/total_tok) if total_tok else float("inf")

    hooks, layer_coeffs = attach_hooks(model, gated, tau_mu, tau_lam)
    total_loss, total_tok = 0.0, 0
    all_savings = []
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True)
            ids = enc["input_ids"].to(model.device)
            if ids.shape[1] < 4: continue
            layer_coeffs.clear()
            out = model(ids, labels=ids)
            total_loss += out.loss.item()*ids.shape[1]
            total_tok  += ids.shape[1]
            sav = [1.0-layer_coeffs[l].mean().item() for l in gated if l in layer_coeffs]
            if sav: all_savings.append(sum(sav)/len(sav))
    remove_hooks(hooks)
    paes_ppl = math.exp(total_loss/total_tok) if total_tok else float("inf")
    mean_sav = sum(all_savings)/len(all_savings) if all_savings else 0.0
    return baseline_ppl, paes_ppl, mean_sav

def main():
    print(f"Model : {MODEL_PATH}\n")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float16, device_map="auto", attn_implementation="eager")
    model.eval()
    results = {}

    # (A) Cross-domain
    print("(A) Cross-domain gating analysis\n")
    domains = {}

    ds = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
    domains["wikitext2"] = [t for t in ds["text"] if len(t.strip())>50][:N_SAMPLES]

    try:
        ds_gsm = load_dataset("openai/gsm8k","main",split="test")
        domains["gsm8k"] = [f"Question: {d['question']}\nAnswer: {d['answer']}"
                            for d in list(ds_gsm)[:N_SAMPLES]]
    except Exception as e:
        print(f"  GSM8K unavailable ({e}), using math fallback")
        domains["gsm8k"] = [
            "If a train travels 60 miles per hour for 2 hours, how far does it travel? 120 miles.",
            "A rectangle has length 8 and width 5. What is its area? 40 square units.",
            "Solve for x: 2x + 6 = 14. x = 4.",
            "What is 15% of 200? 30.",
            "A store sells apples for $0.50 each. How much do 12 apples cost? $6.00.",
        ] * 20

    domains["python_code"] = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "class LinkedList:\n    def __init__(self):\n        self.head = None\n    def append(self, val):\n        node = Node(val)\n        if not self.head:\n            self.head = node",
        "import torch\nimport torch.nn as nn\n\nclass Transformer(nn.Module):\n    def __init__(self, d_model, nhead):\n        super().__init__()\n        self.attn = nn.MultiheadAttention(d_model, nhead)",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n    left = [x for x in arr if x < pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + [pivot] + quicksort(right)",
        "def binary_search(arr, target):\n    left, right = 0, len(arr)-1\n    while left <= right:\n        mid = (left+right)//2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid+1\n        else:\n            right = mid-1\n    return -1",
    ] * 20

    domains["multilingual"] = [
        "Le modèle de langage utilise des mécanismes d'attention pour traiter les séquences de texte.",
        "Die künstliche Intelligenz hat in den letzten Jahren enorme Fortschritte gemacht.",
        "Doğal dil işleme, bilgisayarların insan dilini anlamasını ve üretmesini sağlar.",
        "L'apprentissage automatique transforme la façon dont nous traitons les données complexes.",
        "Maschinelles Lernen ermöglicht Computern, aus Erfahrungen zu lernen und sich zu verbessern.",
        "Makine öğrenmesi algoritmaları, büyük veri kümelerinden anlamlı örüntüler çıkarır.",
        "Les réseaux de neurones profonds sont inspirés du fonctionnement du cerveau humain.",
        "Tiefe neuronale Netzwerke können komplexe Muster in großen Datensätzen erkennen.",
        "Derin öğrenme modelleri, görüntü ve metin verilerini işlemede çok başarılıdır.",
        "La recherche en intelligence artificielle progresse rapidement dans le monde entier.",
    ] * 10

    domain_results = []
    print(f"  {'Domain':15s} {'Base PPL':>10} {'PaES PPL':>10} {'dPPL':>8} {'Savings':>9}")
    print(f"  " + "-"*56)
    for name, texts in domains.items():
        base_ppl, paes_ppl, sav = eval_domain(model, tokenizer, texts, MAX_LENGTH, GATED, TAU_MU, TAU_LAM)
        dppl = paes_ppl - base_ppl
        print(f"  {name:15s} {base_ppl:>10.2f} {paes_ppl:>10.2f} {dppl:>+8.2f} {sav*100:>8.1f}%")
        domain_results.append({"domain":name,"baseline_ppl":round(base_ppl,4),
            "paes_ppl":round(paes_ppl,4),"delta_ppl":round(dppl,4),"savings_pct":round(sav*100,2)})
    results["cross_domain"] = domain_results

    # (B) Input length sensitivity
    print("\n(B) Input length sensitivity")
    ds2 = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
    long_texts = [t for t in ds2["text"] if len(t.split())>200][:50]
    length_results = []
    print(f"  {'Max length':>12} {'Base PPL':>10} {'PaES PPL':>10} {'dPPL':>8} {'Savings':>9}")
    print(f"  " + "-"*54)
    for max_len in [32, 64, 128, 256]:
        base_ppl, paes_ppl, sav = eval_domain(model, tokenizer, long_texts, max_len, GATED, TAU_MU, TAU_LAM)
        dppl = paes_ppl - base_ppl
        print(f"  {max_len:>12}  {base_ppl:>10.2f} {paes_ppl:>10.2f} {dppl:>+8.2f} {sav*100:>8.1f}%")
        length_results.append({"max_length":max_len,"baseline_ppl":round(base_ppl,4),
            "paes_ppl":round(paes_ppl,4),"delta_ppl":round(dppl,4),"savings_pct":round(sav*100,2)})
    results["length_sensitivity"] = length_results

    # (C) Gating consistency
    print("\n(C) Gating consistency (3 repeated passes)")
    test_text = long_texts[0] if long_texts else "The transformer model processes tokens sequentially."
    enc = tokenizer(test_text, return_tensors="pt", max_length=128, truncation=True)
    ids = enc["input_ids"].to(model.device)
    coeff_runs = []
    with torch.no_grad():
        for run in range(3):
            hooks, layer_coeffs = attach_hooks(model, GATED, TAU_MU, TAU_LAM)
            model(ids)
            sav = sum(1.0-layer_coeffs[l].mean().item() for l in GATED if l in layer_coeffs)/len(GATED)
            coeff_runs.append(round(sav,6))
            remove_hooks(hooks)
    is_consistent = max(coeff_runs)-min(coeff_runs) < 1e-4
    print(f"  Savings across 3 runs: {coeff_runs}")
    print(f"  Deterministic        : {is_consistent}")
    results["consistency"] = {"savings_per_run":coeff_runs,"is_deterministic":is_consistent}

    out_path = os.path.join(TABLE_DIR,"robustness_domain_results.json")
    with open(out_path,"w") as f: json.dump(results,f,indent=2)
    print(f"\nResults written to {out_path}")

if __name__=="__main__":
    main()
