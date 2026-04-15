import torch, json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
GATED_LAYERS = list(range(16, 32))  # Son 16 katman
N_MMLU       = 1000
N_HELLASWAG  = 1000
N_ARC        = 500
MAX_LENGTH   = 256
OUTPUT_DIR   = "results/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — Benchmark Evaluation (Baseline vs PaES-Lite)")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)
model.eval()
print(f"  ✓ Model yüklendi")

# ── PaES Hook ────────────────────────────────────────────────────────────
layer_coeffs = [None] * 32

def make_pre_hook(l):
    def hook(module, input, output):
        x = input[0]
        abs_mean = torch.mean(torch.abs(x), dim=-1)
        std_val  = torch.std(x, dim=-1)
        mu  = torch.sigmoid(abs_mean)
        lam = torch.sigmoid(std_val / (abs_mean + 1e-6))
        is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
        is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
        is_none  = (mu < TAU_MU) & (lam < TAU_LAM)
        coeff = torch.ones_like(mu, dtype=x.dtype)
        coeff[is_false] = 0.00
        coeff[is_both]  = 0.15
        coeff[is_none]  = 0.25
        layer_coeffs[l] = coeff
    return hook

def make_out_hook(l):
    def hook(module, input, output):
        coeff = layer_coeffs[l]
        if coeff is None: return output
        return output * coeff.unsqueeze(-1)
    return hook

def attach_hooks():
    hooks = []
    for l in GATED_LAYERS:
        layer = model.model.layers[l]
        hooks.append(layer.input_layernorm.register_forward_hook(make_pre_hook(l)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_out_hook(l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_out_hook(l)))
    return hooks

def remove_hooks(hooks):
    for h in hooks: h.remove()

# ── Accuracy fonksiyonu ───────────────────────────────────────────────────
def eval_accuracy(items, get_prompt_label, n_choices=4):
    correct, total = 0, 0
    with torch.no_grad():
        for item in items:
            prompts, label = get_prompt_label(item)
            scores = []
            for prompt in prompts:
                enc = tokenizer(prompt, return_tensors="pt",
                                max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to("cuda")
                out = model(ids, labels=ids)
                scores.append(-out.loss.item())
            if scores.index(max(scores)) == label:
                correct += 1
            total += 1
    return correct / total * 100

# ── MMLU ─────────────────────────────────────────────────────────────────
print(f"\n[1] MMLU ({N_MMLU} soru)")
ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
items   = list(ds_mmlu)[:N_MMLU]
choices = ["A","B","C","D"]

def mmlu_fn(item):
    q = item["question"]
    prompts = [f"Question: {q}\nAnswer: {choices[i]}) {item['choices'][i]}"
               for i in range(4)]
    return prompts, item["answer"]

print("  Baseline...")
baseline_mmlu = eval_accuracy(items, mmlu_fn)
print(f"  Baseline MMLU: {baseline_mmlu:.2f}%")

hooks = attach_hooks()
print("  PaES-Lite...")
paes_mmlu = eval_accuracy(items, mmlu_fn)
remove_hooks(hooks)
print(f"  PaES-Lite MMLU: {paes_mmlu:.2f}%")
print(f"  ΔMMLU: {paes_mmlu-baseline_mmlu:+.2f}%")

# ── HellaSwag ─────────────────────────────────────────────────────────────
print(f"\n[2] HellaSwag ({N_HELLASWAG} örnek)")
ds_hella = load_dataset("Rowan/hellaswag", split="validation")
items_h  = list(ds_hella)[:N_HELLASWAG]

def hella_fn(item):
    ctx = item["ctx"]
    prompts = [ctx + " " + e for e in item["endings"]]
    return prompts, int(item["label"])

print("  Baseline...")
baseline_hella = eval_accuracy(items_h, hella_fn)
print(f"  Baseline HellaSwag: {baseline_hella:.2f}%")

hooks = attach_hooks()
print("  PaES-Lite...")
paes_hella = eval_accuracy(items_h, hella_fn)
remove_hooks(hooks)
print(f"  PaES-Lite HellaSwag: {paes_hella:.2f}%")
print(f"  ΔHellaSwag: {paes_hella-baseline_hella:+.2f}%")

# ── ARC-Challenge ─────────────────────────────────────────────────────────
print(f"\n[3] ARC-Challenge ({N_ARC} soru)")
ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
items_a = list(ds_arc)[:N_ARC]

def arc_fn(item):
    q = item["question"]
    choices_list = item["choices"]["text"]
    labels_list  = item["choices"]["label"]
    try:
        label_idx = labels_list.index(item["answerKey"])
    except:
        label_idx = 0
    prompts = [f"Question: {q}\nAnswer: {c}" for c in choices_list]
    return prompts, label_idx

print("  Baseline...")
baseline_arc = eval_accuracy(items_a, arc_fn)
print(f"  Baseline ARC: {baseline_arc:.2f}%")

hooks = attach_hooks()
print("  PaES-Lite...")
paes_arc = eval_accuracy(items_a, arc_fn)
remove_hooks(hooks)
print(f"  PaES-Lite ARC: {paes_arc:.2f}%")
print(f"  ΔARC: {paes_arc-baseline_arc:+.2f}%")

# ── Özet ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("BENCHMARK ÖZET")
print(f"{'='*70}")
print(f"  {'Benchmark':15s} {'Baseline':>10} {'PaES-Lite':>10} {'Delta':>8}")
print(f"  {'-'*50}")
print(f"  {'MMLU':15s} {baseline_mmlu:>10.2f}% {paes_mmlu:>10.2f}% {paes_mmlu-baseline_mmlu:>+8.2f}%")
print(f"  {'HellaSwag':15s} {baseline_hella:>10.2f}% {paes_hella:>10.2f}% {paes_hella-baseline_hella:>+8.2f}%")
print(f"  {'ARC-Challenge':15s} {baseline_arc:>10.2f}% {paes_arc:>10.2f}% {paes_arc-baseline_arc:>+8.2f}%")

results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "paes_config": "PaES-Lite, son 16 katman, tau_mu=0.5005, tau_lam=0.7789",
    "mmlu": {"baseline": round(baseline_mmlu,2), "paes_lite": round(paes_mmlu,2),
             "delta": round(paes_mmlu-baseline_mmlu,2)},
    "hellaswag": {"baseline": round(baseline_hella,2), "paes_lite": round(paes_hella,2),
                  "delta": round(paes_hella-baseline_hella,2)},
    "arc_challenge": {"baseline": round(baseline_arc,2), "paes_lite": round(paes_arc,2),
                      "delta": round(paes_arc-baseline_arc,2)},
}
with open(f"{OUTPUT_DIR}/benchmark_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuçlar kaydedildi.")
print("="*70)
