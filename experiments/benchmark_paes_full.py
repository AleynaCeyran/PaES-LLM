import torch
import torch.nn as nn
import json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
TAU_MU       = 0.5005
TAU_LAM      = 0.7789
N_MMLU       = 1000
N_HELLASWAG  = 1000
N_ARC        = 500
MAX_LENGTH   = 256
OUTPUT_DIR   = "results/checkpoints"
PROJ_PATH    = f"{OUTPUT_DIR}/paes_full_projectors.pt"

print("=" * 70)
print("PaES-LLM — Benchmark Evaluation (PaES-Full Learned Projector)")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)
model.eval()
for param in model.parameters():
    param.requires_grad = False

embed_dim = model.config.hidden_size

class EpistemicProjector(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.proj = nn.Linear(D, 2)
    def forward(self, x):
        out = torch.sigmoid(self.proj(x.float()))
        return out[..., 0], out[..., 1]

projectors = nn.ModuleList([
    EpistemicProjector(embed_dim).cuda()
    for _ in range(len(GATED_LAYERS))
])
projectors.load_state_dict(torch.load(PROJ_PATH, map_location="cuda"))
projectors.eval()
print(f"  ✓ Projector ağırlıkları yüklendi: {PROJ_PATH}")

# Hook sistemi
layer_hiddens = {}
gating_coeffs = {}

def make_capture_hook(l):
    def hook(module, input, output):
        layer_hiddens[l] = input[0].detach().float()
    return hook

def make_out_hook(l):
    def hook(module, input, output):
        if l in gating_coeffs:
            c = gating_coeffs[l].to(output.dtype)
            return output * c.unsqueeze(-1)
        return output
    return hook

def attach_hooks():
    hooks = []
    for l in GATED_LAYERS:
        hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(make_capture_hook(l)))
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_hook(make_out_hook(l)))
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(make_out_hook(l)))
    return hooks

def remove_hooks(hooks):
    for h in hooks: h.remove()

def apply_projectors(ids):
    layer_hiddens.clear()
    gating_coeffs.clear()
    with torch.no_grad():
        _ = model(ids)
    for proj_idx, l in enumerate(GATED_LAYERS):
        if l not in layer_hiddens:
            continue
        x = layer_hiddens[l].cuda()
        mu, lam = projectors[proj_idx](x)
        is_false = (mu < TAU_MU) & (lam >= TAU_LAM)
        is_both  = (mu >= TAU_MU) & (lam >= TAU_LAM)
        is_none  = (mu < TAU_MU) & (lam < TAU_LAM)
        coeff = torch.ones_like(mu, dtype=torch.float16)
        coeff[is_false] = 0.00
        coeff[is_both]  = 0.15
        coeff[is_none]  = 0.25
        gating_coeffs[l] = coeff

def eval_accuracy(items, get_prompt_label, use_paes=False):
    hooks = attach_hooks() if use_paes else []
    correct, total = 0, 0
    with torch.no_grad():
        for item in items:
            prompts, label = get_prompt_label(item)
            scores = []
            for prompt in prompts:
                enc = tokenizer(prompt, return_tensors="pt",
                                max_length=MAX_LENGTH, truncation=True)
                ids = enc["input_ids"].to("cuda")
                if use_paes:
                    apply_projectors(ids)
                out = model(ids, labels=ids)
                scores.append(-out.loss.item())
            if scores.index(max(scores)) == label:
                correct += 1
            total += 1
    if hooks:
        remove_hooks(hooks)
    return correct / total * 100

choices = ["A","B","C","D"]

def mmlu_fn(item):
    q = item["question"]
    prompts = [f"Question: {q}\nAnswer: {choices[i]}) {item['choices'][i]}" for i in range(4)]
    return prompts, item["answer"]

def hella_fn(item):
    ctx = item["ctx"]
    prompts = [ctx + " " + e for e in item["endings"]]
    return prompts, int(item["label"])

def arc_fn(item):
    q = item["question"]
    cl = item["choices"]["text"]
    ll = item["choices"]["label"]
    try: lidx = ll.index(item["answerKey"])
    except: lidx = 0
    return [f"Question: {q}\nAnswer: {c}" for c in cl], lidx

# MMLU
print(f"\n[1] MMLU ({N_MMLU} soru)")
ds_mmlu = list(load_dataset("cais/mmlu","all",split="test"))[:N_MMLU]
print("  Baseline...")
b_mmlu = eval_accuracy(ds_mmlu, mmlu_fn, use_paes=False)
print(f"  Baseline:   {b_mmlu:.2f}%")
print("  PaES-Full...")
p_mmlu = eval_accuracy(ds_mmlu, mmlu_fn, use_paes=True)
print(f"  PaES-Full:  {p_mmlu:.2f}%  (Δ={p_mmlu-b_mmlu:+.2f}%)")

# HellaSwag
print(f"\n[2] HellaSwag ({N_HELLASWAG} örnek)")
ds_hella = list(load_dataset("Rowan/hellaswag",split="validation"))[:N_HELLASWAG]
print("  Baseline...")
b_hella = eval_accuracy(ds_hella, hella_fn, use_paes=False)
print(f"  Baseline:   {b_hella:.2f}%")
print("  PaES-Full...")
p_hella = eval_accuracy(ds_hella, hella_fn, use_paes=True)
print(f"  PaES-Full:  {p_hella:.2f}%  (Δ={p_hella-b_hella:+.2f}%)")

# ARC
print(f"\n[3] ARC-Challenge ({N_ARC} soru)")
ds_arc = list(load_dataset("allenai/ai2_arc","ARC-Challenge",split="test"))[:N_ARC]
print("  Baseline...")
b_arc = eval_accuracy(ds_arc, arc_fn, use_paes=False)
print(f"  Baseline:   {b_arc:.2f}%")
print("  PaES-Full...")
p_arc = eval_accuracy(ds_arc, arc_fn, use_paes=True)
print(f"  PaES-Full:  {p_arc:.2f}%  (Δ={p_arc-b_arc:+.2f}%)")

print(f"\n{'='*70}")
print("BENCHMARK ÖZET — Baseline vs PaES-Lite vs PaES-Full")
print(f"{'='*70}")
print(f"  {'Benchmark':15s} {'Baseline':>10} {'PaES-Lite':>10} {'PaES-Full':>10}")
print(f"  {'-'*50}")
print(f"  {'MMLU':15s} {b_mmlu:>10.2f}% {'34.00%':>10} {p_mmlu:>10.2f}%")
print(f"  {'HellaSwag':15s} {b_hella:>10.2f}% {'52.40%':>10} {p_hella:>10.2f}%")
print(f"  {'ARC-Challenge':15s} {b_arc:>10.2f}% {'45.40%':>10} {p_arc:>10.2f}%")

results = {
    "model": "Mistral-7B-Instruct-v0.3",
    "paes_config": "PaES-Full learned projector, son 16 katman",
    "mmlu":        {"baseline":round(b_mmlu,2),"paes_full":round(p_mmlu,2),"delta":round(p_mmlu-b_mmlu,2)},
    "hellaswag":   {"baseline":round(b_hella,2),"paes_full":round(p_hella,2),"delta":round(p_hella-b_hella,2)},
    "arc_challenge":{"baseline":round(b_arc,2),"paes_full":round(p_arc,2),"delta":round(p_arc-b_arc,2)},
}
with open(f"{OUTPUT_DIR}/benchmark_paes_full_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuçlar kaydedildi.")
print("="*70)
