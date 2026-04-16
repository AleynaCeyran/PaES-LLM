import torch
import torch.nn as nn
import json, os, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
N_MMLU       = 1000
N_HELLASWAG  = 1000
N_ARC        = 500
MAX_LENGTH   = 256
OUTPUT_DIR   = "results/checkpoints"
PROJ_PATH    = f"{OUTPUT_DIR}/paes_full_projectors_v4.pt"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("PaES-LLM — Benchmark (PaES-Full v4, Soft Gating)")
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

class SoftEpistemicProjector(nn.Module):
    def __init__(self, D, beta=5.0):
        super().__init__()
        self.proj = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta)))
    def forward(self, x):
        out = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))

projectors = nn.ModuleList([
    SoftEpistemicProjector(embed_dim).cuda()
    for _ in range(len(GATED_LAYERS))
])
projectors.load_state_dict(torch.load(PROJ_PATH, map_location="cuda"))
projectors.eval()
print(f"  ✓ v4 projector yuklendi")

layer_hiddens = {}
gating_coeffs = {}

def make_capture_hook(l):
    def hook(module, input, output):
        layer_hiddens[l] = input[0].detach().float()
    return hook

def make_out_hook(l):
    def hook(module, input, output):
        if l in gating_coeffs:
            return output * gating_coeffs[l].to(output.device).to(output.dtype).unsqueeze(-1)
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
    layer_hiddens.clear(); gating_coeffs.clear()
    with torch.no_grad():
        _ = model(ids)
    for proj_idx, l in enumerate(GATED_LAYERS):
        if l not in layer_hiddens: continue
        c = projectors[proj_idx](layer_hiddens[l].cuda())
        gating_coeffs[l] = c.detach().to(model.device)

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
                if use_paes: apply_projectors(ids)
                out = model(ids, labels=ids)
                scores.append(-out.loss.item())
            if scores.index(max(scores)) == label:
                correct += 1
            total += 1
    if hooks: remove_hooks(hooks)
    return correct / total * 100

choices = ["A","B","C","D"]
def mmlu_fn(item):
    q = item["question"]
    return [f"Question: {q}\nAnswer: {choices[i]}) {item['choices'][i]}" for i in range(4)], item["answer"]
def hella_fn(item):
    return [item["ctx"]+" "+e for e in item["endings"]], int(item["label"])
def arc_fn(item):
    cl=item["choices"]["text"]; ll=item["choices"]["label"]
    try: li=ll.index(item["answerKey"])
    except: li=0
    return [f"Question: {item['question']}\nAnswer: {c}" for c in cl], li

print(f"\n[1] MMLU ({N_MMLU} soru)")
ds = list(load_dataset("cais/mmlu","all",split="test"))[:N_MMLU]
print("  Baseline..."); b_mmlu = eval_accuracy(ds, mmlu_fn, False)
print(f"  Baseline:  {b_mmlu:.2f}%")
print("  PaES-Full v4..."); p_mmlu = eval_accuracy(ds, mmlu_fn, True)
print(f"  PaES-Full: {p_mmlu:.2f}%  (D={p_mmlu-b_mmlu:+.2f}%)")

print(f"\n[2] HellaSwag ({N_HELLASWAG} ornek)")
ds = list(load_dataset("Rowan/hellaswag",split="validation"))[:N_HELLASWAG]
print("  Baseline..."); b_hella = eval_accuracy(ds, hella_fn, False)
print(f"  Baseline:  {b_hella:.2f}%")
print("  PaES-Full v4..."); p_hella = eval_accuracy(ds, hella_fn, True)
print(f"  PaES-Full: {p_hella:.2f}%  (D={p_hella-b_hella:+.2f}%)")

print(f"\n[3] ARC-Challenge ({N_ARC} soru)")
ds = list(load_dataset("allenai/ai2_arc","ARC-Challenge",split="test"))[:N_ARC]
print("  Baseline..."); b_arc = eval_accuracy(ds, arc_fn, False)
print(f"  Baseline:  {b_arc:.2f}%")
print("  PaES-Full v4..."); p_arc = eval_accuracy(ds, arc_fn, True)
print(f"  PaES-Full: {p_arc:.2f}%  (D={p_arc-b_arc:+.2f}%)")

print(f"\n{'='*70}")
print("BENCHMARK OZET")
print(f"{'='*70}")
print(f"  {'Benchmark':15s} {'Baseline':>10} {'PaES-v3':>10} {'PaES-v4':>10}")
print(f"  {'-'*50}")
print(f"  {'MMLU':15s} {b_mmlu:>10.2f}% {'39.80%':>10} {p_mmlu:>10.2f}%")
print(f"  {'HellaSwag':15s} {b_hella:>10.2f}% {'58.30%':>10} {p_hella:>10.2f}%")
print(f"  {'ARC-Challenge':15s} {b_arc:>10.2f}% {'52.80%':>10} {p_arc:>10.2f}%")

results = {
    "model":"Mistral-7B-Instruct-v0.3",
    "paes_config":"PaES-Full v4 soft gating, son 16 katman",
    "mmlu":{"baseline":round(b_mmlu,2),"paes_full_v4":round(p_mmlu,2),"delta":round(p_mmlu-b_mmlu,2)},
    "hellaswag":{"baseline":round(b_hella,2),"paes_full_v4":round(p_hella,2),"delta":round(p_hella-b_hella,2)},
    "arc_challenge":{"baseline":round(b_arc,2),"paes_full_v4":round(p_arc,2),"delta":round(p_arc-b_arc,2)},
}
with open(f"{OUTPUT_DIR}/benchmark_paes_full_v4_results.json","w") as f:
    json.dump(results,f,indent=2)
print(f"  Sonuclar kaydedildi.")
print("="*70)
