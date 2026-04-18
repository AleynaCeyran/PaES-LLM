"""
experiments/10_benchmark_evaluation.py

Standard benchmark evaluation for PaES-Full (soft gating, Mistral-7B).

Evaluates the trained projector checkpoint against the unmodified
baseline on three reasoning benchmarks using a log-likelihood scoring
protocol: the answer option whose completion receives the highest
log-probability under the model is selected as the predicted answer.

Benchmarks

MMLU          : 57-category multiple-choice knowledge test (1 000 questions).
HellaSwag     : Sentence completion requiring commonsense inference (1 000 examples).
ARC           : Grade-school science questions (500 questions, hard partition).

Output

results/tables/benchmark_paes_full_v4_results.json

Usage

    python experiments/10_benchmark_evaluation.py
"""

import json
import os
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH   = "/workspace/Mistral-7B"
GATED_LAYERS = list(range(16, 32))
N_MMLU       = 1000
N_HELLASWAG  = 1000
N_ARC        = 500
MAX_LENGTH   = 256
CKPT_DIR     = "results/checkpoints"
TABLE_DIR    = "results/tables"
PROJ_PATH    = os.path.join(CKPT_DIR, "paes_full_projectors_v4.pt")
os.makedirs(TABLE_DIR, exist_ok=True)


class SoftEpistemicProjector(nn.Module):
    """Differentiable epistemic projector for a single transformer layer.

    Parameters
    
    D : int
        Token representation dimensionality.
    beta_init : float
        Initial value for the learnable sharpness parameter beta.
    """

    def __init__(self, D: int, beta_init: float = 5.0) -> None:
        super().__init__()
        self.proj     = nn.Linear(D, 2)
        self.log_beta = nn.Parameter(torch.log(torch.tensor(beta_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out     = torch.sigmoid(self.proj(x.float()))
        mu, lam = out[..., 0], out[..., 1]
        beta    = torch.exp(self.log_beta).clamp(1.0, 50.0)
        return torch.sigmoid(beta * (mu - lam))


def build_prompt_functions() -> Tuple[Callable, Callable, Callable]:
    """Return prompt-building functions for MMLU, HellaSwag, and ARC."""
    mc_labels = ["A", "B", "C", "D"]

    def mmlu_fn(item) -> Tuple[List[str], int]:
        q = item["question"]
        prompts = [
            f"Question: {q}\nAnswer: {mc_labels[i]}) {item['choices'][i]}"
            for i in range(4)
        ]
        return prompts, item["answer"]

    def hellaswag_fn(item) -> Tuple[List[str], int]:
        prompts = [item["ctx"] + " " + e for e in item["endings"]]
        return prompts, int(item["label"])

    def arc_fn(item) -> Tuple[List[str], int]:
        choices = item["choices"]["text"]
        labels  = item["choices"]["label"]
        try:
            label_idx = labels.index(item["answerKey"])
        except ValueError:
            label_idx = 0
        prompts = [
            f"Question: {item['question']}\nAnswer: {c}"
            for c in choices
        ]
        return prompts, label_idx

    return mmlu_fn, hellaswag_fn, arc_fn


def attach_hooks(model, gated_layers, gating_coeffs):
    """Register capture and gating hooks on the specified layers."""
    layer_hiddens: Dict[int, torch.Tensor] = {}

    def make_capture(l):
        def hook(module, input, output):
            layer_hiddens[l] = input[0].detach().float()
        return hook

    def make_gate(l):
        def hook(module, input, output):
            if l in gating_coeffs:
                c = gating_coeffs[l].to(output.device).to(output.dtype)
                return output * c.unsqueeze(-1)
            return output
        return hook

    hooks = []
    for l in gated_layers:
        hooks.append(
            model.model.layers[l].input_layernorm.register_forward_hook(make_capture(l))
        )
        hooks.append(
            model.model.layers[l].self_attn.o_proj.register_forward_hook(make_gate(l))
        )
        hooks.append(
            model.model.layers[l].mlp.down_proj.register_forward_hook(make_gate(l))
        )
    return hooks, layer_hiddens


def apply_projectors(model, projectors, gated_layers, layer_hiddens,
                     gating_coeffs, ids):
    """Run one forward pass to populate gating coefficients."""
    layer_hiddens.clear()
    gating_coeffs.clear()
    with torch.no_grad():
        model(ids)
    for proj_idx, l in enumerate(gated_layers):
        if l not in layer_hiddens:
            continue
        c = projectors[proj_idx](layer_hiddens[l].cuda())
        gating_coeffs[l] = c.detach().to(model.device)


def evaluate_benchmark(
    model,
    tokenizer,
    projectors,
    gated_layers,
    items: list,
    prompt_fn: Callable,
    use_paes: bool,
    max_length: int,
) -> float:
    """Score a benchmark via log-likelihood multiple-choice selection.

    Parameters
    ----------
    use_paes : bool
        If True, apply the loaded projector before each forward pass.

    Returns
    -------
    accuracy : float
        Percentage of correctly answered questions.
    """
    gating_coeffs: Dict[int, torch.Tensor] = {}
    if use_paes:
        hooks, layer_hiddens = attach_hooks(model, gated_layers, gating_coeffs)
    else:
        hooks = []

    correct, total = 0, 0
    with torch.no_grad():
        for item in items:
            prompts, label = prompt_fn(item)
            scores = []
            for prompt in prompts:
                enc = tokenizer(
                    prompt, return_tensors="pt",
                    max_length=max_length, truncation=True,
                )
                ids = enc["input_ids"].to(model.device)
                if use_paes:
                    apply_projectors(
                        model, projectors, gated_layers,
                        layer_hiddens, gating_coeffs, ids,
                    )
                out = model(ids, labels=ids)
                scores.append(-out.loss.item())
            if scores.index(max(scores)) == label:
                correct += 1
            total += 1

    if hooks:
        for h in hooks:
            h.remove()

    return correct / total * 100


def main() -> None:
    print(f"Model : {MODEL_PATH}\n")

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
    for param in model.parameters():
        param.requires_grad = False

    embed_dim  = model.config.hidden_size
    projectors = nn.ModuleList([
        SoftEpistemicProjector(embed_dim).cuda()
        for _ in range(len(GATED_LAYERS))
    ])
    projectors.load_state_dict(torch.load(PROJ_PATH, map_location="cuda"))
    projectors.eval()
    print(f"Projector checkpoint loaded: {PROJ_PATH}\n")

    mmlu_fn, hellaswag_fn, arc_fn = build_prompt_functions()

    print(f"(1) MMLU  ({N_MMLU} questions)")
    ds_mmlu = list(load_dataset("cais/mmlu", "all", split="test"))[:N_MMLU]
    b_mmlu  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                  ds_mmlu, mmlu_fn, False, MAX_LENGTH)
    p_mmlu  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                  ds_mmlu, mmlu_fn, True,  MAX_LENGTH)
    print(f"  Baseline : {b_mmlu:.2f}%")
    print(f"  PaES-Full: {p_mmlu:.2f}%  (delta={p_mmlu - b_mmlu:+.2f}%)\n")

    print(f"(2) HellaSwag  ({N_HELLASWAG} examples)")
    ds_hella = list(load_dataset("Rowan/hellaswag", split="validation"))[:N_HELLASWAG]
    b_hella  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                   ds_hella, hellaswag_fn, False, MAX_LENGTH)
    p_hella  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                   ds_hella, hellaswag_fn, True,  MAX_LENGTH)
    print(f"  Baseline : {b_hella:.2f}%")
    print(f"  PaES-Full: {p_hella:.2f}%  (delta={p_hella - b_hella:+.2f}%)\n")

    print(f"(3) ARC  ({N_ARC} questions, hard partition)")
    ds_arc = list(load_dataset("allenai/ai2_arc", "ARC-Hard", split="test"))[:N_ARC]
    b_arc  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                 ds_arc, arc_fn, False, MAX_LENGTH)
    p_arc  = evaluate_benchmark(model, tokenizer, projectors, GATED_LAYERS,
                                 ds_arc, arc_fn, True,  MAX_LENGTH)
    print(f"  Baseline : {b_arc:.2f}%")
    print(f"  PaES-Full: {p_arc:.2f}%  (delta={p_arc - b_arc:+.2f}%)\n")

    print(f"{'Benchmark':20s} {'Baseline':>10} {'PaES-Full':>10} {'Delta':>8}")
    print(f"{'MMLU':20s} {b_mmlu:>10.2f}% {p_mmlu:>10.2f}% {p_mmlu - b_mmlu:>+8.2f}%")
    print(f"{'HellaSwag':20s} {b_hella:>10.2f}% {p_hella:>10.2f}% {p_hella - b_hella:>+8.2f}%")
    print(f"{'ARC':20s} {b_arc:>10.2f}% {p_arc:>10.2f}% {p_arc - b_arc:>+8.2f}%")

    results = {
        "model":       "Mistral-7B-Instruct-v0.3",
        "paes_config": "PaES-Full soft gating, layers 16-31",
        "mmlu": {
            "baseline":    round(b_mmlu, 2),
            "paes_full":   round(p_mmlu, 2),
            "delta":       round(p_mmlu - b_mmlu, 2),
        },
        "hellaswag": {
            "baseline":    round(b_hella, 2),
            "paes_full":   round(p_hella, 2),
            "delta":       round(p_hella - b_hella, 2),
        },
        "arc": {
            "baseline":    round(b_arc, 2),
            "paes_full":   round(p_arc, 2),
            "delta":       round(p_arc - b_arc, 2),
        },
    }
    out_path = os.path.join(TABLE_DIR, "benchmark_paes_full_v4_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
