"""
experiments/01_baseline_evaluation.py

Mistral-7B baseline measurement without PaES gating.

Metrics collected

- WikiText-2 perplexity (PPL)
- Throughput: tokens per second and milliseconds per token
- MMLU accuracy (first 200 questions)
- HellaSwag accuracy (first 200 examples)

Output

results/tables/mistral7b_baseline_results.json

Usage

    python experiments/01_baseline_evaluation.py
"""

import json
import math
import os
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME  = "/workspace/Mistral-7B"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_PPL       = 200
N_MMLU      = 200
N_HELLASWAG = 200
MAX_LENGTH  = 128
OUTPUT_DIR  = "results/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_model(model_name: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="auto",
            attn_implementation="eager",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    model.eval()
    return tokenizer, model


def evaluate_perplexity(model, tokenizer, texts, max_length, device):
    total_loss, total_tokens = 0.0, 0
    latencies = []

    with torch.no_grad():
        for i, text in enumerate(texts):
            enc = tokenizer(
                text, return_tensors="pt",
                max_length=max_length, truncation=True,
            )
            input_ids = enc["input_ids"].to(model.device)

            t0  = time.perf_counter()
            out = model(input_ids, labels=input_ids)
            t1  = time.perf_counter()

            n_tok         = input_ids.shape[1]
            total_loss   += out.loss.item() * n_tok
            total_tokens += n_tok
            latencies.append((t1 - t0) / n_tok * 1000)

            if (i + 1) % 50 == 0:
                ppl = math.exp(total_loss / total_tokens)
                print(f"  [{i + 1}/{len(texts)}] PPL={ppl:.2f}")

    ppl      = math.exp(total_loss / total_tokens)
    ms_token = sum(latencies) / len(latencies)
    tok_sec  = 1000.0 / ms_token
    return ppl, ms_token, tok_sec


def evaluate_multiple_choice(model, tokenizer, items, build_prompts, max_length):
    correct, total = 0, 0
    with torch.no_grad():
        for item in items:
            prompts, label = build_prompts(item)
            scores = []
            for prompt in prompts:
                enc = tokenizer(
                    prompt, return_tensors="pt",
                    max_length=max_length, truncation=True,
                )
                input_ids = enc["input_ids"].to(model.device)
                out = model(input_ids, labels=input_ids)
                scores.append(-out.loss.item())
            if scores.index(max(scores)) == label:
                correct += 1
            total += 1
    return correct / total * 100, correct, total


def mmlu_prompt(item):
    q       = item["question"]
    opts    = item["choices"]
    label   = item["answer"]
    choices = ["A", "B", "C", "D"]
    prompts = [
        f"Question: {q}\nAnswer: {choices[i]}) {opts[i]}"
        for i in range(len(opts))
    ]
    return prompts, label


def hellaswag_prompt(item):
    ctx     = item["ctx"]
    endings = item["endings"]
    label   = int(item["label"])
    prompts = [ctx + " " + e for e in endings]
    return prompts, label


def main():
    print(f"Model : {MODEL_NAME}")
    print(f"Device: {DEVICE}")

    tokenizer, model = load_model(MODEL_NAME, DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}\n")

    print("WikiText-2 perplexity")
    ds_wt2 = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts  = [t for t in ds_wt2["text"] if len(t.strip()) > 50][:N_PPL]
    ppl, ms_token, tok_sec = evaluate_perplexity(
        model, tokenizer, texts, MAX_LENGTH, DEVICE
    )
    print(f"  PPL          : {ppl:.4f}")
    print(f"  ms/token     : {ms_token:.3f}")
    print(f"  tokens/sec   : {tok_sec:.2f}\n")

    print("MMLU accuracy")
    ds_mmlu   = list(load_dataset("cais/mmlu", "all", split="test"))[:N_MMLU]
    mmlu_acc, mmlu_correct, mmlu_total = evaluate_multiple_choice(
        model, tokenizer, ds_mmlu, mmlu_prompt, MAX_LENGTH
    )
    print(f"  Accuracy     : {mmlu_acc:.2f}% ({mmlu_correct}/{mmlu_total})\n")

    print("HellaSwag accuracy")
    ds_hella      = list(load_dataset("Rowan/hellaswag", split="validation"))[:N_HELLASWAG]
    hella_acc, hella_correct, hella_total = evaluate_multiple_choice(
        model, tokenizer, ds_hella, hellaswag_prompt, MAX_LENGTH
    )
    print(f"  Accuracy     : {hella_acc:.2f}% ({hella_correct}/{hella_total})\n")

    results = {
        "model":                   MODEL_NAME,
        "device":                  DEVICE,
        "n_params":                n_params,
        "wikitext2_ppl":           round(ppl, 4),
        "ms_per_token":            round(ms_token, 4),
        "tokens_per_sec":          round(tok_sec, 4),
        "mmlu_accuracy_pct":       round(mmlu_acc, 2),
        "mmlu_n":                  mmlu_total,
        "hellaswag_accuracy_pct":  round(hella_acc, 2),
        "hellaswag_n":             hella_total,
    }

    out_path = os.path.join(OUTPUT_DIR, "mistral7b_baseline_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
