"""
experiments/03_interpretability.py

Token-level interpretability analysis for Mistral-7B.

For each token in the WikiText-2 test corpus, the heuristic (mu, lambda)
coordinates are computed from the input embedding layer and the resulting
Belnap L4 state is recorded per semantic category. The output table
quantifies what fraction of stopwords, punctuation marks, content words,
proper nouns, numbers, and short tokens are classified as FALSE — the
primary empirical support for the "FALSE = no semantics" hypothesis.

Output

results/tables/false_token_mistral7b.json

Usage

    python experiments/03_interpretability.py
"""

import json
import math
import os
import string
from collections import defaultdict
from typing import Dict

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH  = "/workspace/Mistral-7B"
TAU_MU      = 0.5005
TAU_LAM     = 0.7789
N_SAMPLES   = 200
MAX_LENGTH  = 128
OUTPUT_DIR  = "results/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "but",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "that",
    "this", "it", "he", "she", "they", "we", "his", "her", "its", "had",
    "have", "has", "be", "been", "being", "not", "as", "if", "so", "up",
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def categorize(token_str: str) -> str:
    """Map a surface token to a semantic category."""
    s = token_str.strip().lstrip("\u2581").lower()
    if not s:
        return "whitespace"
    if all(c in string.punctuation for c in token_str.strip()):
        return "punctuation"
    if s.isdigit():
        return "number"
    if s in STOPWORDS:
        return "stopword"
    if token_str.strip().lstrip("\u2581")[:1].isupper() and len(s) > 1:
        return "proper_noun"
    if len(s) <= 2:
        return "short_token"
    return "content_word"


def classify(mu: float, lam: float) -> str:
    """Assign a Belnap L4 state from (mu, lambda) coordinates."""
    if mu >= TAU_MU and lam <  TAU_LAM:
        return "TRUE"
    if mu <  TAU_MU and lam >= TAU_LAM:
        return "FALSE"
    if mu >= TAU_MU and lam >= TAU_LAM:
        return "BOTH"
    return "NONE"


def main() -> None:
    print(f"Model : {MODEL_PATH}")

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
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]

    embed_layer = model.get_input_embeddings()
    cat_state: Dict = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for i, text in enumerate(texts):
            enc  = tokenizer(
                text, return_tensors="pt",
                max_length=MAX_LENGTH, truncation=True,
            )
            ids  = enc["input_ids"][0].to(model.device)
            toks = tokenizer.convert_ids_to_tokens(ids.cpu().tolist())
            embs = embed_layer(ids)

            for tok, emb in zip(toks, embs):
                abs_mean = torch.mean(torch.abs(emb)).item()
                std_val  = torch.std(emb).item()
                mu       = sigmoid(abs_mean)
                lam      = sigmoid(std_val / (abs_mean + 1e-6))
                state    = classify(mu, lam)
                category = categorize(tok)
                cat_state[category][state] += 1

            if (i + 1) % 50 == 0:
                print(f"  [{i + 1}/{N_SAMPLES}] processed")

    categories = [
        "stopword", "punctuation", "content_word",
        "proper_noun", "number", "short_token",
    ]
    states = ["TRUE", "FALSE", "BOTH", "NONE"]

    header = f"  {'Category':15s} {'N':>5} | {'TRUE':>7} {'FALSE':>7} {'BOTH':>7} {'NONE':>7}"
    print("\nInterpretability table — Mistral-7B")
    print(header)
    print("  " + "-" * (len(header) - 2))

    results: Dict = {}
    for cat in categories:
        if cat not in cat_state:
            continue
        counts = cat_state[cat]
        n      = sum(counts.values())
        row    = {s: counts.get(s, 0) / n * 100 for s in states}
        results[cat] = {"n": n, "state_pct": row}
        print(
            f"  {cat:15s} {n:>5} | "
            f"{row['TRUE']:>7.1f} {row['FALSE']:>7.1f} "
            f"{row['BOTH']:>7.1f} {row['NONE']:>7.1f}"
        )

    output = {
        "model":              "Mistral-7B-Instruct-v0.3",
        "tau_mu":             TAU_MU,
        "tau_lam":            TAU_LAM,
        "n_samples":          N_SAMPLES,
        "interpretability":   results,
    }
    out_path = os.path.join(OUTPUT_DIR, "false_token_mistral7b.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
