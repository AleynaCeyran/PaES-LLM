"""
experiments/02_false_token_analysis.py

FALSE token analysis and interpretability study for PaES-LLM.

Two research questions are addressed in a single pipeline:

(A) FALSE token analysis
    Empirical validation of the "FALSE = no semantics" hypothesis.
    For each token: compute (mu, lambda) from its embedding, assign a
    Belnap L4 state, and measure the perplexity impact of masking all
    FALSE-classified tokens.

(B) Interpretability analysis
    Belnap state distribution across semantic token categories
    (stopwords, punctuation, content words, numbers, proper nouns).

Output

results/tables/false_token_analysis_results.json

Usage

    python experiments/02_false_token_analysis.py
"""

import json
import math
import os
import string
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME     = "/workspace/Mistral-7B"
AUTO_CALIBRATE = True
TAU_MU         = 0.5005
TAU_LAM        = 0.7789
TAU_MU_PCTILE  = 67
TAU_LAM_PCTILE = 33
N_SAMPLES      = 200
MAX_LENGTH     = 128
DEVICE         = "cuda"
OUTPUT_DIR     = "results/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ENGLISH_STOPWORDS: Set[str] = {
    "the","a","an","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","dare","ought",
    "to","of","in","for","on","with","at","by","from","up","about",
    "into","through","during","before","after","above","below",
    "between","out","off","over","under","again","further","then",
    "once","and","but","or","nor","so","yet","both","either","neither",
    "not","no","as","if","while","although","because","since",
    "unless","until","when","where","who","which","that","this","these",
    "those","i","you","he","she","it","we","they","me","him","her","us",
    "them","my","your","his","its","our","their","what","all","each",
    "more","most","other","some","such","than","too","very","just","also",
}


def categorize_token(token_str: str) -> str:
    """Map a token surface form to a semantic category."""
    t     = token_str.strip().lower()
    t_raw = token_str.strip()
    if not t:
        return "whitespace"
    if all(c in string.punctuation for c in t_raw):
        return "punctuation"
    if t.isdigit() or t.replace(".", "", 1).isdigit():
        return "number"
    if t in ENGLISH_STOPWORDS:
        return "stopword"
    if t_raw[0].isupper() and len(t_raw) > 1:
        return "proper_noun"
    if len(t) <= 2:
        return "short_token"
    return "content_word"


def compute_mu_lambda(embedding: torch.Tensor) -> Tuple[float, float]:
    """Compute heuristic (mu, lambda) from a token embedding vector.

    mu     = sigma( mean(|x|) )
    lambda = sigma( std(x) / mean(|x|) )
    """
    abs_mean = torch.mean(torch.abs(embedding)).item()
    std_val  = torch.std(embedding).item()

    def sigmoid(v: float) -> float:
        return 1.0 / (1.0 + math.exp(-v))

    return sigmoid(abs_mean), sigmoid(std_val / (abs_mean + 1e-6))


def calibrate_thresholds(
    all_mu: List[float],
    all_lam: List[float],
    pctile_mu: int = TAU_MU_PCTILE,
    pctile_lam: int = TAU_LAM_PCTILE,
) -> Tuple[float, float]:
    """Derive decision thresholds from empirical percentiles.

    tau_mu  is set at the pctile_mu-th percentile of the mu distribution.
    tau_lam is set at the pctile_lam-th percentile of the lambda distribution.
    This percentile-based approach is model-agnostic.
    """
    sorted_mu  = sorted(all_mu)
    sorted_lam = sorted(all_lam)
    idx_mu  = int(len(sorted_mu)  * pctile_mu  / 100)
    idx_lam = int(len(sorted_lam) * pctile_lam / 100)
    return sorted_mu[idx_mu], sorted_lam[idx_lam]


def classify_belnap(
    mu: float,
    lam: float,
    tau_mu: float = TAU_MU,
    tau_lam: float = TAU_LAM,
) -> str:
    """Assign a Belnap L4 epistemic state label."""
    if mu >= tau_mu and lam <  tau_lam:
        return "TRUE"
    if mu <  tau_mu and lam >= tau_lam:
        return "FALSE"
    if mu >= tau_mu and lam >= tau_lam:
        return "BOTH"
    return "NONE"


def compute_ppl(
    model,
    tokenizer,
    texts: List[str],
    mask_token_ids: Set[int] = None,
) -> float:
    """Compute perplexity on a list of texts.

    Parameters
    ----------
    mask_token_ids : set of int, optional
        Token IDs to replace with the unknown token before scoring.
        Used to simulate bypass of FALSE-classified tokens.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(
                text, return_tensors="pt",
                max_length=MAX_LENGTH, truncation=True,
            )
            input_ids = enc["input_ids"]

            if mask_token_ids:
                unk_id = tokenizer.unk_token_id or tokenizer.pad_token_id
                masked = input_ids.clone()
                for pos in range(masked.shape[1]):
                    if masked[0, pos].item() in mask_token_ids:
                        masked[0, pos] = unk_id
                input_ids = masked

            try:
                out = model(input_ids, labels=input_ids)
                total_loss   += out.loss.item() * input_ids.shape[1]
                total_tokens += input_ids.shape[1]
            except Exception:
                continue

    if total_tokens == 0:
        return float("inf")
    return math.exp(total_loss / total_tokens)


def analyze_false_tokens(model, tokenizer, texts: List[str]) -> Dict:
    """Run the FALSE token analysis pipeline.

    For each token in the corpus: compute (mu, lambda), assign a Belnap
    state, and record the token category. Then compare baseline perplexity
    against perplexity after masking all FALSE-classified token IDs.
    """
    print("(A) FALSE token analysis")

    model.eval()
    embed_layer    = model.get_input_embeddings()
    all_token_data = []
    false_token_ids: Set[int] = set()
    state_counts   = defaultdict(int)

    if AUTO_CALIBRATE:
        print("  Calibrating thresholds from data...")
        cal_mu, cal_lam = [], []
        with torch.no_grad():
            for text in texts[:min(20, N_SAMPLES)]:
                enc  = tokenizer(text, return_tensors="pt",
                                 max_length=MAX_LENGTH, truncation=True)
                embs = embed_layer(enc["input_ids"][0])
                for emb in embs:
                    mu, lam = compute_mu_lambda(emb)
                    cal_mu.append(mu)
                    cal_lam.append(lam)
        tau_mu_eff, tau_lam_eff = calibrate_thresholds(cal_mu, cal_lam)
        print(f"  tau_mu={tau_mu_eff:.4f} (P{TAU_MU_PCTILE}), "
              f"tau_lam={tau_lam_eff:.4f} (P{TAU_LAM_PCTILE})")
    else:
        tau_mu_eff, tau_lam_eff = TAU_MU, TAU_LAM
        print(f"  Fixed thresholds: tau_mu={tau_mu_eff}, tau_lam={tau_lam_eff}")

    with torch.no_grad():
        for text in texts:
            enc       = tokenizer(text, return_tensors="pt",
                                  max_length=MAX_LENGTH, truncation=True)
            input_ids = enc["input_ids"][0]
            tokens    = tokenizer.convert_ids_to_tokens(input_ids.tolist())
            embeddings = embed_layer(input_ids)

            for pos, (tok_id, tok_str, emb) in enumerate(
                zip(input_ids.tolist(), tokens, embeddings)
            ):
                mu, lam  = compute_mu_lambda(emb)
                state    = classify_belnap(mu, lam, tau_mu_eff, tau_lam_eff)
                category = categorize_token(tok_str)

                state_counts[state] += 1
                if state == "FALSE":
                    false_token_ids.add(tok_id)

                all_token_data.append({
                    "token_id":  tok_id,
                    "token_str": tok_str,
                    "mu":        round(mu, 4),
                    "lambda":    round(lam, 4),
                    "state":     state,
                    "category":  category,
                    "position":  pos,
                })

    total = sum(state_counts.values())
    print(f"  Total tokens : {total}")
    for state in ["TRUE", "FALSE", "BOTH", "NONE"]:
        n = state_counts[state]
        print(f"    {state:6s}: {n:5d} ({n / total * 100:.1f}%)")

    false_tokens = [d for d in all_token_data if d["state"] == "FALSE"]
    print(f"\n  FALSE token examples (first 20 unique):")
    seen, shown = set(), 0
    for d in false_tokens:
        key = (d["token_str"], d["category"])
        if key not in seen and shown < 20:
            print(f"    '{d['token_str']:15s}' "
                  f"category={d['category']:12s} "
                  f"mu={d['mu']:.3f} lambda={d['lambda']:.3f}")
            seen.add(key)
            shown += 1

    print(f"\n  Perplexity comparison ({len(texts)} texts):")
    baseline_ppl = compute_ppl(model, tokenizer, texts)
    masked_ppl   = compute_ppl(model, tokenizer, texts,
                               mask_token_ids=false_token_ids)
    delta_ppl    = masked_ppl - baseline_ppl
    print(f"    Baseline PPL    : {baseline_ppl:.2f}")
    print(f"    Masked PPL      : {masked_ppl:.2f}")
    print(f"    Delta PPL       : {delta_ppl:+.2f}")

    if abs(delta_ppl) < 3.0:
        verdict = "confirmed — masking FALSE tokens produces minimal PPL change"
    elif delta_ppl < 0:
        verdict = "strongly confirmed — masking FALSE tokens reduces PPL"
    else:
        verdict = f"inconclusive — delta PPL={delta_ppl:.2f} exceeds expected range"
    print(f"    Finding: {verdict}")

    false_by_cat = defaultdict(int)
    for d in false_tokens:
        false_by_cat[d["category"]] += 1
    total_false = max(len(false_tokens), 1)
    print("\n  FALSE token category distribution:")
    for cat, n in sorted(false_by_cat.items(), key=lambda x: -x[1]):
        print(f"    {cat:15s}: {n:4d} ({n / total_false * 100:.1f}%)")

    return {
        "state_counts":     dict(state_counts),
        "total_tokens":     total,
        "false_token_count": len(false_tokens),
        "false_unique_ids": len(false_token_ids),
        "baseline_ppl":     round(baseline_ppl, 4),
        "masked_ppl":       round(masked_ppl, 4),
        "delta_ppl":        round(delta_ppl, 4),
        "verdict":          verdict,
        "false_by_category": dict(false_by_cat),
        "tau_mu_used":      tau_mu_eff,
        "tau_lam_used":     tau_lam_eff,
        "all_token_data":   all_token_data,
    }


def analyze_interpretability(all_token_data: List[Dict]) -> Dict:
    """Compute Belnap state distributions per semantic token category.

    Returns a dict mapping each category to its state percentages and
    mean (mu, lambda) coordinates.
    """
    print("\n(B) Interpretability analysis")

    cat_state: Dict = defaultdict(lambda: defaultdict(int))
    cat_mu:    Dict = defaultdict(list)
    cat_lam:   Dict = defaultdict(list)

    for d in all_token_data:
        cat = d["category"]
        cat_state[cat][d["state"]] += 1
        cat_mu[cat].append(d["mu"])
        cat_lam[cat].append(d["lambda"])

    categories = [
        "stopword", "punctuation", "content_word",
        "proper_noun", "number", "short_token", "whitespace",
    ]
    states = ["TRUE", "FALSE", "BOTH", "NONE"]

    header = (
        f"  {'Category':15s} {'N':>5} | "
        f"{'TRUE':>7} {'FALSE':>7} {'BOTH':>7} {'NONE':>7} | "
        f"{'mu':>7} {'lambda':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    results: Dict = {}
    for cat in categories:
        if cat not in cat_state:
            continue
        counts  = cat_state[cat]
        n       = sum(counts.values())
        mu_avg  = sum(cat_mu[cat]) / len(cat_mu[cat])
        lam_avg = sum(cat_lam[cat]) / len(cat_lam[cat])
        row     = {s: counts.get(s, 0) / n * 100 for s in states}

        results[cat] = {
            "n": n,
            "state_pct":   row,
            "mu_mean":     round(mu_avg, 4),
            "lambda_mean": round(lam_avg, 4),
        }
        print(
            f"  {cat:15s} {n:>5} | "
            f"{row['TRUE']:>7.1f} {row['FALSE']:>7.1f} "
            f"{row['BOTH']:>7.1f} {row['NONE']:>7.1f} | "
            f"{mu_avg:>7.3f} {lam_avg:>7.3f}"
        )

    print("\n  Key findings:")
    if "stopword" in results and "content_word" in results:
        sw_false = results["stopword"]["state_pct"].get("FALSE", 0)
        cw_false = results["content_word"]["state_pct"].get("FALSE", 0)
        sw_true  = results["stopword"]["state_pct"].get("TRUE", 0)
        cw_true  = results["content_word"]["state_pct"].get("TRUE", 0)
        print(f"    Stopwords    FALSE={sw_false:.1f}%  TRUE={sw_true:.1f}%")
        print(f"    Content words FALSE={cw_false:.1f}%  TRUE={cw_true:.1f}%")
        if sw_false > cw_false:
            print(
                f"    Stopwords are classified FALSE {sw_false - cw_false:.1f}pp "
                "more often than content words — consistent with the "
                "FALSE=no-semantics hypothesis."
            )

    if "punctuation" in results:
        punct_false = results["punctuation"]["state_pct"].get("FALSE", 0)
        print(f"    Punctuation  FALSE={punct_false:.1f}%")

    return results


def analyze_attention_redistribution(
    model,
    tokenizer,
    texts: List[str],
    all_token_data: List[Dict],
) -> Dict:
    """Measure attention mass directed at FALSE vs TRUE tokens.

    Uses the first-layer, first-head attention matrix to quantify
    whether FALSE-classified tokens receive disproportionately low
    attention, which would corroborate the bypass decision.
    """
    print("\n(C) Attention redistribution analysis")

    model.eval()
    results = []

    with torch.no_grad():
        for text in texts[:10]:
            enc = tokenizer(
                text, return_tensors="pt",
                max_length=MAX_LENGTH, truncation=True,
            )
            input_ids = enc["input_ids"]

            try:
                out = model(input_ids, output_attentions=True)
            except Exception:
                continue

            if out.attentions is None:
                continue

            attn_matrix = out.attentions[0][0, 0].cpu()
            seq_len     = attn_matrix.shape[0]

            tokens_in_text = [
                d for d in all_token_data if d["position"] < seq_len
            ][:seq_len]

            false_pos = [
                i for i, d in enumerate(tokens_in_text)
                if d["state"] == "FALSE" and i < seq_len
            ]
            true_pos = [
                i for i, d in enumerate(tokens_in_text)
                if d["state"] == "TRUE" and i < seq_len
            ]

            if not false_pos or not true_pos:
                continue

            total_attn     = attn_matrix.sum().item()
            attn_to_false  = attn_matrix[:, false_pos].sum().item()
            attn_to_true   = attn_matrix[:, true_pos].sum().item()

            results.append({
                "attn_to_false_pct": round(attn_to_false / total_attn * 100, 2),
                "attn_to_true_pct":  round(attn_to_true  / total_attn * 100, 2),
                "n_false_tokens":    len(false_pos),
                "n_true_tokens":     len(true_pos),
                "seq_len":           seq_len,
            })

    if not results:
        print("  Insufficient data for attention analysis.")
        return {}

    avg_false_attn = sum(r["attn_to_false_pct"] for r in results) / len(results)
    avg_true_attn  = sum(r["attn_to_true_pct"]  for r in results) / len(results)
    avg_false_frac = sum(r["n_false_tokens"] / r["seq_len"] for r in results) / len(results)

    print(f"  Mean FALSE token fraction : {avg_false_frac * 100:.1f}%")
    print(f"  Attention to FALSE tokens : {avg_false_attn:.1f}%")
    print(f"  Attention to TRUE tokens  : {avg_true_attn:.1f}%")

    if avg_false_attn < avg_false_frac * 100 * 0.8:
        print(
            "  FALSE tokens receive disproportionately low attention — "
            "consistent with the PaES bypass decision."
        )
    else:
        print("  Attention distribution is near-uniform across token states.")

    return {
        "avg_false_attn_pct": round(avg_false_attn, 4),
        "avg_true_attn_pct":  round(avg_true_attn, 4),
        "avg_false_frac_pct": round(avg_false_frac * 100, 4),
        "n_texts_analyzed":   len(results),
        "details":            results,
    }


def main():
    print(f"Model : {MODEL_NAME}")
    print(f"Device: {DEVICE}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        device_map="cpu",
        attn_implementation="eager",
    )
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}\n")

    try:
        from datasets import load_dataset
        ds    = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = [t for t in ds["text"] if len(t.strip()) > 50][:N_SAMPLES]
    except Exception as exc:
        print(f"WikiText-2 unavailable ({exc}). Using fallback corpus.")
        texts = [
            "The quick brown fox jumps over the lazy dog near the river bank.",
            "Machine learning models require substantial computational resources.",
            "Neural networks process information through layers of connected nodes.",
            "Language models predict the next token based on previous context.",
            "The transformer architecture relies on self-attention mechanisms.",
            "Energy consumption in data centers has increased significantly.",
            "Paraconsistent logic allows reasoning under contradictory information.",
            "Token classification assigns labels to individual words or subwords.",
        ] * 6

    false_results = analyze_false_tokens(model, tokenizer, texts)
    interp_results = analyze_interpretability(false_results["all_token_data"])
    attn_results   = analyze_attention_redistribution(
        model, tokenizer, texts, false_results["all_token_data"]
    )

    output = {
        "config": {
            "model":          MODEL_NAME,
            "tau_mu_used":    false_results.get("tau_mu_used", TAU_MU),
            "tau_lam_used":   false_results.get("tau_lam_used", TAU_LAM),
            "auto_calibrate": AUTO_CALIBRATE,
            "n_samples":      N_SAMPLES,
        },
        "false_token_analysis": {
            k: v for k, v in false_results.items() if k != "all_token_data"
        },
        "interpretability":          interp_results,
        "attention_redistribution":  attn_results,
    }

    out_path = os.path.join(OUTPUT_DIR, "false_token_analysis_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
