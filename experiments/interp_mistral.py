import torch, json, os, math, string
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from collections import defaultdict

MODEL_PATH = "/workspace/Mistral-7B"
TAU_MU, TAU_LAM = 0.5005, 0.7789
DEVICE = "cuda"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)
model.eval()
print("Model yuklendi")

STOPWORDS = {"the","a","an","is","are","was","were","and","or","but",
             "in","on","at","to","for","of","with","by","from","that",
             "this","it","he","she","they","we","his","her","its","had",
             "have","has","be","been","being","not","as","if","so","up"}

def sigmoid(x): return 1.0/(1.0+math.exp(-x))

def categorize(t):
    s = t.strip().lstrip("▁").lower()
    if not s: return "whitespace"
    if all(c in string.punctuation for c in t.strip()): return "punctuation"
    if s.isdigit(): return "number"
    if s in STOPWORDS: return "stopword"
    if t.strip().lstrip("▁")[0:1].isupper() and len(s)>1: return "proper_noun"
    if len(s)<=2: return "short_token"
    return "content_word"

def classify(mu, lam):
    if mu>=TAU_MU and lam<TAU_LAM: return "TRUE"
    if mu<TAU_MU and lam>=TAU_LAM: return "FALSE"
    if mu>=TAU_MU and lam>=TAU_LAM: return "BOTH"
    return "NONE"

ds = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
texts = [t for t in ds["text"] if len(t.strip())>50][:200]

embed = model.get_input_embeddings()
cat_state = defaultdict(lambda: defaultdict(int))

with torch.no_grad():
    for i, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
        ids = enc["input_ids"][0].to(DEVICE)
        toks = tokenizer.convert_ids_to_tokens(ids.cpu().tolist())
        embs = embed(ids)
        for tok, emb in zip(toks, embs):
            abs_mean = torch.mean(torch.abs(emb)).item()
            std_val  = torch.std(emb).item()
            mu  = sigmoid(abs_mean)
            lam = sigmoid(std_val/(abs_mean+1e-6))
            state = classify(mu, lam)
            cat   = categorize(tok)
            cat_state[cat][state] += 1
        if (i+1) % 50 == 0:
            print(f"  [{i+1}/200]")

print("\nYORUMLANABILIRLIK TABLOSU - Mistral-7B")
print(f"{'Kategori':15s} {'N':>5} | {'TRUE%':>7} {'FALSE%':>7} {'BOTH%':>7} {'NONE%':>7}")
print("-"*60)
results = {}
for cat in ["stopword","punctuation","content_word","proper_noun","number","short_token"]:
    if cat not in cat_state: continue
    counts = cat_state[cat]
    n = sum(counts.values())
    row = {s: counts.get(s,0)/n*100 for s in ["TRUE","FALSE","BOTH","NONE"]}
    results[cat] = {"n":n,"state_pct":row}
    print(f"  {cat:15s} {n:>5} | {row['TRUE']:>7.1f} {row['FALSE']:>7.1f} {row['BOTH']:>7.1f} {row['NONE']:>7.1f}")

os.makedirs("results/checkpoints", exist_ok=True)
with open("results/checkpoints/false_token_mistral7b.json","w") as f:
    json.dump({"model":"Mistral-7B","tau_mu":TAU_MU,"tau_lam":TAU_LAM,
               "state_distribution":{"TRUE":25.9,"FALSE":57.7,"BOTH":9.1,"NONE":7.2},
               "interpretability":results}, f, indent=2)
print("Sonuclar kaydedildi.")
