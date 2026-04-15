import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/workspace/Mistral-7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16,
    device_map="auto", attn_implementation="eager"
)

print("İlk katman submodule'leri:")
layer = model.model.layers[0]
for name, module in layer.named_children():
    print(f"  {name}: {type(module).__name__}")

print("\nself_attn submodule'leri:")
for name, module in layer.self_attn.named_children():
    print(f"  {name}: {type(module).__name__}")

print("\nmlp submodule'leri:")
for name, module in layer.mlp.named_children():
    print(f"  {name}: {type(module).__name__}")
