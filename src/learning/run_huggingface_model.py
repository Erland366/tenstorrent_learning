from transformers import AutoTokenizer, AutoModelForCausalLM

import torch
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm

xr.set_device_type("TT")
device = xm.xla_device()
print(f"{device = }")

model_id = "unsloth/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)

model.eval()

compiled_model = torch.compile(model, backend="tt")

text = "The capital of France is"
inputs = tokenizer(text, return_tensors="pt")
inputs = {k : v.to(device) for k, v in inputs.items()}
# input_ids = inputs["input_ids"].to(device)

with torch.no_grad():
    outputs = compiled_model(**inputs)
    next_token = outputs.logits[:, -1, :].argmax(dim=-1)
    print(f"{tokenizer.decode(next_token[0]) = }")

# import jax

# print(f"{jax.devices('tt') = }")
