import os

os.environ["CONVERT_SHLO_TO_SHARDY"] = "1"

from transformers import AutoTokenizer, AutoModelForCausalLM

import torch
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm
import torch_xla.distributed.spmd as xs

xr.set_device_type("TT")
xr.use_spmd()

device = xm.xla_device()
print(f"{device = }")

num_devices = xr.global_runtime_device_count()
mesh = xs.Mesh(
    list(range(num_devices)),
    (1, 4),
    ("batch", "model")
)


model_id = "unsloth/Llama-3.2-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
model.eval()

for layer in model.model.layers:
    xs.mark_sharding(layer.self_attn.q_proj.weight, mesh, ("model", None))
    xs.mark_sharding(layer.self_attn.k_proj.weight, mesh, ("model", None))
    xs.mark_sharding(layer.self_attn.v_proj.weight, mesh, ("model", None))

    xs.mark_sharding(layer.self_attn.o_proj.weight, mesh, (None, "model"))

    xs.mark_sharding(layer.mlp.gate_proj.weight, mesh, ("model", None))
    xs.mark_sharding(layer.mlp.up_proj.weight, mesh, ("model", None))

    xs.mark_sharding(layer.mlp.down_proj.weight, mesh, (None, "model"))

compiled_model = torch.compile(model, backend="tt")

text = "The capital of France is"
inputs = tokenizer(text, return_tensors="pt")
inputs = {k : v.to(device) for k, v in inputs.items()}
# input_ids = inputs["input_ids"].to(device)

with torch.no_grad():
    outputs = compiled_model.generate(**inputs, max_new_tokens=10)
    decoded_outputs = tokenizer.batch_decode(outputs)
    print(f"{decoded_outputs = }")
