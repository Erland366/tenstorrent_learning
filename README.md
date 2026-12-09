Since `Tenstorrent` is a bit clunky. To use the Pytorch with the UV, we need to pass the .env ecause the libpython3 is not going to get detected by the `torch_xla` without it. Therefore to run things we need to do something like this 

```
uv run --env-file .env your_script.py
```

For example :
```
uv run --env-file .env src/learning/run_huggingface_model.py
```

## Paralellization
During parallelization (eg. using multiple GPU at the same time), this looks very similar with `torch_xla` with TPU. So you move it towards GPU like `.to(device)` and then design your mesh like in the TPU  

```
num_devices = xr.global_runtime_device_count()
mesh = xs.Mesh(
    list(range(num_devices)),
    (1, 4),
    ("batch", "model")
)
```

Since my GPU has 4 p150, what I would like to try is to use 4-degree Tensor parallel. 

Then, I marked which layer is column/row-parallel like this :
```
for layer in model.model.layers:
   xs.mark_sharding(layer.self_attn.q_proj.weight, mesh, ("model", None))
   xs.mark_sharding(layer.self_attn.k_proj.weight, mesh, ("model", None))
   xs.mark_sharding(layer.self_attn.v_proj.weight, mesh, ("model", None))

   xs.mark_sharding(layer.self_attn.o_proj.weight, mesh, (None, "model"))

   xs.mark_sharding(layer.mlp.gate_proj.weight, mesh, ("model", None))
   xs.mark_sharding(layer.mlp.up_proj.weight, mesh, ("model", None))

   xs.mark_sharding(layer.mlp.down_proj.weight, mesh, (None, "model"))
```

This is similar with Megatron-LM style of parallelization where `q_proj`, `k_proj`, and `v_proj` is column-wise and `o_proj` is row-wise parallel

One error that I face during parallelization is the need to use `CONVERT_SHLO_TO_SHARDY=1`. This is GSPMD's pytorch conversion to match XLA compiler where if we are not using it, we will get `GSPMD presharded argument missing @Sharding custom call`
