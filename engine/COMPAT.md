# Compatibility

Snapshot of what p36 loads and runs, taken from `README.md`, the loader in
`p36.c` (`weights_validate_layout`, `tensor_type_is_routed_*`) and the shader
set in `vulkan/`. Items marked *tested* were run on hardware; everything else is
read from the code and may lag behind it.

p36 is not a general GGUF loader. A file must match the expected tensor layout,
quantization mix and metadata for one of the models below.

## Models

| Model | Status | Notes |
| --- | --- | --- |
| Qwen3.6/3.8 35B-A3B MoE family (incl. Axion-1.0-35B and Sage, both Qwen3.6-35B-A3B finetunes) | Primary target, *tested* | Q2 routed experts (IQ2_XXS gate/up, Q2_K down, Q8_0 rest); mixed Q2 + Q4_K on layers 34-39 |
| Qwen3.8-27B (dense) | Supported, *tested* | `UD-IQ3_S`, Swift-1.5 / GSQ-RCO `IQ3_S` derivatives. IQ4_XS was dropped: too slow and triggered the host OOM killer |
| Ternary-Bonsai-2-27B (PQ2_0) | Supported, *tested* | PQ2_0 / PTQ1_0 have dedicated kernels |
| Ornith-1.5-35B-A3B and finetunes (e.g. CyberTiel) | Supported, *tested* | P36 re-quants use IQ2_XXS gate/up, Q2_K down, and Q8_0 rest. The APEX-I NanoPlus mix is supported by specialized Vulkan prefill/decode kernels for its three expert recipes. Use `--strip-nextn` when building from a source that carries the MTP block. |
| Inkling-2-Mini (`inkling2_loop`: NanoPlus-V2.1, MiniPlus-V2.1, MiniPlus-R2, GSQ-RCO-IQ3_S) | Supported, *tested* | Dedicated `vulkan/inkling2_*.comp` shaders; affine `Q4_1` KV default (`~128K` safe / `~160K` hard on BC-250 for MiniPlus-R2); vision mmproj sidecars |
| Other GGUFs | No | |

## Quantization types

"Loader" = accepted by the layout validator. "Kernel" = a Vulkan shader exists
(judged from shader file names; a type may also be covered inside a generic
shader, so confirm in `p36_vulkan.c` before relying on a gap).

| Tensor class | Loader accepts | Kernels found |
| --- | --- | --- |
| Routed experts gate/up | Q4_K, IQ1_S (Inkling-2), IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q8_0 | Optimized IQ1_S (Inkling-2), IQ2_XXS, IQ2_S, IQ3_XXS, mixed IQ2_S+IQ2_XXS, and Q4_K paths; generic routed matvec for the rest |
| Routed experts down | Q2_0 (Inkling-2), Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL (Inkling-2), Q8_0 | Optimized Q2_0/IQ4_NL (Inkling-2), Q2_K, Q3_K, Q4_K, IQ2_S, IQ3_XXS, and IQ3_S paths; generic routed matvec for the rest |
| Dense / shared-expert matrices | Q8_0, Q2_K-Q6_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, BF16, F16, PQ2_0, PTQ1_0 | Q8_0 (wave32 MM), Q5_K, Q6_K (specialized MMQ + decode), IQ1_M, IQ3_S, IQ3_XXS, IQ4_XS, BF16 (8-tok prefill), F16, PTQ1_0 |
| Norms, SSM state, router | F32 | n/a |

Known gaps:

- **IQ2_XS and IQ4_XS routed experts** are rejected by the loader and have no
  MoE kernels.
- Mixed non-routed matrix quants are validated by capability instead of using
  the optional 20-tensor embedded NextN block as a proxy for the quant recipe.

## Runtime features

| Feature | Status |
| --- | --- |
| Vulkan (AMD BC-250, RADV) | Primary, *tested*. Generic Vulkan 1.1+ build exists but is not validated on other GPUs |
| CUDA, Metal/macOS, Windows | No |
| CPU backend | Reference/debug only, not a production path |
| Expert streaming from SSD | Yes (`--ssd-streaming`) for models larger than RAM |
| MTP (in-file draft head) | Draft depth 1 by default. Depth 2+ rejected; currently a net loss on BC-250 |
| External draft-model speculative decoding (DFlash, EAGLE, ...) | No |
| Vision (mmproj sidecar) | Yes, Qwen3.6, Qwen3.8 and Inkling-2-Mini; `p36-server --models` pairs each model with its own sidecar (`--vision-dir`, `--vision-for`) |
| KV cache types | Qwen: K and V `f16`, `q8_0`, `q4_0` (default K `q8_0`, V `q4_0`). Inkling-2-Mini: default affine `Q4_1` (`10 KiB/tok` + `50 MiB` SWA, `blk32` full-attn blocks); `P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1` overrides |

## Hardware reference

AMD BC-250 (gfx1013, 24 CUs stock / 40 unlocked, 16 GB unified memory) is the
tuned device. About 10-14 GB is usable for weights after the OS and KV cache;
a model near 14 GiB resident can trigger the host OOM killer.
