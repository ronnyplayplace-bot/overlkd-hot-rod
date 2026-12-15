> **HOT ROD note.** This file is PreonStar's upstream README, kept unchanged below. For HOT ROD, read
> [`HOTROD.md`](HOTROD.md) and [`../INSTALL.md`](../INSTALL.md) first. HOT ROD was tested only with the 8 GB VRAM / 8 GB system
> split and `ttm.pages_limit=1572864`; the 512 MB UMA split recommended below was **not** tested with HOT ROD models.

<p align="center">
  <img src="logo.svg" alt="PreonStar logo" width="220">
</p>

# PreonStar

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey.svg)
![GPU: AMD BC-250 / Vulkan](https://img.shields.io/badge/GPU-BC--250%20Vulkan-red.svg)
![Language: C99](https://img.shields.io/badge/language-C99-555.svg)

> PreonStar is a fork of [**q36 (QuarkStar)**](https://github.com/Ninnix/q36) by
> Ninnix. See [Lineage and acknowledgements](#lineage-and-acknowledgements).

PreonStar is an inference engine in plain C99 that runs a 35B-parameter
mixture-of-experts model on a $150 AMD BC-250 mini-PC (16 GB unified memory,
Vulkan/RADV). When a model does not fit in memory, it streams experts from disk.

It runs these model families:

| Model | What it is |
|---|---|
| **Qwen4-35B-A3B** (BCQ & GGUF) | Hybrid GatedDeltaNet + QSA sparse-attention MoE (3B active, 1M ctx, MTP + vision) |
| Sage (e.g. Sage-A1.5) | Finetune of **Qwen3.6-35B-A3B** (MoE, 3B active) |
| Axion-1.0-35B | Finetune of **Qwen3.6-35B-A3B** (MoE, 3B active) |
| Swift-1.5 | Finetune of **Qwen3.8-27B** (dense) |
| Inkling-2-Mini | Thinking Machines' `inkling2_loop` model, not based on Qwen |

Sage and Axion use the Qwen3.6-35B-A3B code path, so anything that holds for
Qwen3.6-35B-A3B holds for them too.

The repository builds a CLI, an HTTP server that speaks the OpenAI and Anthropic
APIs, a coding agent, a benchmark harness and an evaluation runner. The hot path
has no Python and no framework, and `make` is the whole build system.

## Speed on one BC-250

Measured on one AMD BC-250 (16 GB UMA, RADV, GPU governor active) with
`p36-bench` (2048-token prefill, greedy decode; Qwen4-35B-A3B BCQ measured
2026-12-07 with default `chunk=1024`, Sage from 2026-11-24, Inkling-2-Mini
refreshed 2026-12-02 with default `Q4_1` KV; `chunk=2048` uses
`P36_VK_PREFILL_CHUNK_UNSAFE=1`):

| Model | Prefill (`chunk=1024` / `2048`) | Decode (1-slot) | Decode (MTP / 4× concurrent) |
|---|---:|---:|---:|
| **Qwen4-35B-A3B, BCQ (`short-v3`)** | **1,222 t/s** *(961 @ 31K)* | **93–103 t/s** | **135–143 t/s** *(MTP 1-slot; 117–134 @ 24K–31K)* |
| Sage-A1.5 (Qwen3.6-35B-A3B finetune), APEX-I-NanoPlus | ~1,000 t/s | 118 t/s | — |
| Inkling-2-Mini, APEX-I-NanoPlus | 799 / **827 t/s** | **85.4 t/s** | **126–127 t/s** *(4× concurrent)* |
| Inkling-2-Mini, APEX-I-MiniPlus | 775 / **848 t/s** | **83.2 t/s** | — |
| Inkling-2-Mini, MiniPlus-R2 | 793 / **859 t/s** | **78.9 t/s** | **121.5 t/s** *(4× concurrent)* |

> **Endorsed quants:** PreonStar approves and endorses the
> [IsValorum](https://huggingface.co/IsValorum) custom APEX-I quants,
> **APEX-I-MiniPlus** and **APEX-I-NanoPlus**, for their speed and quality.
> Every number above was measured on them. They load as-is, with no conversion
> step, and use the engine's tuned Vulkan kernels. If you are choosing weights
> for a 16 GB board, start there.

On the same board, the `llama.cpp` Inkling-2 fork decodes Inkling-2-Mini at
47.1 t/s, and PreonStar measured 77.1 t/s under the same `tg128` conditions (see
[Performance](#performance)). The cost is generality: PreonStar targets one
board and a few model families, with kernels tuned for each.

[Quickstart](#quickstart) | [Documentation](docs/README.md) | [Benchmarks](docs/benchmarks.md) | [Status](#status)

## What you get

- **Qwen4-35B-A3B** (native Vulkan **BCQ** directory format and GGUF, with
  GatedDeltaNet + QSA sparse attention, FlashHead, MTP speculative decoding,
  and vision), **Qwen3.6-35B-A3B** (35B total, ~3B active), dense
  **Qwen3.8-27B**, and **Inkling-2-Mini** (`inkling2_loop`, 24 physical and 48
  looped logical layers), resident or streamed from disk.
- An interactive CLI, an HTTP server with OpenAI and Anthropic wire formats, a
  native coding agent, and a batch evaluation harness.
- Kernels tuned and measured on the AMD BC-250 (gfx1013, Vulkan/RADV). Other
  Vulkan 1.1 devices run through generic fallbacks, which are untuned and
  unvalidated.

## Supported runtimes

| Backend | Platform | Status |
|---|---|---|
| Vulkan | Linux, Vulkan 1.1+ | Production path. The BC-250 fast path is selected by device ID |
| CPU | Any C99 platform | Reference and debugging runtime |

Windows and macOS are not build targets.

`make` produces six binaries: `p36`, `p36-server`, `p36-agent`, `p36-bench`,
`p36-eval`, `p36_test`.

## Requirements

- Linux, a C99 compiler, GNU `make`.
- 16 GB of memory to keep the default model resident; 8 GB works with SSD
  streaming.
- `glslang-tools` (or `glslc`) to compile the Vulkan shaders.
- A Vulkan driver with shader `float64` and `int64`. The engine probes subgroup
  arithmetic, 16-bit storage and native `float16` at runtime and falls back
  when they are missing. See [backends.md](docs/backends.md).
- On the BC-250: a recent Mesa/RADV, a 512 MB UMA split, and a GPU governor to
  hold clocks. Setup steps are in [docs/hardware/bc250.md](docs/hardware/bc250.md).

## Quickstart

Debian/Ubuntu:

```sh
sudo apt-get update
sudo apt-get install -y build-essential glslang-tools libvulkan-dev
```

Arch and Fedora equivalents are in [docs/hardware/bc250.md](docs/hardware/bc250.md#1-install-linux-and-radv).

Build and fetch a model:

```sh
git clone https://github.com/Trecto34/PreonStar.git
cd PreonStar

make -j"$(nproc)"        # Vulkan, with runtime capability detection
make vulkan-bc250        # same, plus a BC-250 device check

./download_model.sh q2-imatrix    # Qwen3.6-35B-A3B, ~10 GB
```

Run it:

```sh
./p36 -p "Explain Redis streams in one paragraph."

./p36-server --ctx 32768 --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192

./p36-agent
```

Check the build without a model or a GPU:

```sh
make check
```

## Configuration

These flags cover most use. The rest are in [configuration.md](docs/configuration.md).

| Flag | Use |
|---|---|
| `-m, --model PATH` | Model file (`.gguf`) or BCQ model directory. Defaults to the q2 imatrix download |
| `--ctx N` | Context window in tokens |
| `--vision FILE` | Multimodal projector GGUF (e.g. `mmproj-Qwen4-35B-A3B-Q8_0.gguf`) |
| `--mtp-draft N` | Qwen4 MTP speculative draft depth (recommended: `5` with `--mtp-margin 1.0`) |
| `--ssd-streaming` | Stream experts from disk instead of keeping them resident |
| `-ctk` / `-ctv` | Qwen KV cache types: `f16`, `q8_0`, `q4_0` (GPU default `q8_0` / `q4_0`). Inkling-2 defaults to affine `Q4_1` KV (`P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1` to override) |
| `--backend` | `vulkan` or `cpu` |
| `--kv-disk-dir DIR` | Persist the KV cache so restarts skip prefill |

Hardware-specific flags (prefill chunk width, cache sizing, CU occupancy hints)
are documented with the backend they affect.

## Performance

All numbers come from one BC-250 (16 GB UMA, RADV) with greedy decoding and a
Q8_0 K / Q4_0 V cache unless stated. They need
`systemctl is-active cyan-skillfish-governor-smu` to print `active`; with the
governor stopped, the same build reads 20 to 28% slower.

Results from 2026-11-24 (`p36-bench`, 2048-token prefill chunks, 128 generated
tokens). The figures come from the 2048-token prefill that takes the context
from 2048 to 4096. In a fresh process the first prefill runs while MoE expert
pages are still loading from SSD, and on Sage it reads about 450 to 550 t/s.

| Model (APEX-I quant) | Base | Prefill (warm, 2048 tok) | Decode tg128 @ 4k |
|---|---|---:|---:|
| Sage-A1.5 NanoPlus-V2.1 *(2026-11-24)* | Qwen3.6-35B-A3B finetune | **985-1105 t/s** | **118.2 t/s** |
| Inkling-2-Mini NanoPlus-V2.1 *(2026-12-02, `Q4_1` KV)* | Inkling-2-Mini | **772 / 810 t/s** *(chunk 1024 / 2048)* | **85.1 t/s** |
| Inkling-2-Mini MiniPlus-V2.1 *(2026-12-02, `Q4_1` KV)* | Inkling-2-Mini | **715 / 815 t/s** *(chunk 1024 / 2048)* | **82.6 t/s** |

Axion-1.0-35B (Qwen3.6-35B-A3B finetune) at ctx 1024, 64 generated tokens,
decodes at 111.78 t/s, up from about 103.9 at the start of the 2026-11-20
decode-kernel sprint. Every step was bit-identical (ROADMAP.md; kernel ledger in
[karpathy/AlreadyTried.md](karpathy/AlreadyTried.md)).

### Qwen4-35B-A3B (BCQ native format)

**BCQ** (BC-250 quantization) is a mixed-codec weight format built for this
board, not a GGUF mix. PreonStar runs it with dedicated Vulkan shaders
(`vulkan/bcq_*.comp`, `src/vulkan/vk_16_bcq.inc`). The first model is
[**Qwen4-35B-A3B-BCQ**](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ)
(`short-v3`); the quantizer, its decisions and receipts are in
[**bcq-quant**](https://github.com/Trecto34/bcq-quant).

Each MoE expert gets a codec by routing importance: cold and warm experts use
2D pair vector quantization (`pv2` 2.125 bpw, `pv25` 2.625 bpw, decoded straight
into `f16vec2`), hot experts use `nf4b` (4.125 bpw), and the sensitive trunk
stays at `q6r` (6.125 bpw, GatedDeltaNet) and `q8r` (8.125 bpw, attention,
router, shared expert). Experts are Walsh-Hadamard rotated and GPTQ-calibrated,
and a knapsack allocator spends the bit budget where it lowers KL divergence
most (routed experts average ~2.7 bpw). Weights are stored in a directory
(`manifest.json` + `.bin` payloads) in the wave-coalesced XCOAL layout, next to
a CPU-`mmap`'d 10.13 GiB Q4 per-layer n-gram embedding (PLE) table, a FlashHead
output projection and an optional MTP speculative draft head (`11.97 GiB` GPU
resident without MTP, `12.23 GiB` with MTP, plus `586 MiB` for
`mmproj-Qwen4-35B-A3B-Q8_0.gguf` vision).

It is not lossless: against BF16 logits the top-1 token matches 86.9% of the
time overall (89.2% excluding chat, KLD `0.203` / `0.118`).

Quality vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` GGUF (~12.0 GiB) at the same
GPU footprint:
- **WikiText-2 PPL:** **6.9547** vs 7.4121 (**-6.2%** better)
- **`p36-eval --suite hard-smoke`:** **7/12** vs 5/12
- **Long-context needle retrieval:** verbatim PASS at **31K** (MTP off & on),
  **41K**, and **123K**

Measured 2026-12-07 on one BC-250 (default `prefill_chunk=1024`, `Q8_0`/`Q4_0`
KV, governor active; full ledger in [roadmap/bcq-quant.md](roadmap/bcq-quant.md)
and [tests/bcq_bench/RESULTS.md](tests/bcq_bench/RESULTS.md)):

| Workload | Prefill | Decode (MTP off) | Decode (MTP `--mtp-draft 5 --mtp-margin 1.0`) |
|---|---:|---:|---:|
| `2K` (`p36-bench`, warm) | **1,221.7 t/s** | **93.3–103 t/s** | **135–143 t/s** *(short)* |
| `4K` (`p36-bench`) | **1,018.1 t/s** | **93.2 t/s** | — |
| `6K` (`p36-bench`) | **1,009.7 t/s** | **91.8 t/s** | — |
| `8K` (`p36-bench`) | **979.2 t/s** | **91.7 t/s** | — |
| `24K` (`p36-server` needle) | — | **~90 t/s** | **117–128 t/s** |
| `31K` (`p36-server` needle, PASS) | **960.7 t/s** *(840.5 MTP on)* | **91.0 t/s** | **133.9 t/s** |

### Inkling-2-Mini (`inkling2_loop`)

PreonStar runs Thinking Machines' `inkling2_loop` models with dedicated Vulkan
shaders (`vulkan/inkling2_*.comp`). It reads both the APEX-I and the upstream
`llama.cpp` PR #32695 loop-controller tensor layouts, including `Q5_0` and
`IQ4_NL` MoE down projections. Earlier measurements on the BC-250 (greedy,
`p36-bench`, `n=128`, default `prefill_chunk=1024`):

| Model / Engine | GGUF Size | `pp1024` (warm) | `tg128 @ 512` | `tg128 @ 1k` | `tg128 @ 2k` | `6.5K` Needle *(pp / tg)* | Safe Max Context *(14 GiB RAM)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama-inkling2` `UD-IQ3_XXS` *(ref)* | n/a | 421.5 t/s | 47.1 t/s | n/a | n/a | n/a | n/a |
| **PreonStar NanoPlus-V2.1** | 10.23 GiB | **655.4 t/s** | **77.1 t/s** | **77.1 t/s** | **76.9 t/s** | n/a | **~64K to 96K** *(32 KiB/tok)* |
| **PreonStar MiniPlus-V2.1** | 12.09 GiB | **634.3 t/s** | **75.4 t/s** | **75.4 t/s** | **75.1 t/s** | **582.6 / 66.5 t/s** | **~32K** *(32 KiB/tok, F16 KV)* |

Two later November commits (`5c08a39` MoE expert upload re-layout, +4.7%
MiniPlus decode; `18648e8` long-context attention prefill, +4%) were followed
by the 2026-12-01..02 Inkling-2-Mini kernel & KV sprint (`c8ac8f8`..`08b0010`):
specialized `dense_q6k_mmq`/`dense_q6k_decode` and token-packed wave32
`matmul_q8_0_mm_f16`, affine `Q4_1` KV cache as default (`-41.2%` KV VRAM vs
`Q8`, `-68.8%` vs `F16`), 32-token contiguous per-head KV blocks (`blk32`) +
`far_split` + packed-f16 `kvq4_h` + `4.6 KB` LDS + `wave32` decode attention
(`-27.5%` 32k kernel, marginal 16k→32k bandwidth `158 → 265 GB/s`), and `BQ=16`
(`512`-thread, `64` VGPR, `1,024` threads/CU) prefill attention (`-7.2%` to
`-9.1%` kernel).

Measured 2026-12-02 on one BC-250 (`MiniPlus-R2` —
[Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF](https://huggingface.co/Trecto/Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF),
12.39 GiB weights, `p36-bench`, `gen=128`, no profiler, default `Q4_1` KV,
governor active; `chunk=2048` uses `P36_VK_PREFILL_CHUNK_UNSAFE=1`, bit-exact
with `chunk=1024` at all tested frontiers):

| Context | Prefill `chunk=1024` | Prefill `chunk=2048` | Decode (`tg128`) | Total KV VRAM (`Q4_1`) |
|---|---:|---:|---:|---:|
| `2K` (`2,048`) | **792.7 t/s** | **859.0 t/s** *(+8.4%)* | **78.9 t/s** | `~70 MiB` |
| `8K` (`2k → 8k`) | **669.9 t/s** | **731.1 t/s** *(+9.1%)* | **76.4 t/s** | `130 MiB` |
| `32K` (`0 → 32k` avg) | **559.4 t/s** | **602.0 t/s** *(+7.6%)* | **70.8–71.5 t/s** | `370 MiB` (`610 MiB` w/ 1024 scratch) |
| `64K` (`0 → 64k` avg) | **453.0 t/s** | — | **64.1 t/s** | `690 MiB` |
| `128K` *(est. safe max)* | — | — | — | `1.30 GiB` |

On `APEX-I-NanoPlus-V2.1` (10.23 GiB, default `Q4_1` KV), `p36-bench` reads
**798.5 / 827.3 t/s** prefill (`chunk=1024` / `2048`, **85.4 t/s** decode) at
`2K`, **706.6 / 766.0 t/s** (`82.6 t/s` decode) at `8K`, and **549.6 /
591.3 t/s** (`74.2 t/s` decode) at `32K`.

With `p36-server --batched-session 4` (native 2–4 row Inkling batched decode,
including vision sessions, default `Q4_1` KV, `c=4096`, 128 generated tokens):

| Model | `K=1` | `K=2` (native vs ordered) | `K=4` (native vs ordered) |
|---|---:|---:|---:|
| `NanoPlus-V2.1` | 88.2 t/s | **109.2** vs 86.4 t/s *(+26%)* | **126.3–127.1** vs 84.1 t/s *(+51%)* |
| `MiniPlus-R2` | — | — | **121.5 t/s** *(102.7 t/s agg wall)* |

With 3 concurrent image requests + 1 text request (`mmproj-Inkling-2-Mini-Q8_0`,
`c=8192`), native vision batching finishes **18.5% faster** warm (`6.12 s` vs
`7.51 s` ordered).

40 of the 48 logical layers use sliding-window attention with a fixed window of
1024 (**50 MiB** total in default `Q4_1` KV; `85 MiB` in `Q8`, `160 MiB` in
`F16`), so only the 8 full-attention layers grow with context (**`10 KiB/tok`**
in default `Q4_1`, `17 KiB/tok` in `Q8`, `32 KiB/tok` in `F16`; override with
`P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1`). On a 16 GB BC-250, `MiniPlus-R2`
(12.39 GiB weights) now fits **`~128K` safe / `~160K` hard** (up from `~40K`
safe / `~48K` hard in `F16`). Quality under default `Q4_1` KV passed 17 real
non-repeating 8k–16k NLL frontiers (`mean_nll = 1.9616`, `0` non-finite) and
verbatim needle retrieval at 19k tokens (`7391842`) as well as the earlier 6.5k
(`COBALT-7749`) check.

### Fitting in 16 GB

Engine hard cap: **`1,048,576` (1M) tokens** (`P36_CONTEXT_MAX` in `p36.h`,
matching Qwen4-35B-A3B and Inkling-2-Mini's native context; Qwen3.6 native
context is `262,144`). On one BC-250 (`~15.3 GiB` UMA / `~14.7–14.8 GiB`
practical OOM ceiling, `chunk=1024`, default KV types; `+234 MiB` extra scratch
if using `chunk=2048` on Inkling):

| Model | GPU Weights | 1-slot safe max | 1-slot hard ceiling | Notes / 4-slot safe max |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B BCQ (`short-v3`, MTP off, `Q8`/`Q4` KV) | 11.97 GiB | **~128K** *(123K needle PASS)* | ~192K *(alloc PASS)* | `Q4`/`Q4` KV (`-ctk q4_0 -ctv q4_0`): ~180K safe / ~280K max |
| Qwen4-35B-A3B BCQ (`short-v3`, MTP on, `Q8`/`Q4` KV) | 12.23 GiB | **~80K–96K** | ~150K–160K | `Q4`/`Q4` KV: ~120K–140K safe / ~215K–230K max |
| Qwen4-35B-A3B BCQ (`short-v3`, MTP + Vision, `Q8`/`Q4` KV) | 12.88 GiB | **~32K–48K** | ~96K–110K | `Q4`/`Q4` KV: ~48K–64K safe / ~140K–155K max |
| Inkling-2-Mini `NanoPlus-V2.1` (`Q4_1` KV) | 10.23 GiB | **~320K** *(~13.6 GiB total)* | ~380K | `--batched-session 4`: **~64K–80K** per slot |
| Inkling-2-Mini `MiniPlus-R2` (`Q4_1` KV) | 12.39 GiB | **~128K** *(~13.9 GiB total; 64K tested)* | ~160K | `--batched-session 4`: **~16K–24K** per slot |
| Inkling-2-Mini `MiniPlus-V2.1` (`Q4_1` KV) | 12.09 GiB | **~128K–144K** | ~176K | `--batched-session 4`: **~24K–32K** per slot |
| Sage-A1.5 / Qwen3.6 `NanoPlus` (`Q8_0`/`Q4_0` KV) | ~10.5 GiB | **~128K–160K** | ~192K | `--batched-session 4`: **~32K** per slot |
| Any model w/ `--ssd-streaming` | streamed | **256K** *(Qwen3.6)* / **1M** *(Inkling)* | `ctx_train` | depends on stream cache |

Overriding Inkling-2-Mini KV to `P36_INK_KV_Q8=1` (`17 KiB/tok` + `85 MiB` SWA)
or `P36_INK_KV_F16=1` (`32 KiB/tok` + `160 MiB` SWA) reduces `MiniPlus-R2`
1-slot safe max to **~72K** (`Q8`) or **~40K** (`F16`). Full-attention KV grows
lazily from `2048` rows as prompts get longer; `--ctx` sets the upper bound.

Recommended `p36-server` launches on a 16 GB BC-250:

```sh
# 1. Fastest single-slot Qwen4-35B-A3B BCQ (1,222 t/s prefill, 117-143 t/s MTP decode)
./p36-server --vulkan \
  -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint \
  --host 0.0.0.0 --port 8000
# Add --vision models/mmproj-Qwen4-35B-A3B-Q8_0.gguf (keep --ctx 32768-49152, or add -ctk q4_0 -ctv q4_0 for ~64K)

# 2. Single-slot max speed + long context (Inkling-2-Mini, default Q4_1 KV, bit-exact chunk=2048)
P36_VK_PREFILL_CHUNK_UNSAFE=1 ./p36-server --vulkan \
  -m models/Inkling-2-Mini-MiniPlus-R2.gguf \
  --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --ctx 65536 --prefill-chunk 2048 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint --warm-weights \
  --host 0.0.0.0 --port 8000

# 3. Multi-user concurrent batched server (2-4 slots, native text + vision batching)
./p36-server --vulkan \
  -m models/Inkling-2-Mini-APEX-I-NanoPlus-V2.1.gguf \
  --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --batched-session 4 --ctx 32768 --prefill-chunk 1024 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 \
  --kv-system-checkpoint --warm-weights \
  --host 0.0.0.0 --port 8000
```

*(For `MiniPlus-R2` with `--batched-session 4`, use `--ctx 16384`; for
single-slot `MiniPlus-R2` up to `~128K`, drop `P36_VK_PREFILL_CHUNK_UNSAFE=1`
and use `--prefill-chunk 1024`.)*

- Keep `--prefill-chunk` at `1024` (the default on Qwen4 BCQ, Qwen3.6 MoE, and
  Inkling-2-Mini) unless you want
  the `+8–14%` Inkling prefill boost of `P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048`
  in single-slot mode (`+234 MiB` scratch). On Qwen3.6 MoE models, `1024` fills
  the 32-slot expert tiles and prefills about 18% faster than `512` (Axion at
  16k in `p36-bench`: 759 to 896 t/s; a cold 20.4k-token server prompt: 709 to
  811 t/s end to end) for about 125 MiB more scratch. Dense (GQA 6) models stay
  clamped to `256` on this board, where `512` gave +3% prefill for 93 MiB more
  scratch.
- `--kv-disk-dir` leaves decode speed unchanged and lets a repeated prompt skip
  prefill (time to first token 15.88 s to 1.98 s at 10.8k, on an earlier build).
  If switching Inkling from an older `Q8` disk KV cache to default `Q4_1`, clear
  `--kv-disk-dir` once so old files are not mixed.
- After a route change, rebuild every binary (`make -j16`, not only `make p36`).
  A stale `p36-server` keeps running the old route without an error and reads
  about 30% slower.

These numbers come from one board. [benchmarks.md](docs/benchmarks.md) explains
how to measure your own machine, gives the exact harness command and the A/B
protocol used to accept a performance change, and lists the fields every result
row must record.

## Project layout

```text
p36.c            manifest -> src/core/     GGUF, kernels, forward pass, sampling
p36_server.c     manifest -> src/server/   HTTP, SSE, API parsing, tool schemas
p36_agent.c      manifest -> src/agent/    agent loop, tools, workspace jail
p36_vulkan.c     manifest -> src/vulkan/   device, pipelines, dispatch
p36_cli.c  p36_web.c  p36_eval.c  p36_kvstore.c  p36_ssd.c   support
src/*/*.inc      71 fragments, included in order into one translation unit
tests/           unit, kernel, server and parity tests
speed-bench/     CSV results and the plotting script
karpathy/        measurement campaign, evidence and the rejection ledger
```

The fragments form a single translation unit on purpose. The build has no LTO,
so separate `.c` files would need exported symbols and would lose inlining on
the hot path. [architecture.md](docs/architecture.md) covers why the code is
shaped this way and what each module owns.

## Documentation

- [docs/README.md](docs/README.md): index of everything below.
- [Configuration](docs/configuration.md): all flags, the KV cache, migrating from q36.
- [Server](docs/server.md) and [Agent](docs/agent.md): the two long-running programs.
- [Backends](docs/backends.md): Vulkan and CPU requirements.
- [Benchmarks](docs/benchmarks.md): how to measure and report results.
- [Streaming](docs/streaming.md): running models larger than memory.
- [Models](docs/models.md): supported families, quants, vision.
- [Troubleshooting](docs/troubleshooting.md): steering, debug switches, failure modes.
- [CONTRIBUTING.md](CONTRIBUTING.md): read this before sending a pull request.
- [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md): the release test matrix.
- [MODEL_CARD.md](MODEL_CARD.md): model details and limitations.
- [changelog.md](changelog.md): what changed and when.

## Status

Alpha. The code changes quickly and may be unstable. Each release goes through a
full QA run; see [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md).

## Lineage and acknowledgements

PreonStar started as a fork of [**q36**](https://github.com/Ninnix/q36) (branded
QuarkStar) by Ninnix. Both projects build on **DwarfStar**, **llama.cpp** and
**GGML**. Thank you to Ninnix, Salvatore Sanfilippo (Antirez), Georgi Gerganov,
and every contributor to those projects.

## AI disclosure

Parts of this codebase and its documentation were written with AI assistance. A
human reviews, builds, tests and benchmarks all of it before release. Claims in
this repository are backed by code you can read and numbers you can reproduce,
and unverified claims are marked as such.

## License

MIT. See [LICENSE](LICENSE).
