# Benchmarks

How throughput is measured in this project, how to reproduce a number, and how
to add a row for your own hardware.

Two rules apply to everything below:

1. **A number without its configuration is noise.** Prefill and decode depend on
   context length, KV cache type, quantization, residency mode, and prefill chunk
   width. Every table row records all of them.
2. **A single run is not a measurement.** Run-to-run variance on a shared host is
   large -- 33% on a consumer APU is normal. Changes are accepted only on
   interleaved A/B runs, never on one-off numbers.

## What is measured

- **Prefill** -- prompt tokens per second, measured at context frontiers (2048,
  4096, 6144, ... up to the model's limit).
- **Decode** -- generated tokens per second at the same frontiers, after the
  prompt is resident.

Both are reported for a fixed token budget so rows are comparable across models
and machines.

## Harness

`p36-bench` drives one model process, slices a fixed prompt at each frontier, and
writes a CSV.

```sh
./p36-bench \
  -m gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 32768 --step-incr 2048 \
  --gen-tokens 128 \
  -ctk q8_0 -ctv q4_0 \
  --csv speed-bench/bc250.csv
```

The bundled story prompt tokenizes to 34392 tokens, so 32768 is the last complete
2048-token frontier.

Flags that change what the numbers mean -- record them with the result:

| flag | meaning | default |
|---|---|---|
| `-ctk` / `-ctv` | KV cache type for keys / values: `f16`, `q8_0`, `q4_0` | resident GPU: `q8_0` / `q4_0`; CPU: `f16` |
| `--prefill-chunk` | GPU graph prefill width | auto (resident GPU resolves to 1024) |
| `--ssd-streaming` | stream experts from disk instead of full residency | off |
| `--think` / `--nothink` | thinking mode changes the generated token distribution | `--think` |
| `--backend` | `vulkan`, `cpu` | `vulkan` |

```sh
./p36-bench --help        # full list, including the measured cost of each tradeoff
```

Generation is always greedy, runs exactly `--gen-tokens` tokens, and skips EOS so
every row covers the same work. Passing `--gen-tokens 0` benchmarks prefill
only without snapshot/decode/restore, so each frontier extends the last (useful
for fast multi-frontier prefill or `--dump-frontier-logits-dir` NLL sweeps).

For per-kernel GPU timestamp breakdowns, set `P36_VK_PROF_KERNEL=1`. Because
timestamp profiling serializes dispatches during decode, use it only for kernel
attribution and run final end-to-end A/B comparisons without it.

Plot a CSV:

```sh
python3 speed-bench/plot_speed.py speed-bench/bc250.csv --title "BC-250 Q2 t/s"
```

## A/B protocol

Any change that claims a speedup must be measured against the binary it replaces,
alternating A and B so host drift hits both equally.

```sh
tests/bench_ab.sh ./p36-old ./p36-new gguf/<MODEL>.gguf 7 \
  > karpathy/evidence/raw/ab-<slug>.csv 2> ab-<slug>.summary
```

- **7 interleaved reps** minimum.
- **Gate: prefill median gain >= 1.5%** (`P36_AB_MIN_GAIN`) to keep a change.
- **Noise floors**: MoE prefill 3.4%, dense 27B prefill 0.7%, decode up to 9.4%.
  A result below the floor is not a result.

The rejection ledger in karpathy/AlreadyTried.md records ideas already measured
and dropped. Read it before benchmarking an idea that sounds new.

## Result table

Copy this block into a PR or a new file under `speed-bench/` and fill every
field. **Do not add a row with unknown hardware or an unstated KV cache type.**

```markdown
| Device | CPU / RAM | GPU CUs | Memory | Bus | Model | Params (active) | Quant | Residency | KV cache | Prompt | Prefill t/s | Decode t/s |
|---|---|---|---:|---:|---|---|---|---|---|---:|---:|---:|
| <device> | <cpu> / <ram> | <n> | <gb> <type> | <bits> / <GB/s> | <model> | <total>B (<active>B) | <quant> | resident | q8_0 / q4_0 | 2048 | <n> | <n> |
```

### Reference results -- BC-250

One BC-250 (16 GB GDDR6 unified, 40 CUs, RADV), greedy decoding, Q8_0 K / Q4_0 V
cache, one process at a time. **The GPU governor must be running**
(`systemctl is-active cyan-skillfish-governor-smu`); stopped, the same build reads
about 20-28% slower and looks like a regression.

| Model | Context | Measurement | Result | Date / source |
|---|---:|---|---:|---|
| Sage-A1.5 NanoPlus-V2.1 (Qwen3.6-35B-A3B finetune) | 4096 | warm 2048-tok prefill / tg128 | **985-1105 / 118.2 t/s** (cold first frontier ~450-550) | 2026-11-24, `p36-bench` |
| Inkling-2-Mini MiniPlus-R2 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **792.7 / 859.0 t/s** (+8.4%) / **78.9 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 8192 | 2k→8k prefill (`chunk=1024` / `2048`) / tg128 | **669.9 / 731.1 t/s** (+9.1%) / **76.4 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 32768 | 0→32k prefill (`chunk=1024` / `2048`) / tg128 | **559.4 / 602.0 t/s** (+7.6%) / **70.8–71.5 t/s** (`370 MiB` KV) | 2026-12-02, `p36-bench` (PR #5) |
| | 65536 | 0→64k prefill (`chunk=1024`) / tg128 | **453.0 / 64.1 t/s** (`690 MiB` KV) | 2026-12-02, `p36-bench` (`08b0010`) |
| | 4096 | `p36-server --batched-session 4`, K=4 gen 128 | **121.5 t/s** sum decode (`102.7 t/s` agg wall) | 2026-12-02, PR #1 |
| Inkling-2-Mini NanoPlus-V2.1 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **798.5 / 827.3 t/s** (+3.6%) / **85.4 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | 2k→4k prefill (`chunk=1024` / `2048`) / tg128 | **771.6 / 810.4 t/s** (+5.0%) / **85.1 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 8192 | 6k→8k prefill (`chunk=1024` / `2048`) / tg128 | **706.6 / 766.0 t/s** (+8.4%) / **82.6 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 32768 | 0→32k prefill (`chunk=1024` / `2048`) / tg128 | **549.6 / 591.3 t/s** (+7.6%) / **74.2 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | `p36-server --batched-session 4`, K=1 / K=2 / K=4 | **88.2 / 109.2 / 126.3–127.1 t/s** (+26% K=2, +51% K=4 vs ordered) | 2026-12-02, PR #1 (`0d06e6f`) |
| | 8192 | `p36-server --batched-session 4 --vision`, 3 img + 1 text | **9.82 s** cold / **6.12 s** warm (vs 11.08 / 7.51 s ordered, -18.5% warm) | 2026-12-02, PR #4 (`0d06e6f`) |
| Inkling-2-Mini MiniPlus-V2.1 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **774.7 / 847.5 t/s** (+9.4%) / **83.2 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | 2k→4k prefill (`chunk=1024` / `2048`) / tg128 | **714.7 / 814.7 t/s** (+14.0%) / **82.6 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| Inkling-2-Mini GSQ-RCO-IQ3_S | 2048 | prefill (`matmul_bf16_t8`) | **725.7 t/s** (+6.49% vs 681.4) | 2026-11-30, `a0610a5` |
| | 4096 | `p36-server --batched-session 4`, K=2 gen 48 | **92.7 t/s** sum decode (`2/2 OK`, `IQ1_S`/`Q2_0` native) | 2026-12-02, `2668f01` |
| Axion-1.0-35B (Qwen3.6-35B-A3B finetune) | 1024 | decode, gen 64 | **111.78 t/s** (from ~103.9 at sprint start, bit-identical) | 2026-11-20, ROADMAP.md |
| Inkling-2-Mini NanoPlus-V2.1 *(earlier baseline)* | 1024 | pp1024 / tg128 @ 1k / 2k | 655.41 / 77.08 / 76.89 t/s | llama.cpp inkling2 fork: 47.06 t/s |
| Inkling-2-Mini MiniPlus-V2.1 *(earlier baseline)* | 1024 | pp1024 / tg128 @ 1k / 2k | 634.28 / 75.42 / 75.09 t/s | 6.5k needle: 582.61 pp / 66.53 tg t/s |

The 2026-12-01..02 `MiniPlus-R2` sprint (`c8ac8f8`..`08b0010`) added affine
`Q4_1` KV as default (`-41.2%` KV VRAM vs `Q8`, `-68.8%` vs `F16`), specialized
`dense_q6k_mmq`/`dense_q6k_decode` and wave32 `matmul_q8_0_mm_f16`, `blk32` +
`far_split` + `kvq4_h` + `4.6 KB` LDS + `wave32` decode attention (`-27.5%`
32k kernel, `+4.3%` 32k decode, `+7.9%` 64k decode), and `BQ=16` (`512`-thread,
`64` VGPR) prefill attention (`-7.2%` to `-9.1%` kernel). PRs #1–#5 on
2026-12-02 added native 2–4 row Inkling batched decode (including vision
sessions, ported onto `blk32` decode attention and fixed for `IQ1_S`/`Q2_0`),
fixed Inkling disk KV checkpoints (`swa_cap=1024` + reasoning-stripped prefix
selection), and lifted the Inkling prefill chunk hard clamp to `4096` (with
bit-exact `chunk=2048` prefill gains of `+7.6%` to `+14.0%` using
`P36_VK_PREFILL_CHUNK_UNSAFE=1`, `+234 MiB` scratch; `chunk=4096` is also
bit-exact at `+703 MiB` scratch but slightly slower than `2048`). Earlier
post-Nov-24 Inkling commits (`5c08a39` upload re-layout, `18648e8` attention
prefill, `4931f3d` `IQ1_S`/`Q2_0` MoE kernels, `a0610a5` `matmul_bf16_t8`) are
included in the 2026-12-02 builds.

Older Qwen3.6-35B-A3B Q2 imatrix sweep (`speed-bench/bc250.csv`, `--gen-tokens 128`,
prefill / decode t/s): 2048 640 / 82, 8192 502 / 75, 32768 244 / 51.

### Rebuild before you measure

`make` links six binaries from shared objects, so a route change compiled into
the common objects still leaves stale executables behind. Always rebuild the
whole set and check the clock:

```sh
make -j"$(nproc)"
ls -l p36 p36-server p36-agent
```

A stale `p36-server` does not error. It keeps the old route and reads about 30%
slow, which is indistinguishable from a real regression.

**These are reference points, not guarantees.** They were taken on one board in
one thermal environment, and the board is the variable that moves most: a stock
24-CU part, a different governor, or a warm case will not reproduce them. Refresh
with the harness above before quoting them anywhere.

Streaming from disk trades throughput for the ability to run a larger model on the
same memory; expect roughly an order of magnitude less prefill and decode.

## Interpreting results

- Prefill falls with context because attention cost grows with sequence length; a
  flat curve means you are measuring something else.
- Decode falls more slowly and is dominated by memory bandwidth, not compute. Two
  devices with the same decode number are usually bandwidth-matched, not
  compute-matched.
- A change that helps prefill and hurts decode (or vice versa) is a tradeoff, not
  a win, unless the project's gate says otherwise.
