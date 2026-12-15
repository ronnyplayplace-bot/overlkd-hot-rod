# HOT ROD engine notes

This directory is the HOT ROD engine: a fork of
[PreonStar](https://github.com/Trecto34/PreonStar) by Trecto at revision
`7ef48fb` (MIT), tuned for one model, **HOTROD-CODER v1 (BCQ)**, on one board,
the **AMD BC-250**. Everything upstream PreonStar can do is still here; this
file covers only what HOT ROD adds. For installation see
[`../INSTALL.md`](../INSTALL.md).

The Git history shows the exact split: the first engine commit is the unchanged
upstream subset, followed by the vendored Vulkan headers, the HOT ROD kernels
and the HOT ROD runtime.

## What HOT ROD adds

| Part | Where | Switch |
|---|---|---|
| Wave/pair decode kernels for the q6r/q8r trunk and the routed experts, LDS-pitch-33 prefill GEMMs | `vulkan/*_wave.comp`, `*_pair.comp`, `*_pitch33*.comp`, Makefile | always on with `P36_BCQ_FIT=1` |
| Row-fast expert kernels for 2–15-row verify windows | `src/vulkan/vk_16_bcq.inc` | on (`P36_BCQ_ROWFAST=0` turns it off) |
| Exact shared-memory top-32 for sampled MTP drafts | `vulkan/bcq_fh_topk_sort.comp` | on |
| Bank-free resident profiles (32K/64K): all experts on the GPU, KV grows on demand | `src/core/core_bcq.inc`, `core_12_cpu_runtime_free.inc` | default when `HR_BCQ_BANKS` is unset |
| 128K expert banks: cold experts share per-group banks, the KV cache borrows the freed memory; graded loan | `src/vulkan/vk_16_bcq.inc`, `vk_16_bcq_ladder.inc` | `HR_BCQ_BANKS=40`, `HR_LADDER=1` |
| Copy-run: verify long verbatim copies through the prefill path | `src/core/core_19_mtp_timing_report.inc` | `HR_COPYRUN=1` |
| Prefill kernel switches | `src/vulkan/vk_02_use_attn_qtile2.inc`, `vulkan/bcq_pf_*.comp` | `P36_PF2K=<letters>` |
| Split-K for 5–256-row windows | `vulkan/bcq_sk_*.comp` | `P36_BCQ_SPLITK=<letters>` |

## Profiles

| Profile | Context | Experts | Command line | Status |
|---|---:|---|---|---|
| 32K bank-free | 32,768 | all resident | `--ctx 32768` | tested in the clean install |
| 64K bank-free | 65,536 | all resident | `--ctx 65536` | tested in the clean install; recommended |
| 128K banks | 131,072 | 1,224 cold experts moved out | `--ctx 131072` + `HR_BCQ_BANKS=40 P36_BCQ_FIXED_KV=1 HR_LADDER=1` | our daily 128K service; experimental |

Common flags for all three: `-ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8
--mtp-draft 5 --mtp-margin 1.0 --lookup-k 0` and `P36_BCQ_FIT=1`.

Memory (BC-250, host `MemAvailable` minimum while serving): 32K ≈ 1.24 GB,
64K ≈ 1.02 GB at 60.6K filled positions, 128K banks ≈ 1.0 GB. KV costs about
10.2 KB per position (only 10 of the 40 layers use full attention; the other
30 are linear attention with constant-size state). More than ~64K without banks
does not fit.

All numbers come from a BC-250 with the 8 GB VRAM / 8 GB system split and the
kernel parameter `ttm.pages_limit=1572864`. The system then keeps only about
7.7 GB of RAM, so run no memory-hungry programs next to the server. The 512 MB
UMA setup that upstream recommends was not tested by us with this model.

## Environment variables

Defaults are "off" unless stated. Recommended values are what the HOT ROD
profiles use.

| Variable | Values | Recommended | Effect |
|---|---|---|---|
| `P36_BCQ_FIT` | `0` / `1` | `1` | HOT ROD memory layout and kernels. Rejects configurations it was not built for (`BCQ_FIT rejected configuration`). |
| `HR_BCQ_BANKS` | unset / `0` / `40` | unset (32K/64K), `40` (128K) | Expert banks. `40` only together with `P36_BCQ_FIXED_KV=1`, `--ctx 131072`, `--prefill-chunk 512`, `--mtp-draft 5`, q8_0/q4_0 KV, and only for HOTROD-CODER v1 (layer sizes are checked). |
| `P36_BCQ_FIXED_KV` | `0` / `1` | `1` with banks, else unset | KV allocated for the full context up front (required by the banks). |
| `HR_LADDER` | `0` / `1` | `1` with banks | Graded loan: the bank path no longer copies all cold experts per chunk once the context passes 4K. |
| `HR_COPYRUN` | `0` / `1` | `1` | Copy-run (below). |
| `HR_COPYRUN_SWITCH` | file path | – | Copy-run is active only while this file exists, so it can be toggled without a restart. The file may hold overrides `min= start= max= streak= cool= esc_chars=`. |
| `HR_COPYRUN_MIN/START/MAX` | tokens | 32 / 64 / 256 | Window sizes of a copy run. |
| `HR_COPYRUN_STREAK`, `HR_COPYRUN_COOL`, `HR_COPYRUN_ORDER` | tokens | 64 / 16 / 12 | When a copy is proposed and how long to wait after a miss. |
| `P36_PF2K` | letters | `dqxp` | Prefill kernels. `d` delta-net scan with several columns per thread, `q` mm16 Q6R GEMM, `x` Q8R GEMM on an f16 copy of the activations, `p` n-gram table read-ahead: all bit-identical to the default path. `m` 256-row MoE gate_up (bit-identical), `b` multi-threaded bank copies (banks only), `s` K-split for under-occupied GEMMs (faster, **not** bit-identical). `1` = all. |
| `P36_PF2K_SWITCH` | file path | – | If set, the letters are read from this file (re-read every 20 ms); a missing file means default kernels. |
| `P36_BCQ_SPLITK` | letters | off | Split-K for small verify windows: `8` Q8R, `p` permuted lm_head, `h` HC mixers, `6` Q6R, `m` per-row MoE up to 16 rows, `k` 17–256-row rule. `8p6mk` is the full set. Faster for JSON tool calls with long quoted text (+30–80 % in our tests), but not bit-identical and not shown to be faster for new code, so off by default. |
| `P36_BCQ_SPLITK_SWITCH` | file path | – | File-based on/off for split-K (letters from the file). |
| `HR_LOOKUP_K`, `HR_MTP_DEEP` | numbers | off | Prompt-lookup rows and deeper MTP chains. Measured, no net gain; kept for experiments. |
| `MALLOC_ARENA_MAX=2`, `MALLOC_TRIM_THRESHOLD_=131072` | glibc | set | Keep host memory small. |

Diagnostics that do not change the output: `P36_MTP_TIMING=1` (per speculative
cycle: draft, verify, commit, waits), `P36_VK_PROF_KERNEL=1` (GPU time per
kernel at exit), `HR_COPYRUN_LOG=1` (one line per copy window),
`P36_PREFILL_PROF=<n>` (kernel table per prefill call).

## Copy-run

Coding agents often repeat text that is already in the context: they rewrite a
file with a small change, or quote old code in an edit call. When the output
has followed a block of the context for a while (by default the last 12 tokens
match and the copy has held for 64 tokens), the engine proposes the next 32–256
tokens from that block and verifies them in one batched prefill pass instead of
one MTP window at a time.

- Every proposed token is checked against the model; only the tokens the model
  agrees with are kept. Sampled decoding uses exact rejection sampling.
- The batched path accumulates in FP16 where decoding uses FP32. Greedy output
  can therefore differ from plain decoding at a near-tie, usually at most once
  per copy-heavy answer (typically where the copy ends).
- New code is unaffected (no copy is proposed).

## Benchmarks

All numbers: one BC-250 under CachyOS, HOTROD-CODER v1 (BCQ), MTP 5,
`-ctk q8_0 -ctv q4_0`, GPU clock pinned at 2,000 MHz with the governor unless
noted. Decode t/s is the server's decode rate for the answer (prefill
excluded); prefill t/s is prompt tokens per prefill second.

**Bank-free profiles** (engine of 14 Dec 2026 with the same kernels and the
bank-free path; this tree adds the 128K ladder and prefill switches on top).
Prompt: C source plus the task "write an ISO-8601 duration parser", a unique
nonce at the start (no prefix-cache hit), 300 output tokens, greedy; sampled =
temperature 0.6, top-k 20, top-p 0.95, seed 5.

| Profile | Prompt tokens | Decode greedy | Decode sampled | Prefill |
|---|---:|---:|---:|---:|
| 32K | 917 | 149.1 | 127.2 | 768–1,073 |
| 32K | 8,123 | 124.3 | 118.6 | 923–991 |
| 32K | 14,216 | 127.8 | 116.5 | 918–966 |
| 32K | 24,150 | 123.4 | 124.0 | 913–942 |
| 64K | 917 | 145.6 | – | 783 |
| 64K | 8,123 | 119.6 | – | 896 |
| 64K | 27,474 | 119.1 | – | 832 |
| 64K | 60,618 | 102.9 | – | 716 |

**Copy-run** (128K bank profile, 2,000 MHz, same process with copy-run
toggled, order off-on-on-off): rewrite a 2,154-token C file with one small
change (~2,100 output tokens): greedy 137–161 → 341–344 t/s, sampled
133 → 310 t/s; 95 % of the output tokens came from copy windows. Agent `write`
of a whole file (8 tasks): 170–179 → 326–340 t/s. Agent `edit` with small
functions: unchanged.

**128K banks with `HR_LADDER=1` and `P36_PF2K=dqxp`** (through our service,
governor not pinned, 300 output tokens): decode 144 t/s at 1K, 121 at 8K, 95 at
32K; prefill 748 t/s at 8K, 751 at 16K, 510 at 32K. At 82K (pinned): 75 t/s.

**Prefill** of a 2,079-token prompt on the 128K bank path (chunk 512, n-gram
table in page cache, 2,000 MHz): 1,066 t/s; with `P36_PF2K=sdqpx` 1,124 t/s.

### Reproducing

1. Pin the GPU clock with the governor (see the hardware notes) and check it
   during the run: in `/sys/class/drm/card*/device/pp_dpm_sclk` the `2000Mhz`
   level must be the one marked `*`.
2. Start one server per profile with the commands from `INSTALL.md`; add
   `P36_MTP_TIMING=1` to see the speculative cycles.
3. Send each prompt once to warm the n-gram table, then measure with a new
   nonce at the start of the prompt so nothing comes from the prefix cache.
4. Read `timings` / `usage` of the response; compare decode and prefill
   separately and never mix copy workloads (rewrites, quoted code) with new code.
5. For A/B comparisons inside one process use the `*_SWITCH` files and an
   ABBA order.

The `p36-bench` harness from PreonStar (`make p36-bench`) also works with this
model for plain decode/prefill numbers.

## Known limitations

- Built and tested only for the BC-250 (RDNA2 `gfx1013`, 40 CUs, RADV) and
  HOTROD-CODER v1 (BCQ). Other BCQ models of the same layout work in the
  bank-free profiles; the 128K bank plan accepts only HOTROD-CODER v1.
- One request is generated at a time.
- Speculative decoding (MTP), copy-run, split-K and `P36_PF2K=s` can change
  greedy output at near-ties compared with plain one-token decoding.
- The 128K bank profile was not part of the clean-install test.
- `-march=native`: build on the machine that runs the server.
- Not included: our request router (model switching, clock control while
  requests are pending, request normalization for several clients), our
  agent launchers and our benchmark scripts. The server works without them;
  you set the governor yourself and talk to `p36-server` directly.
