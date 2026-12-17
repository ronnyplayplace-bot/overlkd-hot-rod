# HOT ROD engine notes

This directory is the HOT ROD engine: a fork of
[PreonStar](https://github.com/Trecto34/PreonStar) by Trecto at revision
`7ef48fb` (MIT), tuned for **HOTROD-CODER v2 (BCQ)** and v1, which share one
format, on one board, the **AMD BC-250**. Everything upstream PreonStar can do is still here; this
file covers only what HOT ROD adds. For installation see
[`../INSTALL.md`](../INSTALL.md).

The Git history shows the exact split: the first engine commit is the unchanged
upstream subset, followed by the vendored Vulkan headers, the HOT ROD kernels
and the HOT ROD runtime.

## v1.4.1

Auto enables shared residual loads, small verification kernels, tiled Q8R and Q6R prefill, and smaller down-projection tiles. Gate/up prefill keeps 16-row tiles. The launcher clears inherited HR05_ overrides. Use the launcher defaults for supported combinations. Manual profiles keep their previous settings.

## v1.4.0

The [launcher](../hotrod) enables HR_DYNAMIC_MTP in Auto. The sparse attention index grows in chunks. At a request boundary the engine estimates remaining memory, frees draft weights and scratch space if needed, and preserves the target model's state. HR_ANCHOR_TIER and HR04_IMAGE_CACHE support prefix restoration. The [guide](../INSTALL.md) covers capacity, measurements and rollback.

## v1.3.0

Use the [launcher](../hotrod) for v2 Large. The 128K default enables MTP. The three longer settings enable HR_RESERVE_NO_MTP, HR_KVTIER_REFILL and HR_KVTIER_COMPACT_WANT. The [guide](../INSTALL.md) lists the manual limits and results. The historical configurations below belong to earlier releases.

## v1.2.0 daily profile

Start with the [current launch command](../INSTALL.md#4-start-the-server). The table below includes earlier tuning profiles. Keep their settings separate.

- Set `HR_BCQ_BLOCK_MIB=512` for smaller weight allocations. The default is 2,048 MiB. A single weight may require more than the target.
- For screenshots add `--vision` with the separate Qwen4 F16 projector and set `HR_VISION_STREAM=1`. The 131,072-position text profile allows 65,536 total positions when images are present. Image turns release text prefix snapshots and run without speculation.
- Use an explicit `thinking_budget` within `max_tokens`. Tool schemas with a boolean parameter accept capitalized XML true and false values. [Details and limits](../CHANGELOG.md).
- In v1.2.0 the longer profiles were lab-only. The 1M run reused cached history.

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
| KV tiering to NVMe for full-attention layers (everyday 128K) | `src/core/core_12_cpu_runtime_free.inc`, `src/vulkan/vk_15_qwen4.inc`, `vulkan/qsa_*tier*.comp`, `vulkan/qsa_corecut.comp` | `HR_KVTIER=R,C,K,BAND[,SYNCPF]`, `HR_KVTIER_DIR` |
| Prefix anchor: reuse the state of a repeated request | `src/core/core_18_session_free.inc`, `core_19_mtp_timing_report.inc` | `HR_ANCHOR=1..4` (3 in the everyday profile) |
| n-gram read-ahead per draft token, early GPU submit, 8-row q8r kernels | `src/core/core_15_forward_tokens_cpu.inc`, `src/core/core_19_mtp_timing_report.inc`, `src/vulkan/vk_16_bcq.inc`, Makefile (RN8 variants of the q8r shaders) | `HR_PLE_PREFETCH=3`, `HR_KICK=1`, `HR_Q8R_RN=8` (off unless set; on in the everyday profile; RN8 shaders built by default) |

## Profiles

| Profile | Context | Experts | Command line | Status |
|---|---:|---|---|---|
| 32K bank-free | 32,768 | all resident | `--ctx 32768` | as in v1.0.0-preview |
| 64K bank-free | 65,536 | all resident | `--ctx 65536` | as in v1.0.0-preview; recommended up to 64K |
| **Everyday 128K** (new in v1.1.0) | 131,072 | all resident | `--ctx 131072` + `P36_BCQ_FIXED_KV=0 HR_KVTIER=16384,4096,64,128,1 HR_ANCHOR=3 HR_KVTIER_DIR=<dir on NVMe> HR_PLE_PREFETCH=3 HR_KICK=1 HR_Q8R_RN=8` | our daily service; measured with v1 and v2 |
| 128K banks | 131,072 | 1,224 cold experts moved out | `--ctx 131072` + `HR_BCQ_BANKS=40 P36_BCQ_FIXED_KV=1 HR_LADDER=1` | unchanged; **HOTROD-CODER v1 only** |

Common flags for all profiles: `-ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8
--mtp-draft 5 --mtp-margin 1.0 --lookup-k 0` and `P36_BCQ_FIT=1`
(`--prefill-chunk` 512, or 1024 in the bank-free 32K/64K profiles), plus
`MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072` and `HR_COPYRUN=1`.
The full everyday command is in [`../INSTALL.md`](../INSTALL.md#4-start-the-server).

Memory (BC-250, host `MemAvailable` minimum while serving): 32K ≈ 1.24 GB,
64K ≈ 1.02 GB at 60.6K filled positions, 128K banks ≈ 1.0 GB. KV costs about
10.2 KB per position (only 10 of the 40 layers use full attention; the other
30 are linear attention with constant-size state). More than ~64K without banks
does not fit unless KV tiering (`HR_KVTIER`) keeps only a ring of recent blocks
and a cold cache on the GPU. Everyday 128K profile: lowest `MemAvailable`
673 MB with v2 at 116K filled positions.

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
| `HR_KVTIER` | `R,C,K,BAND[,SYNCPF]` | `16384,4096,64,128,1` (everyday 128K) | KV tiering for the full-attention layers (bank-free profiles only). Units are blocks of 4 positions. `R`: ring, the newest R blocks stay in the KV tensors. `C`: cold cache slots behind the ring; every other block lives only in the tier file. `K`: core, per query only the K best-scored resident blocks are selected by score, the rest of the 512 slots go to the newest resident blocks. `BAND`: wish list, the BAND best blocks per query; missing ones are read in the background (decode never waits for the disk). `SYNCPF=1` (default): prefill chunks wait for their wish list. The ring grows like the normal KV cache, so up to R×4 positions nothing is tiered. Smaller footprint: `4096,4096,64,128,1` with `HR_ANCHOR=1` (more free memory, slower prefill above 64K). |
| `HR_KVTIER_DIR` | directory | a directory on the NVMe drive | Where the tier file goes (default `/var/tmp/hotrod-kvtier`). Must exist and support `O_DIRECT` (not tmpfs). The file is unlinked right after it is opened and grows to at most ~1.4 GiB. |
| `HR_KVTIER_DET` | `0` / `1` | off | Test only: selection independent of what is resident, so greedy output past the ring repeats exactly. Much slower. |
| `HR_ANCHOR` | `1`–`4` | `3` (everyday 128K) | In-memory state anchors (one at the start of the last prefill chunk, the others at prompt ends). A request that repeats a known prefix restores the newest matching anchor instead of prefilling again. `HR_ANCHOR_MIN` (default 2048) is the shortest prompt that gets an anchor. |
| `HR_PLE_PREFETCH` | `1`–`4` | `3` (everyday 128K) | Read the n-gram table pages of each draft token ahead while the draft chain still runs. Values are unchanged. |
| `HR_KICK` | `0` / `1` | `1` (everyday 128K) | Submit recorded GPU work early at two points where the GPU would otherwise idle. Output unchanged. |
| `HR_Q8R_RN` | unset / `8` | `8` (everyday 128K) | Use the 8-row variants of the 3–4-row Q8R decode kernels. Output unchanged. |
| `HR_DRAFT_CORR` | file path | off | Experimental: trained per-depth correction of the MTP draft head. No correction file is shipped; a file trained for one model must not be used with another. Changes the split of verify windows, so greedy output is not byte-identical in general. |
| `HR_FH_ROUTER` | file path | off | Experimental: trained FlashHead cluster router for the draft head. Not shipped. |
| `MALLOC_ARENA_MAX=2`, `MALLOC_TRIM_THRESHOLD_=131072` | glibc | set | Keep host memory small. |

Diagnostics that do not change the output: `P36_MTP_TIMING=1` (per speculative
cycle: draft, verify, commit, waits), `P36_VK_PROF_KERNEL=1` (GPU time per
kernel at exit), `HR_COPYRUN_LOG=1` (one line per copy window),
`P36_PREFILL_PROF=<n>` (kernel table per prefill call), `HR_KVTIER_LOG=1` (tier
state every 64 forwards), `HR_CYCPROF=1` (host time per speculative cycle),
`HR_SPEC_STATS=1` (draft acceptance per depth). Removed in v1.1.0 (no gain in
our measurements): `HR_LENIENT`, `HR_NVME_KEEPALIVE`.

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

### v1.1.0

Measured before the tokenizer fix of v1.1.1 (see the changelog).

One BC-250 under CachyOS, GPU clock pinned to 1,850–2,000 MHz in each
measurement window, chunk 512, `-ctk q8_0 -ctv q4_0`, MTP 5. Each line names its model.

| Test | Model | Result |
|---|---|---|
| v1.1.0 without new switches vs. our previous service engine (greedy, quotes and new code after 9K and 33K, 6 one-off prompts) | v1 | byte-identical 10/10; 140.0 vs 141.6 t/s |
| Everyday 128K profile, 6 short one-off new-code prompts, 300 tokens, greedy | v2 | 176.6 t/s (v1 with default settings: 140–142 t/s) |
| Everyday 128K profile, verbatim quotes from the start of the context | v2 | exact at 9K, 16K, 65K and 116K |
| Everyday 128K profile, prefill of the new part of the prompt | v2 | 803 t/s (to 16K), 773 t/s (to 65K), 712 t/s (to 116K) |
| Everyday 128K profile, agent file-edit tasks (one seed) | v2 | 24/24 |
| Everyday 128K profile, lowest host `MemAvailable` (116K) | v2 | 673 MB |
| Prefix anchor: same 116K request again / last user message changed | v1 | prefill 5.7 ms, byte-identical answer / 0.62 s |
| File rewrite of 2,100 tokens with copy-run and tiering | v1 | 467 t/s greedy, 417 t/s sampled |
| 64K bank-free profile, new code / 8K prompt prefill (previous service build, greedy output reproduced byte for byte by v1.1.0 without switches) | v2 | 164 t/s decode, 976 t/s prefill |
| All speed switches on vs. off in one process at 116K (including an experimental draft correction, not shipped) | v1 | 124.6 vs 119.1 t/s |

### v1.0.0-preview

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

- The `chat_template.jinja` of HOTROD-CODER v1 and v2 is not supported by the
  built-in template evaluator; the server logs this and uses its built-in Qwen
  format. `reasoning_effort` low, medium and high therefore lead to the same prompt.
- Built and tested only for the BC-250 (RDNA2 `gfx1013`, 40 CUs, RADV) with
  HOTROD-CODER v2 and v1 (BCQ). Other BCQ models of the same layout work in the
  bank-free and everyday profiles; the 128K bank plan accepts only
  HOTROD-CODER v1 (with v2: `HR_BANK rejected layer 0 size`). Runs on NVIDIA
  under Linux/Vulkan (RTX 5090, ~50 t/s with v1 and v1.0.0-preview), not
  optimized; Windows is not supported.
- Host memory is tight above 100K in the everyday profile (lowest 673 MB with
  v2 at 116K, 642–736 MB with v1 and the experimental draft correction). Run
  nothing memory-hungry next to the server; the smaller ring
  `HR_KVTIER=4096,4096,64,128,1 HR_ANCHOR=1` keeps more than 1.2 GB free.
- Past the ring (more than 65,536 positions) greedy output is not exactly
  repeatable from run to run (`HR_KVTIER_DET=1` makes it repeatable, slowly).
- Tasks that touch many places at once ("find all callers", "rename
  everywhere") are weaker once the tier is in use: with v1 and many project
  files at 104–114K, 21 of 24 agent tasks passed.
- Parallel tool calls: when a request asks for several tool calls at once, the
  model ends its answer after the first `</tool_call>` (model behavior, not a
  server error). Agents that send one call per turn are not affected.
- Not supported together with `HR_KVTIER`: saving/loading session payloads,
  disk KV cache, multi-session decode, F16 KV, the 128K expert banks,
  `rope_delta ≠ 0`.
- Above 128K: experimental. A 483K-token run worked (86–113 t/s decode,
  prefill 333 t/s, 10 of 13 quotes exact); beyond 64K prefill is limited by the SSD.
- Not measured: a full `HR_KVTIER_DIR` disk, restart after a crash, thinking
  on/off in the everyday profile, v2 agent tasks above 100K.
- One request is generated at a time.
- Speculative decoding (MTP), copy-run, split-K and `P36_PF2K=s` can change
  greedy output at near-ties compared with plain one-token decoding.
- The 128K bank profile was not part of the clean-install test.
- `-march=native`: build on the machine that runs the server.
- Not included: our request router (model switching, clock control while
  requests are pending, request normalization for several clients), our
  agent launchers and our benchmark scripts. The server works without them;
  you set the governor yourself and talk to `p36-server` directly.
