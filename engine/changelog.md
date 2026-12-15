# Changelog

## 2026-12-08

### Qwen4 disk KV checkpoints (GGUF + BCQ), deterministic QSA top-k, BCQ vision

- **Qwen4 checkpoints carry the full session state:** the disk/staged payload
  saved only the Qwen3.5 layout (full-attention KV, GDN conv/state), so a
  restored Qwen4 session resumed with another prompt's PLE conv history, QSA
  pooled index keys and MTP KV (logits off by up to `6.3`; GGUF NanoPlus V3 and
  BCQ alike). A `Q4ST` section now adds PLE state, last-row residuals, QSA
  pools/tails (+ MTP layer) and MTP KV; one walker sizes, writes and reads it.
  Qwen4 KV keys are salted (`qwen4-state-v1`) so old-format files are never
  matched. New `tests/test_payload_roundtrip`: bit-identical continuation after
  restore on BCQ (with/without MTP), GGUF Qwen4 and Axion (payload unchanged).
- **Deterministic QSA top-512 selection:** `qsa_topk.comp` compacted with
  `atomicAdd`, giving a run-dependent block order and a racy tie pick, so Qwen4
  sparse attention (`> 2048` tokens) varied by up to `2.8` logits run to run.
  Ordered prefix-scan compaction makes replays bit-identical at the same speed
  (BCQ decode `96.2–96.9` vs `95.7–96.3 t/s`, ctx 4K–8K).
- **BCQ model directories:** the KV fingerprint read a directory as size
  `LLONG_MAX` with failed reads, so every BCQ model shared one cache identity;
  directories now hash each file. `--vision` was silently ignored for BCQ (the
  sidecar load ran after the BCQ early return) and now loads; BCQ rejects
  `--directional-steering` instead of ignoring it.
- **Qwen-VL vision weights no longer pinned on the GPU:** the resident mmproj
  copy (`586 MiB` for the Qwen4 `Q8_0` sidecar) stayed in GTT from the first
  image until shutdown. It is now released after each encode and re-uploaded
  with readahead hints (the mapping is `MADV_RANDOM`, which faulted the copy in
  4 KiB at a time). BCQ + MTP + vision at 64K: MemAvailable after an image
  `~0.6 → ~1.2 GiB`; image requests `2.0 s` each (was `4.4 s` first, `0.74 s`
  after; NVMe re-read ~0.8 GB/s). Inkling-2 vision is unchanged.

## 2026-12-02

### Inkling-2-Mini native batched decode, disk KV checkpoints, vision batching & `chunk=2048/4096` (PRs #1–#5)

- **Native 2–4 row Inkling batched decode (PR #1, #2, `2668f01`):** Added
  `p36_inkling2_sessions_eval_batch_vulkan` with multi-row MoE, dense `Q4_K` /
  `Q8_0` pair, loop controller, merged `clip_qr` / `moe_down_reduce_conv`, and
  batched `blk32`/wave32 decode attention + combine kernels, plus byte-range
  Vulkan hazard tracking (`96` ranges). Added missing `IQ1_S` / `Q2_0` cases in
  `p36_gpu_inkling2_moe_ffn_decode_batch_tensor` (`GSQ-RCO-IQ3_S` `K=2` passes
  natively at `92.7 t/s`) and fixed `tests/test_inkling2_batch_kernels` to
  validate finite outputs across `Q4_1`, `Q8`, and `F16` KV (`max_ulp=0`). On
  BC-250 (default `Q4_1` KV), `NanoPlus-V2.1` scales to `109.2 t/s` (`K=2`,
  `+26%`) and `126.3–127.1 t/s` (`K=4`, `+51%` vs ordered); `MiniPlus-R2` hits
  `121.5 t/s` at `K=4`.
- **Vision sessions in native Inkling batch (PR #4):** Allowed Inkling vision
  sessions in the native 2–4 row batch (`P36_INK_BATCH_VISION=0` kill switch),
  cutting 3-image + 1-text warm round time by `18.5%` (`6.12 s` vs `7.51 s`).
- **Disk KV checkpoints for Inkling (PR #3):** Fixed `p36_session_payload_bytes`
  `swa_cap` mismatch (`2048 → 1024`, eliminating `50 MiB` `Q4_1` / `85 MiB` `Q8`
  header inflation on checkpoints `> 1024` tokens) and updated
  `kv_cache_try_load_text` to pick the longer of exact vs reasoning-stripped
  prefix matches.
- **Prefill chunk hard clamp lifted to 4096 (PR #5):** Lifted Inkling's runtime
  prefill cap from `1024` to `4096` and updated the SWA ring commit to copy only
  the trailing `swa_kv_cap` rows when `rn > 1024`. With
  `P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048`, frontier logits are
  bit-exact (`1024 == 2048 == 4096`) and prefill improves `+7.6%` to `+14.0%`
  (`MiniPlus-R2`: `793 → 859 t/s` at 2k, `559 → 602 t/s` at 32k;
  `NanoPlus-V2.1`: `799 → 827 t/s` at 2k, `550 → 591 t/s` at 32k;
  `MiniPlus-V2.1`: `775 → 848 t/s` at 2k, `715 → 815 t/s` at 4k).

### Inkling-2-Mini `Q4_1` KV cache default & long-context attention (`c8ac8f8`..`08b0010`)

- **Affine `Q4_1` KV cache default (`75ccafb`):** Inkling-2-Mini now defaults to
  affine `Q4_1` KV (`80 B/head` = `10 KiB/tok` full-attention + `50 MiB` fixed
  SWA; `-41.2%` KV VRAM vs `Q8`, `-68.8%` vs `F16`, raising BC-250 `MiniPlus-R2`
  safe max context from `~40K` to `~128K` / hard `~160K`). Override via
  `P36_INK_KV_Q8=1` (or `P36_INK_KV_Q4=0`) and `P36_INK_KV_F16=1`. Fixed
  `core_04` Inkling-2 context-memory estimation to use active KV row bytes.
- **Long-context decode attention (`746fbd7`):** Blocked full-attention KV into
  32-token contiguous per-head chunks (`blk32`: `[slot>>5, kvh, slot&31]`, 100%
  cache-line efficiency vs 62.5% strided), added `far_split` fast path,
  IEEE-754 `0x64006400` packed-f16 `Q4_1` unpack (`kvq4_h`), rescale-only
  `[[branch]]` softmax, `4.6 KB` sequential-head LDS epilogue, and forced
  `wave32` on `inkling2_attn_decode`. `MiniPlus-R2` 32k decode kernel
  `160.6 → 116.4 ms` (`-27.5%`, marginal 16k→32k bandwidth `158 → 265 GB/s`);
  no-profiler decode `+4.3%` at 32k (`68.0 → 70.9 t/s`) and `+7.9%` at 64k
  (`59.4 → 64.1 t/s`).
- **Long-context prefill attention (`c8ac8f8`, `08b0010`):** Added LDS aliasing
  + packed-f16 `P·V` (`-15.2%` kernel), then raised query tile `BQ = 8 → 16`
  (`512` threads, `64` VGPRs, `28.2 KB` LDS, `1,024` threads/CU, direct
  `kvq4_u2` unpack, contiguous `blk32` `FETCH_TILE`), cutting kernel time a
  further `-9.1%` at 16k and `-7.2%` at 32k (real 8k–16k NLL `1.9616`, `0`
  non-finite, verbatim 19k needle recall).
- **Dense `Q6_K` & `Q8_0` kernels (`87c1559`, `e28e0af`):** Added specialized
  wave32 `dense_q6k_mmq` (`-17.3%`, bit-exact), token-packed wave32
  `matmul_q8_0_mm_f16` (`-30.3%`), and specialized `dense_q6k_decode` (`-7.9%`
  kernel, `+1.14%` 2k decode, byte-identical).

## 2026-11-30

- **`p36-server` thinking self-loop guard (`45d8fc4`):** Short-period (2..8
  byte) repetition detector over the last 96 bytes of thinking raises
  `repeat_penalty` to `1.1` on first hit and closes thinking if the cycle
  persists another 96 bytes.
- **`p36-server` hardening (`51a6d77`):** Self-pipe signal shutdown, atomic
  temp+rename KV checkpoint writes, verbatim `/v1/completions` tokenization,
  `--nothink` in-band guard, `414` on oversized request lines, hardened JSON /
  base64 / XML tool-call parsing, and Inkling-2 Anthropic `tool_result` + image
  rendering.
- **Inkling-2-Mini `GSQ-RCO-IQ3_S` kernels (`4931f3d`, `a0610a5`):** Added
  `IQ1_S` gate-up and `Q2_0` down MoE kernels plus 8-token-per-workgroup
  `matmul_bf16_t8` prefill (`+6.49%` GSQ prefill, bit-identical).

## 2026-10-23

### Documentation restructured

`README.md` went from 1341 lines to ~195. It is now a front door: pitch,
supported runtimes, requirements, a copy-paste quickstart, the six flags most
people need, three reference numbers, and an index. Everything else moved into
`docs/`, which has its own index:

- `docs/architecture.md`, `backends.md`, `benchmarks.md`, `configuration.md`,
  `server.md`, `agent.md`, `streaming.md`, `models.md`, `testing.md`,
  `troubleshooting.md`, `hardware/bc250.md`.
- BC-250 setup is no longer the assumed default. It is documented as the
  **reference configuration** behind the published numbers, and the generic
  Vulkan path is described on its own terms.
- Benchmarks now explain the harness, the flags that change what a number means,
  the interleaved A/B protocol and its noise floors, and carry a result-table
  template. The published values are labelled reference points measured on one
  board, with the command to refresh them.
- Fixed: stale "QuarkStar" branding, links into sections that moved, and the
  `CONTRIBUTING.md` pointer to the disk KV cache format.

### Renamed q36 -> p36

Sources, binaries, on-disk state and documentation are now `p36`. **This is a
breaking change for existing installs**: state moved from `~/.q36` to `~/.p36`
(with `~/.q36_history`, `~/.q36_agent_history` and `<workspace>/.q36-tmp`
moving alongside) and `Q36_AGENT_CACHE_DIR` became `P36_AGENT_CACHE_DIR`.
There is no automatic migration; see "Migrating from q36" in the README for the
three `mv` commands. The only remaining `q36` strings are the upstream fork
name and the benchmark provenance table that cites it.

### Split the monoliths into fragments

`p36.c`, `p36_server.c`, `p36_agent.c` and `p36_vulkan.c` had grown to
16k/16k/15k/10k lines. Each is now a thin manifest over ordered fragments in
`src/core`, `src/server`, `src/agent` and `src/vulkan`. The fragments are
`#include`d in order into one translation unit on purpose: the build has no
LTO, so promoting a function to its own `.c` file would export it and lose
inlining on the hottest paths. Generated code is unchanged — `p36`,
`p36-server`, `p36-bench`, `p36-agent` and `p36-eval` are codegen-identical
to the pre-split build.

### CI

Added `make check` and a GitHub Actions workflow running it: every binary plus
the test modes that need neither a GGUF model nor a Vulkan device.

## 2026-10-16

- Added `repeat_penalty` (llama.cpp-style multiplicative; request alias
  `repetition_penalty`) to the sampler, the server API and `p36-agent --repeat-penalty`.
- Added `p36-server` startup defaults `--temp`, `--top-k`, `--top-p`, `--min-p`
  and `--repeat-penalty`; explicit request values still win.
- Penalized sampling now restores logits exactly instead of adding the penalty back.

## 2026-09-17

- Added Swift Qwen3.8-27B download support for `ukisai/Swift-Qwen3.8-27B-GGUF`.
- Added `run_swift.sh` with BC-250 Vulkan fast-path settings, embedded MTP,
  and automatic model-sensitive context/cache defaults.
- Added `run_swift_iq4_xs.sh` for the IQ4_XS model.
- Added a bounded dense-weight cache controlled by `P36_VK_DENSE_WEIGHT_CACHE_GIB`
  and `P36_VK_DENSE_WEIGHT_PIN_GIB`. Cache eviction drains all Vulkan work first,
  preventing use-after-free while allowing the 14.6 GiB IQ4_XS model to run on
  the 16 GiB BC-250 memory budget.
- IQ4_XS launcher defaults: prewarming disabled, 7 GiB retained prefix plus a
  reclaimable 2 GiB streaming window. Stream-window Vulkan allocations are
  recycled instead of repeatedly allocated and freed,
  1024-token context, and the same optimized Vulkan kernels as the Swift launcher.
- Updated the README with Swift download and launch instructions.
- Added the `swift-iq3` downloader target and `run_swift_iq3_xxs.sh` launcher
  for the faster IQ3_XXS Swift tier.
- Resumed and completed `Swift-Qwen3.8-27B-IQ3_XXS.gguf` at 11.67 GiB, then
  permanently deleted the unused 14.6 GiB IQ4_XS file to reclaim disk space.
- Verified the IQ3_XXS launcher with Vulkan inspection and a protected text
  generation test: `READY`, 39.92 tok/s prefill, and 21.90 tok/s generation.
- Benchmarked IQ3_XXS with `p36-bench` at 1024 context: 180.27 tok/s prefill
  and 23.01 tok/s generation without MTP; three-position MTP measured 175.21
  and 21.73 tok/s, so the launcher now defaults to one draft position.
- Tested attention span 128 at 1024 and 2048 context; it measured 23.80 and
  19.10 tok/s versus 23.01 and 22.02 tok/s at span 512, so it was rejected as
  an unreliable default optimization.
- Verified `make vulkan-generic -j2`, shell syntax, IQ4_XS Vulkan inspection, and
  a bounded single-token generation smoke test returning `READY` without a
  SIGKILL. The IQ4_XS file was subsequently permanently deleted after the
  faster IQ3_XXS replacement was validated.
- Tested a resident IQ4_XS split-heap experiment, but rejected it: the kernel
  reported 14.6 GiB of active GPU memory and the host OOM killer terminated the
  Codex process. The launcher therefore remains on the tested bounded-cache
  profile, which prevents this recurring crash.
- Enabled parallel host copies for large bounded IQ4_XS weight uploads, using
  the existing worker pool without changing GPU residency or model numerics.
- Rebuilt and retested the bounded profile after this change; the smoke test
  still returned `READY` at about 0.11 tok/s with no SIGKILL. The copy setting
  did not materially change this workload, confirming that dense weight
  turnover—not single-threaded memcpy—is the dominant limit.
- Local reference measurements with the same 1024-token prompt: Qwen3.6
  35B-A3B IQ2XXS reached 53.39 tok/s, Qwen3.8-27B IQ3_S reached 18.93 tok/s,
  and bounded IQ4_XS reached 0.11 tok/s. The first two are the practical fast
  options on this machine; IQ4_XS is capacity/I/O limited by its 14.6 GiB size.

## Karpathy bilevel setup

- Added a versioned Swift target profile under `karpathy/`; its entrypoints now
  delegate inner/outer control, persistent state, and experiment branching to
  the authoritative `~/Karpathy` implementation.
- Added `karpathy/compat_gate.sh`, which serially runs Swift IQ3_XXS smoke and
  Qwen3.5/Qwen3.6 qwen35moe CPU/Vulkan parity with per-process timeouts.
- The inner report finalizer records the gate as evidence and prevents a failed
  compatibility run from being accepted. The outer loop performs preflight and
  postflight gates and defaults to one pass to avoid unattended crash loops.
- The compatibility gate was run successfully on the BC-250: Qwen3.5/Qwen3.6
  `qwen35moe` short CPU/Vulkan parity was `OK`, followed by Swift IQ3_XXS at
  177.84 prefill tok/s and 21.19 generation tok/s, with no lingering GPU
  process.
- Added process-group cleanup for Ctrl-C in the shared Karpathy orchestrator and
  target gate, terminating active model/agent children together instead of
  leaving an orphaned `p36_test` behind.
- Reduced the shared meta-agent provider watchdog to 180 seconds per tier,
  added fallback-stage output, and exposed `KARPATHY_META_TIMEOUT` for faster
  failure when the provider is unavailable.
- Added `KARPATHY_SKIP_META=1` to bypass one scheduled meta audit and start the
  inner pass immediately when persistent cadence state lands on that audit.
- Added a project-local direct DeepSeek provider in `opencode.json`, using the
  current `deepseek-flash` API model (DeepSeek V4.1 Flash) at DeepSeek's
  official OpenAI-compatible base URL, and
  `DEEPSEEK_API_KEY`/`DEEPSEEK_API_KEY_FILE` without storing credentials.
- Added `KARPATHY_PROVIDER=deepseek` support to both shared Karpathy loops.
  Inner and outer runs use `deepseek-direct/deepseek-flash`, target the local
  OpenCode config explicitly, and stop on provider failure unless fallback is
  deliberately enabled outside this default mode.
- Added an outer-loop credential preflight so a missing DeepSeek key exits
  before any compatibility/GPU process is launched.
- Fixed the outer Python entrypoint to propagate preflight and loop failure
  statuses, and aligned the shared fallback regression fixture with the
  mandatory target compatibility-gate contract.
- The DeepSeek launcher now automatically loads the owner-only key file at
  `${HOME}/.config/deepseek/api-key`, so normal runs require no per-session
  export; explicit environment variables still override it.
- The target wrappers now select DeepSeek by default, so the persisted-key
  setup runs with `./karpathy/run_outer.sh` directly; `KARPATHY_PROVIDER=union`
  remains an explicit legacy override.
- Tightened the inner DeepSeek worker: the harness injects target/shared
  previous-attempt snapshots and requires a `LEDGER_CHECK` before source work;
  the direct model is capped at 32K context and 4096 output tokens, with a
  600-second default watchdog to stop open-ended exploratory passes.
- Failed or incomplete worker turns now skip the expensive compatibility gate;
  only a successful turn with a `LEDGER_CHECK` marker can consume GPU time on
  validation.
- Added Linux parent-death signals to the orchestrator and experiment worker;
  abrupt supervisor termination can no longer leave an orphaned DeepSeek agent
  running and consuming tokens.
- Added `--verbose`/`KARPATHY_VERBOSE=1` to both target loops; inner worker
  output now streams live to the terminal while remaining saved to its worker
  log.
- Closed and recorded the interrupted DeepSeek experiment
  `20260917T120056-9e9fa702`: its lane-split `dense_iq3_xxs_mmq` candidate was
  bit-exact but regressed down projection by about 2.7%, and the incomplete
  worker was terminated before its report. The rejected mechanism is now in
  the target `karpathy/AlreadyTried.md` ledger.

## 2026-09-17 — vllm-mxfp4 transfer audit on BC-250

- Created branch `experiment/radiance-transfer-bc250` in the clean Swift target;
  left the separate, dirty `/home/server/p36-opt` checkout untouched. Added
  `tests/benchmark_transfer.sh` to benchmark Swift IQ3_XXS and Qwen3.6 IQ2_XXS
  serially at context 1024, 16 generated tokens, safe per-model prefill chunks,
  and three repetitions by default. It kills an active benchmark on interrupt.
- Profiled both models and tested four shader ideas, reverting all source
  candidates that did not improve end-to-end throughput: 512-thread fused
  add/RMS (Swift kernel 23.64 -> 30.13 ms); integer sign-mask IQ3_XXS decode
  (Swift decode kernel 373.83 -> 407.97 ms); XOR-swizzled IQ3_XXS MMQ staging
  (Swift MMQ kernel 940.28 -> 1309.31 ms). Direct global-table reads in the
  Qwen3.6 MoE gate/up GEMM changed its 128-token kernel time 197.71 -> 194.26
  ms, but three full-context candidate runs were 932.91/913.41/953.56 prefill
  tok/s, not a reliable gain over the 951.38 tok/s single baseline point; it
  too was reverted. The model kernels remain unchanged.
- Safe prefill-chunk sweep at context 1024: Swift 64/128/256 yielded
  96.37/164.73/171.91 tok/s; Qwen3.6 256/512/1024 yielded
  720.58/858.86/951.38 tok/s. Existing defaults (256 and 1024) were best
  among tested safe options.
- Final unchanged-kernel three-run means from the new script: Swift 172.41
  prefill and 22.53 decode tok/s; Qwen3.6 923.48 prefill and 88.01 decode
  tok/s. **Accepted model-speed gain: 0% on both.** These are honest baseline
  measurements, not a claimed vLLM-MXFP4 port: neither model uses MXFP4 and
  the candidate kernel transfers failed the BC-250 speed gate. The existing
  Qwen3.6 CPU/Vulkan parity and Swift Vulkan smoke compatibility gate passed.

### Follow-up after throughput feedback

- Tried wider and narrower IQ3_XXS prefill tiles with matching Vulkan
  dispatch changes. At context 1024, the 256-token tile yielded 166.87
  prefill tok/s and the 64-token tile 161.07 tok/s, both below the 172.41
  tok/s three-run baseline for the 128-token tile. Both were reverted.
- Tested Swift's in-file MTP draft depth 2 over 128 generated tokens: 23.28
  tok/s versus 24.14 tok/s with the existing depth 1. No default change.
- Removing forced unrolling in the IQ3_XXS MMQ shader increased 128-token
  kernel time from roughly 940 to 960 ms; reverted. An eight-row IQ3_XXS
  decode variant matched the existing 24.14 tok/s generation rate over 128
  tokens, so it was also reverted. Restored the original shaders and build.
- No runtime speedup was accepted. The next meaningful step would require a
  larger change to the dominant IQ3_XXS prefill or Qwen3.6 MoE data path,
  with correctness and thermal-controlled end-to-end validation.
