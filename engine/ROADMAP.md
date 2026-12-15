# Roadmap

To-dos at a glance. Details, measurements and acceptance criteria live in
`roadmap/`. Performance verdicts still go to `karpathy/AlreadyTried.md`.

## f16 attention — [roadmap/attention-f16.md](roadmap/attention-f16.md)

- [x] Step A: f16 K/V staging in prefill FA LDS (`670febe`, default on)
- [x] Step B: packed-f16 PV math (`96a78f5`; kernel -10%, MoE +1.45% at 8k)
- [ ] Step C: packed-f16 QK math — **delayed**: f16 products push error > 2e-3 for a -7% kernel; needs an f32-accumulating dot2
- [x] Step C.1 (`78bb5d6`): dense gqa6 VGPR relief — 2 rows/lane: 256→128 VGPRs, kernel −11..−14%, bit-identical; whole model +0.4% at 16k
- [x] f16 K/V staging in `attn_decode_fa` (`4328c72`, default on; kernel −19% MoE 32k / −33% dense 16k, MoE 16k decode +2.13%)
- [x] Whole-model prefill at 16k+ (`724f250`; dense 0..16k attention 13.1% of GPU; MoE Axion `0..16k` +6.33%, `16k..32k` +12.87%)
- [x] NLL check on the other FA-path models (`a343f1a`; `Apex`, `Ornith`, `Qwen3.6-35B-A3B`: 0 non-finite, drift in line with f32 reorder control)
- [x] Update README long-context table (`532c53d`; Axion 8k/16k/32k prefill 803/690/537 t/s, decode 82.6/76.6/64.9 t/s)
- [ ] Confirm `v_fma_mix_f32` in the ISA
- [ ] Double buffering (low value; revisit if load time grows)

## Workload-specific MoE expert pruning — [roadmap/moe-expert-pruning.md](roadmap/moe-expert-pruning.md)

- [ ] Complete the routing profiler (resident path, router weight, mergeable)
- [ ] Diagnostic expert mask `P36_MOE_EXPERT_MASK`
- [ ] Offline pruning tool `gguf-tools/prune-experts`
- [ ] Engine audit for `expert_count != 256`

## Decode synchronisation — `karpathy/AlreadyTried.md` (2026-11-17 hazard barrier)

- [x] Hazard barrier carries TRANSFER masks only when a copy is pending (`6c5f966`; +3.98% MoE / +1.35% dense decode)
- [x] Dst-only barrier form (`234b660`; 1.90 vs 2.25 us/barrier; +1.55% MoE decode) — relies on GFX10 L2 coherence, re-check after Mesa upgrades
- [x] Last-workgroup ticket on the MoE down sum — **rejected**, -2.14% decode (per-workgroup atomic costs more than the 80 barriers it removes); router matvec -> top-k ticket untried
- [x] Counter-chained dispatches / persistent per-layer kernel / router ticket — **rejected by probe** (25 / 6.5 / 27.7 us per link vs 3.7-4.3 for dispatch + barrier)

## Decode kernels

- [x] Q4_K decode at 1 row per workgroup (+1.37% MoE decode, bit-identical; dense neutral)
- [x] IQ3_XXS MoE down sum-decode on the gate/up lane map (+4.70% MoE decode, reordered sums, NLL-checked)
- [x] Q3_K down: bytes preloaded + 4 rows per workgroup instead of the lane map (-60% kernel, +0.72% MoE decode, bit-identical)
- [x] IQ3_XXS MoE down sum-decode, 4 rows per workgroup sharing activations (+4.20% MoE decode, bit-identical)
- [x] Activation sharing for the IQ2_S / IQ2_S+IQ2_XXS gate-up decode kernels (+1.76% MoE decode, bit-identical)
- [x] `add_rms_norm_q8_k` fp64 divisions on one wave (-30% kernel, +0.78% MoE decode, bit-identical)
- [x] Decode after a chunk-1024 prefill 23% slow: scratch pool kept prefill-sized buffers, decode allocated host memory every token — fixed (decode 76 -> 99 t/s at chunk 1024, bit-identical)
- [x] Same fp64 hoist in the other small decode kernels — **closed**, no second case (route_reduce is latency, not fp64: 64-thread groups 0%, native fma -7% kernel)

### Next decode items and their gates

Every item: a kernel-level win in a 63-token `P36_VK_PROF_KERNEL` window (2 runs
per arm, same binary or `P36_SHADER_DIR`), then `bench_ab.sh` 3 interleaved reps
(ctx 1024, gen 64) with clean decode separation; stop and reject on a >5% first
pair. **Bit-identical** items need byte-identical `--dump-logprobs` vs HEAD on
Axion + one more NanoPlus file; `5008064` and `582e1ff` were kept on kernel win +
clean separation with the decode median under 1.25% (**owner to confirm** that
as the bit-identical gate). **Reordered-sum** items also need the frontier NLL
check (`3ade95c` protocol) and the 1.25% median. No LFM2 runs; 14 GB MiniPlus
files only with memory headroom.

- [x] Fuse `moe_down_route_reduce` into `ffn_tail` — 40 dispatches/token removed (`moe_down_route_reduce_tail`, −20.7% combined kernel GPU time, +0.65% Axion decode, 6/7 pairs positive, bit-identical on Axion + Qwen3.6)
- [ ] IQ3_XXS gate/up decode, 4 rows per workgroup — 4 layers on every NanoPlus file, 175 us/token at ~148 GB/s, est. −15% kernel. Gate: bit-identical; kernel win only (≈0.2% decode is below A/B resolution).
- [ ] Q3_K gate/up decode, preloaded bytes as `582e1ff` — 20 layers on MiniPlus, 8 on LFM2.5. Gate: bit-identical. **Blocked:** no runnable test model (LFM2 off-limits, MiniPlus has no memory headroom); needs an owner call.
- [ ] IQ2_S / IQ3_S down (Qwen3.8-IQ2_M: 37 / 3 layers) — preloaded bytes first (bit-identical gate); the lane map only if that falls short (NLL gate).
- [x] Q4_K trunk decode — read precomputed `q8_K` `bsums`, `unpackHalf2x16` d/dmin, direct word scale unpack, stream `q8` words for `ROWS=1` (`dense_q4k_decode_r1` −16.1% kernel, Axion decode **103.89 → 108.34 t/s, +4.28%**, clean separation, bit-identical on Axion + Qwen3.6)
- [x] `matmul_f32_fast` decode 4× unroll (router `256×2048`, shared gate `1×N`, `ssm_alpha/beta`) — −44.1% kernel (`43.7 → 24.4 ms`), Axion decode **108.77 → 110.44 t/s (+1.54%**, clean separation, bit-identical on Axion + Qwen3.6)
- [x] `router_topk` single-wave64 zero-barrier + parallel lanes `0..7` `exp`/`ddiv` — −40.5% kernel (`13.0 → 7.7 ms`), Axion decode **110.21 → 110.55 t/s (+0.31%**, 4/5 pairs positive, bit-identical on Axion + Qwen3.6)
- [x] Q6_K trunk/lm_head decode (`dense_q6k_decode.spv`, `-DP36_Q6K_ONLY=1`, branchless `uint16_t` loads + precomputed `q8_K` `bsums`, `48 VGPRs`, `20` subgroups/SIMD, `3.0 KB` vs `21.8 KB` uber-shader) — kernel **264.5 → 243.8 ms (−7.9%)**, MiniPlus-R2 2k decode **78.17 → 78.92 t/s (+1.14% median, 3/3 pairs positive, clean separation `min 78.77 > max 78.18`, byte-identical)**
- [x] `inkling2_attn_decode` long-context speedup (`blk32` 32-token contiguous KV blocks `[slot>>5, kvh, slot&31]` for full-attention layers + `far_split` fast path + `Q4_1` IEEE-754 `0x64006400` f16 unpack/`v_pk_fma_f16` Q·K/`v_fma_mix_f32` P·V + rescale-only `[[branch]]` + `4.6 KB` LDS + `wave32`) — 32k kernel **160.6 → 116.4 ms (−27.5% total, −34% full-attn, marginal 16k→32k bandwidth 158 → 265 GB/s)**, 32k no-profiler decode **68.37/68.12 → 71.28/70.68 t/s (+4.0%, clean separation)**; 8k–16k frontier NLL bit-exact (`dNLL +0.0000`, `17/17` top-1, `0` non-finite), `Q8` 16k decode `8/8` match, verbatim 19k needle recall on `Q4_1`
- [x] Q4_K decode shape-aware row count (`out_dim >= 4096 || (out_dim >= 2048 && in_dim <= 512) → 4 rows`, else 1 row) — `2048×8192` −8.6%, `512×2048` −7.4%, Axion decode **109.44 → 111.78 t/s (+2.14%**, 5/5 pairs positive, bit-identical on Axion + Qwen3.6)

## Prefill kernels

- [x] `inkling2_attn_prefill` `BQ=16` (512 threads = 16 half-waves, 2 WGs/CU = 1,024 threads/CU, `64 VGPRs`, `28.2 KB` LDS, `16` subgroups/SIMD, 2× less KV DRAM reads & dequants, direct `kvq4_u2` packed-f16 unpack, `blk32` contiguous full-attn `FETCH_TILE`) — clock-normalized kernel **−9.1% at 16k**, **−7.2% at 32k** (`14.35 s`); thermally-settled 32k prefill **542.95/543.22 → 549.63/573.72 t/s (+1.2–5.6%)**; combined Lever D+A at 64k (`ctx=65536`, `gen=128`): prefill **448.0 → 453.0 t/s (+1.1%)**, decode **59.36 → 64.06 t/s (+7.9%)**; 8k–16k NLL **1.9616** (`med dNLL -0.0000`, `9/17` better, `0` non-finite)
- [x] Inkling-2-Mini affine `Q4_1` KV cache default (`80 B/head` = `640 B/row`, `inkling2_{conv_kv_store,attn_decode,attn_prefill}_q4.spv`; `P36_INK_KV_Q8=1` / `P36_INK_KV_F16=1` overrides) + fixed `core_04` Inkling-2 KV estimator — **−41.2% KV VRAM** vs `Q8` (**−68.8%** vs `F16`; 32k context buffers `1,425 → 614 MiB`), neutral speed at 32k (`539 vs 540 t/s` prefill, `68.2 vs 68.3–69.0 t/s` decode), real 8k–16k NLL **2.0108** (`med dNLL -0.0000`, `9/17` better, `17/17` top-1 match, `0` non-finite) + verbatim 19k needle recall
- [x] `dense_q6k_mmq` (specialized 256-thread `64×128` `4×4` wave32 Q6_K MMQ, `uint16_t` loads, pre-scaled `q6_ds`, `VGPRs 96→64`, `Subgroups/SIMD 8→16`, bit-identical `max_abs = 0`) + `matmul_q8_0_mm_f16` (token-packed 256-thread `128×64` `4×4` wave32 Q8_0 MM, `VGPRs 120→64`, `Subgroups/SIMD 8→16`) — clock-normalized at 16k on MiniPlus-R2: `dense_q6k_mmq` **−17.3%** (`2,957.9 ms`), `matmul_q8_0_mm_f16` **−30.3%** (`942.0 ms`), combined **−4.25% total GPU time**; 2k prefill **729.6 → 758.2 t/s (+3.9%)**, steady-state `16k→32k` **467.3/473.5 → 480.5/481.0 t/s (+1.6–2.8%)**; real 8k–16k NLL **1.9582 vs ctl 1.9723** (`12/17` better, `0` non-finite), closer to `--quality` f32 on both MiniPlus-R2 and Sage (Qwen3.6)
- [x] `inkling2_attn_prefill` LDS aliasing (3 WGs/CU, 84 VGPRs, 18.9 KB LDS) + 8-byte `uvec2` `sh_kv` + pre-decoded `V` + 8-key packed-f16 `P·V` (`v_pk_fma_f16`) — kernel **5,222 → 4,429 ms (−15.2%)** at 16k on MiniPlus-R2; `16k→32k` prefill **+4.9–5.0%** (`436.2/425.1` → `452.3/446.0 t/s`), real non-repeating 8k–16k NLL **1.9723 vs ctl 1.9966 / f16ref 1.9835** (`17/17` top-1 match, `0` non-finite)
- [x] `matmul_bf16` 8-token prefill build (`matmul_bf16_t8`, `P36_VK_BF16_T8`, bit-identical): one workgroup per (row, 8 tokens) instead of per (row, token), kernel 272.3 -> 115.9 ms, Inkling-2 GSQ-RCO-IQ3_S prefill **681.43 -> 725.65 t/s (+6.49%**, clean separation), MiniPlus-R2 null control -0.33%, frontier logits md5-identical at 2k/4k/8k
- [x] `moe_down_gemm` `BM=128` (8-row × 2-slot tile, 64 VGPRs, 10.7 KB LDS, 16 waves/SIMD) + aligned 16-bit IQ3_XXS/Q3_K loads — `moe_iq3xxs_down_gemm` −7.8%, `moe_q3k_down_gemm` −21.1% (combined −9.6%), Axion 4k chunk-1024 prefill **1039.93 → 1060.95 t/s (+2.02%**, 4/5 pairs positive, bit-identical on Axion c1024/c64 + Qwen3.6)
- [x] `dense_kquant_mmq` transposed `buf_b` (`B_STRIDE=64`) + swizzled `f16vec4 buf_a` + `uvec4 b16` + aligned Q4_K word loads — VGPRs 120→96, LDS 15.9→14.8 KB, `dense_kquant_mmq` −8.5% (Q4_K −8.9%, Q6_K −4.3%), Axion 4k chunk-1024 prefill **1052.55 → 1079.75 t/s (+2.58%**, 4/5 pairs positive, bit-identical on Axion c1024/c64 + Qwen3.6)
- [x] `recur_conv_silu_decode` hoisted `k[4]` + 32-token Y-tiled prefill (`gy=(n_tok+31)/32`) + `cache_conv` copy — kernel **83.0 → 22.4 ms (−73.2%)**, Axion 4k chunk-1024 prefill **1073.18 → 1090.86 t/s (+1.65%**, 4/5 pairs positive, bit-identical on Axion + Qwen3.6)
- [x] `recur_norm_gate` single-wave64 zero-barrier + single `state[]` load (`width==128`) — kernel **53.6 → 16.8 ms (−68.7%)**, Axion 4k chunk-1024 prefill **1082.29 → 1092.63 t/s (+0.96%**, bit-identical on Axion + Qwen3.6)

## Qwen4-35B-A3B (`qwen4exp`) — run log `q36-runs/qwen4-a3b/PLAN.md`

- [x] Load + run on Vulkan: 4-stream hyper-connections, layer-1 n-gram PLE (table stays CPU mmap), sigmoid GDN gate, `output_hc` head; greedy parity vs llama.cpp (`tests/qwen4_parity.py`), Qwen3.6 bit-identical
- [x] Vision mmproj support (`qwen3vl_merger` sidecar, 27-block ViT 1152/16×72/4304 + 2×2 merge): `p36_forward_tokens_vulkan_into` accepts vision embeddings for qwen4exp (PLE still keys on the real `image_pad` ids), qwen3vl preprocessor matches the mtmd `smart_resize` budget (8..4096 merged tokens, round-half-even, 8192-px floor); greedy OCR parity vs llama.cpp on the ticket fixture (`q36-runs/qwen4-a3b-vision/`)
- [x] GPU-resident qwen3vl ViT encode: sidecar weights uploaded once into a resident buffer (F16 matrices read from it via `p36_gpu_vision_matmul_f16_tensor` instead of per-call pread), whole ViT + merge + projector batched in one command stream with new `vision_ops` ops 6–9 (fused-qkv bias+split-half M-RoPE, bias/residual add, CLS-less merge, align-corners position-embedding bilinear) and a Wave64 LDS-tiled `vision_attention_hd72` kernel — 1000×800 image encode **16.9 → 2.67 s (6.3×)**, per-image LLM prefill unchanged (1.34 s), staged host path kept as the memory-tight fallback; exact greedy OCR parity retained (`q36-runs/qwen4-a3b-vision/encode-gpu.json`)
- [x] MoE f32 path for IQ2_S/IQ2_XXS/IQ2_S experts + parallel, `MADV_WILLNEED`-prefetched PLE fetch — pp1536 **148 → 604–631 t/s**, tg128 **49.6 → 86–88 t/s** (llama.cpp 842 / 68)
- [x] Fold the hyper-connection combine into the following `hc_norm` (`qwen4_hc_combine_norm`, one pass, 81 fewer dispatches per forward) — **bit-identical but rejected on wall decode, reverted**: full frontier logits md5-identical vs `f7292b5` on Qwen4 and Sage at 512/1536 and its own GPU time is lower (`hc_combine`+`hc_norm` 52.0 → 37.4 ms per 1536-token chunk, 15.9 → 13.2 µs per pair at decode), yet tg128 lost 0.8–1.1% in three 3-pair experiments (18 runs, every base run above every fused run, order-independent). The dispatch/queue path, not kernel time, sets decode here
- [ ] Drop the padded third 128-row tile of the HC down GEMM — **tried and rejected, reverted** (`ac7eb39`): the 4-row kernel re-read the activation vector per row and the weight rows per token (~5.4 GB DRAM per 512-token chunk, 69.7 ms) and slowed the 256-row GEMM (62.8 → 79.2 ms); the padded tile is free while its 24 WGs fit 40 CUs. Retry only with 64-token tiling and `gx*gy > CUs`
- [ ] int8-dot HC matmuls (267 ms / 1024 tok, lossy); fold `hc_mean` into `hc_up`; overlap PLE fetch with layer-0 GPU work; **find where decode's ~1.1 µs/mix overhead goes** (1428 dispatches/token, yet 81 fewer dispatches made decode slower)
- [ ] PLE state in spec rollback and KV disk save; QSA sparse attention past 2048 tokens

## Server & telemetry

- [ ] `p36-server` MTP speed reporting & telemetry fixes (`src/server/server_16_generate_job.inc`, `src/server/server_14_telemetry.inc`):
  - Stop charging `p36_session_rewind` (on early block stop / drafted EOS where `kept < ntok`) into `j->req.decode_s`, `timings.decode_ms`, final `log_decode_progress`, and `/metrics` `tokens_predicted_seconds_total` (on GGUF MTP where `spec_tail_valid` is false, this includes a full context re-prefill); also validate/enable cheap `spec_tail_valid` rewind on GGUF MTP
  - Move `log_decode_progress` (`completion >= next_decode_log`) out of the per-token `ti < ntok` speculative-block loop so mid-block 50-token crossings don't skew `chunk=` / `avg=` or produce bogus microsecond-interval `chunk=` rates on the final log line
  - Hold `s->inference_mu` around `p36_session_eval_speculative_argmax` (matching `server_eval_token`) to prevent `/metrics` and `/slots` scrapes from racing on `checkpoint.len` or counting an uncommitted drafted EOS; expose real `speculative` / `speculative.types` state in `/slots`

