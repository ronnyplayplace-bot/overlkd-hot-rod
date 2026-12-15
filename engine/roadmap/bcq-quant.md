# BCQ — a BC-250-native weight format for Qwen4-35B-A3B

**Status:** P0–P8 complete (2026-12-07, `tests/bcq_bench/RESULTS.md`, model card at `/home/server/bcq-models/qwen4-35b-bcq-short-v3/README.md`).
- v3 pipeline (`bcq/recipes/qwen4_moe.json`: `q8r` attn/shared/HC/router, `q6r` GDN, WHT-32 on BOTH `gate_up` and `down`, adaptive per-expert GPTQ damping, P2-weighted normalized P3 allocation) runs P4 in **~23 min** on the local RTX 3080.
- `allocshort_v2-v3` (`2.67 bpw` experts, ~11.97 GiB GPU weights + 10.13 GiB host-mmap `ple_ngram.bin` → fits **192K ctx** with default Q8/Q4 KV on BC-250): **non-chat KLD 0.118** (reasoning `0.055`, docs `0.066`, code `0.075`, top1 `0.892`).
- `alloc500k_v2-v3` + P5 polish (`2.27 bpw` experts, ~10.2 GiB weights → full **500K ctx**): **non-chat KLD 0.176** (code `0.097`, reasoning `0.107`, docs `0.111`, top1 `0.867`; 40/40 polish layers kept).
- **P6 PASS:** `gguf-tools/bcq_pack.py` packed `short_v3` in 90 s (`11.978 GiB` resident); `tests/bcq_decode.py` verified bit-exact XCOAL decode (`max_abs_diff ≤ 5.96e-7` across all 40 layers + 2,048 experts) and single-layer forward parity at pos 0 & 1 (`rel_err ≤ 2.0e-7` on L0 GDN & L3 IndexedAttn).
- **P7 PASS:** Production `p36` Vulkan runtime (`vk_16_bcq.inc`, `core_bcq.inc`, 2D LDS `f16vec2` GEMMs, GPU-side expert-grouped MoE prefill, fused HC/MoE-tail decode, 1-row-per-WG small-N `q8r`, packed-FP16 `0x64006400` + 2-way pipelined `q6r`/`q8r`, and **Qwen4 QSA sparse attention** with pooled Q8 indexer keys, parallel radix top-512, GQA-8 shared-KV prefill, and 8-span decode). Short-ctx decode jumped `63.9 -> 95.3 t/s` (peak `103.0 t/s`), prefill `186 -> 751 t/s`.
- **P8 PASS (head-to-head vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` on NVMe, BC-250):**
  - **WikiText-2 PPL (`-c 512`, 10,200 tok):** BCQ **`6.9547 ± 0.1854`** vs NanoPlus V3 `7.4121 ± 0.1976` (**-0.457 PPL / -6.2%**, top-1 target acc `57.52%` vs `56.61%`, BCQ wins per-token NLL on `57.2%` of tokens).
  - **`p36-eval --suite hard-smoke` (`--temp 0`, 4K cap):** BCQ **`7/12` passed** (5/6 MMLU-Pro, 2/2 Juliet, 5m) vs NanoPlus V3 `5/12` passed (3/6 MMLU-Pro, 2/2 Juliet, 7m).
  - **Speed (NVMe `p36-bench`):** 2K `674.4 / 93.4 t/s` vs `627.9 / 87.6 t/s` (**+6.7% dec**); 8K `646.8 / 95.3 t/s` vs `679.5 / 85.5 t/s` (**+11.4% dec**); 32K QSA `586.5 / 78.6 t/s` vs `594.2 / 79.4 t/s`.
  - **Long-Context QSA:** **41K needle PASS** (`630.9 t/s` pref, `85.4 t/s` dec); **123K needle PASS** (`560.6 t/s` pref, `71.5 t/s` dec, `13.55 GiB` UMA, 0 OOM); **192K allocation PASS** (`-c 196608`, `14.13 GiB` UMA, `88.8 t/s`, 0 OOM). Next: **P9 (Qwen4 BCQ MTP)**.
- **P9 PASS (opt-in, short & long context):** BCQ MTP (`mtp.safetensors`) + BCQ-native FlashHead draft head + split-K QSA verify + kv-only MTP fill + device-side `tensor_zero`. `--mtp-draft 5 --mtp-margin 1.0` decodes **142.7 / 134.8 t/s** short-ctx (code / prose, +45% / +34% vs 98.1 / 100.4 base) and **117.2 t/s** at 24K needle (**+28.2%** vs 91.5 base, **+47.2%** vs pre-split-K 79.6; 7/7 PASS). 4K MTP prefill GPU overhead is +2.2% (+125 ms; wall -4.6% at 4K, -7.8% at 24K). Non-MTP logits bit-identical; GGUF Sage-A1.5, Axion-35B & Ekbasis-27B bit-identical. Open: pre-existing QSA top-k nondeterminism above 2K (`qsa_topk.comp` atomic compaction). Details `tests/bcq_bench/RESULTS.md` P9.

BCQ is a new container + codec set, in the spirit of LAMQ (LookAtMyQuant) but
designed around the BC-250 (RADV GFX1013, 40 CUs) instead of Apple/CUDA. It is
not a GGUF and not a GGUF type mix.

## 1. Targets

| | 500K build | short-context build |
|---|---|---|
| Max context | 500K | ~32K |
| Resident weights | ~10.2 GiB | ~11.7 GiB |
| Routed experts avg | ~2.37 bpw | ~2.79 bpw |
| Quality (KLD vs BF16, top-64, 0-16K) | ≤ 0.07 | ≤ 0.05 |
| Decode, short ctx | ≥ 100 t/s (120+ after dispatch cuts) | same |
| Decode @500K | ≥ 70 t/s (80-95 if QSA churn is low) | n/a |
| Prefill ≤ 8K | 800-900 t/s (depends on sustained 40-CU clock) | same |

Reference points: LAMQ 11.4 GB = KLD 0.092, LAMQ 14.7 GB = 0.050, LAMQ 19.1 GB =
0.021. p36 + NanoPlus GGUF today: 86 t/s decode, ~630 t/s prefill.
"~100% precision" (KLD ~0.02) does not fit resident in 14.84 GiB; flash
streaming cannot make up the gap on this board (see §2).

Both builds come out of the same pipeline with a different byte budget (§6
P3). Building both is cheap once the pipeline exists: only P3 and P4 rerun.

## 2. Settled facts (do not re-litigate)

| Fact | Evidence |
|---|---|
| No int8 dot product, no cooperative matrix; packed FP16 + `v_fma_mix_f32` is the fast path | vulkaninfo 2026-12-06; `vulkan/inkling2_attn_decode.comp:28-33` already ships the `0x64006400` Q4_1 unpack and `v_fma_mix_f32` |
| 40 CUs, 2000 MHz burst; P0.5 at 40 CU: decode holds 1.9-2.0 GHz, sustained prefill falls to ~1.6 GHz after ~2 min (thermal, 85 C edge) | `RADV_DEBUG=info`; `tests/bcq_bench/RESULTS.md` P0.5 |
| DRAM 437.5 GB/s seq, 53.6 GB/s random | memory `bc250-measured-bandwidth` |
| NVMe link is PCIe Gen2 x2, pread ceiling ~0.8 GB/s | sysfs `current_link_speed`; LAMQ commit `82ceca5` |
| Every weight a token touches must be resident; no per-token expert streaming | the two lines above |
| LAMQ trellis GEMVs sit at ~94 GB/s because they are short of memory-level parallelism, not because of the LUT method | lamq-opt PLAN E27/E28 |
| Decode's fixed gap is dispatch count (1428 dispatches/token); a fused kernel that cut GPU time still slowed decode | `.worktrees/qwen4-lamq/ROADMAP.md:110` |
| QSA indexer budget = 2048 **tokens** = 512 pooled blocks of 4 | llama.cpp `models/qwen4exp.cpp:76` |
| Decode scores only pooled keys; raw indexer keys are needed only until their 4-token block completes | `qwen4exp.cpp:811-879` (`build_qsa_sel`) |
| Qwen4 RMSNorm is `x*(1+w)`; HF stores raw `w`; GDN value head j reads key head j/rep | memory `lamq-container-convention` |

## 3. Memory budget

MemTotal 14.84 GiB. OS + server + scratch ~1.5 GiB (headless helps).

| Item | 500K build | short build |
|---|---|---|
| Main KV, Q4_1 (10 layers × K,V × 2 heads × 256 ≈ 6.4 KB/token) | ~3.0 GiB | ~0.2 GiB |
| QSA pooled keys, Q8 (+3-token raw tail) | ~0.16 GiB | ~0.01 GiB |
| Trunk (~1.73B params: GDN/attn/HC/shared/router) @ ~4.5 bpw, HC/router higher | ~0.95 GiB | ~0.95 GiB |
| Frequency-bucketed LM head | ~0.18 GiB | ~0.18 GiB |
| Norms, indexer, steering, small tensors | ~0.12 GiB | ~0.12 GiB |
| **Routed experts (32.21B params)** | **~8.95 GiB (2.37 bpw)** | **~10.45 GiB (2.79 bpw)** |
| `token_embd`, PLE n-gram table | host mmap / NVMe, not counted | same |

KV stays resident by default. NVMe KV spill is decode-only and only if P0
measures low selection churn; it is never used during prefill unless the
per-chunk selection union is measured to be small (§6 P0.4).

## 4. Format design

### 4.1 Codecs (all decode straight into `f16vec2` for `v_pk_fma_f16`, FP32 accumulate)

| id | Use | bpw (incl. scales) | Decode |
|---|---|---|---|
| `q8r` | router, HC if sensitive | 8.5 | bytes → f16 |
| `q6r` | sensitive trunk (decided by sensitivity scan) | ~6.5 | shift/mask + magic bias |
| `q4h` | trunk, hot experts | 4.25 (g128, f16 scale+min) | `(w & 0x000f000f) \| 0x64006400`, sub 1024, fma |
| `nf4b` | **chosen over `q4h` in P0.3** (-20% error, -5% speed) | 4.125 | 16-entry f16 table in one VGPR, one shuffle per weight |
| `pv25` | warm experts | 2.625 | 2D pair-VQ: 32-entry `f16vec2` codebook across wave32 lanes, one `ds_bpermute_b32` → 2 weights |
| `pv2` | cold experts | 2.125 | same, 16-entry codebook |
| ~~`e8g`~~ | dropped in P0.2 | ~2.06-2.56 | IQ2-style 8D grid ran at 40% / 15% of peak |

`pv*` vs `e8g` is decided in P0 on both bandwidth and quantization error, not
assumed. No bit-planes, no LDS LUT in the inner loop.

### 4.2 Rotation

Random-sign Walsh-Hadamard along K, applied to the weights offline and to the
activation inside the GEMV in registers (wave32 `subgroupShuffleXor`, no
dispatch, no LDS, no barrier). **Updated in P4 v3:** WHT-32 is applied to trunk (`q6r` GDN),
`gate_up`, **and `down`** (P0.3's diagonal imatrix RTN rejected `down` rotation, but held-out
GPTQ sweeps on L0 and L3 proved WHT-32 cuts `down` output MSE by 15–62% across all codecs
and lets all experts share the fixed Gaussian codebook). Per-tensor sign seed stored in metadata.

### 4.3 Layout

- One workgroup = one expert's rows → codec is uniform per WG, no divergence.
- Each layer's experts sorted hot → cold; router rows permuted to match.
  A per-expert `{codec, offset}` table lives on the device: router top-8 →
  dispatch with no host round trip.
- gate+up rows interleaved in one tensor (same input): one dispatch, SwiGLU in
  the epilogue. Down: one WG sums all 8 experts for its output rows.
- Tensors stored in GPU tile order, 64 KiB aligned: load = mmap + one upload,
  no repack.
- Loads are 128-bit per lane with ≥2 outstanding per lane (the E28 lesson).

### 4.4 Container

safetensors files (reuse the parser and Python tooling) plus `bcq.json`:

```
bcq.json                     format version, model config, budget, codec table, per-tensor {codec, group, seed, file, offset}
trunk.safetensors           trunk + head + norms + indexer + router (U8 blobs in tile layout)
experts_LL.safetensors      per layer: packed expert blob + expert table
ple_ngram.bin / embd        host-only tables (keep at Q8/BF16: costs disk, not RAM)
tokenizer.json, chat_template.jinja, config.json
```

## 5. What is needed

| Need | Detail | Status |
|---|---|---|
| Source weights | `Qwen/Qwen4-35B-A3B` BF16 safetensors, 113.6 GB in 33 shards (incl. n-gram table, vision) | download to `/mnt/external/bcq/src`; shards 13/32/33 (layers 3-4 + trunk) already there (HDD has 400 GB free) |
| Local disk | NVMe has **18 GB free**: final BCQ (~12 GB) + scratch need ~30 GB | free space on `/` before P8 |
| GPU | **RTX 3080 10 GB + 32 GB RAM on the pc (owner decision 2026-12-07)**, layer-major per §5.1 | decided |
| GPU budget (rough) | `--fast`: stats pass ~0.5-1 h, GPTQ pass ~1.5-3 h; polish ~0.5-1 h; overnight `--distill` only if gated in | estimate; refine after the first P1 run |
| Calibration corpus | 128K-256K tokens (`--fast`; more only for `--distill`): chat, agent/tool, code, multilingual, long docs; reuse `gguf-tools/imatrix/dataset` + EVAL_DATA sources | assemble |
| Eval corpus | ~32 × 1K tokens (short-bench rule) + 128K/500K needle; held out from calibration | assemble |
| Python | numpy + safetensors on the BC-250; torch + CUDA on the pc | check on the pc |
| p36 work | BCQ loader, codec kernels, fused MoE dispatch, QSA sparse attention, dispatch reduction | §6 P7 |

### 5.1 Running P1-P5 on the local RTX 3080 (10 GB) + 32 GB RAM

Possible for everything except a full end-to-end KL stage, by processing the
model **layer-major** (all calibration tokens through layer L, then L+1), with
one BF16 layer (~1.7 GB) on the GPU at a time, read from mmap'd safetensors.

| Step | Fits? | How |
|---|---|---|
| Teacher top-64 refs (eval, ~32K tokens) | yes | layer-major pass; head applied in chunks, keep top-64 only |
| Stats pass (P1) | yes | 128K-256K tokens in sequences ≤ 2048 (QSA is dense there, so attention is exact); 4 HC streams × 2048 f16 = 16 KB/token → 2-4 GiB per layer boundary in RAM |
| Sensitivity recipe (P2) | yes, slow, once per architecture | per class, layer-major KLD on an eval subset |
| GPTQ pass (P4) | yes | ~10240 experts × 1 codec; Hessians built per layer (per-expert gate/up 2048² f32 = 16 MiB, in expert batches) and dropped |
| Polish / blockwise distillation (P5) | yes | per layer: student layer + stored teacher in/out; teacher and student streams kept in lockstep |
| End-to-end KL | no (student ~11 GB > 10 GB VRAM) | skip, or rent an 80 GB GPU for ~5-10 h only if blockwise misses the KLD gate |

Notes: cold experts see few routed tokens (1M tokens → ~32K average, a few
hundred for the coldest), so blend their Hessian with the layer-level one
(dampening). Checkpoint after every layer: the pc's NVIDIA driver has a known
freeze (env.pc.nvidia notes), and a lost run must cost one layer, not a day.

## 6. Step by step

Each phase ends at a gate. Commit each kept step with its evidence (AGENT.md).

### P0 — microbench + measurements on the BC-250 (decides the codec, ~2-3 days)

Status 2026-12-06 (details in `tests/bcq_bench/RESULTS.md`):
- P0.1 PASS: top 20% of experts take 61% of selections.
- P0.2 PASS with the coalesced-x layout (XCOAL): `q4s` 85%, `pv2` 78% (1283 Gw/s),
  `u2` 73%, `pv25` 76%, `n2` 58% of 437.5 GB/s at true bpw; IQ2 kernels in p36 today
  run ~40% / ~15%. The packer must emit the XCOAL k order. `e8g` dropped (the IQ2
  path measured above).
- P0.3 done: `nf4b` over `q4s`, `pv2` over `u2`/`n2`, one pv2 codebook per tensor,
  WHT-32 on trunk/gate_up and none on down; `pv25` sits on the pv2-nf4b log chord.

0.1 Routing skew: run p36 qwen4exp (NanoPlus) with the expert profiler
(`P36_VK_STREAMING_EXPERT_PROFILE`, add weight accumulation, see
`roadmap/moe-expert-pruning.md`) over ~200K tokens of the calibration mix.
Output: per-(layer, expert) selection count + routing-weight mass.
**Gate:** top 20% of experts carry ≥ 35% of routing mass, or the tiering
in §4.1 is pointless and the budget goes uniform.

0.2 One parameterised GEMV shader (`vulkan/bcq_gemv.comp`) for `q4h`, `nf4b`,
`pv25`, `pv2`, plus the existing IQ2_S/IQ2_XXS kernels, at shapes 1024×2048
(gate+up), 2048×512 (down), 8192×2048 (trunk). 128-bit loads, ≥2 in flight
per lane. Report GB/s vs 437.5.
**Gate:** `q4h` ≥ 70%, best 2-bit tier ≥ 60%. Otherwise redesign before P1.

0.3 Rotation block size: on real Qwen4 expert/trunk weights (dequantised from
the BF16 shards, numpy), quantise with each codec after block-32, block-256 and
full WHT. Report weighted MSE (imatrix-weighted). Also time block-32 in-register
WHT inside the GEMV.
**Gate:** pick the smallest block within 5% MSE of full width.

0.4 QSA behaviour at 128K (needs a minimal QSA path or llama.cpp instrumentation):
per-decode-token selection churn (new blocks per step per layer) and per-512-chunk
selection union during prefill.
Decides: KV spill for decode yes/no; for prefill almost certainly no.
**Result (16K/32K):** 31% of the 512-block selection changes per decode token; a
prefill chunk touches 30-50% of the context. No KV spill: KV stays fully resident.

0.5 Sustained clock at 40 CUs: 2-min p36-bench while logging `freq1_input`,
temperature, power. Sets the prefill ceiling; decides whether cooling work pays.

**Requirement (owner, 2026-12-07): quantizing must be cheap.** A fine-tune of a supported
base, or a new model, must go through the pipeline in hours on the RTX 3080, not days.
So the default path is `--fast`: two layer-major passes, one GPTQ per matrix on its chosen
codec, no stored Hessians, and distillation only if the measured KLD asks for it. The
quantizer is model-agnostic: it walks the HF model's layers from `AutoConfig` and
quantizes `nn.Linear` / fused-expert parameters picked by name patterns from a per-
architecture recipe file. Qwen4 specifics (HC streams, GDN, QSA, PLE) stay inside HF's
modeling code. Budget for one Qwen4 run: ~2-4 h, then optional polish.

### P1 — reference + statistics pass (pc, layer-major, `bcq-quant stats`)

1. Weights on the pc's NVMe (`hf download Qwen/Qwen4-35B-A3B`, all 33 shards:
   vision shares shards with the LLM layers).
2. One BF16 teacher pass, layer-major, with one layer on the GPU at a time:
   - eval set (~32 × 1K tokens): store top-64 logprobs per position (`ref_top64.npz`),
     the KLD reference for every later step;
   - calibration set (**128K-256K tokens**, sequences ≤ 2048, mixed chat / agent+tool /
     code / reasoning / multilingual / long docs; the allocation follows its routing mass): per layer,
     per-expert routing mass, and per input space the diagonal energy
     `E[x²]` plus `||W||²_diag(E[x²])` per matrix. That is all the allocator needs. Size:
     kilobytes per layer.
   Teacher activations are kept for one layer boundary only (128K × 4 HC × 2048 × 2 B
   ≈ 2 GiB, in RAM). Checkpoint after every layer.

### P2 — sensitivity recipe (once per base architecture, `bcq-quant sense`)

3. For each tensor class (HC down/up, GDN qkv/z/out, attn q/k/v/o, shared expert,
   router, head, expert gate/up/down), quantize only that class to its low codec and
   measure KLD vs `ref_top64` on a short eval subset. Output: `recipe/<arch>.json`,
   with each class's codec floor and KLD per byte. **Fine-tunes of the same base reuse
   it and skip P2.** A new architecture without a recipe starts from the defaults
   (trunk nf4b, router/head q8r) and can run P2 later.

### P3 — allocation (CPU, seconds, `bcq-quant alloc`)

4. Estimated error of expert e under codec c: `mass_e × ||W_e||²_H × r_c`, where r_c
   is the codec's relative error measured in P0.3 (pv2 1.04e-1, pv25 5.4e-2, nf4b
   7.8e-3 on rotated weights; down unrotated: 9.8e-2 / 5.1e-2 / 6.8e-3). P0.3
   showed these ratios hold across experts within ~5%, so the allocator does not need
   a GPTQ per candidate codec. Greedy knapsack over (expert, projection) upgrades by
   error reduction per byte until the budget (§3) is met. Trunk floors come from the
   recipe. Output `allocation.json`.

### P4 — GPTQ pass (pc, layer-major, `bcq-quant gptq`)

5. Second layer-major pass, fed the **quantized** output of layer L-1 (sequential GPTQ,
   default; `--teacher-inputs` to compare), so later layers absorb earlier error. Per layer: build the Hessians
   in GPU/RAM from the calibration activations, apply WHT-32 (seeded) to trunk and
   gate_up, keep down unrotated, run GPTQ **once per matrix on its allocated codec**,
   write the packed result, discard the Hessians. Cold experts with few routed tokens
   blend their Hessian with the layer-level one (dampening).
   Codebooks: rotated pv2/pv25 start from a fixed Gaussian-optimal 2D codebook (rotated
   weights are Gaussian, per P0.3). Down's per-tensor codebook is a k-means fit taking
   seconds. nf4b starts at NF4.
6. Measure KLD vs `ref_top64` right away (layer-major student forward on the eval set).

### P5 — polish / distillation (optional, gated on step 6)

7. `--polish` (~30-60 min): blockwise, per layer, with the teacher's layer input,
   minimize the MSE of the 4 HC output streams vs the teacher. Trainable: group scales,
   pv/nf4b codebook levels, norms. Codes are frozen, then re-assigned once.
   ~64K-128K tokens, 1-2 epochs.
8. `--distill` (overnight, flagship builds only): the same, with more tokens and
   epochs, plus rank-8 trunk adapters if the gate still misses. End-to-end KL needs a
   >10 GB GPU and stays out unless blockwise misses the gate.
**Gate:** KLD vs `ref_top64` at or under the §1 target. Run the steps in order and stop
at the first that passes.

Cost for a fine-tune of a supported base: P1 + P3 + P4 (+ optional polish) ≈ 2-4 h on the
3080. P2 is reused.

### P6 — pack + verify (BC-250, CPU)

12. `gguf-tools/bcq-pack` (Python or C): emit §4.4 files in tile layout, router
    rows permuted, norms stored as `1+w` where Qwen4 applies `x*(1+w)`
    (gated GDN norm stays plain `w`).
13. NumPy reference decoder (`tests/bcq_decode.py`): decode every tensor back,
    bit-compare with the P5 export. Then NumPy single-layer forward vs teacher
    activations at pos 0 and 1 (the LAMQ lesson: debug with NumPy recompute
    from the container before touching kernels).

### P7 — p36 runtime (BC-250)

Base on the production qwen4exp graph (86 t/s, llama.cpp parity), not the
LAMQ backend; reuse LAMQ's in-register rotation ideas and NumPy oracles.

14. Loader: `bcq.json` + mmap + single upload; refuse unknown codec ids.
15. Kernels from P0 promoted to production: GEMV + prefill GEMM per codec
    (decode in the GEMM, single pass), fused gate+up+SwiGLU, fused 8-expert
    down, device-side expert table.
16. Dispatch reduction in the same phase (not later): per-layer command batching,
    fold `hc_mean` into `hc_up`, overlap PLE fetch with layer 0. Target < 600
    dispatches/token.
17. Frequency-bucketed head (6-8 / 4 / 2-bit buckets), single pass.
18. QSA: pooled-key indexer in Q8, 3-token raw tail, top-512-block selection,
    sparse attention past 2048 tokens; Q4_1 KV.
**Gates:** kernel output bit-exact vs CPU oracle (like `lamq_vk_parity`);
model logits vs NumPy forward; Sage + Axion bit-identical (shared shaders);
no new semantic flags.

### P8 — qualification (BC-250)

19. Quality: KLD + top-1 agreement vs `ref_top64`, p36-eval, short task set;
    compare against NanoPlus GGUF and LAMQ 11.4 on the same tokens.
20. Context: needle at 32K/128K/500K (500K build), soak run, no OOM; NVMe arm
    if KV spill is enabled.
21. Speed: governor checked, control-candidate-control, 3 reps, ctx 512-1024
    plus one 32K and one 500K point; finish with `~/q36-runs/gate_check.py`.
22. Write model card: budgets, KLD, speed, known limits.

### P9 — Qwen4 BCQ MTP (optional companion `mtp.safetensors` + `p36` runtime)

- **Quantizer (`bcq/p4_quant.py`):** Quantize `mtp.layers.0` (1 full-attention MoE layer + `nextn_fc_embedding` / `nextn_fc_hidden` + norms) as an optional 41st layer; experts can use `pv2` (~0.25–0.30 GiB total) since MTP never alters output quality (main model verifies every drafted token).
- **Packer (`gguf-tools/bcq_pack.py`):** Emit optional companion `mtp.safetensors` alongside `bcq.json` (`0 GiB` VRAM overhead when not enabled; ~`0.28 GiB` when enabled, still fitting ~128K–160K context on `short-v3` and ~450K on `500K`).
- **Runtime (`p36`):** Add Qwen4 MTP draft + 2-token batched verify path (`BM=2` reuses dense trunk + `lm_head` weights once across both tokens; MoE experts are only 14% of BCQ decode time, projecting ~115–140 t/s on code/structured text).
- Cooling/undervolt if P0.5 shows clock sag.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| P0 codec < 60-70% bandwidth | decode ~90-100 t/s | redesign layout before any GPU spend |
| Distilled 2.37 bpw misses KLD 0.07 | 500K build too lossy | prune/1-bit coldest experts, or ship only the short build |
| Prefill selection union wide | KV must stay resident (already the default) | budget already assumes resident KV |
| Dispatch gap does not shrink | decode capped ~110 t/s | P7 step 16 is in scope, measured per step |
| Disk space | NVMe 93% full | work on `/mnt/external`, free ~30 GB on `/` before P8 |
| 40-CU sustained clock lower than 1.75 GHz — **fired in P0.5 (~1.6 GHz, thermal)** | prefill ~10% below the 1.75 GHz estimate | cooling/undervolt (P9) |

## 8. Post-P9 Speedup Roadmap & Context Capacity (BC-250, as of `51649f8`)

Measured baseline on AMD BC-250 (RADV GFX1013, 40 CUs, 437.5 GB/s seq DRAM, 15.34 GiB UMA, no matrix cores) from `~/q36-runs/p9split/`:

| Metric | Current (`51649f8`) | Hard Physics Floor | Realistic BC-250 Ceiling | Biggest Next Lever |
|---|---:|---:|---:|---|
| Plain decode (`M=1`, short–4K) | 93–103 t/s (~10.0 ms) | 182 t/s (5.49 ms @ 2.40 GB/tok) | **115–125 t/s** lossless (**130–145 t/s** w/ bucketed head + `nf4b` GDN) | Frequency-bucketed `lm_head` + `q6r`/MoE BW |
| MTP decode (short ctx) | 135–143 t/s | — | **185–210 t/s** (burst >230; 250+ w/ `--lookup`) | Small-`M` grouped MoE (`M=2..8`) + bucketed `lm_head` |
| MTP decode (24K ctx) | 117.2 t/s | — | **155–175 t/s** | Same (`verify n=4` 19–22 ms → 13–14 ms) |
| Prefill (sustained, 2K–31K) | **1,222 t/s** (2K) / **961–1,018 t/s** (4K–31K) | ~1,360 t/s FP32 / 16.4 TFLOP/s FP16 @ 1.6 GHz | **960–1,220 t/s** SW *(reached)* (**1,150–1,500 t/s** cooled) | Hardware cooling (hold 2.0 GHz sustained) |

### 8.1 Plain `M=1` decode levers (`~9.2 ms` GPU / `~10.0 ms` wall in `pf/kon5.err`)

Current per-token GPU kernel breakdown:
- `bcq_dense_q6r` (GDN, 60 dispatches, ~718 MiB): **2.41 ms** (~68% of peak DRAM BW)
- `bcq_dense_q8r_f32` + `w64` (attn/shared/router/indexer, 156 dispatches, ~640 MiB): **1.78 ms** (~82% BW)
- `bcq_moe_gate_up` + `down_tail` (8 active experts × 40L, ~380 MiB): **1.58 ms** (~57% BW)
- `bcq_dense_q8r_perm_m1` (`lm_head`, 481 MiB): **1.43 ms** (~77% BW)
- `bcq_hc_down_lo` + `bcq_hc_up_mean` (162 dispatches): **1.36 ms** (launch/barrier dominated)
- QSA sparse attention + score + top-k (10 layers @ 4K): **0.69 ms**

Ordered levers:
1. **Frequency-bucketed `lm_head`:** keep hot vocab rows `q8r`, bucket cold rows to 2–4 bit (-300 MiB). Saves **0.8–0.9 ms/tok** (+9–10 t/s M=1) and fully offsets MTP's 259.6 MiB GPU footprint.
2. **BW-tune `bcq_dense_q6r` + MoE `gate_up`/`down_tail`:** bring `q6r` (68%) and MoE (57%) toward `q8r`'s ~82% DRAM BW via wider loads / deeper pipelining. Saves **0.7–0.9 ms/tok**.
3. **HC dispatch reduction:** fuse `qwen4_hc_combine` into preceding projections / cut small-matrix barriers. Saves **0.4–0.6 ms/tok**.
4. *(Quality-gated)* **GDN `q6r` → `nf4b`:** saves ~250 MiB and **~0.7 ms/tok** if held-out KLD stays within budget.

### 8.2 MTP speculative decode levers (`verify n=4` ~19–22 ms + draft ~4–5 ms)

1. **Small-`M` grouped MoE for verify (`M=2..8`) — #1 MTP lever:** `src/vulkan/vk_16_bcq.inc` currently sets `use_grp = (M >= 16u && top_k <= 16u)`. Consequently `verify n=4` runs ungrouped across `4 × 8 = 32` expert slots, re-reading shared hot experts up to 4× from DRAM (typically only ~14–18 unique experts out of 32). A lightweight small-`M` expert-dedup/grouped MoE path cuts **~2.0–2.5 ms per verify step** (+10–15% MTP decode at all contexts).
2. **Frequency-bucketed `lm_head` on verify rows:** cuts the 4-row `lm_head` verify pass by ~60% (**-1.2 to -1.5 ms/verify**).
3. **Tighter `M=2..4` verify dense shaders (`q6r_m4`, `q8r_m4`, HC fusion):** **-1.5 to -2.0 ms/verify**.
4. **Lighter MTP draft layer (`mtp.safetensors`):** compress MTP dense/experts from `q8r` to `nf4b`/`pv25` + tune dynamic draft stopping, cutting draft cost from ~4–5 ms to **~2.5 ms/cycle**.
5. **Multi-row `qsa_score_m8` for `M=2..3`:** `src/vulkan/vk_15_qwen4.inc` currently gates `use_m8` at `bm_tot >= 4u`; enabling it for 2–3 rows amortizes `kpool_q8` reads on short verify blocks at 80K+ context.
6. **Prompt-lookup (`--lookup`) + MTP:** already wired into `core_19_mtp_timing_report.inc`; on code editing / tool output, free lookup chains push repetitive spans to **200–350+ t/s**.

### 8.3 Prefill levers — **SW ceiling reached (2026-12-07: `1,222 t/s` @ 2K, `961–1,018 t/s` @ 4K–31K)**

ISA inspection proved all 4 dominant prefill GEMMs already emitted `v_pk_fma_f16` / `v_pk_fmac_f16`; the actual limiters were uncoalesced XCOAL weight loads, serialized VMEM/barrier stalls, un-tiled BM=8 MoE GEMV loops, and default `chunk=512`.
- **Landed:** XCOAL-ordered 4-thread/row coalesced `bcq_dense_q6r_mm` (`4,264 → 1,734 ms`, 11.9 TFLOP/s), branchless pipelined `bcq_dense_q8r_mm` (`3,458 → 2,113 ms`), `TILE_N=64` 128×64×32 LDS GEMMs for `bcq_moe_gate_up_grp` (`2,691 → 1,662 ms`) and `bcq_moe_down_grp` (`1,616 → 883 ms`), and default `prefill_chunk=1024` for BCQ (`total GPU 14,659 → 9,000 ms`, **+55–67% prefill**). Four follow-on micro-experiments (Split-K `q8r`, unified MoE loop, 64×32 `q8r_sm`, 24 KiB double-buffered LDS `q8r`) all regressed/landed flat.
- **Remaining lever (hardware):** P0.5 measured sustained prefill throttling `2000 → ~1590 MHz` at 85 °C; holding ~2.0 GHz adds **+20–25% sustained prefill** (`~1,150–1,500 t/s`). Note: 2,000 t/s is beyond RDNA1's 40-CU FP16 ALU physics roof (`16.4` / `20.5 TFLOP/s`, no `v_dot4_i32_i8` or matrix cores).

### 8.4 Correctness / hygiene levers

- **Deterministic `qsa_topk.comp` (>2K ctx):** replace `atomicAdd` compaction with a deterministic workgroup prefix scan so runs >2K are bit-reproducible (both MTP-off and MTP-on).

### 8.5 BC-250 (`15.34 GiB` UMA) Context Capacity

Per-token resident cost (10 full-attn layers, or 11 with MTP; includes `33 B/tok/layer` QSA pool + `64 B/tok` `qsa_scores`):
- Default **`-ctk q8_0 -ctv q4_0`**: `8.51 KiB/tok` (MTP off) / `9.35 KiB/tok` (MTP on)
- **`-ctk q4_0 -ctv q4_0`**: `6.01 KiB/tok` (MTP off) / `6.60 KiB/tok` (MTP on) *(uses generic KV path in `qsa_attn_sparse.comp`)*

| Build + KV | GPU weights + scratch | Per-token | Comfortable (good PLE page cache) | Hard ceiling (~14.2 GiB UMA) |
|---|---:|---:|---:|---:|
| **`short-v3` (current), MTP off, Q8/Q4** | `11.97 + 0.32 GiB` | `8.51 KiB` | **~128K** *(123K needle PASS @ 13.55 GiB)* | **~192K–210K** *(192K alloc PASS @ 14.13 GiB)* |
| **`short-v3` (current), MTP on, Q8/Q4** | `12.23 + 0.33 GiB` | `9.35 KiB` | **~80K–96K** *(~13.3–13.5 GiB)* | **~150K–160K** |
| **`short-v3`, MTP + Vision (resident `mmproj` 586 MiB), Q8/Q4** | `12.23 + 0.98 GiB` | `9.35 KiB` | **~32K–48K** *(~13.5–13.7 GiB)* | **~96K–110K** |
| **`short-v3`, MTP + Vision (resident `mmproj` 586 MiB), Q4/Q4** | `12.23 + 0.98 GiB` | `6.60 KiB` | **~48K–64K** | **~140K–155K** |
| **`short-v3`, MTP off, Q4/Q4** | `11.97 + 0.32 GiB` | `6.01 KiB` | **~180K** | **~270K–290K** |
| **`short-v3`, MTP on, Q4/Q4** | `12.23 + 0.33 GiB` | `6.60 KiB` | **~120K–140K** | **~215K–230K** |
| **`500k-v3` (if packed), MTP off, Q8/Q4** | `10.20 + 0.32 GiB` | `8.51 KiB` | **~320K** | **~400K–420K** *(~500K+ w/ Q4/Q4)* |
