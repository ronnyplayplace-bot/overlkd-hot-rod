# BCQ P0 results (BC-250, RADV GFX1013, 40 CU, governor active, 2026-12-06)

Raw logs: `~/q36-runs/pq-p0/`. Plan: `roadmap/bcq-quant.md`.

## P0.1 routing skew — PASS

`llama-imatrix` expert counts on the NanoPlus V3 GGUF, 41K tokens of
`gguf-tools/imatrix/dataset/rendered_prompts.txt`. Share of selections held by the
most-selected experts, mean over 40 layers: top10% 0.431, **top20% 0.614**
(range 0.502-0.713), top30% 0.739; 1-6 experts per layer never selected.
Gate (top20% >= 0.35) passes. Caveats: counts not routing mass, quantised router,
chat-only corpus; re-measure with the BF16 teacher in P1.

## P0.2 decode GEMV codecs — PASS (after the coalesced-x layout)

Harness: `bcq_bench.c` + `bcq_gemv.comp`, 8 expert matrices per dispatch, chains of
48 dispatches with barriers, 1.5 s clock warm-up, median of 21, CPU-checked
(rel rms err 3-7e-4, f16 accumulate per load). Weights, x and codebook all in
DEVICE_LOCAL memory. Bench stores a u32 per scale (2.25 / 4.25 bpw); the format
stores f16 scales (2.125 / 4.125), so compare in G weights/s and convert:
share of peak = Gw/s x true_bpw / 8 / 437.5.

Best config for every codec: wave32, `LAYOUT=1` (XCOAL), ROWS 1, LPR 32 (gate_up)
/ 16 (q4s down) / 8 (2-bit down), T 2 (q4s gate_up) else 1. `layouts.sh` reproduces.

| codec | true bpw | gate_up 1024x2048 x8 | down 2048x512 x8 | share of 437.5 GB/s |
|---|---|---|---|---|
| raw read (roof) | — | 425 GB/s | 411 GB/s | 97% / 94% |
| **q4s** 4-bit magic unpack | 4.125 | **719 Gw/s** | **701 Gw/s** | **85% / 83%** |
| **pv2** 2D pair-VQ, 16 entries | 2.125 | **1283 Gw/s** | **1177 Gw/s** | **78% / 71%** |
| u2 uniform 2-bit | 2.125 | 1202 | 1098 | 73% / 67% |
| pv25 pair-VQ, 32 entries | 2.625 | 1009 | 946 | 76% / 71% |
| n2 cubic 4-level codebook | 2.125 | 948 | 897 | 58% / 54% |
| p36 today: IQ2_S/IQ2_XXS decode (in-model profile) | 2.06-2.56 | ~590 | ~207 (incl. route sum) | ~40% / ~15% |

Gates: q4s >= 70% PASS; 2-bit tier >= 60% PASS (pv2, u2, pv25). pv2 decodes at
2.2x (gate_up) and 5.7x (down) the rate of the IQ2 kernels p36 uses now.

### Layout comparison (G weights/s, gate_up / down)

| codec | NAT ROWS 1 | NAT ROWS 2 | **XCOAL ROWS 1** | RPL (row per lane, uniform x) |
|---|---|---|---|---|
| q4s | 707 / 692 | 575 / 576 | **719 / 701** | 568 / 473 |
| u2 | 570 / 534 | 850 / 723 | **1202 / 1098** | 803 / 642 |
| pv2 | 564 / 540 | 806 / 750 | **1283 / 1177** | 697 / 592 |
| pv25 | 557 / 530 | 738 / 646 | **1009 / 946** | 564 / 485 |
| n2 | 560 / 531 | 776 / 647 | **948 / 897** | 666 / 590 |

**Format consequence:** codes are packed so that, for each 128-bit load, adjacent
lanes read adjacent x groups (group = (t*XPL+e)*LPR+j). The quantizer/packer must
emit that k order; the scale group stays "128 weights of the row" in that order.

### What set the numbers (measured, keep for later work)

1. **Clock warm-up.** The SMU governor targets 50-65% load; 40 short warm-up
   dispatches (and a CPU check inside the warm-up) left it at 500-1500 MHz and
   the same config read 21-37 us. Time-based 1.5 s chained warm-up fixes it.
   A "TLB jump" effect seen before the fix was this artifact, not TLB.
2. **x loads, not decode, capped the 2-bit codecs.** In the natural layout lane j
   reads x at 128 B stride (32 cache lines per x load); every 2-bit codec sat at
   ~560 Gw/s and a constant-x probe ran 1240. Coalescing x across lanes (XCOAL) is
   the fix; caching x across 2 rows was a partial one (no longer needed).
3. **ds_bpermute is not the limit**: pv2 is the fastest 2-bit codec once x is
   coalesced. Under wave64 a full-wave shuffle becomes a waterfall loop; pin wave32.
4. Rejected: 4 independent f16 accumulators (no change), x staged in LDS per
   workgroup (slower: 4 KB per 8-16 rows plus a barrier), ROWS >= 2 under XCOAL
   (register pressure), row-per-lane with uniform x (RPL: too few waves, 6-13/CU).
5. With loads fixed, ALU shows: n2's 3 FMAs per pair cost ~25% vs u2.

## P0.3 codec x rotation error on the BF16 weights — DONE

`rotation_test.py 1 1` (numpy, RTN with per-group scale search + LS refine, no GPTQ):
layers 3 and 4, one hot and one cold expert each (gate_up 1024x2048, down 2048x512),
plus 2048 rows of q_proj / in_proj_qkv / o_proj for the 4-bit codecs. Error = imatrix-
weighted relative MSE in the unrotated basis. imatrix channels align with the BF16
tensors (corr of hc_norm^2 vs router E[x^2] -0.42, +0.01 when shifted one channel).
Log `~/q36-runs/pq-p0/p0.3-smoke.txt`, raw `p0.3-results.json`.

Weighted rel MSE x1e-3 (hot experts; cold within ~5%):

| matrix | rotation | q4s | nf4b | u2 | n2 | pv2 | pv25 |
|---|---|---|---|---|---|---|---|
| gate_up | none | 10.5 | 7.9 | 122 | 119 | 108 | 56.1 |
| gate_up | WHT-32 | 9.8 | 7.8 | 113 | 112 | 104 | 53.8 |
| gate_up | WHT-256 / full | 9.8 | 7.8 | 113 | 111 | 103 | 53.7 |
| down | **none** | **9.0** | **6.8** | **109** | **106** | **98** | **50.8** |
| down | WHT-32 / 256 / full | 10.1 | 8.0 | 116 | 114 | 106 | 55.3 |
| trunk q_proj | none / WHT-32 / full | 16.2 / 9.1 / 9.1 | 9.8 / 7.2 / 7.2 | | | | |
| trunk in_proj_qkv | none / WHT-32 / full | 18.0 / 8.2 / 8.1 | 10.5 / 6.5 / 6.5 | | | | |
| trunk o_proj | none / WHT-32 / full | 14.4 / 9.0 / 8.9 | 9.2 / 7.2 / 7.1 | | | | |

Rotated errors sit on the Gaussian theory values (4-bit uniform ~9.5e-3, 2-bit Lloyd
1.175e-1), so RTN is what limits these numbers; GPTQ (P3) lowers all of them.

Decisions:
1. **Rotation: WHT-32 for trunk and gate_up, none for down.** Block 256 and full width
   are within 1% of block-32 everywhere (gate: smallest block within 5% of full).
   Rotation halves trunk 4-bit error and helps gate_up 2-bit by 7%, but hurts down by
   8-12% for every codec. Unrotated down lets the scale search follow the uneven
   SwiGLU-output channel energy, which a rotation flattens. No WHT is needed on the
   SwiGLU output.
2. **nf4b replaces q4s:** -20% to -40% error at the same 4.125 bpw. Decode (codec 6,
   one shuffle per weight from a 16-entry table, XCOAL) runs 686 / 670 Gw/s vs q4s
   719 / 701, i.e. 81% / 79% of 437.5 GB/s, -5% speed (`p0.3-nf4b-speed.txt`).
3. **pv2 is the 2-bit codec:** -8% error vs u2, -7% vs n2, and the fastest decode.
4. **One pv2 codebook per tensor** (global over experts) = per-expert codebook (within +-1%).
5. **pv25 is the best upgrade per bit.** (Corrected after review: the knapsack mixes experts
   linearly in (bpw, err), so the log chord was the wrong reference.) gate_up WHT-32:
   pv2→pv25 cuts 100 (x1e-3) per bit, pv2→nf4b 48, pv25→nf4b 31. At 2.625 bpw uniform,
   pure pv25 (53.8) beats a 75/25 pv2+nf4b mix (80) by a third. Expect pv25 to carry the
   warm tier in both builds.
6. At 2.1 bpw the relative error is ~10%: the 2-bit tier only works with GPTQ plus
   distillation, and the hot experts need to move up a tier (already the plan).

7. **Do not sort down's intermediate channels by activation energy** (exact permutation of
   gate_up rows and down columns): unrotated down error goes UP 4-10% for every codec
   (L3 hot e229/e234, `down_sort_test.py`, `p0.3-down-sort.txt`). Mixed-energy groups fit
   their scale better than grouping the heavy channels under one scale.
8. nf4b's 16 levels come from the codebook buffer like pv2's, so P3/P5 can train them
   per tensor (start at NF4) at no decode cost.

Not done: in-register WHT timing (block-32 is the cheapest case and is folded into the
norm / gate_up epilogue). Cold-expert imatrix weights come from only 11-22 tokens. The
full 3+3 expert run was skipped: two experts agree within ~5% and the rankings do not move.

## P0.5 sustained clock at 40 CUs — prefill is thermally limited at ~1.6 GHz

p36-bench, NanoPlus V3 GGUF, governor active, `freq1_input` / `temp1_input` / PPT
logged every 0.5 s (`~/q36-runs/pq-p0/p0.5-*`).

| load | 0-60 s | 60-90 s | 90-120 s | 120-140 s |
|---|---|---|---|---|
| decode, 9000 tokens at ctx 1K-10K (88.7 t/s) | 2000 MHz, 72-78 C | 2000, 78-82 C | 1987, 84 C | 1942 (min 1900), 85 C (max 92) |
| prefill-only sweep 4K→48K | 2000→1950, 76-84 C | 1775 (min 1420) | 1660 | **1590**, 84-85 C |

PPT stays ~110-115 W while the prefill clock falls and the edge temperature holds at
84-85 C: the limit is thermal, not power. Decode is bandwidth bound and barely feels
it; prefill does. Prefill t/s in the sweep: 749 at 8K, 432 at 32K, 333 at 48K (mixes
attention growth and the clock drop).

Consequences: plan prefill numbers at **~1.6 GHz sustained**, not 1.75 (the risk row
"40-CU sustained clock lower than 1.75 GHz" fired). Cooling (P9) pays for prefill:
each 100 MHz is ~6% of compute-bound prefill. Decode estimates are unchanged.

## P0.4 QSA selection churn — KV stays fully resident (no NVMe KV tier)

`qsa_churn.cpp` (built by `qsa_churn.sh` against llama-inkling2 e734ca0): cb_eval records
every `indexer_top_k-<il>` tensor of qwen4exp (budget 2048 tokens = 512 blocks of 4) on
the NanoPlus V3 GGUF. Text: repo docs (markdown), ubatch 512, then 48 greedy decode steps.
Only positions with more blocks than the budget count. Logs `~/q36-runs/pq-p0/p0.4-*`.

| ctx | blocks in context | decode: new blocks per step (mean / p90 / max) | decode: union of 48 steps per layer | prefill: union per 512-token chunk (p50 / p90) |
|---|---|---|---|---|
| 16K | 4082 | 157 / 242 / 369 (31% of budget) | 1958 (48% of context) | 2171 / 3446 (4.2x / 6.7x budget) |
| 32K | 8178 | 160 / 236 / 362 (31% of budget) | 2347 (29% of context) | 3670 / 5923 (7.2x / 11.6x budget) |

Decision: **no KV spill, for decode or prefill.** A third of the selection changes every
token, and the changed blocks are scattered 2.5 KB (Q4_1) pieces. At 160 blocks x 4 tokens x
10 layers that is ~4 MB of random reads per token. On ~0.8 GB/s NVMe with small-read IOPS
limits, that alone costs several times the 11 ms decode step. Each prefill chunk touches
30-50% of the whole context. The resident Q4_1 KV budget (~3.0 GiB at 500K) stays as
planned, which is what forces the 500K build's ~2.37 bpw experts.

128K not run: at 32K the box had 1.9 GiB headroom and 128K adds ~1.1 GiB of q8 KV plus
larger masks. The per-step churn is flat from 16K to 32K and the decision does not need it.

## P1 teacher reference + stats (pc RTX 3080, 2026-12-07) — DONE

`bcq/bcq_quant.py corpus` + `stats`. Layer-major BF16 pass, one decoder layer on the GPU at a
time; the layer loop matches HF's own forward bit-exactly on layers 0-1 (`bcq/test_lm.py`).
The PLE n-gram table is 38 GiB in BF16 (128 shards x 1.25M x 128), more than the pc's RAM: it is
served from mmap'd shard files (`MmapEmbedding`); BCQ will need its own n-gram table codec
later (p36's GGUF ships it at 10.7 GiB).

Corpus: calib 64 x 2048 = 131K tokens (chat/agent 18, code 14, reasoning 10 (OpenR1-Math),
multilingual 10 (wiki pt/es/zh/de/ja/fr), wiki_en 6, local docs 6 rows); eval 32 x 1024 from
disjoint documents of the same sources. Whole P1 pass: ~4 min (5 s per layer).

Teacher sanity (eval, next-token): top-1 code 0.81, reasoning 0.81, wiki_en 0.70, docs 0.67,
chat/agent 0.53, multilingual 0.51. Routing (BF16 router, mixed corpus): top 20% of experts take
0.39-0.55 of selections per layer (P0.1's 0.61 was chat-only on a quantized router).

## P2 per-class sensitivity, fp32 (pc RTX 3080, 2026-12-07) — DONE

Method: one class quantized (RTN, its low codec), every other weight exact, 8 eval rows x 1024 tokens,
student streams, KLD vs the fp32 teacher (top-64 + tail). fp32 compute with TF32 off: the bf16 run gave a
control KLD of 0.063 from batch noise alone (see P1), so the earlier bf16 P2 numbers are discarded.

| class | codec | KLD | top1 |
|---|---|---|---|
| none (control) | — | 0.0000 | 1.000 |
| experts gate_up | pv2 | 0.3345 | 0.830 |
| experts down | pv2 | 0.2680 | 0.844 |
| attn q/k/v/o | nf4b | 0.1156 | 0.908 |
| gdn qkv/z/out | nf4b | 0.1431 | 0.903 |
| shared expert | nf4b | 0.0887 | 0.920 |
| router | nf4b | 0.1342 | 0.905 |
| hyper-connection | nf4b | 0.4515 | 0.808 |

- nf4b per-tensor error on real attn/GDN weights is ~9% (rotated) / 11–13% (plain): normal 4-bit RTN,
  so the attn/GDN KLD is a real sensitivity, not a codec bug. GPTQ (P4) is expected to cut it.
- Router and hc stay q8r (as designed); hc at 4 bits alone would cost KLD 0.45.
- fp32 needs bs 2 on the 10 GB card (GDN reference kernel); weights are cast to fp32 on the CPU.
- Raw: `runs/p2_sense.json`.

## P3 allocation (expert matrices only; trunk at its recipe codec)

| build | experts bpw | pv2 | pv25 | nf4b |
|---|---|---|---|---|
| alloc500k | 2.370 | 15950 | 3137 | 1393 |
| allocshort | 2.790 | 10920 | 4917 | 4643 |

## P4 sequential GPTQ, alloc500k (2.37 bpw experts) — DONE, KLD 0.319 (target 0.07: MISS)

Student streams (layer L quantized output feeds L+1), 64 x 2048 calib, expert Hessians in chunks of 32
experts with a 256-token prior for cold experts, trunk nf4b GPTQ, router/hc/head q8r. 40 layers in 47 min
on the 3080 (~68 s/layer, fp32).

| build | KLD mean | KLD p99 | top1 |
|---|---|---|---|
| alloc500k GPTQ | 0.3186 | 4.77 | 0.831 |

Per-domain (eval rows, in corpus order): chat_agent 0.42–1.30 (worst), code 0.05–0.13, docs 0.13–0.31,
reasoning 0.13–0.17, multilingual 0.06–0.39, wiki_en 0.20–0.43. Chat is also where the teacher itself is
least certain (P1 top1 0.53), so small logit moves flip its argmax.

Context: P2 RTN pv2 on gate_up alone was 0.33 and on down alone 0.27; GPTQ at the mixed allocation brings
everything together (experts + trunk) to 0.32. 0.32 at ~2.4 bpw is in the usual range for 2-bit-class MoE
quants; 0.07 is an IQ3-class number. Raw: `runs/p4_alloc500k_kld.json`, `runs/alloc500k.json`.

Memory fixes needed for fp32 on the 10 GB card: quantized expert copies on the CPU, 32-expert Hessian
chunks, original experts freed before upload, lm_head quantized on the CPU.

## P5 quick polish, alloc500k — DONE, KLD 0.329 (no gain)

Blockwise per layer: trainable group-scale log-multipliers, pv codebooks, nf4b levels and norms; codes
frozen; loss = relative MSE of the 4-stream HC output vs the teacher layer output, inputs from the student
stream. Settings: 32 calib rows x 512-token prefixes (causal, so prefix outputs equal the full run's),
4 rows/step, 1 epoch, lr 3e-3 (layer 0 ran 64 rows x 2 epochs at lr 1e-3 before the switch to the quick
setting). 40 layers in ~60 min (95 s/layer).

| build | KLD mean | KLD p99 | top1 |
|---|---|---|---|
| alloc500k GPTQ | 0.3186 | 4.77 | 0.831 |
| + quick polish | 0.3291 | 4.95 | 0.834 |

- Scales/levels with frozen codes do not close a 4–5x gap: KLD +3%, top1 +0.3 pt (noise level).
- Student-stream relative MSE at each layer output grows 0.005 (L0) → 0.03 (L12) → 0.17 (L23) and stays
  0.10–0.15 to L39; the biggest jumps are layers 11–13 and 17–23.
- First 2-epoch attempt at 2048-token rows ran out of memory; fixes: per-expert decode recomputed in
  backward (checkpoint), 512-token prefixes. 2 epochs x 64 rows was 17 min/layer, too slow for a quick pass.
- Raw: `runs/p5_polish_alloc500k_kld.json`.

## P2–P5 verification & v3 fixes (pc RTX 3080, 2026-12-07) — DONE

Audit of the v1 P1–P5 pipeline uncovered five bugs and one eval-corpus artifact:

1. **Eval `chat_agent` prompt-only artifact:** rows 0–7 (25% of eval) come from `rendered_prompts.txt`,
   which contains `<|im_start|>user` prompts followed by empty `<|im_start|>assistant\n<think>\n\n</think>\n\n<|endoftext|>` turns.
   Because user-turn tokens are loss-masked during SFT, the BF16 teacher predicts `<|endoftext|>` on 19–224 / 1024
   tokens mid-code/text in rows 0–7 (vs 0 / 1024 in code/docs/wiki/multilingual) with chaotic `1e-4` sensitivity:
   even `q8r` on `router` alone (rest 100% BF16) gave row-0 KLD `0.1699` (max `14.93`), and `q8r` on `HC` alone gave
   `0.1625`. We therefore report both all-32 KLD and **non-chat (24-row) KLD** alongside per-domain numbers.
2. **Trunk at `nf4b` alone exceeded the KLD target:** v1's GPTQ trunk + `q8r` head with exact BF16 experts gave
   `0.0898` KLD on rows `[0, 8, 18, 28]` (`0.023–0.044` on code/reasoning/wiki). Moving `shared_expert` (0.119 GiB)
   and `attn` (0.270 GiB) to `q8r` and `gdn` (0.718 GiB) to new `q6r` (6.125 bpw, `-31..31` symmetric) cut trunk-only
   KLD 2.2x–2.5x (`0.010–0.019` before GPTQ) for `+0.426 GiB` (`bcq/recipes/qwen4_moe.json`).
3. **P3 cross-layer & cross-projection unnormalized bias:** raw `imp_gu` grows 15x and `imp_dn` grows 103x from L0→L39,
   starving L00–L19 to `2.164 bpw` (0 upgraded `down` experts in 17 of the first 22 layers) and `down` to `2.241 bpw`
   despite P2 showing `down` has 1.6x higher KLD/GB than `gate_up`. Fixed P3 normalizes `mass * imp` within each
   `(layer, proj)` and weights `gate_up` vs `down` by P2 `sense.json` KLD:
   - `alloc500k_v2`: `2.270 bpw` experts (`gu 2.229`, `dn 2.351`, `early 2.275`, `late 2.265`; `15750 pv2 / 4050 pv25 / 680 nf4b`), same ~10.2 GiB resident weight total.
   - `allocshort_v2`: `2.670 bpw` experts (`gu 2.610`, `dn 2.789`, `early 2.712`, `late 2.628`; `8926 pv2 / 7558 pv25 / 3996 nf4b`), ~11.68 GiB total (fits **~180K–220K** context with Q4_1 KV on BC-250!).
4. **GPTQ `damp=0.01` overfitting + unrotated `down_proj`:** on held-out tokens at L0 and L3, `damp=0.01` overfit
   rank-deficient cold/medium expert Hessians by up to **2.21x worse than RTN** (`0.233` vs `0.106` on L0 `e=237`),
   and WHT-32 rotation on `down_proj` (rejected in P0.3 only on diagonal imatrix RTN) cut held-out GPTQ output MSE
   by **15–62%** across every expert and codec (`pv2`, `pv25`, `nf4b`) while eliminating `fit_codebook` (all experts
   use fixed Gaussian codebooks). Fixed with per-expert adaptive damping `clamp(0.08 + 2*K/(n+K), 0.08, 1.0)`, WHT-32
   on `down`, 3-iter LS scale refinement for `pv2`/`pv25`, isotropic diagonal cold-expert prior for `Hdn`, and single-pass
   cached MLP inputs (P4 wall time cut **47 min → 23 min**, ~32 s/layer).
5. **P5 polish fixes:** froze `q8r`/`q6r` trunk (v1's `lr=3e-3` on `q8r` degraded HC/router MSE 3–5x), added cosine LR
   schedule + grad clipping + fp16-matched eval + strided 8-row validation rollback gate (56 train / 8 val rows × 512 tok,
   1 epoch, `lr 1.5e-3`, 150 s/layer; **40/40 layers `KEEP`**).

| build | experts bpw | resident weights | All-32 KLD | **Non-chat (24) KLD** | p99 | top1 (non-chat) | code / reas / docs | wiki / multi |
|---|---|---|---|---|---|---|---|---|
| v1 `alloc500k` P4 | 2.370 | ~10.2 GiB | 0.3186 | 0.2005 | 4.77 | 0.831 (0.858) | 0.119 / 0.112 / 0.132 | 0.334 / 0.338 |
| v1 `alloc500k` + broken P5 | 2.370 | ~10.2 GiB | 0.3291 | 0.2036 | 4.95 | 0.834 | — | — |
| **v3 `alloc500k_v2` P4** | 2.270 | ~10.2 GiB | 0.2830 | **0.1775** | 4.26 | 0.841 (0.866) | 0.099 / 0.104 / 0.114 | 0.291 / 0.308 |
| **v3 `alloc500k_v2` + P5 polish** | 2.270 | ~10.2 GiB | **0.2775** | **0.1760** | 4.21 | **0.844 (0.867)** | 0.097 / 0.107 / 0.111 | 0.290 / 0.305 |
| **v3 `allocshort_v2` P4 (~200K ctx)** | 2.670 | ~11.7 GiB | **0.2030** | **0.1182** | **3.37** | **0.869 (0.892)** | **0.075 / 0.055 / 0.066** | **0.202 / 0.206** |

Takeaways:
- Fixed P5 polish cleanly improved 40/40 layers without regression, but with frozen GPTQ codes yields only `-1–2%` KLD
  (`0.1775 → 0.1760`): the remaining error on `500k_v3` is intrinsic 2D pair-VQ (`pv2`) rate-distortion on the 77% cold experts.
- `allocshort_v2-v3` (`~11.68 GiB` with bucketed head, leaving `~1.66 GiB` for Q4_1 KV = **~180K–220K context** on BC-250)
  reaches **0.055 reasoning / 0.066 docs / 0.075 code / 0.118 non-chat KLD** in a 23-minute GPTQ pass with zero polish.
- Raw: `runs/alloc500k_v2.json`, `runs/allocshort_v2.json`, `runs/p4_alloc500k_v3_kld.json`,
  `runs/p4_allocshort_v3_kld.json`, `runs/p5_polish_alloc500k_v3_kld.json`.

## P6 pack + pure-NumPy verify (`short_v3`, 2026-12-07) — PASS

Packer: `gguf-tools/bcq_pack.py`; pure-NumPy verifier: `tests/bcq_decode.py`.
Packed `q_allocshort_v2-v3` on CPU in **90.3 s** into `~/bcq/packed/qwen4-35b-bcq-short-v3` on `pc`:
- **Format v1 (`XCOAL` layout matching `bcq_gemv.comp`):** `bcq.json`, `trunk.safetensors` (`1.485 GiB`, 1002 tensors incl. packed 1-bit WHT-32 sign masks), 40 × `experts_LL.safetensors` (`10.013 GiB`, 64B-aligned blobs + device-side `expert_table[256, 8]` u32 in hot→cold routing order, `mlp.gate.weight` rows permuted to match), `head.safetensors` (`lm_head` `q8r` `0.481 GiB` + host-only BF16 `embed_tokens` `970 MiB`).
- **Resident total:** **`11.978 GiB`** (`11.68 GiB` once `lm_head` is frequency-bucketed in P7).
- **Norm convention verified vs HF `modeling_qwen4_moe.py`:** `Qwen4MoeTextRMSNorm` stored as `1.0 + w`; `Qwen4MoeTextRMSNormGated` (`linear_attn.norm.weight`) stays plain `w`.
- **`verify-pack` (pure NumPy XCOAL unpack vs P4 `.pt`):**
  - All 40 layers (`642` trunk tensors + `lm_head` + `560` sampled experts): `lm_head max_abs_diff = 0.00e+00`, trunk `4.77e-07`, experts `3.58e-07`.
  - All 256 experts on L0, L1, L3, L39 (`2,048` expert matrices): `max_abs_diff = 5.96e-07`.
- **`verify-forward` (container-only decode vs P4 torch forward at pos 0 & 1):**
  - `embed_tokens` BCQ vs HF: `max_abs_diff = 0.00e+00`.
  - Layer 0 (`linear_attention` GDN): pos 0 `rel_err = 1.64e-07`, pos 1 `2.03e-07`; standalone pure-NumPy MoE (permuted router + BCQ experts + shared) vs HF: `9.86e-07`.
  - Layer 3 (`indexed_attention`): pos 0 `rel_err = 3.87e-08`, pos 1 `3.80e-08`; standalone pure-NumPy MoE vs HF: `9.93e-07`.

## P7 `p36` Vulkan runtime & optimization (`short_v3`, BC-250, 2026-12-07) — PASS

Production runtime in `src/vulkan/vk_16_bcq.inc`, `src/core/core_bcq.inc`, `src/vulkan/vk_15_qwen4.inc`, and `vulkan/{bcq_*,qsa_*}.comp` on branch `feat/bcq` (AMD BC-250, RADV GFX1013, 40 CUs, 15.34 GiB UMA).

| Milestone | Commit | Prefill 512 / 2K (t/s) | Decode 512 / 2K (t/s) | Key Change |
|---|---|---:|---:|---|
| P7.2 baseline | `9daa103` | 186.0 / 199.8 | 63.9 / 65.3 | End-to-end BCQ arena, HF tokenizer, GDN `[16,2]` HF head order |
| P7.3a | `9653183` | 309.1 / 340.6 | 81.8 / 84.1 | Direct-F32 `q8r`/`f16`, `x16_buf` reuse (-493 `wht32`/tok), BM=8 dense |
| P7.3b | `36ab8ec` | 482.9 / 546.4 | 81.6 / 84.1 | 128×64×32 LDS `f16vec2` GEMMs (`bcq_dense_{q8r,q6r}_mm.comp`) |
| P7.3c | `fc6d384` | 633.3 / 730.7 | 81.9 / 84.5 | GPU-side expert-grouped BM=8 MoE prefill (0 host sync) |
| P7.3d | `3e0b131` | 579.7 / 730.0 | 83.1 / 85.4 | Fused `hc_down_lo`, `hc_up_mean`, `moe_down_tail` |
| P7.3e | `a63d665` | 702.7 / 751.4 | 89.4 / 89.0 | 1-row-per-WG small-N `q8r` (`bcq_q8r_1row.comp`), streaming `q6r` BM=1 |
| P7.3f | `5d612d7` | 579.0 / 726.8 | 90.2 / 93.8 | Packed-FP16 `0x64006400` `q6r` unpack + 2-way pipelined `q6r`/`q8r` (peak burst `103.0 t/s`) |
| P7.4 QSA | `13076f7` | 674.4 (2K) / 630.9 (41K) | 95.3 (8K) / 85.4 (41K) | Qwen4 QSA sparse attention (Q8 pooled keys, parallel radix top-512, GQA-8 prefill, 8-span decode) |

## P8 qualification head-to-head vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` (BC-250, NVMe, 2026-12-07) — PASS

Both models tested on the same AMD BC-250, same NVMe drive, same `p36` binary (`13076f7`, QSA enabled for both):

| Metric | **BCQ `short-v3`** | **GGUF `NanoPlus-V3`** | Delta |
|---|---:|---:|---:|
| GPU weight footprint | **11.97 GiB** | ~12.0 GiB | Parity |
| WikiText-2 PPL (`-c 512`, 40 chunks / 10,200 tok) | **6.9547 ± 0.1854** | 7.4121 ± 0.1976 | **-0.4574 PPL (-6.2%)** |
| WikiText-2 next-token top-1 acc (vs target) | **57.52%** | 56.61% | **+0.91%** (BCQ wins NLL on 57.24% of tokens) |
| `p36-eval --suite hard-smoke` (`--temp 0`, 4K cap) | **7 / 12 passed** (5m) | 5 / 12 passed (7m) | **+2 passes** (`5/6` vs `3/6` MMLU-Pro; `2/2` Juliet both) |
| `p36-bench` 2K (prefill / decode) | **674.4 / 93.4 t/s** | 627.9 / 87.6 t/s | **+7.4% pref / +6.7% dec** |
| `p36-bench` 8K (prefill / decode) | 646.8 / **95.3 t/s** | **679.5** / 85.5 t/s | **+11.4% dec** |
| `p36-bench` 32K QSA (prefill / decode) | 586.5 / 78.6 t/s | 594.2 / 79.4 t/s | Parity (vs `440.3 / 61.7 t/s` pre-QSA dense!) |
| 41K Needle-in-a-Haystack (QSA) | **PASS** (`630.9 / 85.4 t/s`) | — | Verbatim retrieval (`ORCHID-74291-QUARTZ`) |
| 123K Needle-in-a-Haystack (QSA, `13.55 GiB` UMA) | **PASS** (`560.6 / 71.5 t/s`) | — | Verbatim retrieval (`COBALT-91834-FALCON`), 0 OOM |
| 192K Context Allocation (`-c 196608`, `14.13 GiB` UMA) | **PASS** (`88.8 t/s`) | — | Clean Q8/Q4 KV fit, 0 OOM |
| Zero-regression (`Sage-A1.5.APEX-I-NanoPlus-V2.1`) | **PASS** | — | Coherent output, untouched GGUF path |

Model card written to `/home/server/bcq-models/qwen4-35b-bcq-short-v3/README.md`. Next: **P9 (Qwen4 BCQ MTP)**.

## P9 Qwen4 BCQ MTP + BCQ-native FlashHead (BC-250, 2026-12-07) — PASS (short & long context, opt-in)

Pieces: `gguf-tools/bcq_pack_mtp.py` (MTP layer -> `mtp.safetensors`, 259.6 MiB GPU; fixed an
expert column-permutation bug, rel_err 1.37 -> 0.32), `gguf-tools/bcq_pack_flashhead.py`
(`head.safetensors` lm_head rows re-ordered into 512 x 485 spherical k-means clusters, +2.95 MiB;
the runtime un-permutes ids, so **this head no longer works with p36 before this commit**; the
unclustered pack stays on pc `~/bcq/packed/qwen4-35b-bcq-short-v3`), FlashHead draft scoring
(`bcq_fh_topp/lmhead/top2.comp`, P=32 clusters: 0.106 ms vs 1.43 ms full lm_head per draft),
`BM=2/4` + `RN=4` register-blocked verify shaders. Enable with `--mtp-draft 5 --mtp-margin 1.0`.

Decode, `p36-server --temp 0`, 256 tokens, thinking on, governor on, 3 reps bracketed by a
control (`/home/server/q36-runs/p9ab`):

| arm | code (C99 SHA-256, 53-tok prompt) | prose (essay, 43-tok prompt) |
|---|---:|---:|
| base | 98.1 | 100.4 |
| `--mtp-draft 5 --mtp-margin 0` | 131.7 | 122.2 |
| **`--mtp-draft 5 --mtp-margin 1.0`** | **142.7 (+45%)** | **134.8 (+34%)** |
| `--mtp-draft 5 --mtp-margin 2.0` | 136.9 | 139.6 |
| base (closing control) | 98.7 | 100.0 |

Correctness:
- Non-MTP logits are **bit-identical** to `55bb23d` (`tests/qwen4_parity`, hex logprobs, prefill
  chunk 1024 and 1), and GGUF Axion-35B / Ekbasis-27B (64-layer) are bit-identical to `55bb23d`.
- MTP greedy text is **not** byte-identical to MTP-off: every MTP arm (FlashHead on or off, m2 or
  m4) splits from base at a near-tie (top-2 gap 0.14-0.6 nat). The base engine already moves
  those gaps by 0.2-0.6 nat when only the prefill chunk changes (1 / 4 / 1024), i.e. the M=1 and
  M>1 BCQ paths differ numerically; MTP verify (M<=4) inherits that, it adds no new error.
- Long-context needle (`VIOLET-58213-HARBOR` at 40% depth, `/home/server/q36-runs/p9needle`):
  PASS at 6.6K and 24K, MTP on and off.

Fixed while qualifying:
- A speculative block that ends in EOS made the server rewind one token through the full
  resync path (whole-context re-prefill: **44 s at 24K**, decode 2.3 t/s in 3 of 6 runs). The
  Qwen4 BCQ MTP cycle now marks its verified tail rewindable (cheap `p36_vulkan_spec_rewind`);
  `rewind: cheap keep_n=1/3`, 0 stalls in 3 runs, and a follow-up turn reuses the session.
- `il <= P36_N_LAYER` reset/free loops indexed `qsa_*[64]` past the end for the 64-layer
  Qwen 27B dense variant; the five per-layer QSA arrays now have `P36_MAX_LAYER + 1` slots.
- **Long-context MTP verify (`6cff466`, split-K QSA + kv-only MTP fill):**
  - Speculative verify batches (`n_tok <= 16`) now route QSA through the 8-span split-K decode path
    (`qsa_attn_sparse` + `attn_combine`, exact M=1 span/combine order) instead of the single-pass
    prefill kernel (which launched only 8 WGs for `n=4`). At 24K (`~/q36-runs/p9split/n24b`, 3
    alternating pairs + MTP-off base, needle `VIOLET-58213-HARBOR`, 7/7 PASS): `verify n=4` fell
    30 ms → 19–22 ms; MTP decode rose **79.6 → 117.2 t/s (+47.2%, +28.2% over 91.5 t/s MTP-off)**;
    MTP prefill rose **585.7 → 612.6 t/s (+4.6%, -7.8% vs 664.4 t/s MTP-off)**.
  - MTP KV fill (`kv_only`) now skips Q, attention, output projection, FFN, and `q4_mtp_cur`, and
    copies prompt embeddings from the main pass's staging buffer (`emb_rows`) via device
    `p36_gpu_tensor_copy` (0 `submit_wait_embed_tokens` drains vs 31 per 4K). At 4K
    (`~/q36-runs/p9split/pf`), MTP-on GPU kernel overhead fell **+433 ms → +125 ms (+2.2% over
    MTP-off)**; wall-clock prefill rose 629.6 → 658.9 t/s (-4.6% vs 690.5 t/s off).
  - Device-side `p36_gpu_tensor_fill_zero` (`vkCmdFillBuffer`) removes the remaining **84.7 ms**
    `submit_wait_tensor_zero` host drain on fresh prompts (`pos0 == 0`; 0 flushes in `pf/kon5.err`).
  - Parity: short-context Qwen4 BCQ (`short2` + `short_tz`) is byte-for-byte identical to `79c35b1`
    with MTP off and on; GGUF `Sage-A1.5.APEX-I-NanoPlus-V2.1` (`~/q36-runs/p9split/sage`) is
    byte-for-byte identical on code & prose (123.8 vs 123.7 t/s warm decode).

Known limits (open):
- MTP prefill wall-clock overhead is ~4.6% at 4K and ~7.8% at 24K (at long context, the extra
  259.6 MiB pinned MTP weights + 11th KV/QSA layer also reduce Linux page cache for the 10.13 GiB
  mmap'd PLE table; practical BC-250 ceiling with MTP on is ~150–160K vs ~192K off).
- **QSA decode is non-deterministic above 2K context (pre-existing, P7.4)**: two identical base
  runs at 24K diverge (byte 107). `vulkan/qsa_topk.comp` compacts the selected blocks with
  `atomicAdd`, so block order (and the tie set) depends on thread timing.

## Post-P9 Prefill GEMM Optimization (BC-250, 2026-12-07) — PASS (+55–67% prefill)

RDNA1 ISA inspection (`RADV_DEBUG=asm` + `VK_KHR_pipeline_executable_properties`) showed all 4
dominant prefill GEMMs (`82%` of GPU time) already emitted `v_pk_fma_f16` / `v_pk_fmac_f16`,
but were held to 4.3–5.1 TFLOP/s by uncoalesced XCOAL weight reads, serialized VMEM/barrier stalls,
un-tiled BM=8 MoE GEMV loops, and default `prefill_chunk=512`.

Accepted changes:
- `vulkan/bcq_dense_q6r_mm.comp`: XCOAL-ordered `tg` loop with 4-thread/row 64 B coalesced
  `uvec4` W + `uvec2` hi + 128-K scale loads reused across 4 `q`-tiles, branchless `restrict`
  loads, and register-pipelined `X` prefetch (`4,264 → 1,734 ms`, **2.46×**, **11.89 TFLOP/s**).
- `vulkan/bcq_dense_q8r_mm.comp`: branchless `restrict` loads, hoisted 128-K scale reload,
  register-pipelined `W+X` prefetch (`3,458 → 2,113 ms`, **1.64×**, bit-identical 2K logits).
- `vulkan/bcq_moe_tiles.comp` (`TILE_N=64`) + `vulkan/bcq_moe_gate_up_grp.comp` (`2,691 → 1,662 ms`,
  **1.62×**) + `vulkan/bcq_moe_down_grp.comp` (`1,616 → 883 ms`, **1.83×**) + `src/vulkan/vk_16_bcq.inc`:
  rewrote both MoE prefill shaders into 128×64×32 LDS-tiled `v_pk_fma_f16` GEMMs with 4-thread/row
  coalesced `uvec4` weight reuse and 4-tier (`16/32/48/64`) uniform early-skip (80 VGPRs, 12 sg/SIMD).
- `src/core/core_00_f16_to_f32.inc`: default `prefill_chunk=1024` for Qwen4 BCQ (`e->model.is_bcq`;
  GGUF Qwen4 unchanged at `512`).

Qualification:
- Interleaved 6-run C-A-C-A-C-A untraced `p36-bench` (`code.txt`, `-n 32`, 70–72 °C steady state):
  - **2K prefill:** `733.9 → 1,221.7 t/s` (**+66.5%**, decode `93.3` vs `92.7 t/s`)
  - **4K prefill:** `655.3 → 1,018.1 t/s` (**+55.4%**, decode `93.2` vs `92.2 t/s`)
  - **6K prefill:** `625.7 → 1,009.7 t/s` (**+61.4%**, decode `91.8` vs `91.0 t/s`)
  - **8K prefill:** `607.1 → 979.2 t/s` (**+61.3%**, decode `91.7` vs `90.3 t/s`)
- Long-context 30.8K needle (`VIOLET-58213-HARBOR` @ 40% depth, `p36-server -c 32048 --temp 0 --nothink`):
  - **MTP off:** **PASS**, **960.7 t/s** sustained prefill (32.0 s), **91.0 t/s** decode
  - **MTP on (`--mtp-draft 5 --mtp-margin 1.0`):** **PASS**, **840.5 t/s** sustained prefill (36.6 s), **133.9 t/s** decode
- Parity: `tests/qwen4_parity` 64-tok (`chunk=64` vs exact `M=1` `chunk=1`) 4/4 greedy match (top-1 logprob within `0.004–0.018` nat); `make check` ok.
