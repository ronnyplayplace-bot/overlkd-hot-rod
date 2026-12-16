/* =========================================================================
 * Qwen4-35B-A3B (qwen4exp) Vulkan kernels and dispatch wrappers.
 *
 * qwen4exp is the qwen35moe trunk (GatedDeltaNet + gated full attention +
 * 256-expert MoE) with two additions handled here:
 *   - hyper-connections: the residual is 4 parallel streams [n_tok][4][2048];
 *     each block reads a gated mean of the normalised streams and its output
 *     is scattered back into every stream with a learned per-stream weight;
 *   - PLE: on layer 1, a hashed n-gram embedding is gated against the
 *     residual and passed through a dilated causal conv whose 9-row history
 *     is per-session state.
 * The matvecs between these steps use the existing Q8_0 / BF16 kernels.
 * ========================================================================= */

#define P36_QWEN4_EMBD   2048u
#define P36_QWEN4_HC     4u
#define P36_QWEN4_HC_DIM (P36_QWEN4_HC * P36_QWEN4_EMBD)
#define P36_QWEN4_PLE_DIL  3u                       /* conv dilation = n-gram size */
#define P36_QWEN4_PLE_HIST (3u * P36_QWEN4_PLE_DIL) /* (kernel 4 - 1) * dilation */

static p36_vk_kernel p36_vk_q4_hc_norm;
static p36_vk_kernel p36_vk_q4_hc_lo;
static p36_vk_kernel p36_vk_q4_hc_mean;
static p36_vk_kernel p36_vk_q4_hc_combine;
static p36_vk_kernel p36_vk_q4_sigmoid_mul;
static p36_vk_kernel p36_vk_q4_ple_gate;
static p36_vk_kernel p36_vk_q4_ple_conv;
static p36_vk_kernel p36_vk_qsa_pool_qrope;
static p36_vk_kernel p36_vk_qsa_score_m1;
static p36_vk_kernel p36_vk_qsa_score_m8;
static p36_vk_kernel p36_vk_qsa_topk;
/* HR_KVTIER / HR_QSA_CORE (lab switches, see core_12 "KV tier"): all 0 / NULL = production path */
static p36_vk_kernel p36_vk_qsa_corecut, p36_vk_qsa_tier_cand, p36_vk_qsa_tier_pick, p36_vk_qsa_attn_sparse_tier, p36_vk_qsa_attn_pf_gqa8_tier;
uint32_t p36_hr_core_k = 0;               /* plain core cut: keep the K best block scores */
float p36_hr_core_tau = 0.0f;             /* ... plus every score >= tau * best */
uint32_t p36_hr_tier_ring_blocks = 0;     /* tier: KV slots [0, ring) hold block % ring, cold slots follow */
uint32_t p36_hr_tier_band = 0;            /* tier: wish list = the band best blocks per row */
/* tier, prefill: called between candidates and selection of a chunk (vk mutex released) */
void (*p36_hr_tier_batch_cb)(uint32_t t0, uint32_t n) = NULL;
uint32_t p36_hr_tier_ring_lo = 0;         /* tier: blocks >= ring_lo are in the ring, older ones in the cold table */
p36_gpu_tensor *p36_hr_tier_tab = NULL;   /* u32 per block: slot or 0xffffffff */
p36_gpu_tensor *p36_hr_tier_want = NULL;  /* u32 [n_tok][512]: wish list of this layer */
static p36_vk_kernel p36_vk_qsa_attn_sparse;
static p36_vk_kernel p36_vk_qsa_attn_pf_gqa8;
static p36_vk_kernel p36_vk_q4_mtp_add;
static p36_gpu_tensor *p36_vk_qsa_part = NULL;
static bool p36_vk_q4_kernels_inited = false;

static void p36_vk_qwen4_init_kernels_unlocked(void) {
    if (p36_vk_q4_kernels_inited) return;
    p36_vk_q4_hc_norm      = P36_VK_KERNEL("vulkan/qwen4_hc_norm.spv", 3, 8, 1u << 2);
    p36_vk_q4_hc_lo        = P36_VK_KERNEL("vulkan/qwen4_hc_lo.spv", 3, 8, (1u << 1) | (1u << 2));
    p36_vk_q4_hc_mean      = P36_VK_KERNEL("vulkan/qwen4_hc_mean.spv", 3, 4, 1u << 2);
    p36_vk_q4_hc_combine   = P36_VK_KERNEL("vulkan/qwen4_hc_combine.spv", 3, 8, 1u << 0);
    p36_vk_q4_sigmoid_mul  = P36_VK_KERNEL("vulkan/qwen4_sigmoid_mul.spv", 3, 4, 1u << 2);
    p36_vk_q4_ple_gate     = P36_VK_KERNEL("vulkan/qwen4_ple_gate.spv", 8, 12, (1u << 6) | (1u << 7));
    p36_vk_q4_ple_conv     = P36_VK_KERNEL("vulkan/qwen4_ple_conv.spv", 4, 12, 1u << 3);
    p36_vk_qsa_pool_qrope  = P36_VK_KERNEL("vulkan/qsa_pool_qrope.spv", 8, 32, (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7));
    p36_vk_qsa_score_m1    = P36_VK_KERNEL("vulkan/qsa_score_m1.spv", 4, 32, 1u << 3);
    p36_vk_qsa_score_m8    = P36_VK_KERNEL("vulkan/qsa_score_m8.spv", 4, 32, 1u << 3);
    p36_vk_qsa_topk        = P36_VK_KERNEL("vulkan/qsa_topk.spv", 2, 16, 1u << 1);
    p36_vk_qsa_corecut     = P36_VK_KERNEL("vulkan/qsa_corecut.spv", 2, 32, 1u << 0);
    p36_vk_qsa_tier_cand   = P36_VK_KERNEL("vulkan/qsa_tier_cand.spv", 2, 32, 1u << 1);
    p36_vk_qsa_tier_pick   = P36_VK_KERNEL("vulkan/qsa_tier_pick.spv", 3, 24, 1u << 2);
    p36_vk_qsa_attn_sparse_tier  = P36_VK_KERNEL("vulkan/qsa_attn_sparse_tier.spv", 6, 48, 1u << 5);
    p36_vk_qsa_attn_pf_gqa8_tier = P36_VK_KERNEL("vulkan/qsa_attn_pf_gqa8_tier.spv", 6, 48, 1u << 5);
    p36_vk_qsa_attn_sparse = P36_VK_KERNEL("vulkan/qsa_attn_sparse.spv", 6, 48, 1u << 5);
    p36_vk_qsa_attn_pf_gqa8 = P36_VK_KERNEL("vulkan/qsa_attn_pf_gqa8.spv", 6, 48, 1u << 5);
    p36_vk_q4_mtp_add      = P36_VK_KERNEL("vulkan/qwen4_mtp_add.spv", 2, 8, 1u << 0);
    p36_vk_q4_kernels_inited = true;
}

static void p36_vk_qwen4_cleanup_unlocked(void) {
    if (!p36_vk_q4_kernels_inited) return;
    p36_vk_kernel_destroy(&p36_vk_q4_hc_norm);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_lo);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_mean);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_combine);
    p36_vk_kernel_destroy(&p36_vk_q4_sigmoid_mul);
    p36_vk_kernel_destroy(&p36_vk_q4_ple_gate);
    p36_vk_kernel_destroy(&p36_vk_q4_ple_conv);
    p36_vk_kernel_destroy(&p36_vk_qsa_pool_qrope);
    p36_vk_kernel_destroy(&p36_vk_qsa_score_m1);
    p36_vk_kernel_destroy(&p36_vk_qsa_score_m8);
    p36_vk_kernel_destroy(&p36_vk_qsa_topk);
    p36_vk_kernel_destroy(&p36_vk_qsa_corecut);
    p36_vk_kernel_destroy(&p36_vk_qsa_tier_cand);
    p36_vk_kernel_destroy(&p36_vk_qsa_tier_pick);
    p36_vk_kernel_destroy(&p36_vk_qsa_attn_sparse_tier);
    p36_vk_kernel_destroy(&p36_vk_qsa_attn_pf_gqa8_tier);
    p36_vk_kernel_destroy(&p36_vk_qsa_attn_sparse);
    p36_vk_kernel_destroy(&p36_vk_qsa_attn_pf_gqa8);
    p36_vk_kernel_destroy(&p36_vk_q4_mtp_add);
    if (p36_vk_qsa_part) {
        p36_vk_tensor_free_unlocked(p36_vk_qsa_part);
        p36_vk_qsa_part = NULL;
    }
    p36_vk_q4_kernels_inited = false;
}

void p36_gpu_set_recurrent_gate_sigmoid(int on) {
    pthread_mutex_lock(&p36_vk_mu);
    p36_vk_gate_sigmoid = on != 0;
    pthread_mutex_unlock(&p36_vk_mu);
}

void p36_gpu_set_recurrent_group_interleaved(int on) {
    pthread_mutex_lock(&p36_vk_mu);
    p36_vk_group_interleaved = on != 0;
    pthread_mutex_unlock(&p36_vk_mu);
}

/* Bind a small f32/bf16 weight that lives in the model mmap. */
static p36_gpu_tensor *p36_vk_q4_weight_unlocked(const void *map, uint64_t size,
                                                 uint64_t off, uint64_t bytes) {
    const void *w = p36_gpu_weight_bytes(map, size, off, bytes);
    return w ? p36_vk_weight_get_unlocked(w, bytes) : NULL;
}

static int p36_vk_q4_ready_unlocked(void) {
    if (!p36_vk.ready) return 0;
    p36_vk_qwen4_init_kernels_unlocked();
    return 1;
}

int p36_gpu_qwen4_hc_norm_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t gamma_offset, uint32_t n_tok, float eps) {
    uint64_t bytes = (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float);
    if (!n_tok || !p36_gpu_tensor_range_ok(out, 0, bytes) || !p36_gpu_tensor_range_ok(x, 0, bytes)) return 0;
    struct { uint32_t n_tok; float eps; } pc = { n_tok, eps };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    p36_gpu_tensor *g = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, gamma_offset,
                                                       P36_QWEN4_HC_DIM * sizeof(float)) : NULL;
    ok = g != NULL;
    if (ok) {
        const p36_gpu_tensor *b[3] = { x, g, out };
        ok = p36_vk_run_unlocked("qwen4_hc_norm", &p36_vk_q4_hc_norm, b, &pc, sizeof(pc),
                                 P36_QWEN4_HC, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* inject may be NULL only for the output head mixer (ld == 256). */
int p36_gpu_qwen4_hc_lo_tensor(p36_gpu_tensor *lo, p36_gpu_tensor *inject,
                               const p36_gpu_tensor *li, uint32_t ld, uint32_t n_tok) {
    if (!n_tok || (ld != 256u && ld != 260u) || (ld == 260u && !inject)) return 0;
    if (!p36_gpu_tensor_range_ok(li, 0, (uint64_t)n_tok * ld * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(lo, 0, (uint64_t)n_tok * 256u * sizeof(float)) ||
        (inject && !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float)))) return 0;
    struct { uint32_t ld, n_tok; } pc = { ld, n_tok };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        /* with no inject the shader never writes binding 2, so lo stands in */
        const p36_gpu_tensor *b[3] = { li, lo, inject ? inject : lo };
        ok = p36_vk_run_unlocked("qwen4_hc_lo", &p36_vk_q4_hc_lo, b, &pc, sizeof(pc), n_tok, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_qwen4_hc_mean_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *xn,
                                 const p36_gpu_tensor *gate, uint32_t n_tok) {
    uint64_t wide = (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float);
    if (!n_tok || !p36_gpu_tensor_range_ok(xn, 0, wide) || !p36_gpu_tensor_range_ok(gate, 0, wide) ||
        !p36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float))) return 0;
    struct { uint32_t n_tok; } pc = { n_tok };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { xn, gate, out };
        ok = p36_vk_run_unlocked("qwen4_hc_mean", &p36_vk_q4_hc_mean, b, &pc, sizeof(pc),
                                 P36_QWEN4_EMBD / 256u, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* x[t][s] += b[t] * 2*sigmoid(inject[t][s]); with inject == NULL, x[t][s] = b[t]
 * (the residual starts as 4 copies of the embedding). */
int p36_gpu_qwen4_hc_combine_tensor(p36_gpu_tensor *x, const p36_gpu_tensor *b,
                                    const p36_gpu_tensor *inject, uint32_t n_tok) {
    if (!n_tok || !p36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(b, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float)) ||
        (inject && !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float)))) return 0;
    struct { uint32_t n_tok, mode; } pc = { n_tok, inject ? 0u : 1u };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *bb[3] = { x, b, inject ? inject : b };
        ok = p36_vk_run_unlocked("qwen4_hc_combine", &p36_vk_q4_hc_combine, bb, &pc, sizeof(pc),
                                 P36_QWEN4_EMBD / 256u, n_tok, P36_QWEN4_HC);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_qwen4_sigmoid_mul_tensor(p36_gpu_tensor *y, const p36_gpu_tensor *x,
                                     const p36_gpu_tensor *g, uint32_t n) {
    uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!n || !p36_gpu_tensor_range_ok(y, 0, bytes) || !p36_gpu_tensor_range_ok(x, 0, bytes) ||
        !p36_gpu_tensor_range_ok(g, 0, bytes)) return 0;
    struct { uint32_t n; } pc = { n };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { x, g, y };
        ok = p36_vk_run_unlocked("qwen4_sigmoid_mul", &p36_vk_q4_sigmoid_mul, b, &pc, sizeof(pc),
                                 (n + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* PLE block for one chunk of n_tok tokens of ONE sequence (layer 1, before
 * its hyper-connection mix).  key [n_tok][8192] and value [n_tok][2048] are
 * the ple_key / ple_value matvecs of the gathered n-gram embedding.
 * seq is scratch of (HIST + n_tok) rows of 8192 floats: the conv history is
 * copied in front of this chunk's normalised rows, so a chunked prefill and a
 * token-by-token decode see the same window.  state holds the HIST rows and
 * is advanced to the last HIST rows of seq.  gated is [n_tok][8192] scratch. */
int p36_gpu_qwen4_ple_tensor(p36_gpu_tensor *x,
                             const p36_gpu_tensor *key, const p36_gpu_tensor *value,
                             p36_gpu_tensor *gated, p36_gpu_tensor *seq, p36_gpu_tensor *state,
                             const void *model_map, uint64_t model_size,
                             uint64_t norm_key_off, uint64_t norm_query_off,
                             uint64_t norm_conv_off, uint64_t conv_w_off,
                             uint32_t n_tok, float eps) {
    const uint64_t row = (uint64_t)P36_QWEN4_HC_DIM * sizeof(float);
    const uint64_t hist_bytes = (uint64_t)P36_QWEN4_PLE_HIST * row;
    if (!n_tok ||
        !p36_gpu_tensor_range_ok(x, 0, n_tok * row) || !p36_gpu_tensor_range_ok(key, 0, n_tok * row) ||
        !p36_gpu_tensor_range_ok(gated, 0, n_tok * row) ||
        !p36_gpu_tensor_range_ok(value, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(seq, 0, hist_bytes + n_tok * row) ||
        !p36_gpu_tensor_range_ok(state, 0, hist_bytes)) return 0;

    p36_gpu_tensor *seq_hist = p36_gpu_tensor_view(seq, 0, hist_bytes);
    p36_gpu_tensor *seq_tail = p36_gpu_tensor_view(seq, (uint64_t)n_tok * row, hist_bytes);
    int ok = seq_hist && seq_tail &&
             p36_gpu_copy_f32_tensor(seq_hist, state, P36_QWEN4_PLE_HIST * P36_QWEN4_HC_DIM);
    if (ok) {
        pthread_mutex_lock(&p36_vk_mu);
        ok = p36_vk_q4_ready_unlocked();
        const uint64_t nb = P36_QWEN4_HC_DIM * sizeof(float);
        p36_gpu_tensor *nk = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_key_off, nb) : NULL;
        p36_gpu_tensor *nq = nk ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_query_off, nb) : NULL;
        p36_gpu_tensor *nc = nq ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_conv_off, nb) : NULL;
        /* BF16 [8192 channels][4 taps] */
        p36_gpu_tensor *cw = nc ? p36_vk_q4_weight_unlocked(model_map, model_size, conv_w_off,
                                                            P36_QWEN4_HC_DIM * 4u * 2u) : NULL;
        ok = cw != NULL;
        if (ok) {
            struct { uint32_t n_tok, hist; float eps; } gpc = { n_tok, P36_QWEN4_PLE_HIST, eps };
            const p36_gpu_tensor *gb[8] = { key, value, x, nk, nq, nc, gated, seq };
            ok = p36_vk_run_unlocked("qwen4_ple_gate", &p36_vk_q4_ple_gate, gb, &gpc, sizeof(gpc),
                                     n_tok, 1, 1);
        }
        if (ok) {
            struct { uint32_t n_tok, hist, dil; } cpc = { n_tok, P36_QWEN4_PLE_HIST, P36_QWEN4_PLE_DIL };
            const p36_gpu_tensor *cb[4] = { seq, cw, gated, x };
            ok = p36_vk_run_unlocked("qwen4_ple_conv", &p36_vk_q4_ple_conv, cb, &cpc, sizeof(cpc),
                                     P36_QWEN4_HC_DIM / 256u, n_tok, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
    }
    /* the last HIST rows of [history | chunk] become the next chunk's history */
    if (ok) ok = p36_gpu_copy_f32_tensor(state, seq_tail, P36_QWEN4_PLE_HIST * P36_QWEN4_HC_DIM);
    p36_gpu_tensor_free(seq_hist);
    p36_gpu_tensor_free(seq_tail);
    return ok;
}

int p36_gpu_qsa_pool_qrope_tensor(p36_gpu_tensor *q_out,
                                  p36_gpu_tensor *kraw_tail,
                                  p36_gpu_tensor *kpool_q8,
                                  p36_gpu_tensor *kpool_sc,
                                  const p36_gpu_tensor *q_in,
                                  const p36_gpu_tensor *k_in,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t q_norm_off, uint64_t k_norm_off,
                                  uint32_t pos0, uint32_t n_tok,
                                  uint32_t q_stride, uint32_t k_stride, uint32_t k_off,
                                  uint32_t do_q, float eps) {
    if (!n_tok || !q_out || !kraw_tail || !kpool_q8 || !kpool_sc || !q_in || !k_in) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    const uint64_t nb = 128u * sizeof(float);
    p36_gpu_tensor *qn = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, q_norm_off, nb) : NULL;
    p36_gpu_tensor *kn = qn ? p36_vk_q4_weight_unlocked(model_map, model_size, k_norm_off, nb) : NULL;
    ok = kn != NULL;
    if (ok) {
        const uint32_t b0 = pos0 >> 2u;
        const uint32_t b_end = (pos0 + n_tok) >> 2u;
        const uint32_t n_new = b_end - b0;
        const uint32_t n_pool_wgs = n_new > 0u ? n_new : 1u;
        const uint32_t n_q_wgs = do_q ? (n_tok * 4u) : 0u;
        struct {
            uint32_t pos0, n_tok, q_stride, k_stride, k_off, do_q;
            float eps;
            uint32_t pad;
        } pc = { pos0, n_tok, q_stride, k_stride, k_off, do_q, eps, 0u };
        const p36_gpu_tensor *b[8] = { q_in, k_in, qn, kn, kraw_tail, kpool_q8, kpool_sc, q_out };
        ok = p36_vk_run_unlocked("qsa_pool_qrope", &p36_vk_qsa_pool_qrope, b, &pc, sizeof(pc),
                                 n_pool_wgs + n_q_wgs, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Narrow only the temporary score matrix. The index, candidate and cold
 * request rows still cover the entire history and the entire prefill chunk. */
static uint32_t hr_score_batch(uint64_t bytes, uint32_t max_blocks, uint32_t active, uint32_t *stride) {
    if (!max_blocks || active > max_blocks) return 0;
    uint32_t cols = max_blocks;
    if (bytes < 64ull * max_blocks * sizeof(float) && max_blocks > 32768u) {
        cols = 32768u;
        while (cols < active && cols <= UINT32_MAX / 2u) cols *= 2u;
        if (cols < active || cols > max_blocks) cols = max_blocks;
    }
    *stride = cols;
    uint32_t rows = 64u;
    while (rows && bytes < (uint64_t)rows * cols * sizeof(float)) rows /= 2u;
    return rows;
}

int p36_gpu_qsa_select_and_attn_tensor(p36_gpu_tensor *attn_out,
                                       p36_gpu_tensor *scores_buf,
                                       p36_gpu_tensor *sel_blk,
                                       const p36_gpu_tensor *idx_q,
                                       const p36_gpu_tensor *kpool_q8,
                                       const p36_gpu_tensor *kpool_sc,
                                       const p36_gpu_tensor *attn_q,
                                       const p36_gpu_tensor *attn_qg,
                                       const p36_gpu_tensor *k_cache,
                                       const p36_gpu_tensor *v_cache,
                                       uint32_t pos0, uint32_t n_tok,
                                       uint32_t max_blocks,
                                       uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
                                       uint32_t k_cache_type, uint32_t v_cache_type,
                                       uint32_t k_cache_row_bytes, uint32_t v_cache_row_bytes,
                                       uint32_t split_k) {
    if (!n_tok || !attn_out || !scores_buf || !sel_blk || !idx_q || !kpool_q8 || !kpool_sc) return 0;
    const uint32_t n_blocks_all = (pos0 + n_tok) >> 2u;
    if (n_blocks_all > max_blocks) return 0;
    const bool hr_tier = p36_hr_tier_ring_blocks != 0u && p36_hr_tier_tab && p36_hr_tier_want;
    if (hr_tier && !(n_tok == 1u || (split_k && n_tok <= 16u)) && !(head_dim == 256u && n_head == n_head_kv * 8u)) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();

    /* Step 1+2: Score pooled blocks + exact top-512 radix select in sub-batches of up to 64 tokens */
    uint32_t score_stride = 0;
    const uint32_t batch_cap = hr_score_batch(scores_buf->bytes, max_blocks, n_blocks_all, &score_stride);
    if (!batch_cap) ok = 0;
    for (uint32_t t0 = 0u; ok && t0 < n_tok; t0 += batch_cap) {
        const uint32_t bm_tot = (n_tok - t0 < batch_cap) ? (n_tok - t0) : batch_cap;
        const uint32_t n_blk = (pos0 + t0 + bm_tot) >> 2u;
        if (n_blk > 512u) {
            const bool use_m8 = (bm_tot >= 4u);
            const uint32_t bm = use_m8 ? 8u : 1u;
            struct { uint32_t pos0, t0, batch_m, n_blocks, score_stride, p0, p1, p2; } spc = {
                pos0, t0, bm_tot, n_blk, score_stride, 0u, 0u, 0u
            };
            const p36_gpu_tensor *sb[4] = { idx_q, kpool_q8, kpool_sc, scores_buf };
            ok = p36_vk_run_unlocked(use_m8 ? "qsa_score_m8" : "qsa_score_m1",
                                     use_m8 ? &p36_vk_qsa_score_m8 : &p36_vk_qsa_score_m1,
                                     sb, &spc, sizeof(spc),
                                     (n_blk + 3u) >> 2u, (bm_tot + bm - 1u) / bm, 1u);
        }
        if (hr_tier) {
            /* candidate row per token (cold candidates = wish list, ring candidates); nothing after this dispatch
             * reads the scores again, so the 64-row score buffer is free for the next batch.  The tier only selects
             * once blocks have left the ring, i.e. far beyond 512 blocks. */
            struct { uint32_t pos0, t0, batch_m, score_stride, k, band, ring_lo, ring; } spc2 = {
                pos0, t0, bm_tot, score_stride, p36_hr_core_k ? p36_hr_core_k : 64u, p36_hr_tier_band,
                p36_hr_tier_ring_lo, p36_hr_tier_ring_blocks
            };
            const p36_gpu_tensor *sb2[2] = { scores_buf, p36_hr_tier_want };
            if (n_blk <= 512u) ok = 0;
            if (ok) ok = p36_vk_run_unlocked("qsa_tier_cand", &p36_vk_qsa_tier_cand, sb2, &spc2, sizeof(spc2), bm_tot, 1u, 1u);
            continue;
        }
        if (ok && n_blk > 512u && !hr_tier && p36_hr_core_k) {
            struct { uint32_t pos0, t0, batch_m, score_stride, k; float tau; uint32_t mask, pad; } cpc = {
                pos0, t0, bm_tot, score_stride, p36_hr_core_k, p36_hr_core_tau, 0u, 0u
            };
            const p36_gpu_tensor *cb[2] = { scores_buf, sel_blk };
            ok = p36_vk_run_unlocked("qsa_corecut", &p36_vk_qsa_corecut, cb, &cpc, sizeof(cpc), bm_tot, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t pos0, t0, batch_m, score_stride; } tpc = {
                pos0, t0, bm_tot, score_stride
            };
            const p36_gpu_tensor *tb[2] = { scores_buf, sel_blk };
            ok = p36_vk_run_unlocked("qsa_topk", &p36_vk_qsa_topk, tb, &tpc, sizeof(tpc),
                                     bm_tot, 1u, 1u);
        }
    }

    if (ok && hr_tier) {
        if (p36_hr_tier_batch_cb) {
            /* prefill chunk: the host reads the cold candidates of all rows, fetches the most wanted ones and
             * installs them (one wait per layer and chunk); the scores are not needed again */
            pthread_mutex_unlock(&p36_vk_mu);
            p36_hr_tier_batch_cb(0u, n_tok);
            pthread_mutex_lock(&p36_vk_mu);
        }
        struct { uint32_t pos0, t0, batch_m, k, ring_lo, ring; } ppc = {
            pos0, 0u, n_tok, p36_hr_core_k ? p36_hr_core_k : 64u, p36_hr_tier_ring_lo, p36_hr_tier_ring_blocks
        };
        const p36_gpu_tensor *pb[3] = { p36_hr_tier_want, p36_hr_tier_tab, sel_blk };
        ok = p36_vk_run_unlocked("qsa_tier_pick", &p36_vk_qsa_tier_pick, pb, &ppc, sizeof(ppc), n_tok, 1u, 1u);
    }
    /* Step 3: Sparse attention over the top-512 blocks + incomplete tail (0..3 tokens) */
    if (ok) {
        const uint32_t qg_stride = n_head * head_dim * 2u;
        /* Split-K decode path, also taken by small speculative-verify batches (split_k):
         * the single-pass kernel below gives one workgroup per (kv head, token), i.e. only
         * 8 workgroups for a 4-token verify, and cost 30 ms vs 11.5 ms per step at 24K.
         * Per token this is the exact M=1 decode math (same spans, same combine order). */
        const uint32_t split_tok_cap = 16u; /* = P36_MTP_MAX_DRAFT */
        if (n_tok == 1u || (split_k && n_tok <= split_tok_cap)) {
            const uint32_t n_spans = 8u;
            const uint32_t span_keys = 260u; /* 8 * 260 = 2080 >= 2051 max selected tokens */
            /* Sized for the largest verify batch at first use: never reallocated while an
             * earlier layer's dispatch in the open command buffer still reads it. */
            const uint64_t part_need = (uint64_t)split_tok_cap * n_head * n_spans * (head_dim + 2u) * sizeof(float);
            if (!p36_vk_qsa_part || p36_vk_qsa_part->bytes < part_need) {
                if (p36_vk_qsa_part) p36_vk_tensor_free_unlocked(p36_vk_qsa_part);
                p36_vk_qsa_part = p36_vk_tensor_alloc_dl_unlocked(part_need);
            }
            ok = (p36_vk_qsa_part != NULL);
            if (ok) {
                struct {
                    uint32_t pos0, n_head, n_head_kv, head_dim, qg_stride;
                    uint32_t n_spans, span_keys, k_type, v_type, k_row_bytes, v_row_bytes, pad;
                } apc = {
                    pos0, n_head, n_head_kv, head_dim, qg_stride,
                    n_spans, span_keys, k_cache_type, v_cache_type,
                    k_cache_row_bytes, v_cache_row_bytes, hr_tier ? p36_hr_tier_ring_blocks : 0u
                };
                const p36_gpu_tensor *ab[6] = { attn_q, attn_qg, k_cache, v_cache, sel_blk, p36_vk_qsa_part };
                ok = p36_vk_run_unlocked("qsa_attn_dec", hr_tier ? &p36_vk_qsa_attn_sparse_tier : &p36_vk_qsa_attn_sparse, ab, &apc, sizeof(apc),
                                         n_head, n_tok, n_spans);
            }
            if (ok) {
                /* attn_combine folds ceil(n_sel_tok / span_keys) spans for every token.  Use
                 * the last token's count: all tokens here have n_sel_tok in [1821, 2051]
                 * (pos0 + n_tok > 2048, n_tok <= 16), i.e. 8 spans, as their M=1 step would,
                 * and a span past a token's own keys is an exact no-op (m = -FLT_MAX, l = 0). */
                const uint32_t p_last     = pos0 + n_tok - 1u;
                const uint32_t n_full_blk = (p_last + 1u) >> 2u;
                const uint32_t n_sel_blk  = n_full_blk < 512u ? n_full_blk : 512u;
                const uint32_t n_sel_tok  = (n_sel_blk << 2u) + ((p_last + 1u) & 3u);
                struct {
                    uint32_t pos0, n_head, head_dim, n_spans, qg_stride, has_sinks, span_keys, tok0;
                } cpc = {
                    pos0, n_head, head_dim, n_spans, qg_stride, n_sel_tok << 1u, span_keys, 0u
                };
                const p36_gpu_tensor *cb[4] = { p36_vk_qsa_part, attn_qg, p36_vk_qsa_part, attn_out };
                ok = p36_vk_run_unlocked("qsa_attn_comb", &p36_vk.attn_combine, cb, &cpc, sizeof(cpc),
                                         n_head, n_tok, 1u);
            }
        } else if (head_dim == 256u && n_head == n_head_kv * 8u) {
            struct {
                uint32_t pos0, n_head, n_head_kv, head_dim, qg_stride;
                uint32_t n_spans, span_keys, k_type, v_type, k_row_bytes, v_row_bytes, pad;
            } apc = {
                pos0, n_head, n_head_kv, head_dim, qg_stride,
                1u, 0u, k_cache_type, v_cache_type,
                k_cache_row_bytes, v_cache_row_bytes, hr_tier ? p36_hr_tier_ring_blocks : 0u
            };
            const p36_gpu_tensor *ab[6] = { attn_q, attn_qg, k_cache, v_cache, sel_blk, attn_out };
            ok = p36_vk_run_unlocked("qsa_attn_pf_gqa8", hr_tier ? &p36_vk_qsa_attn_pf_gqa8_tier : &p36_vk_qsa_attn_pf_gqa8, ab, &apc, sizeof(apc),
                                     n_head_kv, n_tok, 1u);
        } else {
            struct {
                uint32_t pos0, n_head, n_head_kv, head_dim, qg_stride;
                uint32_t n_spans, span_keys, k_type, v_type, k_row_bytes, v_row_bytes, pad;
            } apc = {
                pos0, n_head, n_head_kv, head_dim, qg_stride,
                1u, 0u, k_cache_type, v_cache_type,
                k_cache_row_bytes, v_cache_row_bytes, 0u
            };
            const p36_gpu_tensor *ab[6] = { attn_q, attn_qg, k_cache, v_cache, sel_blk, attn_out };
            ok = p36_vk_run_unlocked("qsa_attn_pf", &p36_vk_qsa_attn_sparse, ab, &apc, sizeof(apc),
                                     n_head, n_tok, 1u);
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_qwen4_mtp_add_tensor(p36_gpu_tensor *res_hc, const p36_gpu_tensor *e_proj,
                                 uint32_t n_tok) {
    if (!n_tok ||
        !p36_gpu_tensor_range_ok(res_hc, 0, (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(e_proj, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float))) {
        return 0;
    }
    struct { uint32_t n_tok, D; } pc = { n_tok, P36_QWEN4_EMBD };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[2] = { res_hc, e_proj };
        ok = p36_vk_run_unlocked("qwen4_mtp_add", &p36_vk_q4_mtp_add, b, &pc, sizeof(pc),
                                 P36_QWEN4_EMBD / 256u, n_tok, P36_QWEN4_HC);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}
