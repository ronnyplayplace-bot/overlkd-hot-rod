static void p36_cpu_runtime_free(p36_cpu_runtime *rt) {
    if (!rt) return;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        free(rt->full[il].k);
        free(rt->full[il].v);
        free(rt->recurrent[il].conv);
        free(rt->recurrent[il].state);
    }
    free(rt->hidden);
    free(rt->next_hidden);
    free(rt->work0);
    free(rt->work1);
    free(rt->work2);
    free(rt->work3);
    free(rt->work4);
    free(rt->work5);
    free(rt->scores);
    free(rt->batch_hidden);
    free(rt->batch_next_hidden);
    free(rt->batch_norm);
    free(rt->batch_qg);
    free(rt->batch_q);
    free(rt->batch_k);
    free(rt->batch_v);
    free(rt->batch_attn_out);
    free(rt->batch_recur_qkv);
    free(rt->batch_recur_z);
    free(rt->batch_recur_alpha);
    free(rt->batch_recur_beta);
    free(rt->batch_recur_proj);
    free(rt->batch_ffn_gate_logits);
    free(rt->batch_ffn_shared_gate);
    free(rt->batch_ffn_shared_up);
    free(rt->batch_ffn_shared_mid);
    free(rt->batch_ffn_shared_out);
    free(rt->batch_ffn_scalar);
    free(rt->batch_xq);
    free(rt->batch_had);
    free(rt);
}

#ifndef P36_NO_GPU
static bool p36_gpu_tensor_zero(p36_gpu_tensor *tensor) {
    if (!tensor) return false;
    return p36_gpu_tensor_fill_zero(tensor, 0, p36_gpu_tensor_bytes(tensor)) != 0;
}

static bool p36_gpu_tensor_all_finite(const p36_gpu_tensor *tensor, uint32_t n) {
    float *p = p36_gpu_tensor_contents_named((p36_gpu_tensor *)tensor, "submit_wait_all_finite");
    return p && p36_all_finite(p, n);
}

static bool p36_gpu_tensor_scale_host(p36_gpu_tensor *tensor, uint32_t n, float scale) {
    float *p = p36_gpu_tensor_contents_named(tensor, "submit_wait_scale_host");
    if (!p) return false;
    p36_scale_inplace(p, n, scale);
    return true;
}

static bool p36_gpu_embed_tokens(const p36_model *m, const p36_tensor *t,
                                 const int *tokens, uint32_t n_tok, p36_gpu_tensor *dst) {
    /* Decode takes the row straight off the device copy of the table: no
     * host dequant, and no host write into a staging buffer the GPU is
     * about to read.  Prefill batches and the hadamard-inverse variant
     * keep the host path. */
    if (!t->hadamard_inverse &&
        (t->type == P36_TENSOR_Q8_0 || t->type == P36_TENSOR_Q4_K)) {
        p36_gpu_embed_table_prepare(m->map, m->size, t->abs_offset, t->bytes);
    }
    if (n_tok == 1 && !t->hadamard_inverse &&
        tokens[0] >= 0 && tokens[0] < (int)P36_N_VOCAB &&
        p36_gpu_embed_row_tensor(dst, m->map, m->size, t->abs_offset, t->bytes,
                                 P36_N_EMBD, (uint32_t)t->type, NULL,
                                 (uint32_t)tokens[0])) {
        return true;
    }
    static int hr_prof = -1;
    if (hr_prof < 0) { const char *pe = getenv("HR_CYCPROF"); hr_prof = pe && pe[0] == '2'; }
    const double hr_t0 = hr_prof ? p36_now_sec() : 0.0;
    float *p = p36_gpu_tensor_contents_named(dst, "submit_wait_embed_tokens");
    if (!p) return false;
    const double hr_t1 = hr_prof ? p36_now_sec() : 0.0;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] < 0 || tokens[i] >= (int)P36_N_VOCAB) return false;
        float *row = p + (uint64_t)i * P36_N_EMBD;
        if (!p36_tensor_row_to_float(m, t, (uint64_t)tokens[i], row, P36_N_EMBD)) {
            return false;
        }
        if (t->hadamard_inverse) p36_hadamard_inverse_host(row, P36_N_EMBD);
    }
    if (hr_prof && n_tok <= 16u)
        fprintf(stderr, "p36: emb t=%.6f n=%u map=%.3f rows=%.3f\n", hr_t0, n_tok,
                (hr_t1 - hr_t0) * 1e3, (p36_now_sec() - hr_t1) * 1e3);
    return true;
}

/* Build the n_tok conv windows in token order while sliding the persistent
 * conv history, exactly n_tok runs of p36_recurrent_conv_step(). */
static P36_MAYBE_UNUSED bool p36_gpu_recurrent_conv_step(p36_gpu_tensor *cache_conv,
                                        const p36_gpu_tensor *cur,
                                        p36_gpu_tensor *window,
                                        uint32_t n_tok) {
    const uint32_t hist = P36_N_SSM_CONV - 1u;
    const size_t row_bytes = (size_t)P36_N_SSM_CONV_DIM * sizeof(float);
    float *cachep = p36_gpu_tensor_contents_named(cache_conv, "submit_wait_conv_cache");
    float *windowp = p36_gpu_tensor_contents_named(window, "submit_wait_conv_window");
    float *curp = p36_gpu_tensor_contents_named((p36_gpu_tensor *)cur, "submit_wait_conv_cur");
    if (!cachep || !windowp || !curp) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        float *wt = windowp + (uint64_t)t * P36_N_SSM_CONV * P36_N_SSM_CONV_DIM;
        const float *ct = curp + (uint64_t)t * P36_N_SSM_CONV_DIM;
        for (uint32_t i = 0; i < hist; i++) {
            memcpy(wt + (uint64_t)i * P36_N_SSM_CONV_DIM,
                   cachep + (uint64_t)i * P36_N_SSM_CONV_DIM,
                   row_bytes);
        }
        memcpy(wt + (uint64_t)hist * P36_N_SSM_CONV_DIM, ct, row_bytes);
        if (hist > 1u) {
            memmove(cachep,
                    cachep + P36_N_SSM_CONV_DIM,
                    (size_t)(hist - 1u) * row_bytes);
        }
        memcpy(cachep + (uint64_t)(hist - 1u) * P36_N_SSM_CONV_DIM, ct, row_bytes);
    }
    return true;
}

static P36_MAYBE_UNUSED bool p36_gpu_extract_full_attn_q(p36_gpu_tensor *dst, const p36_gpu_tensor *qg, uint32_t n_tok) {
    const float *src = p36_gpu_tensor_contents_named((p36_gpu_tensor *)qg, "submit_wait_extract_q_src");
    float *out = p36_gpu_tensor_contents_named(dst, "submit_wait_extract_q_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t h = 0; h < P36_N_HEAD; h++) {
            memcpy(out + ((uint64_t)t * P36_N_HEAD + h) * P36_N_HEAD_DIM,
                   src + (uint64_t)t * P36_N_HEAD * P36_N_HEAD_DIM * 2u + (uint64_t)h * P36_N_HEAD_DIM * 2u,
                   (size_t)P36_N_HEAD_DIM * sizeof(float));
        }
    }
    return true;
}

static P36_MAYBE_UNUSED bool p36_gpu_extract_recurrent_v(p36_gpu_tensor *dst, const p36_gpu_tensor *conv, uint32_t n_tok) {
    const float *src = p36_gpu_tensor_contents_named((p36_gpu_tensor *)conv, "submit_wait_extract_v_src");
    float *out = p36_gpu_tensor_contents_named(dst, "submit_wait_extract_v_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        memcpy(out + (uint64_t)t * P36_N_SSM_INNER,
               src + (uint64_t)t * P36_N_SSM_CONV_DIM + (uint64_t)P36_N_SSM_QK * 2u,
               (size_t)P36_N_SSM_INNER * sizeof(float));
    }
    return true;
}

static bool p36_gpu_tensor_matmul_scaled(const p36_model *m,
                                         const p36_tensor *t,
                                         const p36_gpu_tensor *x,
                                         p36_gpu_tensor *out,
                                         uint32_t in_dim,
                                         uint32_t out_dim,
                                         uint32_t n_tok,
                                         float scale) {
    bool ok = false;
    if (!m || !t || !x || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case P36_TENSOR_F32:
        ok = p36_gpu_matmul_f32_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                              in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_F16:
        ok = p36_gpu_matmul_f16_tensor(out, m->map, m->size, t->abs_offset,
                                       in_dim, out_dim, x, n_tok) != 0;
        if (ok && scale != 1.0f) ok = p36_gpu_tensor_scale_host(out, n_tok * out_dim, scale);
        break;
    case P36_TENSOR_BF16:
        ok = p36_gpu_matmul_bf16_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_Q8_0:
        ok = p36_gpu_matmul_q8_0_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_Q2_K:
    case P36_TENSOR_Q3_K:
    case P36_TENSOR_Q4_K:
    case P36_TENSOR_Q5_K:
    case P36_TENSOR_Q6_K:
        ok = p36_gpu_matmul_k_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                  t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_IQ3_XXS:
    case P36_TENSOR_IQ3_S:
    case P36_TENSOR_IQ2_XXS:
    case P36_TENSOR_IQ2_XS:
    case P36_TENSOR_IQ2_S:
    case P36_TENSOR_IQ1_S:
    case P36_TENSOR_IQ4_NL:
    case P36_TENSOR_IQ4_XS:
    case P36_TENSOR_IQ1_M:
        ok = p36_gpu_matmul_iq_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                   t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_BCQ_NF4B:
    case P36_TENSOR_BCQ_Q6R:
    case P36_TENSOR_BCQ_Q8R:
    case P36_TENSOR_BCQ_F16:
        ok = p36_gpu_bcq_dense_tensor(out, x, t->bcq_id, n_tok) != 0;
        if (ok && scale != 1.0f) ok = p36_gpu_tensor_scale_host(out, n_tok * out_dim, scale);
        break;
    default:
        return false;
    }
    return ok;
}

static bool p36_gpu_tensor_matmul_q8_scaled(const p36_model *m,
                                            const p36_tensor *t,
                                            const p36_gpu_tensor *xq,
                                            p36_gpu_tensor *out,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            uint32_t n_tok,
                                            float scale) {
    if (!m || !t || !xq || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case P36_TENSOR_Q2_K:
    case P36_TENSOR_Q3_K:
    case P36_TENSOR_Q4_K:
    case P36_TENSOR_Q5_K:
    case P36_TENSOR_Q6_K:
        return p36_gpu_matmul_k_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    case P36_TENSOR_Q2_0:
    case P36_TENSOR_PQ2_0:
    case P36_TENSOR_PTQ1_0:
    case P36_TENSOR_IQ3_XXS:
    case P36_TENSOR_IQ3_S:
    case P36_TENSOR_IQ2_XXS:
    case P36_TENSOR_IQ2_XS:
    case P36_TENSOR_IQ2_S:
    case P36_TENSOR_IQ1_S:
    case P36_TENSOR_IQ4_NL:
    case P36_TENSOR_IQ4_XS:
    case P36_TENSOR_IQ1_M:
        return p36_gpu_matmul_iq_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    default:
        return false;
    }
}

static bool p36_gpu_tensor_matmul_q8_or_float_scaled(const p36_model *m,
                                                     const p36_tensor *t,
                                                     const p36_gpu_tensor *x,
                                                     const p36_gpu_tensor *xq,
                                                     p36_gpu_tensor *out,
                                                     uint32_t in_dim,
                                                     uint32_t out_dim,
                                                     uint32_t n_tok,
                                                     float scale) {
    if (!t) return false;
    if (t->type == P36_TENSOR_F32 || t->type == P36_TENSOR_F16 ||
        t->type == P36_TENSOR_BF16 || t->type == P36_TENSOR_Q8_0 ||
        p36_tensor_is_bcq(t)) {
        return p36_gpu_tensor_matmul_scaled(m, t, x, out, in_dim, out_dim, n_tok, scale);
    }
    return p36_gpu_tensor_matmul_q8_scaled(m, t, xq, out, in_dim, out_dim, n_tok, scale);
}

static bool p36_gpu_tensor_matmul_dense_q8_scaled(const p36_model *m,
                                                   const p36_tensor *t,
                                                   const p36_gpu_tensor *x,
                                                   const p36_gpu_tensor *xq,
                                                   p36_gpu_tensor *out,
                                                   uint32_t in_dim,
                                                   uint32_t out_dim,
                                                   uint32_t n_tok,
                                                   float scale) {
    if (!P36_MODEL_DENSE)
        return p36_gpu_tensor_matmul_scaled(m, t, x, out,
                                            in_dim, out_dim, n_tok, scale);
    return p36_gpu_tensor_matmul_q8_or_float_scaled(m, t, x, xq, out,
                                                     in_dim, out_dim, n_tok, scale);
}

static bool p36_inkling2_vulkan_runtime_reset(p36_vulkan_runtime *rt);
static void p36_inkling2_vulkan_runtime_free(p36_vulkan_runtime *rt);
static p36_vulkan_runtime *p36_inkling2_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap);
static bool p36_inkling2_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt, uint32_t need, uint32_t limit, uint32_t rows);


#ifndef P36_NO_GPU
/* ==== HR_KVTIER: tiered KV store for the full-attention layers (lab switch, off by default) =====================
 * HR_KVTIER="R,C,K,BAND[,SYNCPF]"  (blocks = groups of 4 positions; e.g. 2048,4096,64,128,1)
 *   R     ring: the newest R blocks stay in the KV tensors at slot (block % R)
 *   C     cold cache slots behind the ring; every other block lives only in a file on the NVMe
 *         (HR_KVTIER_DIR, default /var/tmp/hotrod-kvtier; O_DIRECT, one 4-KiB page = K+V of one block and layer)
 *   K     core: per query only the K best-scored RESIDENT blocks are selected by score, the rest of the 512 slots
 *         goes to the newest resident blocks (qsa_corecut.comp)
 *   BAND  wish list: the BAND best blocks per query by production score; missing ones are read in the background
 *         and are resident from a later pass on (decode never waits for the disk)
 *   SYNCPF 1 (default): prefill chunks wait for their wish list before selecting (one wait per layer and chunk;
 *         the scores are computed once: qsa_tier_cand keeps a candidate row per token, qsa_tier_pick selects from it)
 * The KV tensors of the ten layers and of the MTP head (HR_KVTIER_NO_MTP=1: head stays resident) shrink from ctx rows
 * to 4*(R+C) rows; the index keys (132 B per block and layer) stay resident: the score kernel reads all of them.  Bank-free profile only.  Without the variable nothing below runs. */
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
extern uint32_t p36_hr_core_k, p36_hr_tier_ring_blocks, p36_hr_tier_band, p36_hr_tier_ring_lo, p36_hr_tier_ring_rows;
extern float p36_hr_core_tau;
extern p36_gpu_tensor *p36_hr_tier_tab, *p36_hr_tier_want;
extern void (*p36_hr_tier_batch_cb)(uint32_t t0, uint32_t n);

enum { HRT_LAYERS = 16, HRT_PAGE = 4096, HRT_NONE = 0xffffffffu, HRT_THREADS = 32,
       HRT_WROW = 1024, HRT_WCOLD = 256 };   /* candidate row of qsa_tier_cand: the first HRT_WCOLD entries are the wish list */
typedef struct hrt_job { struct hrt_job *next; uint32_t li, blk, gen; uint64_t ordinal; bool read_ok; uint8_t *page; } hrt_job;
typedef struct {
    uint32_t *tab;            /* host copy of the cold table: block -> slot (>= R) or HRT_NONE */
    uint32_t dirty[1024];     /* changed entries since the last upload */
    uint32_t n_dirty;         /* > 1024: upload everything */
    uint32_t *slot_blk;       /* cold slot -> block (HRT_NONE = free) */
    uint32_t *slot_stamp;     /* last use of this layer (stamp) a cold slot was wished for */
    uint32_t stamp;           /* +1 per forward and per prefill fetch of this layer: slot ages count uses of the layer */
    uint32_t *pend;           /* block -> generation of a queued read (0 = none) */
    uint32_t n_used, hand;
    uint32_t want_rows;       /* rows of this layer's last decode forward whose wish lists are still unread */
    bool tab_dirty;           /* host table changed since the last upload */
    p36_gpu_tensor *g_tab, *g_want;
} hrt_layer;
static struct {
    int state;                /* 0 unknown, 1 off, 2 on */
    uint32_t R, C, K, band, sync_pf, max_blocks, n_layers, n_main;   /* n_layers includes the MTP head (last) */
    bool defer_writes, failed;
    uint32_t head_lo;
    uint32_t det;             /* HR_KVTIER_DET=1 (test switch): selection independent of what happens to be resident */
    uint32_t il_of[HRT_LAYERS];
    hrt_layer L[HRT_LAYERS];
    int fd, fd_w;             /* fd: O_DIRECT reads; fd_w: buffered writes (O_DIRECT writes reach only 30-100 MB/s on this ext4) */
    uint64_t w_since_drop;
    p36_vulkan_runtime *cb_rt; uint32_t cb_li;
    uint32_t ring_hi, ring_lo, persist_hi, gen;   /* ring_lo: blocks >= ring_lo are still in the ring */
    uint8_t *iobuf;
    p36_gpu_tensor *g_want_all;   /* one tensor for the wish lists of all layers: one readback per forward */
    p36_gpu_tensor *g_want_prefill;   /* shared by synchronous layer calls */
    uint32_t want_cap;               /* async rows retained per layer */
    pthread_mutex_t mu;
    pthread_cond_t cv, cv_done;
    hrt_job *q_head, *q_tail, *done;
    uint32_t inflight;
    pthread_t th[HRT_THREADS];
    bool threads;
    bool refill;
    uint64_t offered, added, missing, installed;
    uint64_t n_async, n_sync, n_persist, n_evict, n_fwd;
    double ms_sync, ms_gpu, ms_persist, ms_apply, ms_want, ms_begin;   /* ms_gpu: wait for the GPU before a wish list can be read */
} hrt;

/* GPU buffers are mapped write-combined: plain loads from them are uncached and slow (about 100 MB/s measured for
 * the ring write-out), streaming loads are not. */
#if defined(__x86_64__)
#include <smmintrin.h>
__attribute__((target("sse4.1")))
static void hrt_copy_wc(void *dst, const void *src, size_t n) {
    const uint8_t *s = src; uint8_t *d = dst;
    if ((((uintptr_t)s) & 15u) == 0u) {
        for (; n >= 64u; n -= 64u, s += 64, d += 64) {
            const __m128i a = _mm_stream_load_si128((__m128i *)s), b = _mm_stream_load_si128((__m128i *)(s + 16));
            const __m128i c = _mm_stream_load_si128((__m128i *)(s + 32)), e = _mm_stream_load_si128((__m128i *)(s + 48));
            _mm_storeu_si128((__m128i *)d, a); _mm_storeu_si128((__m128i *)(d + 16), b);
            _mm_storeu_si128((__m128i *)(d + 32), c); _mm_storeu_si128((__m128i *)(d + 48), e);
        }
    }
    if (n) memcpy(d, s, n);
}
#else
static void hrt_copy_wc(void *dst, const void *src, size_t n) { memcpy(dst, src, n); }
#endif
static double hrt_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}
static bool hrt_on(void) {
    if (hrt.state == 0) {
        const char *e = getenv("HR_KVTIER");
        hrt.state = 1;
        if (e && e[0]) {
            unsigned r = 0, c = 0, k = 0, b = 0, sp = 1;
            if (sscanf(e, "%u,%u,%u,%u,%u", &r, &c, &k, &b, &sp) >= 4 && r >= 1024u && (r % 128u) == 0u && c >= 1024u && k >= 1u && k <= 128u && b >= k && b <= 256u) {
                hrt.R = r; hrt.C = c; hrt.K = k; hrt.band = b; hrt.sync_pf = sp; hrt.state = 2;
                /* test switch for byte-exact acceptance runs: every forward (decode too) waits for its complete
                 * core before selecting, wish list = core, and only ring blocks fill the remaining slots.  The
                 * selection is then a function of the scores alone.  Default stays: decode never waits. */
                const char *de = getenv("HR_KVTIER_DET");
                const char *defer = getenv("HR_KVTIER_DEFER");
                hrt.defer_writes = defer && !strcmp(defer, "1");
                const char *fill = getenv("HR_KVTIER_REFILL");
                hrt.refill = fill && !strcmp(fill, "1");
                hrt.det = de && de[0] == '1';
                if (hrt.det) { hrt.band = hrt.K; hrt.sync_pf = 1; }
            } else fprintf(stderr, "HR_KVTIER: bad value '%s' (R,C,K,BAND[,SYNCPF]; R >= 1024 multiple of 128, C >= 1024, K <= 128, K <= BAND <= 256): off\n", e);
        }
    }
    return hrt.state == 2;
}
static uint32_t hrt_rows(void) { return hrt_on() ? 4u * (hrt.R + hrt.C) : 0u; }
static p36_vulkan_full_attn_cache *hrt_cache(p36_vulkan_runtime *rt, uint32_t li) {
    return hrt.il_of[li] >= P36_N_LAYER ? &rt->mtp_full : &rt->full[hrt.il_of[li]];
}
/* first block of a layer that is read from the ring.  The MTP head writes draft rows a few positions ahead of the
 * committed text, i.e. over the oldest ring blocks: for the head those count as cold already. */
static uint32_t hrt_lo(uint32_t li) {
    return hrt.il_of[li] >= P36_N_LAYER ? hrt.head_lo : hrt.ring_lo;
}

static void *hrt_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&hrt.mu);
        while (!hrt.q_head) pthread_cond_wait(&hrt.cv, &hrt.mu);
        hrt_job *j = hrt.q_head;
        hrt.q_head = j->next;
        if (!hrt.q_head) hrt.q_tail = NULL;
        pthread_mutex_unlock(&hrt.mu);
        const off_t off = ((off_t)j->li * hrt.max_blocks + j->blk) * HRT_PAGE;
        ssize_t got;
        do { got = pread(hrt.fd, j->page, HRT_PAGE, off); } while (got < 0 && errno == EINTR);
        j->read_ok = (got == HRT_PAGE);
        pthread_mutex_lock(&hrt.mu);
        j->next = hrt.done; hrt.done = j;
        if (--hrt.inflight == 0) pthread_cond_broadcast(&hrt.cv_done);
        pthread_mutex_unlock(&hrt.mu);
    }
    return NULL;
}
static void hrt_enqueue(uint32_t li, uint32_t blk) {
    hrt_job *j = malloc(sizeof(*j));
    if (!j || posix_memalign((void **)&j->page, HRT_PAGE, HRT_PAGE)) {
        free(j); hrt.failed = true; return;
    }
    static uint64_t serial; /* one submitting inference thread */
    j->ordinal=++serial;
    j->li = li; j->blk = blk; j->gen = hrt.gen; j->next = NULL;
    hrt.L[li].pend[blk] = hrt.gen;
    pthread_mutex_lock(&hrt.mu);
    if (hrt.q_tail) hrt.q_tail->next = j; else hrt.q_head = j;
    hrt.q_tail = j;
    hrt.inflight++;
    pthread_cond_signal(&hrt.cv);
    pthread_mutex_unlock(&hrt.mu);
}
static void hrt_set_tab(hrt_layer *L, uint32_t blk, uint32_t v) {
    if (L->tab[blk] == v) return;
    L->tab[blk] = v;
    L->tab_dirty = true;
    if (L->n_dirty < 1024u) L->dirty[L->n_dirty] = blk;
    L->n_dirty++;
}
/* one upload per layer and forward instead of one per entry */
static void hrt_flush_tabs(void) {
    for (uint32_t li = 0; li < hrt.n_layers; li++) {
        hrt_layer *L = &hrt.L[li];
        if (!L->tab_dirty) continue;
        uint32_t *g = p36_gpu_tensor_contents_named(L->g_tab, "submit_wait_tensor_write");
        if (!g) hrt.failed = true;
        else {
            if (L->n_dirty > 1024u) memcpy(g, L->tab, (size_t)hrt.max_blocks * sizeof(uint32_t));
            else for (uint32_t i = 0; i < L->n_dirty; i++) g[L->dirty[i]] = L->tab[L->dirty[i]];
        }
        L->tab_dirty = false; L->n_dirty = 0;
    }
}
/* move finished reads into cold slots (GPU idle: called before a forward or between the two prefill phases) */
static void hrt_apply(p36_vulkan_runtime *rt) {
    pthread_mutex_lock(&hrt.mu);
    hrt_job *j = hrt.done;
    hrt.done = NULL;
    pthread_mutex_unlock(&hrt.mu);
    const double t0 = hrt_now_ms();
    uint8_t *kp[HRT_LAYERS] = {0}, *vp[HRT_LAYERS] = {0};      /* mapped KV tensors, fetched once per layer */
    while (j) {
        hrt_job *nx = j->next;
        hrt_layer *L = &hrt.L[j->li];
        if (j->gen == hrt.gen && L->pend[j->blk] == hrt.gen && L->tab[j->blk] == HRT_NONE && j->blk < hrt_lo(j->li)) {
            if (!j->read_ok) {
                if (!hrt.failed) fprintf(stderr, "HR_KVTIER: read failed layer=%u block=%u\n", j->li, j->blk);
                hrt.failed = true;
            }
            uint32_t slot = HRT_NONE;
            if (L->n_used < hrt.C) slot = L->n_used++;
            else {
                /* clock hand instead of a full scan: first slot that was not wished for in the last two uses of the
                 * layer (an older one if one is within the next 64 slots: measured, a longer search only costs time -
                 * prefill chunks ask for new blocks every time) */
                uint32_t best = HRT_NONE, bs = 0xffffffffu;
                for (uint32_t n = 0; n < hrt.C + 64u && best == HRT_NONE; n++) {
                    const uint32_t i = L->hand; L->hand = (L->hand + 1u) % hrt.C;
                    const uint32_t age = L->stamp - L->slot_stamp[i];
                    if (age >= (n < 64u ? 16u : 2u)) { best = i; bs = L->slot_stamp[i]; }
                }
                if (best != HRT_NONE && bs + 2u <= L->stamp) {
                    if (L->slot_blk[best] != HRT_NONE) hrt_set_tab(L, L->slot_blk[best], HRT_NONE);
                    slot = best; hrt.n_evict++;
                }
            }
            if (slot != HRT_NONE && !hrt.failed) {
                p36_vulkan_full_attn_cache *c = hrt_cache(rt, j->li);
                const uint64_t row = 4ull * (hrt.R + slot);
                if (!kp[j->li]) {
                    kp[j->li] = p36_gpu_tensor_contents_named(c->k, "submit_wait_tensor_write");
                    vp[j->li] = p36_gpu_tensor_contents_named(c->v, "submit_wait_tensor_write");
                }
                if (!kp[j->li] || !vp[j->li]) hrt.failed = true;
                else {
                    memcpy(kp[j->li] + row * c->k_row_bytes, j->page, 4u * c->k_row_bytes);
                    memcpy(vp[j->li] + row * c->v_row_bytes, j->page + 4u * c->k_row_bytes, 4u * c->v_row_bytes);
                    L->slot_blk[slot] = j->blk; L->slot_stamp[slot] = L->stamp;
                    hrt_set_tab(L, j->blk, hrt.R + slot);
                    hrt.installed++;
                }
            }
        }
        if (L->pend[j->blk] == j->gen) L->pend[j->blk] = 0;
        free(j->page); free(j);
        j = nx;
    }
    hrt_flush_tabs();
    hrt.ms_apply += hrt_now_ms() - t0;
}
/* wish list rows of one layer -> background reads; returns the number queued */
static uint32_t hrt_wish(uint32_t li, const uint32_t *want, uint32_t rows, uint32_t cold_hi, uint32_t limit) {
    hrt_layer *L = &hrt.L[li];
    uint32_t queued = 0;
    /* decode never waits for the disk, so the read queue must not grow without bound: every queued read holds a
     * 4-KiB page (512K-token test: MemAvailable dipped by 200 MB in two turns whose wishes outran the disk).  Beyond
     * 2048 open reads (8 MB) new wishes are dropped; they come again with the next forward if still wanted. */
    pthread_mutex_lock(&hrt.mu);
    const uint32_t active = hrt.inflight;
    pthread_mutex_unlock(&hrt.mu);
    if (active >= 2048u) limit = 0;
    else if (limit > 2048u - active) limit = 2048u - active;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t *w = want + (size_t)r * HRT_WROW;
        for (uint32_t i = 0; i < HRT_WCOLD; i++) {
            const uint32_t b = w[i];
            if (b >= cold_hi || b >= hrt.max_blocks) continue;          /* ring block, or unused entry */
            const uint32_t s = L->tab[b];
            if (s != HRT_NONE) { if (s >= hrt.R) L->slot_stamp[s - hrt.R] = L->stamp; continue; }
            if (L->pend[b] == hrt.gen || queued >= limit) continue;
            hrt_enqueue(li, b); queued++;
        }
    }
    return queued;
}
static void hrt_reset(p36_vulkan_runtime *rt) {
    if (hrt.state != 2 || !hrt.n_layers) return;
    (void)rt;
    pthread_mutex_lock(&hrt.mu);
    while (hrt.inflight) pthread_cond_wait(&hrt.cv_done, &hrt.mu);
    hrt_job *j = hrt.done; hrt.done = NULL;
    pthread_mutex_unlock(&hrt.mu);
    while (j) { hrt_job *nx = j->next; free(j->page); free(j); j = nx; }
    hrt.failed = false;
    hrt.gen++; if (hrt.gen == 0) hrt.gen = 1;
    for (uint32_t li = 0; li < hrt.n_layers; li++) {
        hrt_layer *L = &hrt.L[li];
        memset(L->tab, 0xff, (size_t)hrt.max_blocks * sizeof(uint32_t));
        memset(L->pend, 0, (size_t)hrt.max_blocks * sizeof(uint32_t));
        memset(L->slot_blk, 0xff, (size_t)hrt.C * sizeof(uint32_t));
        memset(L->slot_stamp, 0, (size_t)hrt.C * sizeof(uint32_t));
        L->n_used = 0; L->want_rows = 0; L->stamp = 2;
        const char *replay = getenv("HR_ANCHOR_TIER");
        if(replay && !strcmp(replay,"1")) L->hand=0;
        L->tab_dirty = false; L->n_dirty = 0;
        if (!p36_gpu_tensor_write(L->g_tab, 0, L->tab, (uint64_t)hrt.max_blocks * sizeof(uint32_t))) hrt.failed = true;
    }
    hrt.head_lo = hrt.ring_hi = hrt.ring_lo = hrt.persist_hi = 0;
}
static bool hrt_init(p36_vulkan_runtime *rt, uint32_t prefill_cap) {
    if (!hrt_on() || hrt.n_layers) return true;
    if (!rt->qsa_max_blocks) { fprintf(stderr, "HR_KVTIER: needs the sparse indexer (ctx > 2048): off\n"); hrt.state = 1; return true; }
    hrt.max_blocks = rt->qsa_max_blocks;
    uint32_t n = 0;
    for (uint32_t il = 0; il < P36_N_LAYER && n < HRT_LAYERS; il++) if (p36_layer_is_full_attention(il)) hrt.il_of[n++] = il;
    hrt.n_main = n;
    if (rt->mtp_enabled && n < HRT_LAYERS && !getenv("HR_KVTIER_NO_MTP")) hrt.il_of[n++] = P36_N_LAYER;
    const char *dir = getenv("HR_KVTIER_DIR");
    char path[512];
    const int plen = snprintf(path, sizeof(path), "%s/kvtier-%d.bin",
                              dir && dir[0] ? dir : "/var/tmp/hotrod-kvtier", (int)getpid());
    if (plen < 0 || (size_t)plen >= sizeof(path)) return false;
    hrt.fd = open(path, O_RDWR | O_CREAT | O_EXCL | O_DIRECT | O_CLOEXEC, 0600);
    if (hrt.fd < 0) { fprintf(stderr, "HR_KVTIER: cannot create %s\n", path); return false; }
    /* Reopen the same anonymous inode without O_DIRECT for buffered writes. */
    if (unlink(path)) { close(hrt.fd); return false; }
    char proc[64];
    snprintf(proc, sizeof(proc), "/proc/self/fd/%d", hrt.fd);
    hrt.fd_w = open(proc, O_RDWR | O_CLOEXEC);
    if (hrt.fd_w < 0) { close(hrt.fd); return false; }
    if (posix_memalign((void **)&hrt.iobuf, HRT_PAGE, (size_t)512u * HRT_PAGE)) return false;
    memset(hrt.iobuf, 0, (size_t)512u * HRT_PAGE);
    const char *compact_want = getenv("HR_KVTIER_COMPACT_WANT");
    const bool shared_prefill = compact_want && !strcmp(compact_want, "1") &&
                                hrt.sync_pf && prefill_cap > P36_MTP_MAX_DRAFT;
    const uint64_t row_bytes = (uint64_t)HRT_WROW * sizeof(uint32_t);
    hrt.want_cap = shared_prefill ? P36_MTP_MAX_DRAFT : prefill_cap;
    const uint64_t async_bytes = (uint64_t)n * hrt.want_cap * row_bytes;
    const uint64_t prefill_bytes = shared_prefill ? prefill_cap * row_bytes : 0;
    hrt.g_want_all = p36_gpu_tensor_alloc(async_bytes + prefill_bytes);
    if (!hrt.g_want_all) return false;
    if (shared_prefill) {
        hrt.g_want_prefill = p36_gpu_tensor_view(hrt.g_want_all, async_bytes, prefill_bytes);
        if (!hrt.g_want_prefill) return false;
        fprintf(stderr, "HR_KVTIER: compact candidate buffer %.3f MiB (was %.3f MiB)\n",
                (double)(async_bytes + prefill_bytes) / 1048576.0,
                (double)n * prefill_cap * row_bytes / 1048576.0);
    }
    for (uint32_t li = 0; li < n; li++) {
        hrt_layer *L = &hrt.L[li];
        L->tab = malloc((size_t)hrt.max_blocks * sizeof(uint32_t));
        L->pend = calloc(hrt.max_blocks, sizeof(uint32_t));
        L->slot_blk = malloc((size_t)hrt.C * sizeof(uint32_t));
        L->slot_stamp = calloc(hrt.C, sizeof(uint32_t));
        L->g_tab = p36_gpu_tensor_alloc((uint64_t)hrt.max_blocks * sizeof(uint32_t));
        L->g_want = p36_gpu_tensor_view(hrt.g_want_all, (uint64_t)li * hrt.want_cap * row_bytes,
                                        (uint64_t)hrt.want_cap * row_bytes);
        if (!L->tab || !L->pend || !L->slot_blk || !L->slot_stamp || !L->g_tab || !L->g_want) return false;
    }
    pthread_mutex_init(&hrt.mu, NULL); pthread_cond_init(&hrt.cv, NULL); pthread_cond_init(&hrt.cv_done, NULL);
    int workers = 0;
    for (; workers < HRT_THREADS; workers++)
        if (pthread_create(&hrt.th[workers], NULL, hrt_worker, NULL)) break;
    if (!workers) return false;
    if (workers < HRT_THREADS) fprintf(stderr, "HR_KVTIER: only %d IO workers\n", workers);
    hrt.threads = true;
    hrt.n_layers = n; hrt.gen = 1;
    hrt_reset(rt);
    fprintf(stderr, "HR_KVTIER on: ring %u blocks, cold %u, core %u, band %u, sync_pf %u, kv rows %u per layer (%.1f MB), file %s\n",
            hrt.R, hrt.C, hrt.K, hrt.band, hrt.sync_pf, hrt_rows(), (double)hrt_rows() * 832.0 * n / 1048576.0, path);
    return true;
}
/* write the complete blocks [persist_hi, upto) of every layer to the file (they are still in the ring) */
static bool hrt_persist(p36_vulkan_runtime *rt, uint32_t upto) {
    const double t0 = hrt_now_ms();
    while (hrt.persist_hi < upto) {
        uint32_t n = upto - hrt.persist_hi;
        if (n > 512u) n = 512u;
        for (uint32_t li = 0; li < hrt.n_layers; li++) {
            p36_vulkan_full_attn_cache *c = hrt_cache(rt, li);
            const uint8_t *kp = p36_gpu_tensor_contents_named(c->k, "submit_wait_tensor_read");
            const uint8_t *vp = p36_gpu_tensor_contents_named(c->v, "submit_wait_tensor_read");
            if (!kp || !vp) return false;
            for (uint32_t i = 0; i < n; i++) {
                const uint64_t row = 4ull * ((hrt.persist_hi + i) % hrt.R);
                uint8_t *pg = hrt.iobuf + (size_t)i * HRT_PAGE;
                hrt_copy_wc(pg, kp + row * c->k_row_bytes, 4u * c->k_row_bytes);
                hrt_copy_wc(pg + 4u * c->k_row_bytes, vp + row * c->v_row_bytes, 4u * c->v_row_bytes);
            }
            const off_t off = ((off_t)li * hrt.max_blocks + hrt.persist_hi) * HRT_PAGE;
            ssize_t wrote;
            do { wrote = pwrite(hrt.fd_w, hrt.iobuf, (size_t)n * HRT_PAGE, off); }
            while (wrote < 0 && errno == EINTR);
            if (wrote != (ssize_t)((size_t)n * HRT_PAGE)) {
                fprintf(stderr, "HR_KVTIER: write failed\n"); return false;
            }
            /* start writeback now, never wait for it; a direct read of a range that is still dirty is flushed by the kernel */
            if (sync_file_range(hrt.fd_w, off, (off_t)n * HRT_PAGE, SYNC_FILE_RANGE_WRITE)) {
                fprintf(stderr, "HR_KVTIER: writeback failed\n"); return false;
            }
            hrt.w_since_drop += (uint64_t)n * HRT_PAGE;
        }
        hrt.persist_hi += n; hrt.n_persist += (uint64_t)n * hrt.n_layers;
    }
    if (hrt.w_since_drop > (64ull << 20)) {              /* keep the page cache small: drop what is already on disk */
        (void)posix_fadvise(hrt.fd_w, 0, 0, POSIX_FADV_DONTNEED);
        hrt.w_since_drop = 0;
    }
    hrt.ms_persist += hrt_now_ms() - t0;
    return true;
}
/* MTP may overwrite the oldest ring rows before the main model does.
 * Save with 16 blocks of margin and 512 blocks of write-ahead. */
static bool hrt_deferred_target(uint32_t ring, uint32_t hi_new, uint32_t safe,
                                uint32_t saved, uint32_t *target) {
    const uint32_t must = hi_new > ring - 16u ? hi_new - (ring - 16u) : 0u;
    *target = saved;
    if (must <= saved) return true;
    if (must > safe) return false;
    *target = safe - must < 512u ? safe : must + 512u;
    return true;
}

/* once per forward, before the first full-attention layer stores its rows */
static bool hrt_forward_begin(p36_vulkan_runtime *rt, uint32_t pos0, uint32_t n_tok) {
    const uint32_t cur = pos0 >> 2u, hi_new = (pos0 + n_tok + 3u) >> 2u;
    if (hi_new > hrt.max_blocks || n_tok > 4u * (hrt.R / 4u)) return false;
    if (hrt.failed || cur < hrt.ring_lo || cur < hrt.head_lo) {
        fprintf(stderr, "HR_KVTIER: invalid rewind or failed IO at %u\n", pos0);
        return false;
    }
    hrt.n_fwd++;
    for (uint32_t li = 0; li < hrt.n_layers; li++) hrt.L[li].stamp++;
    const double tb0 = hrt_now_ms();
    /* wish lists of the previous decode forward (its rows are read now, the GPU is idle) */
    {
        const uint32_t *wa = NULL;
        for (uint32_t li = 0; li < hrt.n_layers; li++) {
            hrt_layer *L = &hrt.L[li];
            if (L->want_rows && hrt_lo(li)) {
                if (!wa) wa = p36_gpu_tensor_contents_named(hrt.g_want_all, "submit_wait_tensor_read");
                if (!wa) return false;
                hrt.n_async += hrt_wish(li, wa + (size_t)li * hrt.want_cap * HRT_WROW, L->want_rows, hrt_lo(li), 4096u);
            }
            L->want_rows = 0;
        }
    }
    hrt.ms_want += hrt_now_ms() - tb0;
    /* rollback (rejected speculation, rewind, anchor): blocks from cur on are rewritten */
    if (cur < hrt.persist_hi) hrt.persist_hi = cur;
    if (cur < hrt.ring_hi) {
        for (uint32_t li = 0; li < hrt.n_layers; li++) {
            hrt_layer *L = &hrt.L[li];
            for (uint32_t b = cur; b < hrt.ring_hi && b < hrt_lo(li); b++) {
                const uint32_t s = L->tab[b];
                if (s != HRT_NONE && s >= hrt.R) { L->slot_blk[s - hrt.R] = HRT_NONE; L->slot_stamp[s - hrt.R] = 0; hrt_set_tab(L, b, HRT_NONE); }
                L->pend[b] = 0;
            }
        }
        hrt.ring_hi = cur;
        if (cur < hrt.ring_lo) hrt.ring_lo = cur;       /* far rollback: everything below cur is cold, the ring restarts here */
    }
    /* everything this forward can overwrite in the ring must be on the file first */
    /* decode: in batches of 256 blocks (a block is only overwritten R blocks later); prefill: every chunk */
    /* 8 blocks behind the forward: the MTP head refreshes the rows of the last commit after the main pass */
    const uint32_t safe = cur > 8u ? cur - 8u : 0u;
    if (hrt.defer_writes) {
        uint32_t upto;
        if (!hrt_deferred_target(hrt.R, hi_new, safe, hrt.persist_hi, &upto)) return false;
        if (upto > hrt.persist_hi && !hrt_persist(rt, upto)) return false;
    } else if (safe > hrt.persist_hi && (safe - hrt.persist_hi >= 256u || n_tok > 16u)) {
        if (!hrt_persist(rt, safe)) return false;
    }
    hrt_apply(rt);
    if (hi_new > hrt.ring_hi) hrt.ring_hi = hi_new;
    if (hrt.ring_hi > hrt.R && hrt.ring_hi - hrt.R > hrt.ring_lo) hrt.ring_lo = hrt.ring_hi - hrt.R;   /* never moves back */
    hrt_flush_tabs();
    /* Protect speculative head writes even at the first ring boundary.
     * Keep the floor monotonic across rejected drafts. */
    if (hrt.n_layers > hrt.n_main && (hrt.ring_lo || hrt_cache(rt, hrt.n_main)->cap >= hrt_rows()) &&
        hi_new > hrt.R - 8u && hi_new - (hrt.R - 8u) > hrt.head_lo)
        hrt.head_lo = hi_new - (hrt.R - 8u);
    if (hrt.failed || hrt.ring_lo > hrt.persist_hi || hrt.head_lo > hrt.persist_hi) return false;
    hrt.ms_begin += hrt_now_ms() - tb0;
    if (getenv("HR_KVTIER_LOG") && (hrt.n_fwd % 64u) == 0u)
        fprintf(stderr, "HR_KVTIER fwd %llu pos %u: async pages %llu, sync pages %llu (%.1f ms + gpu wait %.1f ms), persisted %llu (%.1f ms), evicted %llu, apply %.1f ms, wish %.1f ms, begin total %.1f ms\n",
                (unsigned long long)hrt.n_fwd, pos0, (unsigned long long)hrt.n_async, (unsigned long long)hrt.n_sync, hrt.ms_sync, hrt.ms_gpu,
                (unsigned long long)hrt.n_persist, hrt.ms_persist, (unsigned long long)hrt.n_evict, hrt.ms_apply, hrt.ms_want, hrt.ms_begin);
    return true;
}
/* per layer, before the sparse selection: point the kernels at this layer's table and wish list */
static void hrt_layer_bind(uint32_t li, uint32_t pos0, uint32_t n_tok) {
    p36_hr_tier_ring_blocks = hrt.R;
    /* prefill chunks wish only for their core (HR_KVTIER_PF_BAND overrides): 512 queries share the cold slots */
    static int pf_band = -1;
    if (pf_band < 0) { const char *e = getenv("HR_KVTIER_PF_BAND"); pf_band = e ? atoi(e) : (int)hrt.K; if (pf_band < (int)hrt.K) pf_band = (int)hrt.K; if (pf_band > 256) pf_band = 256; }
    p36_hr_tier_band = n_tok > P36_MTP_MAX_DRAFT ? (uint32_t)pf_band : hrt.band;
    if (hrt.det) p36_hr_tier_band = hrt.K;
    p36_hr_core_k = hrt.K;
    p36_hr_tier_tab = hrt.L[li].g_tab;
    /* The synchronous callback and tier selection consume this view before
     * another layer uses it. Async rows survive until hrt_forward_begin. */
    p36_hr_tier_want = hrt.g_want_prefill && n_tok > hrt.want_cap
        ? hrt.g_want_prefill : hrt.L[li].g_want;
    p36_hr_tier_ring_lo = hrt_lo(li);
    (void)pos0;
}
static void hrt_layer_unbind(void) {
    p36_hr_tier_ring_blocks = 0; p36_hr_tier_band = 0; p36_hr_core_k = 0;
    p36_hr_tier_tab = NULL; p36_hr_tier_want = NULL; p36_hr_tier_batch_cb = NULL;
}
/* prefill: between candidates and selection of a chunk - read the wish lists of all rows, fetch the most wanted missing blocks
 * (HR_KVTIER_PF_FETCH per layer and chunk, default C/4: 512 queries share the cold slots, a block that only one or
 * two rows ask for is not worth a slot), wait, install */
static bool hrt_sync_fetch(p36_vulkan_runtime *rt, uint32_t li, uint32_t t0, uint32_t n_tok) {
    const uint32_t cold_hi = hrt_lo(li);
    if (!cold_hi) return true;
    static uint16_t *cnt = NULL;
    static uint32_t *list = NULL;
    static int pf_fetch = -1;
    if (!cnt) { cnt = calloc(hrt.max_blocks, sizeof(uint16_t)); list = malloc((size_t)hrt.max_blocks * sizeof(uint32_t)); }
    if (pf_fetch < 0) { const char *e = getenv("HR_KVTIER_PF_FETCH"); pf_fetch = e ? atoi(e) : (int)(hrt.C / 4u); if (pf_fetch < 64) pf_fetch = 64; if (pf_fetch > (int)(hrt.C / 2u)) pf_fetch = (int)(hrt.C / 2u); if (hrt.det) pf_fetch = (int)(hrt.C - hrt.C / 8u); }
    if (!cnt || !list) return false;
    const double t0ms = hrt_now_ms();
    if (!p36_hr_tier_want || ((uint64_t)t0 + n_tok) * HRT_WROW * sizeof(uint32_t) >
        p36_gpu_tensor_bytes(p36_hr_tier_want)) return false;
    const uint32_t *wa = p36_gpu_tensor_contents_named(p36_hr_tier_want, "submit_wait_tensor_read");
    if (!wa) return false;
    wa += (size_t)t0 * HRT_WROW;
    const double t1ms = hrt_now_ms();
    hrt.ms_gpu += t1ms - t0ms;
    hrt_layer *L = &hrt.L[li];
    L->stamp++;
    uint32_t n_list = 0;
    for (uint32_t r = 0; r < n_tok; r++) {
        uint32_t w[HRT_WCOLD];
        hrt_copy_wc(w, wa + (size_t)r * HRT_WROW, sizeof(w));
        for (uint32_t i = 0; i < HRT_WCOLD; i++) {
            const uint32_t b = w[i];
            if (b >= cold_hi || b >= hrt.max_blocks) continue;
            const uint32_t sl = L->tab[b];
            if (sl != HRT_NONE) { if (sl >= hrt.R) L->slot_stamp[sl - hrt.R] = L->stamp; continue; }
            if (cnt[b]++ == 0) list[n_list++] = b;
        }
    }
    uint32_t thr = 1;
    const uint32_t budget = (uint32_t)pf_fetch;          /* per layer and chunk */
    if (n_list > budget) {                                /* smallest count threshold that fits the budget */
        uint32_t hist[514] = {0};
        for (uint32_t i = 0; i < n_list; i++) if (!hrt.refill || hrt.det || L->pend[list[i]] != hrt.gen) hist[cnt[list[i]] > 512u ? 512u : cnt[list[i]]]++;
        uint32_t acc = 0;
        for (thr = 512; thr > 1; thr--) { if (acc + hist[thr] > budget) break; acc += hist[thr]; }
        thr++;
    }
    /* The old cut drops the entire tied group. Spread spare reads through
     * that group in encounter order instead of starving the final queries. */
    uint32_t q = 0, tied = 0, extra = 0;
    for (uint32_t i = 0; i < n_list; i++) {
        const uint32_t b = list[i];
        if (L->pend[b] == hrt.gen) continue;
        if (cnt[b] >= thr && q < budget) { hrt_enqueue(li, b); q++; }
        else if (thr > 1u && cnt[b] == thr - 1u) tied++;
    }
    const uint32_t spare = budget - q < tied ? budget - q : tied;
    if (hrt.refill && !hrt.det && spare) {
        uint32_t cursor = tied / 2u;
        for (uint32_t i = 0; i < n_list && extra < spare; i++) {
            const uint32_t b = list[i];
            if (cnt[b] != thr - 1u || L->pend[b] == hrt.gen) continue;
            cursor += spare;
            if (cursor >= tied) {
                cursor -= tied;
                hrt_enqueue(li, b);
                extra++;
            }
        }
    }
    for (uint32_t i = 0; i < n_list; i++) cnt[list[i]] = 0;
    hrt.offered += spare;
    hrt.added += extra;
    hrt.missing += n_list;
    hrt.n_sync += q + extra;
    pthread_mutex_lock(&hrt.mu);
    while (hrt.inflight) pthread_cond_wait(&hrt.cv_done, &hrt.mu);
    pthread_mutex_unlock(&hrt.mu);
    /* All workers have completed. Recreate the LIFO order of a single
     * reader. Only the synchronous prefill calls this path. This preserves
     * both the actual page set and the eviction policy on a replay. */
    const char *stable=getenv("HR_ANCHOR_TIER");
    if (stable && !strcmp(stable,"1")) {
        pthread_mutex_lock(&hrt.mu);
        hrt_job *sorted=NULL;
        while(hrt.done) {
            hrt_job *node=hrt.done;
            hrt.done=node->next;
            /* Insert in ascending order, normally at the front. */
            hrt_job **at=&sorted;
            while(*at && (*at)->ordinal<node->ordinal) at=&(*at)->next;
            node->next=*at;
            *at=node;
        }
        while(sorted) {
            hrt_job *node=sorted;
            sorted=node->next; node->next=hrt.done; hrt.done=node;
        }
        pthread_mutex_unlock(&hrt.mu);
    }
    hrt_apply(rt);
    if (li == 0 && getenv("HR_KVTIER_LOG") && ((hrt.n_fwd % 64u) == 0u || n_tok < 512))
        fprintf(stderr,"HR_REFILL missing=%llu queued=%llu eligible=%llu extra=%llu installed_incl_async=%llu\n",
            (unsigned long long)hrt.missing, (unsigned long long)hrt.n_sync, (unsigned long long)hrt.offered,
            (unsigned long long)hrt.added, (unsigned long long)hrt.installed);
    if (hrt.failed) return false;
    hrt.ms_sync += hrt_now_ms() - t1ms;
    return true;
}
static void hrt_batch_cb(uint32_t t0, uint32_t n) { if (!hrt_sync_fetch(hrt.cb_rt, hrt.cb_li, t0, n)) hrt.failed = true; }
#endif

static bool p36_vulkan_runtime_reset(p36_vulkan_runtime *rt) {
    uint64_t state_dim = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK;
    uint64_t state_bytes;
    if (!rt) return false;
    if (rt->ink) return p36_inkling2_vulkan_runtime_reset(rt);
    hrt_reset(rt);
    rt->inp_q8_valid = false;
    state_bytes = state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float));
    if (!p36_gpu_tensor_zero(rt->hidden) || !p36_gpu_tensor_zero(rt->next_hidden)) return false;
    if (rt->last_h && !p36_gpu_tensor_zero(rt->last_h)) return false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (rt->recurrent[il].conv && !p36_gpu_tensor_zero(rt->recurrent[il].conv)) return false;
        if (rt->recurrent[il].state && !p36_gpu_tensor_zero(rt->recurrent[il].state)) return false;
        if (rt->recurrent[il].state && p36_gpu_tensor_bytes(rt->recurrent[il].state) != state_bytes) return false;
    }
    if (rt->q4_ple_state && !p36_gpu_tensor_zero(rt->q4_ple_state)) return false;
    if (rt->q4_last_h && !p36_gpu_tensor_zero(rt->q4_last_h)) return false;
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        if (rt->qsa_kraw_tail[il] && !p36_gpu_tensor_zero(rt->qsa_kraw_tail[il])) return false;
    }
    rt->q4_mtp_fh_valid = false;
    rt->q4_mtp_fh_topk_valid = false;
    rt->q4_mtp_fh_want_topk = false;
    return true;
}

extern uint32_t hr_loan_acquire(const void *);
extern void hr_loan_drop(const void *);
extern p36_gpu_tensor *hr_loan_kv(const void *,unsigned);
extern uint32_t hr_loan_reserve(const void *,uint32_t,uint32_t);
/* Bank-free profiles: true when the model was loaded with HR_BCQ_BANKS=40 (loan
 * profile). Bank-free profiles (HR_BCQ_BANKS unset/0: every expert resident)
 * allocate their own KV like upstream PreonStar and grow it on demand. */
static bool p36_hr_banked = false;
extern int hrdyn04_begin(const void *, uint64_t);
extern void hrdyn04_end(void);
extern uint64_t hrdyn04_weights(int);
extern void hrdyn04_destroy(p36_gpu_tensor *);

static bool hrdyn04_enabled(void) {
    const char *opt = getenv("HR_DYNAMIC_MTP");
    return opt && !strcmp(opt, "1") && !getenv("HR_RESERVE_NO_MTP") &&
           getenv("HR_COMPACT_KV") && !p36_hr_banked;
}

/* Index data are append-only until a real reset. Keep the logical maximum
 * for score strides and NVMe addressing. Round in 128K-position steps, the
 * release's short profile. Reserve extra rows for look-ahead writes. */
static uint32_t hrdyn04_blocks(uint32_t need, uint32_t limit) {
    uint64_t n = ((uint64_t)need + P36_MTP_MAX_DRAFT + 3u) / 4u;
    n = (n + 32767u) & ~32767ull;
    return n > limit ? limit : (uint32_t)n;
}

static bool hrdyn04_resize(p36_gpu_tensor **slot, uint64_t bytes, bool reset) {
    uint64_t old = p36_gpu_tensor_bytes(*slot);
    if (old == bytes || (!reset && old > bytes)) return true;
    p36_gpu_tensor *t = p36_gpu_tensor_alloc(bytes);
    if (!t) return false;
    if (!reset && (!p36_gpu_tensor_copy(t, 0, *slot, 0, old) || !p36_gpu_synchronize())) {
        p36_gpu_tensor_free(t);
        return false;
    }
    hrdyn04_destroy(*slot);
    *slot = t;
    return true;
}

static bool hrdyn04_index(p36_vulkan_runtime *rt, uint32_t need, bool reset) {
    uint32_t blocks = hrdyn04_blocks(need, rt->qsa_max_blocks);
    if (!reset && blocks <= rt->hrdyn04_blocks) return true;
    if (!p36_gpu_synchronize()) return false;
    for (uint32_t il = 0; il <= P36_N_LAYER; ++il) {
        if (!rt->qsa_kpool_q8[il]) continue;
        if (!hrdyn04_resize(&rt->qsa_kpool_q8[il], (uint64_t)blocks * 128u, reset) ||
            !hrdyn04_resize(&rt->qsa_kpool_sc[il], (uint64_t)blocks * sizeof(float), reset)) return false;
    }
    rt->hrdyn04_blocks = blocks;
    fprintf(stderr, "HR_DYNAMIC index_blocks=%u layers=%d reset=%d\n",
            blocks, 10 + rt->mtp_enabled, reset);
    return true;
}

static void p36_vulkan_runtime_free(p36_vulkan_runtime *rt) {
    if (!rt) return;
    if (rt->ink) {
        p36_inkling2_vulkan_runtime_free(rt);
        return;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        p36_gpu_tensor_free(rt->full[il].k);
        p36_gpu_tensor_free(rt->full[il].v);
        p36_gpu_tensor_free(rt->recurrent[il].conv);
        p36_gpu_tensor_free(rt->recurrent[il].state);
        p36_gpu_tensor_free(rt->spec_recurrent[il].conv);
        p36_gpu_tensor_free(rt->spec_recurrent[il].state);
        p36_gpu_tensor_free(rt->spec_recur_qkv[il]);
        p36_gpu_tensor_free(rt->spec_recur_gb[il]);
    }
    p36_gpu_tensor_free(rt->hidden);
    p36_gpu_tensor_free(rt->next_hidden);
    p36_gpu_tensor_free(rt->embed_stage[0]);
    p36_gpu_tensor_free(rt->embed_stage[1]);
    p36_gpu_tensor_free(rt->norm);
    p36_gpu_tensor_free(rt->last_h);
    p36_gpu_tensor_free(rt->last_h_raw);
    p36_gpu_tensor_free(rt->inp_q8);
    p36_gpu_tensor_free(rt->had_q8);
    p36_gpu_tensor_free(rt->had_signs);
    p36_gpu_tensor_free(rt->attn_qg);
    p36_gpu_tensor_free(rt->attn_q);
    p36_gpu_tensor_free(rt->attn_k);
    p36_gpu_tensor_free(rt->attn_v);
    p36_gpu_tensor_free(rt->attn_out);
    p36_gpu_tensor_free(rt->recur_qkv);
    p36_gpu_tensor_free(rt->recur_window);
    p36_gpu_tensor_free(rt->recur_conv);
    p36_gpu_tensor_free(rt->recur_z);
    p36_gpu_tensor_free(rt->recur_alpha);
    p36_gpu_tensor_free(rt->recur_beta);
    p36_gpu_tensor_free(rt->recur_gb);
    p36_gpu_tensor_free(rt->recur_q);
    p36_gpu_tensor_free(rt->recur_k);
    p36_gpu_tensor_free(rt->recur_v);
    p36_gpu_tensor_free(rt->recur_proj);
    p36_gpu_tensor_free(rt->ffn_gate_logits);
    p36_gpu_tensor_free(rt->ffn_selected);
    p36_gpu_tensor_free(rt->ffn_weights);
    p36_gpu_tensor_free(rt->ffn_shared_gate);
    p36_gpu_tensor_free(rt->ffn_shared_up);
    p36_gpu_tensor_free(rt->ffn_shared_mid);
    p36_gpu_tensor_free(rt->ffn_shared_out);
    p36_gpu_tensor_free(rt->ffn_scalar);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    p36_gpu_tensor_free(rt->topk8);
    p36_gpu_tensor_free(rt->minp_pack);
    p36_gpu_tensor_free(rt->scores);
    p36_gpu_tensor_free(rt->mtp_full.k);
    p36_gpu_tensor_free(rt->mtp_full.v);
    p36_gpu_tensor_free(rt->spec_logits);
    p36_gpu_tensor_free(rt->spec_tops);
    p36_gpu_tensor_free(rt->spec_pack);
    p36_gpu_tensor_free(rt->mtp_tok_embd);
    p36_gpu_tensor_free(rt->mtp_e_norm);
    p36_gpu_tensor_free(rt->mtp_h_norm);
    p36_gpu_tensor_free(rt->mtp_concat);
    p36_gpu_tensor_free(rt->mtp_cur);
    p36_gpu_tensor_free(rt->mtp_next);
    p36_gpu_tensor_free(rt->mtp_head);
    p36_gpu_tensor_free(rt->mtp_logits);
    p36_gpu_tensor *q4[] = {rt->q4_x, rt->q4_xn, rt->q4_gate, rt->q4_li, rt->q4_lo, rt->q4_inj,
                            rt->q4_v, rt->q4_seq, rt->q4_ple_state, rt->q4_e_stage[0], rt->q4_e_stage[1],
                            rt->qsa_qk, rt->qsa_k, rt->qsa_q, rt->qsa_scores, rt->qsa_sel_blk,
                            rt->q4_last_h, rt->q4_ple_spec_state, rt->q4_ple_spec_seq,
                            rt->q4_mtp_cur, rt->q4_mtp_x, rt->q4_mtp_h_in, rt->q4_mtp_e_proj,
                            rt->q4_mtp_h_norm, rt->q4_mtp_tok_embd, rt->q4_mtp_e_norm};
    for (size_t i = 0; i < sizeof(q4) / sizeof(q4[0]); i++) p36_gpu_tensor_free(q4[i]);
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        p36_gpu_tensor_free(rt->qsa_kpool_q8[il]);
        p36_gpu_tensor_free(rt->qsa_kpool_sc[il]);
        p36_gpu_tensor_free(rt->qsa_kraw_tail[il]);
        p36_gpu_tensor_free(rt->qsa_spec_kraw_tail[il]);
        p36_gpu_tensor_free(rt->qsa_spec_qk_rows[il]);
    }
    hr_loan_drop(rt);
    free(rt);
}

static p36_vulkan_runtime *p36_vulkan_runtime_create(int ctx_size,
                                                     uint32_t prefill_cap,
                                                     bool enable_mtp,
                                                     bool enable_spec,
                                                     bool quality,
                                                     bool ssd_streaming,
                                                     p36_kv_cache_type cache_type_k,
                                                     p36_kv_cache_type cache_type_v) {
    p36_vulkan_runtime *rt;
    uint64_t state_dim;
    uint64_t hist_rows;
    uint32_t kv_cap;
    if (ctx_size <= 0 || !p36_gpu_init()) return NULL;
    if (g_p36_shape.variant == P36_VARIANT_INKLING2_LOOP) {
        return p36_inkling2_vulkan_runtime_create(ctx_size, prefill_cap);
    }
    uint32_t k_row_bytes = p36_kv_cache_row_bytes(cache_type_k, P36_N_HEAD_KV * P36_N_HEAD_DIM);
    uint32_t v_row_bytes = p36_kv_cache_row_bytes(cache_type_v, P36_N_HEAD_KV * P36_N_VALUE_DIM);
    if (!k_row_bytes || !v_row_bytes) return NULL;
    rt = xcalloc(1, sizeof(*rt));
    kv_cap = p36_kv_initial_cap(ctx_size);
    if (prefill_cap < 1) prefill_cap = 1;
    rt->prefill_cap = prefill_cap;
    rt->mtp_enabled = enable_mtp;
    /* Verify scratch is shared: prompt lookup speculates without an MTP head. */
    const bool spec_scratch = enable_mtp || enable_spec;
    {
        const char *env = getenv("P36_VK_RECURRENT_CONV_DECODE");
        rt->recur_conv_fused = !quality && !ssd_streaming &&
                               (!env || !env[0] || env[0] != '0');
    }
    {
        const char *env = getenv("P36_VK_RECURRENT_STATE_F16");
        rt->recur_state_f16 = !quality && !ssd_streaming &&
                              !getenv("P36_VK_STRICT_PARITY") &&
                              (!env || !env[0] || env[0] != '0');
    }
    state_dim = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK;
    hist_rows = P36_N_SSM_CONV - 1u;
    /* Activation scratch carries prefill_cap token rows for batched prefill;
     * single-token decode just uses row 0. */
#define P36_GPU_ALLOC_F32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_SCRATCH_F32(field, n) do { \
        rt->field = quality ? \
            p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(float)) : \
            p36_gpu_tensor_alloc_scratch((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_U32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(uint32_t)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_MTP_F32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)

    const char *fit_env=getenv("P36_BCQ_FIT");
    const bool fit=fit_env && fit_env[0]=='1' && !fit_env[1];
    if (fit_env && !fit && !(fit_env[0]=='0' && !fit_env[1])) goto fail;
    const char *fixed_env=getenv("P36_BCQ_FIXED_KV");
    if (fixed_env && !(fixed_env[0]=='0' && !fixed_env[1])) {
        if (!fit || fixed_env[0]!='1' || fixed_env[1]) goto fail;
        kv_cap=(uint32_t)ctx_size;
        fprintf(stderr,"BCQ_FIT fixed_kv=%u\n",kv_cap);
    }
    const char *hr_no_mtp = getenv("HR_RESERVE_NO_MTP");
    if (hr_no_mtp && (strcmp(hr_no_mtp, "1") || !fit || !getenv("HR_COMPACT_KV") ||
                    spec_scratch || g_p36_qwen4.mtp_bcq_ready || prefill_cap != 512 ||
                    P36_N_LAYER != 40 || P36_FULL_ATTENTION_INTERVAL != 4)) goto fail;
    if (fit) {
        if (g_p36_shape.variant!=P36_VARIANT_QWEN4EXP ||
            (!hr_no_mtp && (!g_p36_qwen4.mtp_bcq_ready || !enable_mtp)) ||
            quality || ssd_streaming || P36_MODEL_DENSE ||
            getenv("P36_VK_SKIP_BARRIERS") || getenv("P36_QSA_DISABLE") ||
            (prefill_cap!=512 && prefill_cap!=1024) || (ctx_size>131072 && !hrt_on()) ||
            P36_N_EMBD!=2048 || P36_N_HEAD!=16 || P36_N_HEAD_KV!=2 ||
            P36_N_HEAD_DIM!=256 || P36_N_VALUE_DIM!=256 || P36_N_SSM_INNER!=4096 ||
            P36_N_SSM_CONV_DIM!=8192 || P36_N_EXPERT_USED!=8 || P36_N_EXPERT!=256 ||
            P36_N_FF_SHARED!=512 || P36_Q4_HC!=4 || P36_Q4_HC_LOW_RANK!=256 ||
            !p36_gpu_attn_fused_enabled()) {
            fprintf(stderr,"BCQ_FIT rejected configuration\n");
            goto fail;
        }
        rt->q4_seq=p36_gpu_tensor_alloc((uint64_t)prefill_cap*16384u*4u);
        if (!rt->q4_seq) goto fail;
        fprintf(stderr,"BCQ_FIT cap=%u ctx=%d arena=%llu\n",prefill_cap,ctx_size,
                (unsigned long long)prefill_cap*16384u*4u);
    }
    if (p36_hr_banked &&
        (!fit || !fixed_env || strcmp(fixed_env,"1") || ctx_size!=131072 ||
        kv_cap!=131072 || P36_N_LAYER!=40 || P36_FULL_ATTENTION_INTERVAL!=4 ||
        cache_type_k!=P36_KV_CACHE_Q8_0 || cache_type_v!=P36_KV_CACHE_Q4_0 ||
        k_row_bytes!=544 || v_row_bytes!=288 || prefill_cap!=512 ||
        !(kv_cap=hr_loan_acquire(rt)))) goto fail;
    /* R4 compact lab. A tier cache never needs more than ring + cold rows.
     * Allocate this bound once for all eleven layers, including MTP. */
    if (getenv("HR_COMPACT_KV")) {
        if (strcmp(getenv("HR_COMPACT_KV"), "1") || !fit || p36_hr_banked ||
            !fixed_env || strcmp(fixed_env, "0") || !hrt_on() ||
            getenv("HR_KVTIER_NO_MTP") || hrt.R != 3072 || hrt.C != 1024 ||
            k_row_bytes != 544 || v_row_bytes != 288 || kv_cap < hrt_rows()) goto fail;
        kv_cap = hrt_rows();
    }
    if (hr_no_mtp) fprintf(stderr, "HR_RESERVE_NO_MTP=1 draft=1 lookup=0 spec_scratch=0\n");
    if (!p36_hr_banked) fprintf(stderr,"BCQ_RESIDENT kv_cap=%u ctx=%d (no banks)\n",kv_cap,ctx_size);
    P36_GPU_ALLOC_F32(hidden, P36_N_EMBD);
    P36_GPU_ALLOC_F32(next_hidden, P36_N_EMBD);
    P36_GPU_ALLOC_F32(embed_stage[0], P36_N_EMBD);
    P36_GPU_ALLOC_F32(embed_stage[1], P36_N_EMBD);
    P36_GPU_ALLOC_SCRATCH_F32(norm, P36_N_EMBD);
    rt->last_h = p36_gpu_tensor_alloc((uint64_t)P36_N_EMBD * sizeof(float));
    if (!rt->last_h) goto fail;
    rt->last_h_raw = p36_gpu_tensor_alloc((uint64_t)P36_N_EMBD * sizeof(float));
    if (!rt->last_h_raw) goto fail;
    uint32_t q8_width = P36_MODEL_DENSE && P36_N_FF_SHARED > P36_N_EMBD ?
        P36_N_FF_SHARED : P36_N_EMBD;
    rt->inp_q8 = quality ?
        p36_gpu_tensor_alloc((uint64_t)((q8_width + P36_QK_K - 1u) / P36_QK_K) * P36_VK_Q8_K_BYTES * prefill_cap) :
        p36_gpu_tensor_alloc_scratch((uint64_t)((q8_width + P36_QK_K - 1u) / P36_QK_K) * P36_VK_Q8_K_BYTES * prefill_cap);
    if (!rt->inp_q8) goto fail;
    P36_GPU_ALLOC_SCRATCH_F32(attn_qg, P36_N_HEAD * P36_N_HEAD_DIM * 2u);
    { if(fit){rt->attn_q=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*12288u*4u,(uint64_t)(P36_N_HEAD * P36_N_HEAD_DIM)*prefill_cap*4u); if(!rt->attn_q)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(attn_q, P36_N_HEAD * P36_N_HEAD_DIM);} }
    { if(fit){rt->attn_k=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_HEAD_KV * P36_N_HEAD_DIM)*prefill_cap*4u); if(!rt->attn_k)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(attn_k, P36_N_HEAD_KV * P36_N_HEAD_DIM);} }
    { if(fit){rt->attn_v=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*512u*4u,(uint64_t)(P36_N_HEAD_KV * P36_N_VALUE_DIM)*prefill_cap*4u); if(!rt->attn_v)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(attn_v, P36_N_HEAD_KV * P36_N_VALUE_DIM);} }
    P36_GPU_ALLOC_SCRATCH_F32(attn_out, P36_N_SSM_INNER);
    if (g_p36_hadamard.enabled) {
        uint32_t had_width = P36_N_EMBD;
        uint64_t signs_total = 0;
        if (P36_N_FF_SHARED > had_width) had_width = P36_N_FF_SHARED;
        if (P36_N_SSM_INNER > had_width) had_width = P36_N_SSM_INNER;
        if (P36_N_SSM_CONV_DIM > had_width) had_width = P36_N_SSM_CONV_DIM;
        {
            uint64_t q8_bytes = (uint64_t)((had_width + P36_QK_K - 1u) / P36_QK_K) *
                                P36_VK_Q8_K_BYTES * prefill_cap;
            rt->had_q8 = quality ? p36_gpu_tensor_alloc(q8_bytes)
                                 : p36_gpu_tensor_alloc_scratch(q8_bytes);
            if (!rt->had_q8) goto fail;
        }
        for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
            signs_total += g_p36_hadamard.widths[i];
        }
        rt->had_signs = p36_gpu_tensor_alloc(signs_total * sizeof(float));
        if (!rt->had_signs) goto fail;
        {
            float *sp = (float *)p36_gpu_tensor_contents(rt->had_signs);
            uint64_t off = 0;
            if (!sp) goto fail;
            for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
                memcpy(sp + off, g_p36_hadamard.signs[i],
                       (size_t)g_p36_hadamard.widths[i] * sizeof(float));
                off += g_p36_hadamard.widths[i];
            }
        }
    }
    /* A layer is attention or recurrent, never both. These equal-sized
     * views remove 64 MiB of mutually exclusive 1024-row scratch. */
    rt->recur_qkv = p36_gpu_tensor_view(rt->attn_qg, 0,
        (uint64_t)P36_N_SSM_CONV_DIM * prefill_cap * sizeof(float));
    if (!rt->recur_qkv) goto fail;
    if (!rt->recur_conv_fused)
        P36_GPU_ALLOC_F32(recur_window, (uint64_t)P36_N_SSM_CONV * P36_N_SSM_CONV_DIM);
    if (!P36_MODEL_DENSE)
        P36_GPU_ALLOC_F32(recur_conv, P36_N_SSM_CONV_DIM);
    rt->recur_z = fit ? p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*12288u*4u,(uint64_t)prefill_cap*4096u*4u) : p36_gpu_tensor_view(rt->attn_q, 0,
        (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_z) goto fail;
    if (!P36_MODEL_DENSE) {
        P36_GPU_ALLOC_F32(recur_alpha, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_beta, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_gb, P36_N_SSM_DT_RANK * 2u);
    }
    if (P36_MODEL_DENSE) {
        rt->recur_q = p36_gpu_tensor_view(rt->attn_qg, 0,
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
        rt->recur_k = p36_gpu_tensor_view(rt->attn_qg,
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float),
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
        if (!rt->recur_q || !rt->recur_k) goto fail;
    } else {
        { if(fit){rt->recur_q=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_SSM_INNER)*prefill_cap*4u); if(!rt->recur_q)goto fail;}else{P36_GPU_ALLOC_F32(recur_q, P36_N_SSM_INNER);} }
        { if(fit){rt->recur_k=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*4096u*4u,(uint64_t)(P36_N_SSM_INNER)*prefill_cap*4u); if(!rt->recur_k)goto fail;}else{P36_GPU_ALLOC_F32(recur_k, P36_N_SSM_INNER);} }
    }
    if (!P36_MODEL_DENSE)
        { if(fit){rt->recur_v=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*8192u*4u,(uint64_t)(P36_N_SSM_INNER)*prefill_cap*4u); if(!rt->recur_v)goto fail;}else{P36_GPU_ALLOC_F32(recur_v, P36_N_SSM_INNER);} }
    rt->recur_proj = p36_gpu_tensor_view(rt->attn_out, 0,
        (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_proj) goto fail;
    if (P36_MODEL_DENSE) {
        { if(fit){rt->ffn_shared_gate=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_FF_SHARED)*prefill_cap*4u); if(!rt->ffn_shared_gate)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, P36_N_FF_SHARED);} }
        { if(fit){rt->ffn_shared_up=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*512u*4u,(uint64_t)(P36_N_FF_SHARED)*prefill_cap*4u); if(!rt->ffn_shared_up)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, P36_N_FF_SHARED);} }
        {
            uint64_t offset = 0;
#define P36_GPU_ALIAS_DENSE_RECUR(field, n) do { \
            uint64_t alias_bytes = (uint64_t)(n) * prefill_cap * sizeof(float); \
            rt->field = p36_gpu_tensor_view(rt->ffn_shared_gate, offset, alias_bytes); \
            if (!rt->field) goto fail; \
            offset += alias_bytes; \
        } while (0)
            P36_GPU_ALIAS_DENSE_RECUR(recur_conv, P36_N_SSM_CONV_DIM);
            P36_GPU_ALIAS_DENSE_RECUR(recur_v, P36_N_SSM_INNER);
#undef P36_GPU_ALIAS_DENSE_RECUR
        }
        /* Own buffers, not aliases of the scratch root: beta, alpha and the
         * gates are independent writes, and on one root the hazard tracker
         * sees a write-after-write and drains the queue between them. */
        P36_GPU_ALLOC_F32(recur_alpha, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_beta, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_gb, P36_N_SSM_DT_RANK * 2u);
        rt->ffn_shared_mid = p36_gpu_tensor_view(
            rt->ffn_shared_gate, 0,
            (uint64_t)P36_N_FF_SHARED * prefill_cap * sizeof(float));
        if (!rt->ffn_shared_mid) goto fail;
    } else {
        { if(fit){rt->ffn_gate_logits=p36_gpu_tensor_view(rt->recur_conv,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_EXPERT)*prefill_cap*4u); if(!rt->ffn_gate_logits)goto fail;}else{P36_GPU_ALLOC_F32(ffn_gate_logits, P36_N_EXPERT);} }
        { if(fit){rt->ffn_selected=p36_gpu_tensor_view(rt->recur_conv,(uint64_t)prefill_cap*768u*4u,(uint64_t)(P36_N_EXPERT_USED)*prefill_cap*4u); if(!rt->ffn_selected)goto fail;}else{P36_GPU_ALLOC_U32(ffn_selected, P36_N_EXPERT_USED);} }
        { if(fit){rt->ffn_weights=p36_gpu_tensor_view(rt->recur_conv,(uint64_t)prefill_cap*512u*4u,(uint64_t)(P36_N_EXPERT_USED)*prefill_cap*4u); if(!rt->ffn_weights)goto fail;}else{P36_GPU_ALLOC_F32(ffn_weights, P36_N_EXPERT_USED);} }
        { if(fit){rt->ffn_shared_gate=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_FF_SHARED)*prefill_cap*4u); if(!rt->ffn_shared_gate)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, P36_N_FF_SHARED);} }
        { if(fit){rt->ffn_shared_up=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*512u*4u,(uint64_t)(P36_N_FF_SHARED)*prefill_cap*4u); if(!rt->ffn_shared_up)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, P36_N_FF_SHARED);} }
        { if(fit){rt->ffn_shared_mid=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*1024u*4u,(uint64_t)(P36_N_FF_SHARED)*prefill_cap*4u); if(!rt->ffn_shared_mid)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_mid, P36_N_FF_SHARED);} }
        { if(fit){rt->ffn_shared_out=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*1536u*4u,(uint64_t)(P36_N_EMBD)*prefill_cap*4u); if(!rt->ffn_shared_out)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_out, P36_N_EMBD);} }
        { if(fit){rt->ffn_scalar=p36_gpu_tensor_view(rt->recur_conv,(uint64_t)prefill_cap*256u*4u,(uint64_t)(1)*prefill_cap*4u); if(!rt->ffn_scalar)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(ffn_scalar, 1);} }
    }
    if (g_p36_shape.variant == P36_VARIANT_QWEN4EXP) {
        const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
        P36_GPU_ALLOC_F32(q4_x, hc_dim);
        { if(fit){rt->q4_xn=p36_gpu_tensor_view(rt->recur_conv,(uint64_t)prefill_cap*0u*4u,(uint64_t)(hc_dim)*prefill_cap*4u); if(!rt->q4_xn)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(q4_xn, hc_dim);} }
        { if(fit){rt->q4_gate=p36_gpu_tensor_view(rt->attn_qg,(uint64_t)prefill_cap*0u*4u,(uint64_t)(hc_dim)*prefill_cap*4u); if(!rt->q4_gate)goto fail;}else{P36_GPU_ALLOC_SCRATCH_F32(q4_gate, hc_dim);} }
        { if(fit){rt->q4_li=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_Q4_HC_LOW_RANK + P36_Q4_HC)*prefill_cap*4u); if(!rt->q4_li)goto fail;}else{P36_GPU_ALLOC_F32(q4_li, P36_Q4_HC_LOW_RANK + P36_Q4_HC);} }
        { if(fit){rt->q4_lo=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*512u*4u,(uint64_t)(P36_Q4_HC_LOW_RANK)*prefill_cap*4u); if(!rt->q4_lo)goto fail;}else{P36_GPU_ALLOC_F32(q4_lo, P36_Q4_HC_LOW_RANK);} }
        P36_GPU_ALLOC_F32(q4_inj, P36_Q4_HC);
        { if(fit){rt->q4_v=p36_gpu_tensor_view(rt->attn_out,(uint64_t)prefill_cap*0u*4u,(uint64_t)(P36_N_EMBD)*prefill_cap*4u); if(!rt->q4_v)goto fail;}else{P36_GPU_ALLOC_F32(q4_v, P36_N_EMBD);} }
        P36_GPU_ALLOC_F32(q4_e_stage[0], P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM);
        P36_GPU_ALLOC_F32(q4_e_stage[1], P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM);
        /* conv history (9 rows, (kernel-1) * dilation 3) + this chunk */
        if (!fit) rt->q4_seq = p36_gpu_tensor_alloc((uint64_t)(9u + prefill_cap) * hc_dim * sizeof(float));
        rt->q4_ple_state = p36_gpu_tensor_alloc((uint64_t)9u * hc_dim * sizeof(float));
        rt->q4_last_h = p36_gpu_tensor_alloc((uint64_t)hc_dim * sizeof(float));
        if (!rt->q4_seq || !rt->q4_ple_state || !rt->q4_last_h ||
            !p36_gpu_tensor_zero(rt->q4_ple_state) || !p36_gpu_tensor_zero(rt->q4_last_h)) goto fail;
        if (spec_scratch) {
            rt->q4_ple_spec_state = p36_gpu_tensor_alloc((uint64_t)9u * hc_dim * sizeof(float));
            rt->q4_ple_spec_seq   = p36_gpu_tensor_alloc((uint64_t)(9u + P36_MTP_MAX_DRAFT) * hc_dim * sizeof(float));
            if (!rt->q4_ple_spec_state || !rt->q4_ple_spec_seq) goto fail;
        }
        if (enable_mtp) {
            const uint32_t mcap = prefill_cap < 64u ? prefill_cap : 64u;
            rt->q4_mtp_cur      = p36_gpu_tensor_alloc((uint64_t)hc_dim * sizeof(float));
            rt->q4_mtp_x        = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_h_in     = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_h_norm   = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_e_proj   = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            rt->q4_mtp_tok_embd = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            rt->q4_mtp_e_norm   = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            if (!rt->q4_mtp_cur || !rt->q4_mtp_x || !rt->q4_mtp_h_in || !rt->q4_mtp_h_norm ||
                !rt->q4_mtp_e_proj || !rt->q4_mtp_tok_embd || !rt->q4_mtp_e_norm) goto fail;
        }

        const char *qsa_dis = getenv("P36_QSA_DISABLE");
        if (ctx_size > 2048 && (!qsa_dis || qsa_dis[0] != '1')) {
            const uint32_t max_blk = ((uint32_t)ctx_size + 3u) >> 2u;
            const uint32_t sc_rows = prefill_cap < 64u ? prefill_cap : 64u;
            rt->qsa_max_blocks = max_blk;
            if (enable_mtp && hrdyn04_enabled()) rt->hrdyn04_blocks = hrdyn04_blocks(0, max_blk);
            const uint32_t physical = rt->hrdyn04_blocks ? rt->hrdyn04_blocks : max_blk;
            rt->hr_tier_pending_init = true;
            { if(fit){rt->qsa_qk=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*1024u*4u,(uint64_t)prefill_cap * 640u * sizeof(float)); if(!rt->qsa_qk)goto fail;}else{rt->qsa_qk      = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 640u * sizeof(float));} }
            { if(fit){rt->qsa_k=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*1664u*4u,(uint64_t)prefill_cap * 128u * sizeof(float)); if(!rt->qsa_k)goto fail;}else{rt->qsa_k       = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 128u * sizeof(float));} }
            { if(fit){rt->qsa_q=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*1792u*4u,(uint64_t)prefill_cap * 512u * sizeof(float)); if(!rt->qsa_q)goto fail;}else{rt->qsa_q       = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 512u * sizeof(float));} }
            /* The score kernel and its consumers share the active stride, not the
             * maximum index capacity. FIT has 4864 floats per prefill token here. */
            if (fit && (ctx_size <= 131072 || getenv("HR_COMPACT_KV")) && !getenv("HR_QSA_SCORES_OWN")) {
                const uint32_t cols = max_blk < 32768u ? max_blk : 32768u;
                rt->qsa_scores = p36_gpu_tensor_view(rt->q4_seq, (uint64_t)prefill_cap * 2304u * 4u,
                                                     (uint64_t)sc_rows * cols * sizeof(float));
            } else {
                rt->qsa_scores = p36_gpu_tensor_alloc((uint64_t)sc_rows * max_blk * sizeof(float));
            }
            { if(fit){rt->qsa_sel_blk=p36_gpu_tensor_view(rt->q4_seq,(uint64_t)prefill_cap*7168u*4u,(uint64_t)prefill_cap * 512u * sizeof(uint32_t)); if(!rt->qsa_sel_blk)goto fail;}else{rt->qsa_sel_blk = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 512u * sizeof(uint32_t));} }
            if (!rt->qsa_qk || !rt->qsa_k || !rt->qsa_q || !rt->qsa_scores || !rt->qsa_sel_blk) goto fail;
            for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
                if (il < P36_N_LAYER && !p36_layer_is_full_attention(il)) continue;
                if (il == P36_N_LAYER && !enable_mtp) continue;
                rt->qsa_kpool_q8[il]  = p36_gpu_tensor_alloc((uint64_t)physical * 128u);
                rt->qsa_kpool_sc[il]  = p36_gpu_tensor_alloc((uint64_t)physical * sizeof(float));
                rt->qsa_kraw_tail[il] = p36_gpu_tensor_alloc(4u * 128u * sizeof(float));
                if (!rt->qsa_kpool_q8[il] || !rt->qsa_kpool_sc[il] || !rt->qsa_kraw_tail[il] ||
                    !p36_gpu_tensor_zero(rt->qsa_kraw_tail[il])) goto fail;
                if (spec_scratch) {
                    rt->qsa_spec_kraw_tail[il] = p36_gpu_tensor_alloc(4u * 128u * sizeof(float));
                    if (il < P36_N_LAYER) {
                        rt->qsa_spec_qk_rows[il] = p36_gpu_tensor_alloc((uint64_t)P36_MTP_MAX_DRAFT * 640u * sizeof(float));
                        if (!rt->qsa_spec_qk_rows[il]) goto fail;
                    }
                    if (!rt->qsa_spec_kraw_tail[il]) goto fail;
                }
            }
        }
    }
    /* The fused attention path never touches the scores scratch; skipping it
     * saves ctx_size * n_head * prefill_cap floats (128 MiB at ctx 32k). */
    if (!p36_gpu_attn_fused_enabled())
        P36_GPU_ALLOC_SCRATCH_F32(scores, (uint64_t)ctx_size * P36_N_HEAD);
    rt->logits = p36_gpu_tensor_alloc((uint64_t)P36_N_VOCAB * sizeof(float));
    rt->top2[0] = p36_gpu_tensor_alloc(2u * sizeof(int32_t));
    rt->top2[1] = p36_gpu_tensor_alloc(2u * sizeof(int32_t));
    rt->topk8 = p36_gpu_tensor_alloc(8u * (sizeof(int32_t) + sizeof(float)));
    rt->minp_pack = p36_gpu_tensor_alloc(P36_GPU_MINP_BYTES(P36_N_VOCAB));
    if (!rt->logits || !rt->top2[0] || !rt->top2[1] || !rt->topk8 || !rt->minp_pack) goto fail;
    if (enable_mtp) {
        rt->mtp_full.cap = kv_cap;
        rt->mtp_full.type_k = cache_type_k;
        rt->mtp_full.type_v = cache_type_v;
        rt->mtp_full.k_row_bytes = k_row_bytes;
        rt->mtp_full.v_row_bytes = v_row_bytes;
        rt->mtp_full.k = p36_hr_banked ? hr_loan_kv(rt,10u+0u) :
            p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * k_row_bytes);
        rt->mtp_full.v = p36_hr_banked ? hr_loan_kv(rt,10u+11u) :
            p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * v_row_bytes);
        if (!rt->mtp_full.k || !rt->mtp_full.v) goto fail;
        P36_GPU_ALLOC_MTP_F32(mtp_tok_embd, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_e_norm, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_h_norm, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_concat, P36_N_EMBD * 2u);
        P36_GPU_ALLOC_MTP_F32(mtp_cur, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_next, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_head, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_logits, P36_N_VOCAB);
    }
    if (spec_scratch) {
        rt->spec_logits = p36_gpu_tensor_alloc((uint64_t)P36_MTP_MAX_DRAFT * P36_N_VOCAB * sizeof(float));
        rt->spec_tops = p36_gpu_tensor_alloc((uint64_t)P36_MTP_MAX_DRAFT * 2u * sizeof(int32_t));
        rt->spec_pack = p36_gpu_tensor_alloc(P36_GPU_SPEC_PACK_BYTES(P36_MTP_MAX_DRAFT));
        if (!rt->spec_logits || !rt->spec_tops || !rt->spec_pack) goto fail;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            rt->full[il].cap = kv_cap;
            rt->full[il].type_k = cache_type_k;
            rt->full[il].type_v = cache_type_v;
            rt->full[il].k_row_bytes = k_row_bytes;
            rt->full[il].v_row_bytes = v_row_bytes;
            rt->full[il].k = p36_hr_banked ? hr_loan_kv(rt,il/4u+0u) :
                p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * k_row_bytes);
            rt->full[il].v = p36_hr_banked ? hr_loan_kv(rt,il/4u+11u) :
                p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * v_row_bytes);
            if (!rt->full[il].k || !rt->full[il].v) goto fail;
        } else {
            rt->recurrent[il].conv = p36_gpu_tensor_alloc(hist_rows * P36_N_SSM_CONV_DIM * sizeof(float));
            rt->recurrent[il].state = p36_gpu_tensor_alloc(
                state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
            if (!rt->recurrent[il].conv || !rt->recurrent[il].state) goto fail;
            if (spec_scratch) {
                rt->spec_recurrent[il].conv = p36_gpu_tensor_alloc(hist_rows * P36_N_SSM_CONV_DIM * sizeof(float));
                rt->spec_recurrent[il].state = p36_gpu_tensor_alloc(
                    state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
                rt->spec_recur_qkv[il] = p36_gpu_tensor_alloc(
                    (uint64_t)P36_MTP_MAX_DRAFT * P36_N_SSM_CONV_DIM * sizeof(float));
                rt->spec_recur_gb[il] = p36_gpu_tensor_alloc(
                    (uint64_t)P36_MTP_MAX_DRAFT * P36_N_SSM_DT_RANK * 2u * sizeof(float));
                if (!rt->spec_recurrent[il].conv || !rt->spec_recurrent[il].state ||
                    !rt->spec_recur_qkv[il] || !rt->spec_recur_gb[il]) goto fail;
            }
        }
    }
    if (!p36_vulkan_runtime_reset(rt)) goto fail;
#undef P36_GPU_ALLOC_F32
#undef P36_GPU_ALLOC_SCRATCH_F32
#undef P36_GPU_ALLOC_U32
#undef P36_GPU_ALLOC_MTP_F32
    return rt;
fail:
#undef P36_GPU_ALLOC_F32
#undef P36_GPU_ALLOC_SCRATCH_F32
#undef P36_GPU_ALLOC_U32
#undef P36_GPU_ALLOC_MTP_F32
    p36_vulkan_runtime_free(rt);
    return NULL;
}

static bool p36_vulkan_cache_reserve(p36_vulkan_full_attn_cache *c,
                                     uint32_t cap, uint32_t rows) {
    p36_gpu_tensor *k, *v;
    if (!c || rows > c->cap || cap <= c->cap) return false;
    p36_gpu_trim_scratch();
    k = p36_gpu_tensor_alloc_uninitialized((uint64_t)cap * c->k_row_bytes);
    v = p36_gpu_tensor_alloc_uninitialized((uint64_t)cap * c->v_row_bytes);
    if (!k || !v) goto fail;
    if (rows &&
        (!p36_gpu_tensor_copy(k, 0, c->k, 0, (uint64_t)rows * c->k_row_bytes) ||
         !p36_gpu_tensor_copy(v, 0, c->v, 0, (uint64_t)rows * c->v_row_bytes))) goto fail;
    if (!p36_gpu_synchronize()) goto fail;
    p36_gpu_tensor_free(c->k);
    p36_gpu_tensor_free(c->v);
    c->k = k;
    c->v = v;
    c->cap = cap;
    return true;
fail:
    p36_gpu_tensor_free(k);
    p36_gpu_tensor_free(v);
    return false;
}

/* HR_KVTIER: a layer tensor holds ring + cold slots, never more.  It grows like the production cache while
 * everything fits the ring, then once to ring + cold slots. */
static bool hrt_reserve(p36_vulkan_full_attn_cache *c, uint32_t need, uint32_t rows) {
    const uint32_t ring_rows = 4u * hrt.R;
    uint32_t target;
    if (need > ring_rows) target = hrt_rows();
    else { if (need <= c->cap) return true; target = p36_kv_next_cap(c->cap, need, ring_rows); if (!target) target = ring_rows; }
    if (c->cap >= target) return true;
    return p36_vulkan_cache_reserve(c, target, rows < c->cap ? rows : c->cap);
}

static bool p36_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt,
                                          uint32_t need, uint32_t limit,
                                          uint32_t rows) {
    if (!p36_hr_banked) {
        /* Bank-free: upstream PreonStar growth (1.25x steps, exact-need retry). */
        if (!rt || need > limit || rows > need) return false;
        if (rt->hrdyn04_blocks && !hrdyn04_index(rt, need, false)) return false;
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            p36_vulkan_full_attn_cache *c;
            uint32_t cap;
            if (!p36_layer_is_full_attention(il)) continue;
            c = &rt->full[il];
            if (hrt_rows()) { if (!hrt_reserve(c, need, rows)) return false; continue; }
            if (need <= c->cap) continue;
            cap = p36_kv_next_cap(c->cap, need, limit);
            if (!cap) return false;
            if (!p36_vulkan_cache_reserve(c, cap, rows) &&
                (need == cap || !p36_vulkan_cache_reserve(c, need, rows))) return false;
        }
        if (rt->mtp_enabled && hrt_rows() && !getenv("HR_KVTIER_NO_MTP")) return hrt_reserve(&rt->mtp_full, need, rows);
        if (rt->mtp_enabled && need > rt->mtp_full.cap) {
            uint32_t cap = p36_kv_next_cap(rt->mtp_full.cap, need, limit);
            if (!cap || !p36_vulkan_cache_reserve(&rt->mtp_full, cap, rows)) return false;
        }
        return true;
    }
    if (!rt || limit!=131072u || need>limit || rows>need || !rt->mtp_enabled)
        return false;
    uint32_t cap=hr_loan_reserve(rt,need,rows);
    if (!cap || cap<need) return false;
    for (uint32_t i=3;i<40;i+=4) rt->full[i].cap=cap;
    rt->mtp_full.cap=cap;
    return true;
}
#endif

static bool p36_embed_token(const p36_engine *e, int token, float *out) {
    if (!e || !out || token < 0 || token >= (int)P36_N_VOCAB) return false;
    if (!p36_tensor_row_to_float(&e->model, e->weights.token_embd, (uint64_t)token, out, P36_N_EMBD)) {
        return false;
    }
    if (e->weights.token_embd->hadamard_inverse) p36_hadamard_inverse_host(out, P36_N_EMBD);
    return true;
}

/* Multi-section M-RoPE rotation, shared by the CPU reference and the Vulkan
 * scheduler (p36_vulkan_rope_heads): both engines must go through this one
 * compiled body, because a second copy of the rotation fuses differently
 * under -ffast-math and drifts by ulps. */
