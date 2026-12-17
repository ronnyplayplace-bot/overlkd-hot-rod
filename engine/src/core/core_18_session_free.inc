static void hri_release_owner(const p36_session *s);
#ifndef P36_NO_GPU
static void p36_hr_anchor_drop(const p36_session *s);
static void p36_hr_anchor_take(p36_session *s, bool has_logits);
#endif
void p36_session_free(p36_session *s) {
#ifndef P36_NO_GPU
    if (s) hri_release_owner(s);
    if (s) p36_hr_anchor_drop(s);
#endif
    if (!s) return;
    s->engine->session_bytes -= s->reserved_context_bytes;
    s->engine->live_sessions--;
    p36_tokens_free(&s->checkpoint);
    free(s->copyrun_text);
    free(s->copyrun_text_ids);
    if (p36_engine_uses_vulkan_runtime(s->engine)) {
#ifndef P36_NO_GPU
        p36_vulkan_runtime_free((p36_vulkan_runtime *)s->runtime);
#endif
    } else {
        p36_cpu_runtime_free((p36_cpu_runtime *)s->runtime);
    }
    free(s->logits);
    free(s->sample_probs);
    free(s->mtp_logits);
    free(s->spec_pen_map);
    free(s->vision_spans);
    free(s);
}

void p36_session_set_progress(p36_session *s, p36_session_progress_fn fn, void *ud) {
    if (!s) return;
    s->progress = fn;
    s->progress_ud = ud;
}

int p36_session_power(p36_session *s) {
    return s ? p36_engine_power(s->engine) : 100;
}

static bool p36_session_reserve_kv(p36_session *s, uint32_t need,
                                   uint32_t rows) {
    if (!s || need > (uint32_t)s->ctx_size) return false;
    if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
#ifdef P36_NO_GPU
        return false;
#else
        return p36_inkling2_vulkan_runtime_reserve_kv(
            (p36_vulkan_runtime *)s->runtime, need,
            (uint32_t)s->ctx_size, rows);
#endif
    }
#ifdef P36_NO_GPU
    (void)rows;
#endif
    if (p36_engine_uses_vulkan_runtime(s->engine)) {
#ifdef P36_NO_GPU
        return false;
#else
        return p36_vulkan_runtime_reserve_kv(
            (p36_vulkan_runtime *)s->runtime, need,
            (uint32_t)s->ctx_size, rows);
#endif
    }
    return p36_cpu_runtime_reserve_kv(
        (p36_cpu_runtime *)s->runtime, need, (uint32_t)s->ctx_size);
}

int p36_session_set_power(p36_session *s, int power_percent) {
    return s ? p36_engine_set_power(s->engine, power_percent) : 1;
}

float p36_session_directional_steering_ffn(p36_session *s) {
    return s && s->engine ? s->engine->directional_steering_ffn_scale : 0.0f;
}

int p36_session_set_directional_steering_ffn(p36_session *s, float scale) {
    if (!s || !s->engine || !isfinite(scale) || scale < -100.0f || scale > 100.0f)
        return 1;
    bool loaded = s->engine->directional_steering_dirs != NULL;
#ifndef P36_NO_GPU
    loaded = loaded || s->engine->directional_steering_gpu != NULL;
#endif
    if (scale != 0.0f && !loaded) {
        fprintf(stderr, "p36: live FFN steering needs a vector loaded at startup\n");
        return 1;
    }
    s->engine->directional_steering_ffn_scale = scale;
    s->mtp_draft_valid = false;
    return 0;
}

void p36_session_set_display_progress(p36_session *s, p36_session_progress_fn fn, void *ud) {
    if (!s) return;
    s->display_progress = fn;
    s->display_progress_ud = ud;
}

void p36_session_set_cancel(p36_session *s, p36_session_cancel_fn fn, void *ud) {
    if (!s) return;
    s->cancel = fn;
    s->cancel_ud = ud;
}

/* Evaluate prompt tokens [start, len) on top of the current checkpoint
 * (start must equal s->checkpoint.len), leaving the last token's logits in
 * s->logits.  The Vulkan runtime walks the range in prefill-sized batches;
 * the CPU path uses smaller layer-major chunks that keep recurrent state
 * updates ordered while batching projections and FFN work. */
#ifndef P36_NO_GPU
void p36_gpu_prof_reset(void);
void p36_gpu_prof_report(const char *label);
/* Diagnostics (no effect on tokens):
 *   P36_PREFILL_PROF=<min tokens>  with P36_VK_PROF_KERNEL=1: kernel table per
 *       prefill call of at least <min tokens> tokens (reset before, report after).
 *   P36_PREFILL_CHUNK_FILE=<path>  read a chunk size from <path> on every prefill
 *       call; it can only lower the runtime's prefill cap (one server process
 *       measures several chunk sizes). */
static uint32_t p36_session_prefill_chunk_file(void) {
    const char *path = getenv("P36_PREFILL_CHUNK_FILE");
    if (!path || !path[0]) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned v = 0;
    if (fscanf(f, "%u", &v) != 1) v = 0;
    fclose(f);
    return v;
}
#endif

/* PF2K 'p': PLE look-ahead.  The layer-1 PLE gathers 16 random rows per token from the
 * 10.7 GiB n-gram table (NVMe mmap, MADV_RANDOM); p36_qwen4_ple_vulkan asks for a chunk's pages only
 * when that chunk is recorded, so a fresh prompt waits on the disk chunk by chunk.  Here the rows of
 * the next P36_PF2K_PLE_AHEAD tokens (default 2048) are hashed from the prompt and handed to a
 * background thread as MADV_WILLNEED, so the reads run while the GPU works on earlier chunks.
 * Only page-cache hints: no effect on any value. */
int p36_gpu_pf2k_on(int c);
typedef struct { void **addr; size_t *len; uint32_t n; } p36_ple_pf_job;
static pthread_t p36_ple_pf_thread;
static bool p36_ple_pf_running;
static void *p36_ple_pf_main(void *arg) {
    p36_ple_pf_job *j = arg;
    for (uint32_t i = 0; i < j->n; i++) madvise(j->addr[i], j->len[i], MADV_WILLNEED);
    free(j->addr); free(j->len); free(j);
    return NULL;
}
static void p36_ple_prefetch(const p36_tokens *prompt, int p0, int p1) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (!q->ple_table || !q->ple_model.map || p1 <= p0) return;
    if (p36_ple_pf_running) { pthread_join(p36_ple_pf_thread, NULL); p36_ple_pf_running = false; }
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    p36_ple_pf_job *j = malloc(sizeof(*j));
    const uint32_t n = (uint32_t)(p1 - p0) * P36_Q4_PLE_HEADS;
    if (!j) return;
    j->addr = malloc(sizeof(void *) * n); j->len = malloc(sizeof(size_t) * n); j->n = 0;
    if (!j->addr || !j->len) { free(j->addr); free(j->len); free(j); return; }
    const uint32_t per_gram = P36_Q4_PLE_HEADS / (P36_Q4_PLE_NGRAM - 1u);
    for (int t = p0; t < p1; t++) {
        uint64_t ctx[P36_Q4_PLE_NGRAM];
        bool cut = false;
        ctx[0] = (uint64_t)(uint32_t)prompt->v[t];
        for (uint32_t k = 1; k < P36_Q4_PLE_NGRAM; k++) {
            int64_t tok = (t >= (int)k) ? prompt->v[t - (int)k] : -1;
            cut = cut || tok < 0 || tok == (int64_t)q->ple_eos_id;
            ctx[k] = cut ? q->ple_eos_id : (uint64_t)tok;
        }
        for (uint32_t gn = 2; gn <= P36_Q4_PLE_NGRAM; gn++) {
            uint64_t mixed = ctx[0] * q->ple_mult[0];
            for (uint32_t jj = 1; jj < gn; jj++) mixed ^= ctx[jj] * q->ple_mult[jj];
            for (uint32_t g = 0; g < per_gram; g++) {
                const uint32_t h = (gn - 2u) * per_gram + g;
                const uint64_t row = mixed % q->ple_vocab[h] + q->ple_offset[h];
                const uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset + row * row_bytes);
                const uintptr_t a0 = a & ~(page - 1u);
                j->addr[j->n] = (void *)a0; j->len[j->n] = (size_t)((a + row_bytes) - a0); j->n++;
            }
        }
    }
    if (pthread_create(&p36_ple_pf_thread, NULL, p36_ple_pf_main, j) == 0) p36_ple_pf_running = true;
    else { free(j->addr); free(j->len); free(j); }
}

#ifndef P36_NO_GPU
#include "hr04_pair.h"

static bool hr05_strip_read(void) {
    const char *path = getenv("HR05_STRIP_FILE");
    if (!path || !*path) {
        const char *opt = getenv("HR05_STRIP");
        return opt && !strcmp(opt, "1");
    }
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    int mode = fgetc(f);
    int end = fgetc(f);
    bool valid = true;
    if (end == '\r') {
        end = fgetc(f);
        valid = end == '\n';
    }
    if (end == '\n') end = fgetc(f);
    valid = valid && !ferror(f) && end == EOF && mode == '1';
    fclose(f);
    return valid;
}

static bool hr05_dn_read(void) {
    const char *path = getenv("HR05_DN_FILE");
    if (!path || !*path) {
        const char *opt = getenv("HR05_DN");
        return opt && !strcmp(opt, "1");
    }
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    int mode = fgetc(f);
    int end = fgetc(f);
    bool valid = true;
    if (end == '\r') {
        end = fgetc(f);
        valid = end == '\n';
    }
    if (end == '\n') end = fgetc(f);
    valid = valid && !ferror(f) && end == EOF && mode == '1';
    fclose(f);
    return valid;
}

static bool hr05_pf_read(void) {
    const char *path = getenv("HR05_PF_FILE");
    if (!path || !*path) {
        const char *opt = getenv("HR05_PF");
        return opt && !strcmp(opt, "1");
    }
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    int mode = fgetc(f);
    int end = fgetc(f);
    bool valid = true;
    if (end == '\r') {
        end = fgetc(f);
        valid = end == '\n';
    }
    if (end == '\n') end = fgetc(f);
    valid = valid && !ferror(f) && end == EOF && mode == '1';
    fclose(f);
    return valid;
}

static bool hr05_q6_read(void) {
    const char *path = getenv("HR05_Q6_FILE");
    if (!path || !*path) {
        const char *v = getenv("HR05_Q6");
        return v && !strcmp(v, "1");
    }
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    int mode = fgetc(f);
    int end = fgetc(f);
    bool valid = true;
    if (end == '\r') {
        end = fgetc(f);
        valid = end == '\n';
    }
    if (end == '\n') end = fgetc(f);
    valid = valid && !ferror(f) && end == EOF && mode == '1';
    fclose(f);
    return valid;
}

static unsigned hr04_dense_read(void) {
    const char *path = getenv("HR04_DENSE_FILE");
    if (!path || !*path) {
        const char *opt=getenv("HR04_DENSE");
        return opt && *opt>='1' && *opt<='6' && !opt[1] ? (unsigned)(*opt-'0') : 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    int mode = fgetc(f), ch = fgetc(f);
    if (ch == '\r') ch = fgetc(f);
    if (ch == '\n') ch = fgetc(f);
    int valid = !ferror(f) && ch == EOF && mode >= '1' && mode <= '6';
    fclose(f);
    return valid ? (unsigned)(mode - '0') : 0u;
}


#endif

static int p36_session_prefill_range(p36_session *s, const p36_tokens *prompt, int start,
                                     char *err, size_t errlen) {
    /* Report the actual frontier after reuse, restore or fallback. A fully
     * restored prompt has no prefill_chunk callback. */
    if (s->progress) s->progress(s->progress_ud, "prefill_base", start, prompt->len);
    int i = start;
#ifndef P36_NO_GPU
    if (start == 0 && p36_engine_uses_vulkan_runtime(s->engine)) {
        p36_gpu_stream_expert_cache_reset_route_hotness();
    }
    const char *pf_env = getenv("P36_PREFILL_PROF");
    const bool pf_prof = pf_env && pf_env[0] && p36_engine_uses_vulkan_runtime(s->engine) &&
                         prompt->len - start >= atoi(pf_env);
    const bool q6_prefill = prompt->len - start >= 128 && !s->vision_state &&
        !s->rope_delta && g_p36_shape.variant == P36_VARIANT_QWEN4EXP && hr05_q6_read();
    const bool strip05 = !s->vision_state && !s->rope_delta && hr05_strip_read();
    const unsigned dense_mode = !s->vision_state && !s->rope_delta &&
        g_p36_shape.variant == P36_VARIANT_QWEN4EXP ? hr04_dense_read() : 0u;
    const bool hr05_text = prompt->len - start >= 512 &&
        !s->vision_state && !s->rope_delta && g_p36_shape.variant == P36_VARIANT_QWEN4EXP;
    const bool hr05_down = hr05_text && hr05_dn_read();
    const bool hr05_enable = hr05_text && hr05_pf_read();
    const char *hr05_diag = hr05_text ? getenv("HR05_ROUTES") : NULL;
    hr04_pair pair = { .mode = hr04_prefill_mode() };
    hr04_lookahead look = {0};
    if (prompt->len-start >= 1024 && !s->vision_state && !s->rope_delta &&
        p36_engine_uses_vulkan_runtime(s->engine) && g_p36_shape.variant == P36_VARIANT_QWEN4EXP &&
        hr04_ple_enabled()) look.prompt = prompt;
    const uint32_t pf_chunk = p36_session_prefill_chunk_file();
    const bool ple_ahead = g_p36_shape.variant == P36_VARIANT_QWEN4EXP &&
                           p36_engine_uses_vulkan_runtime(s->engine) && p36_gpu_pf2k_on('p');
    int ple_until = start;
    static int ple_ahead_tok = -1;
    if (ple_ahead_tok < 0) {
        const char *v = getenv("P36_PF2K_PLE_AHEAD");
        ple_ahead_tok = (v && v[0]) ? atoi(v) : 2048;
    }
    double pf_t0 = 0.0;
    if (pf_prof) {
        p36_gpu_prof_reset();
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        pf_t0 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
#endif
    /* Reserve KV for the full incoming prompt upfront so multi-chunk prefills
     * grow once (0 copies when starting from empty) instead of per-chunk. */
    if (prompt->len > start &&
        !p36_session_reserve_kv(s, (uint32_t)prompt->len, (uint32_t)s->checkpoint.len)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow KV cache");
        return 1;
    }
    while (i < prompt->len) {
        if (s->cancel && s->cancel(s->cancel_ud)) {
            if (err && errlen) snprintf(err, errlen, "interrupted");
#ifndef P36_NO_GPU
            hr04_ple_finish(&look);
            hr04_release(&pair);
#endif
            return P36_SESSION_SYNC_INTERRUPTED;
        }
        int n = prompt->len - i;
        bool compute_logits;
        bool ok;
#ifndef P36_NO_GPU
        if (p36_engine_uses_vulkan_runtime(s->engine)) {
            p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
            if (rt && hr04_chunk(&pair, s, i, n, pf_chunk)) ++pair.pairs;
            else hr04_release(&pair);
            if (rt && n > (int)rt->prefill_cap) n = (int)rt->prefill_cap;
            if (pf_chunk && n > (int)pf_chunk) n = (int)pf_chunk;
        } else
#endif
        {
            p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
            if (rt && n > (int)rt->prefill_cap) n = (int)rt->prefill_cap;
        }
        if (!p36_session_reserve_kv(s, (uint32_t)(i + n),
                                    (uint32_t)s->checkpoint.len)) {
            if (err && errlen) snprintf(err, errlen, "failed to grow KV cache");
#ifndef P36_NO_GPU
            hr04_ple_finish(&look);
            hr04_release(&pair);
#endif
            return 1;
        }
        compute_logits = (i + n) == prompt->len;
#ifndef P36_NO_GPU
        /* HR_ANCHOR: state at the start of the last chunk of a longer prefill (covers a changed last message) */
        if (compute_logits && i > start && i == s->checkpoint.len) p36_hr_anchor_take(s, false);
        if (ple_ahead && !look.prompt) {
            /* rows of this chunk are asked for by the PLE layer itself; hint the following ones */
            int want = i + n + ple_ahead_tok;
            if (want > prompt->len) want = prompt->len;
            int from = ple_until > i + n ? ple_until : i + n;
            if (want - from >= 64 || (want == prompt->len && want > from)) {
                p36_ple_prefetch(prompt, from, want);
                ple_until = want;
            }
        }
        if (p36_engine_uses_vulkan_runtime(s->engine)) {
            p36_vulkan_runtime *vrt = (p36_vulkan_runtime *)s->runtime;
            if (look.prompt && vrt) vrt->hr04_ple = &look;
            hr05_q6_set(q6_prefill);
            hr05_strip_set(strip05);
            hr04_dense_set(dense_mode);
            hr05_pf_set(hr05_enable, hr05_down, hr05_diag && !strcmp(hr05_diag, "1"));
            ok = p36_forward_tokens_vulkan(s, prompt->v + i, (uint32_t)n,
                                           (uint32_t)i, compute_logits);
            hr05_pf_set(false, false, false);
            hr05_q6_set(false);
            hr05_strip_set(false);
            hr04_dense_set(0u);
            if (look.prompt && vrt) vrt->hr04_ple = NULL;
        } else
#endif
        {
            p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
            ok = !p36_engine_uses_vulkan_runtime(s->engine) &&
                 (n == 1 && rt && rt->prefill_cap == 1
                  ? p36_forward_token_cpu(s, prompt->v[i], (uint32_t)i, compute_logits)
                  : p36_forward_tokens_cpu(s, prompt->v + i, (uint32_t)n, (uint32_t)i, compute_logits));
        }
        if (!ok) {
            if (err && errlen) snprintf(err, errlen, "%s prefill failed at token %d",
                                         p36_backend_name(s->engine->backend), i);
            s->checkpoint_valid = false;
#ifndef P36_NO_GPU
            hr04_ple_finish(&look);
            hr04_release(&pair);
#endif
            return 1;
        }
        for (int j = 0; j < n; j++) p36_tokens_push(&s->checkpoint, prompt->v[i + j]);
        s->checkpoint_valid = true;
        i += n;
        if (s->progress) s->progress(s->progress_ud, "prefill_chunk", i, prompt->len);
        if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", i, prompt->len);
    }
#ifndef P36_NO_GPU
    hr04_ple_finish(&look);
    hr04_release(&pair);
    if (pf_prof) {
        char label[96];
        p36_gpu_synchronize();
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        double ms = ((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9 - pf_t0) * 1e3;
        snprintf(label, sizeof(label), "prefill tokens=%d start=%d chunk=%u wall_ms=%.1f",
                 prompt->len - start, start,
                 pf_chunk ? pf_chunk : ((p36_vulkan_runtime *)s->runtime)->prefill_cap, ms);
        p36_gpu_prof_report(label);
    }
#endif
    return 0;
}

int p36_session_vision_ctx(const p36_session *s) {
    if (!s) return 0;
#ifndef P36_NO_GPU
    if (s->engine && s->engine->variant == P36_VARIANT_QWEN4EXP && hr_vision_tier())
        return hr_vision_limit(s->ctx_size);
    /* Without vision indexing only the contiguous part of the ring is safe. */
    if (s->engine && s->engine->variant == P36_VARIANT_QWEN4EXP &&
        hrt_on() && 4ull * hrt.R < (uint64_t)s->ctx_size)
        return (int)(4ull * hrt.R);
#endif
    return s->ctx_size;
}

/* Image pads alone cannot identify the image that conditioned the live state. */
const p36_vision_span *p36_session_vision_spans(const p36_session *s, size_t *count) {
    if (count) *count = s && s->checkpoint_valid ? s->vision_count : 0;
    return s && s->checkpoint_valid ? s->vision_spans : NULL;
}

bool p36_session_vision_prefix_matches(const p36_session *s,
                                       const p36_vision_span *images, size_t count) {
    if (!s || !s->checkpoint_valid || (count && !images)) return false;
#ifndef P36_NO_GPU
    /* Restoring a short text anchor does not bring evicted rows back to
     * their absolute positions. Rebuild before switching to dense attention. */
    if (count && !s->vision_count && hrt.ring_lo) return false;
#endif
    if (count < s->vision_count) return false;
    for (size_t i = 0; i < s->vision_count; i++) {
        const p36_vision_span *a = &s->vision_spans[i], *b = &images[i];
        if (a->token_start != b->token_start ||
            a->embedding.token_count != b->embedding.token_count ||
            a->embedding.grid_width != b->embedding.grid_width ||
            a->embedding.grid_height != b->embedding.grid_height ||
            memcmp(a->embedding.fingerprint, b->embedding.fingerprint, 32)) return false;
    }
    if (s->vision_state && !s->vision_count) return false;
    for (size_t i = s->vision_count; i < count; i++) {
        if (!images[i].token_start || images[i].token_start - 1u < (uint32_t)s->checkpoint.len)
            return false;
    }
    return true;
}

/* ---- HR_ANCHOR=<1..4>: in-memory state anchors (off by default) ----
 * The recurrent layers cannot be rewound, so a request whose prompt is not an extension of the live session used to
 * re-prefill everything from token 0 (same request twice, retry, changed last message, follow-up after an answer that
 * was cut at the token limit).  The KV rows, pooled index keys and MTP rows below a position stay valid when later rows
 * are overwritten; what is missing is only the O(1) frontier state at that position.  An anchor is a host copy of
 * exactly that state (GDN state + conv of the recurrent layers, the indexer's open-group tails, PLE conv history, last
 * hidden, logits; ~36 MB).  Anchors are taken at the end of every prompt sync and at the start of the last prefill
 * chunk of a prompt (no logits there: usable only when at least one token follows), for positions of at least
 * HR_ANCHOR_MIN tokens (default 2048).  A later sync or rewind that diverges at or after an anchor restores the newest
 * usable anchor: a prompt-end anchor when the new prompt ends exactly there (same request again, retry), otherwise the
 * chunk-start anchor (changed last message, follow-up after a cut answer: at most one chunk is prefilled again).
 * HR_ANCHOR = number of anchors (1 chunk-start + HR_ANCHOR-1 prompt-end; 3 is a good value). */
#ifndef P36_NO_GPU
enum { P36_HR_ANCHOR_MAX = 4 };
typedef struct {
    bool valid;
    bool has_logits;
    int pos;
    const p36_session *owner;
    uint8_t *buf;
    size_t cap;
} p36_hr_anchor;
static p36_hr_anchor g_hr_anchor[P36_HR_ANCHOR_MAX];

/* The compact profile has 1024 cold slots per layer. Store no KV bytes.
 * Slots in a released MTP layer are ignored. A new MTP session resets gen. */
typedef struct {
    uint32_t used, hand, stamp;
    uint32_t blk[1024], age[1024];
} hr_rw_layer;
typedef struct {
    uint32_t gen, layers, lo, head, hi, persisted;
    hr_rw_layer layer[HRT_LAYERS];
} hr_rw_anchor;
static hr_rw_anchor hr_rw_saved[P36_HR_ANCHOR_MAX];

static void hr_rw_save(p36_hr_anchor *a) {
    hr_rw_anchor *z = &hr_rw_saved[a - g_hr_anchor];
    z->gen = 0;
    const char *opt = getenv("HR_ANCHOR_TIER");
    if (!opt || strcmp(opt, "1") || hrt.state != 2 || !hrt.n_layers ||
        hrt.C != 1024 || hrt.R != 3072 || !hrt.sync_pf || hrt.failed) return;
    /* A synchronous prefill leaves no pending wishlist. Never pretend that
     * an asynchronous tail is a synchronous starting point. */
    pthread_mutex_lock(&hrt.mu);
    bool busy = hrt.inflight || hrt.done;
    pthread_mutex_unlock(&hrt.mu);
    if (busy) return;
    for (uint32_t li = 0; li < hrt.n_layers; li++) {
        const hrt_layer *l = &hrt.L[li];
        if (l->want_rows || l->tab_dirty) return;
        hr_rw_layer *v = &z->layer[li];
        v->used = l->n_used;
        v->hand = l->hand;
        v->stamp = l->stamp;
        memcpy(v->blk, l->slot_blk, sizeof(v->blk));
        memcpy(v->age, l->slot_stamp, sizeof(v->age));
    }
    z->layers = hrt.n_layers;
    z->lo = hrt.ring_lo;
    z->head = hrt.head_lo;
    z->hi = hrt.ring_hi;
    z->persisted = hrt.persist_hi;
    z->gen = hrt.gen;
}

static bool hr_rw_safe(const p36_hr_anchor *a) {
    /* qsa_tier_pick fills the non-core positions from the newest 512
     * complete blocks via b % R without consulting the cold table. */
    uint32_t floor = hrt.ring_lo > hrt.head_lo ? hrt.ring_lo : hrt.head_lo;
    if (!floor) return true;
    const uint32_t cur = (uint32_t)a->pos / 4u;
    if (cur < floor) return false; /* partial block cannot be restored */
    const hr_rw_anchor *z = &hr_rw_saved[a - g_hr_anchor];
    if (z->gen && z->gen == hrt.gen && z->layers >= hrt.n_layers) {
        floor = z->lo;
        if (hrt.n_layers > hrt.n_main && z->head > floor) floor = z->head;
    }
    return !floor || cur >= floor + 512u;
}

/* fd_w is opened O_RDWR on the very same inode. Use buffered reads here:
 * rollback is rare, a just-persisted page may still be in the page cache. */
static bool hr_rw_load(uint32_t li, uint32_t b, uint32_t slot, uint8_t *k,
                       uint8_t *v, const p36_vulkan_full_attn_cache *c) {
    if (b >= hrt.persist_hi || b >= hrt.max_blocks || 4ull * (slot + 1u) > c->cap)
        return false;
    const off_t off = ((off_t)li * hrt.max_blocks + b) * HRT_PAGE;
    ssize_t got;
    do { got = pread(hrt.fd_w, hrt.iobuf, HRT_PAGE, off); } while (got < 0 && errno == EINTR);
    if (got != HRT_PAGE) return false;
    const uint32_t kb = 4u * c->k_row_bytes, vb = 4u * c->v_row_bytes;
    if (kb + vb > HRT_PAGE) return false;
    memcpy(k + (size_t)slot * kb, hrt.iobuf, kb);
    memcpy(v + (size_t)slot * vb, hrt.iobuf + kb, vb);
    return true;
}

static bool hr_rw_restore(p36_vulkan_runtime *rt, const p36_hr_anchor *a) {
    const hr_rw_anchor *z = &hr_rw_saved[a - g_hr_anchor];
    if (!z->gen || (!hrt.ring_lo && !hrt.head_lo)) return true;
    if (z->gen != hrt.gen || z->layers < hrt.n_layers || hrt.failed ||
        z->persisted > hrt.persist_hi || !p36_gpu_synchronize()) return false;
    const double t0 = hrt_now_ms();
    /* Drain old decode reads, discarding the old branch's unconsumed pages.
     * Workers only read into private buffers. No read can complete after this. */
    pthread_mutex_lock(&hrt.mu);
    while (hrt.inflight) pthread_cond_wait(&hrt.cv_done, &hrt.mu);
    hrt_job *j = hrt.done;
    hrt.done = NULL;
    pthread_mutex_unlock(&hrt.mu);
    while (j) { hrt_job *next = j->next; free(j->page); free(j); j = next; }
    uint32_t rings = 0, cold = 0;
    for (uint32_t li = 0; li < hrt.n_layers; li++) {
        hrt_layer *l = &hrt.L[li];
        const hr_rw_layer *snap = &z->layer[li];
        const uint32_t lo = li < hrt.n_main ? z->lo : z->head;
        const uint32_t old = hrt_lo(li);
        if (old < lo || old > hrt.persist_hi || old > (uint32_t)a->pos / 4u) return false;
        const p36_vulkan_full_attn_cache *c = hrt_cache(rt, li);
        uint8_t *k = p36_gpu_tensor_contents_named(c->k, "submit_wait_tensor_write");
        uint8_t *v = p36_gpu_tensor_contents_named(c->v, "submit_wait_tensor_write");
        if (!k || !v) return false;
        for (uint32_t b = lo; b < old; b++) {
            if (!hr_rw_load(li, b, b % hrt.R, k, v, c)) return false;
            ++rings;
        }
        memset(l->pend, 0, (size_t)hrt.max_blocks * sizeof(uint32_t));
        memset(l->tab, 0xff, (size_t)hrt.max_blocks * sizeof(uint32_t));
        for (uint32_t slot = 0; slot < snap->used; slot++) {
            const uint32_t b = snap->blk[slot];
            if (b == HRT_NONE) continue;
            if (b >= lo) return false;
            if (b != l->slot_blk[slot]) {
                if (!hr_rw_load(li, b, hrt.R + slot, k, v, c)) return false;
                ++cold;
            }
            l->tab[b] = hrt.R + slot;
        }
        memcpy(l->slot_blk, snap->blk, sizeof(snap->blk));
        memcpy(l->slot_stamp, snap->age, sizeof(snap->age));
        l->n_used = snap->used;
        l->hand = snap->hand;
        l->stamp = snap->stamp;
        l->want_rows = 0;
        l->n_dirty = 0;
        l->tab_dirty = false;
        if (!p36_gpu_tensor_write(l->g_tab, 0, l->tab, (uint64_t)hrt.max_blocks * sizeof(uint32_t)))
            return false;
    }
    fprintf(stderr, "HR_ANCHOR_TIER pos=%d ring=%u->%u head=%u->%u hi=%u->%u persisted=%u->%u ring_pages=%u cold_pages=%u ms=%.2f\n",
            a->pos, hrt.ring_lo, z->lo, hrt.head_lo, hrt.n_layers > hrt.n_main ? z->head : 0u,
            hrt.ring_hi, z->hi, hrt.persist_hi, z->persisted, rings, cold, hrt_now_ms() - t0);
    hrt.ring_lo = z->lo;
    hrt.head_lo = hrt.n_layers > hrt.n_main ? z->head : 0u;
    hrt.ring_hi = z->hi;
    hrt.persist_hi = z->persisted;
    return true;
}


static int p36_hr_anchor_count(void) {
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("HR_ANCHOR");
        n = e ? atoi(e) : 0;
        if (n < 0) n = 0;
        if (n > P36_HR_ANCHOR_MAX) n = P36_HR_ANCHOR_MAX;
    }
    return n;
}

/* mode 0: size, 1: runtime -> buf, 2: buf -> runtime.  Returns the byte count, 0 on failure. */
static size_t p36_hr_anchor_walk(p36_vulkan_runtime *rt, uint8_t *buf, int mode) {
    size_t off = 0;
    p36_gpu_tensor *list[2 * P36_MAX_LAYER + 8];
    uint64_t bytes[2 * P36_MAX_LAYER + 8];
    int n = 0;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il]) { list[n] = rt->qsa_kraw_tail[il]; bytes[n++] = 4u * 128u * sizeof(float); }
            continue;
        }
        if (!rt->recurrent[il].conv || !rt->recurrent[il].state) return 0;
        list[n] = rt->recurrent[il].conv; bytes[n++] = p36_vulkan_recurrent_conv_bytes();
        list[n] = rt->recurrent[il].state; bytes[n++] = p36_gpu_tensor_bytes(rt->recurrent[il].state);
    }
    if (rt->qsa_kraw_tail[P36_N_LAYER] || rt->hrdyn04_blocks) { list[n] = rt->qsa_kraw_tail[P36_N_LAYER]; bytes[n++] = 4u * 128u * sizeof(float); }
    if (rt->q4_ple_state) { list[n] = rt->q4_ple_state; bytes[n++] = 9u * P36_Q4_HC * P36_N_EMBD * sizeof(float); }
    if (rt->last_h) { list[n] = rt->last_h; bytes[n++] = (uint64_t)P36_N_EMBD * sizeof(float); }
    if (rt->last_h_raw) { list[n] = rt->last_h_raw; bytes[n++] = (uint64_t)P36_N_EMBD * sizeof(float); }
    if (rt->q4_last_h) { list[n] = rt->q4_last_h; bytes[n++] = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float); }
    if (rt->logits) { list[n] = rt->logits; bytes[n++] = (uint64_t)P36_N_VOCAB * sizeof(float); }
    for (int i = 0; i < n; i++) {
        if (!list[i]) { if (mode==1) memset(buf+off,0,bytes[i]); off+=bytes[i]; continue; }
        if (mode == 1 && !p36_gpu_tensor_read(list[i], 0, buf + off, bytes[i])) return 0;
        if (mode == 2 && !p36_gpu_tensor_write(list[i], 0, buf + off, bytes[i])) return 0;
        off += (size_t)bytes[i];
    }
    return off;
}

static void p36_hr_anchor_drop(const p36_session *s) {
    for (int i = 0; i < P36_HR_ANCHOR_MAX; i++) if (g_hr_anchor[i].owner == s) g_hr_anchor[i].valid = false;
}

/* Text anchors cannot restore multimodal positions. Once this session
 * enters vision, give their host allocations back to the local browser.
 * The next text prefill recreates them on demand. */
static void p36_hr_anchor_release_vision(const p36_session *s) {
    size_t released = 0;
    for (int i = 0; i < P36_HR_ANCHOR_MAX; i++) {
        p36_hr_anchor *a = &g_hr_anchor[i];
        if (a->owner != s) continue;
        released += a->cap;
        free(a->buf);
        *a = (p36_hr_anchor){0};
    }
    if (released && getenv("HR_ANCHOR_LOG"))
        fprintf(stderr, "p36: vision released text anchors bytes=%zu\n", released);
}

static void p36_hr_anchor_take(p36_session *s, bool has_logits) {
    const int count = p36_hr_anchor_count();
    if (count <= 0 || !s || !p36_engine_uses_vulkan_runtime(s->engine) ||
        g_p36_shape.variant != P36_VARIANT_QWEN4EXP || s->vision_state || !s->checkpoint_valid ||
        (has_logits && s->logits_stale)) return;
    static int min_tok = -1;
    if (min_tok < 0) { const char *e = getenv("HR_ANCHOR_MIN"); min_tok = e ? atoi(e) : 2048; }
    if (s->checkpoint.len < min_tok) return;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->q4_last_h) return;
    /* slot 0: the newest chunk-start anchor (no logits); slots 1..count-1: prompt-end anchors, lowest position replaced */
    p36_hr_anchor *a = NULL;
    if (!has_logits) {
        a = &g_hr_anchor[0];
        if (a->valid && a->owner == s && a->pos == s->checkpoint.len) return;
    } else {
        if (count < 2) return;
        for (int i = 1; i < count; i++)
            if (g_hr_anchor[i].valid && g_hr_anchor[i].owner == s && g_hr_anchor[i].pos == s->checkpoint.len) return;
        for (int i = 1; i < count && !a; i++) if (!g_hr_anchor[i].valid) a = &g_hr_anchor[i];
        if (!a) for (int i = 1; i < count; i++) if (!a || g_hr_anchor[i].pos < a->pos) a = &g_hr_anchor[i];
    }
    const size_t need = p36_hr_anchor_walk(rt, NULL, 0);
    if (!need) return;
    if (a->cap < need) {
        free(a->buf);
        a->buf = malloc(need);
        a->cap = a->buf ? need : 0;
    }
    a->valid = false;
    if (!a->buf) return;
    if (p36_hr_anchor_walk(rt, a->buf, 1) != need) return;
    hr_rw_save(a);
    a->valid = true; a->has_logits = has_logits; a->pos = s->checkpoint.len; a->owner = s;
    if (getenv("HR_ANCHOR_LOG")) fprintf(stderr, "p36: anchor take pos=%d logits=%d bytes=%zu\n", a->pos, (int)has_logits, need);
}

/* Restore the newest anchor at or before max_pos for a prompt of need_len tokens.  An anchor without logits is only
 * usable when tokens follow it.  On success the session stands at the anchor position. */
static bool p36_hr_anchor_restore_for(p36_session *s, int max_pos, int need_len) {
    if (p36_hr_anchor_count() <= 0 || !s || s->vision_state || !p36_engine_uses_vulkan_runtime(s->engine)) return false;
    p36_hr_anchor *best = NULL;
    for (int i = 0; i < P36_HR_ANCHOR_MAX; i++) {
        p36_hr_anchor *a = &g_hr_anchor[i];
        if (!a->valid || a->owner != s || a->pos > max_pos || a->pos > s->checkpoint.len) continue;
        /* Verified exact on the device: a prompt-end anchor followed by decode (anchor == prompt end), and a
         * chunk-start anchor followed by prefill.  A prompt-end anchor followed by prefill gave a wrong state in the
         * test (cause not found yet), so that combination is not used. */
        if (a->has_logits ? a->pos != need_len : a->pos >= need_len) continue;
        /* The anchor stores frontier state, not the partial KV block. */
        if (!hr_rw_safe(a)) continue;
        if (!best || a->pos > best->pos) best = a;
    }
    if (!best) return false;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (rt && !hr_rw_restore(rt, best)) {
        fprintf(stderr, "HR_ANCHOR_TIER replay unavailable; rebuilding prompt\n");
        p36_session_invalidate(s);
        return false;
    }
    if (!rt || p36_hr_anchor_walk(rt, best->buf, 2) == 0) { p36_hr_anchor_drop(s); return false; }
    for (int i = 0; i < P36_HR_ANCHOR_MAX; i++)
        if (g_hr_anchor[i].owner == s && g_hr_anchor[i].pos > best->pos) g_hr_anchor[i].valid = false;
    s->checkpoint.len = best->pos;
    s->checkpoint_valid = true;
    s->spec_tail_valid = false;
    s->copyrun_tail_valid = false;
    s->spec_tail_tops_raw = false;
    s->spec_bonus_valid = false;
    s->logits_stale = !best->has_logits;
    s->logits_host_valid = false;
    s->gpu_top2_valid = false;
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    if (getenv("HR_ANCHOR_LOG")) fprintf(stderr, "p36: anchor restore pos=%d (common %d, prompt %d)\n", best->pos, max_pos, need_len);
    return true;
}
#endif

static int p36_session_sync_inner(p36_session *s, const p36_tokens *prompt, char *err, size_t errlen);

int p36_session_sync(p36_session *s, const p36_tokens *prompt, char *err, size_t errlen) {
    int rc = p36_session_sync_inner(s, prompt, err, errlen);
#ifndef P36_NO_GPU
    p36_session_release_prefill_slab(s);
    if (rc == 0) p36_hr_anchor_take(s, true);
#endif
    return rc;
}

static int p36_session_sync_inner(p36_session *s, const p36_tokens *prompt, char *err, size_t errlen) {
    if (!s || !prompt) {
        if (err && errlen) snprintf(err, errlen, "invalid sync arguments");
        return 1;
    }
    if (prompt->len <= 0) {
        if (err && errlen) snprintf(err, errlen, "empty prompt");
        return 1;
    }
    if (prompt->len >= s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "prompt exceeds context");
        return 1;
    }
    if (!s->vision_state && s->checkpoint_valid &&
        prompt->len >= s->checkpoint.len &&
        !(s->logits_stale && prompt->len == s->checkpoint.len) &&
        p36_tokens_starts_with(prompt, &s->checkpoint))
    {
        return p36_session_prefill_range(s, prompt, s->checkpoint.len, err, errlen);
    }
#ifndef P36_NO_GPU
    if (!s->vision_state && s->checkpoint_valid && p36_hr_anchor_count() > 0) {
        int common = 0;
        const int lim = prompt->len < s->checkpoint.len ? prompt->len : s->checkpoint.len;
        while (common < lim && prompt->v[common] == s->checkpoint.v[common]) common++;
        if (p36_hr_anchor_restore_for(s, common, prompt->len))
            return p36_session_prefill_range(s, prompt, s->checkpoint.len, err, errlen);
    }
#endif
    p36_session_reset_runtime(s);
    s->vision_state = false;
    free(s->vision_spans);
    s->vision_spans = NULL;
    s->vision_count = 0;
    s->rope_delta = 0;
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    return p36_session_prefill_range(s, prompt, 0, err, errlen);
}

int p36_session_sync_vision(p36_session *s, const p36_tokens *prompt,
                            const p36_vision_span *images, size_t image_count,
                            char *err, size_t errlen) {
    if (!s || !prompt || !images || image_count == 0 ||
        !p36_engine_has_vision(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "invalid vision sync arguments");
        return 1;
    }
    if (!p36_engine_uses_vulkan_runtime(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "vision prompts require the Vulkan backend");
        return 1;
    }
    if (prompt->len <= 0 || prompt->len >= s->ctx_size ||
        prompt->len > p36_session_vision_ctx(s)) {
        if (err && errlen) snprintf(err, errlen, "vision prompt exceeds context");
        return 1;
    }
    bool reuse = p36_session_vision_prefix_matches(s, images, image_count) &&
                 prompt->len >= s->checkpoint.len &&
                 p36_tokens_starts_with(prompt, &s->checkpoint);
    uint64_t previous_end = 0;
    for (size_t k = 0; k < image_count; k++) {
        const p36_vision_span *span = &images[k];
        if (!p36_vision_grid_supported(s->engine, &span->embedding, err, errlen)) return 1;
        uint64_t end = (uint64_t)span->token_start + span->embedding.token_count;
        if ((!span->embedding.data && !(reuse && k < s->vision_count)) ||
            !span->embedding.token_count ||
            !span->embedding.grid_width || !span->embedding.grid_height ||
            (uint64_t)span->embedding.grid_width * span->embedding.grid_height !=
                span->embedding.token_count ||
            span->token_start == 0 || span->token_start - 1u < previous_end ||
            end >= (uint64_t)prompt->len ||
            prompt->v[span->token_start - 1] != s->engine->vocab.vision_start_id ||
            prompt->v[end] != s->engine->vocab.vision_end_id) {
            if (err && errlen) snprintf(err, errlen, "malformed vision span");
            return 1;
        }
        for (uint64_t i = span->token_start; i < end; i++) {
            if (prompt->v[i] != s->engine->vocab.image_pad_id) {
                if (err && errlen) snprintf(err, errlen, "vision span does not cover image tokens");
                return 1;
            }
        }
        previous_end = end + 1;
    }

    int pos = 0;
    size_t first_image = 0;
    if (reuse) {
        pos = s->checkpoint.len;
        first_image = s->vision_count;
    } else {
        p36_session_invalidate(s);
    }
    p36_vision_span *identities = realloc(s->vision_spans, image_count * sizeof(*identities));
    if (!identities) {
        if (err && errlen) snprintf(err, errlen, "unable to allocate image identities");
        p36_session_invalidate(s);
        return 1;
    }
    s->vision_spans = identities;
    s->vision_state = true;
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
#ifndef P36_NO_GPU
    p36_hr_anchor_release_vision(s);
    if (!reuse) p36_gpu_stream_expert_cache_reset_route_hotness();
    for (size_t k = first_image; k < image_count; k++) {
        const p36_vision_span *span = &images[k];
        p36_tokens prefix = *prompt;
        prefix.len = (int)span->token_start;
        int rc = p36_session_prefill_range(s, &prefix, pos, err, errlen);
        if (rc != 0) return rc;
        pos = prefix.len;
        uint32_t base = (uint32_t)((int32_t)pos + s->rope_delta);
        uint32_t *positions = malloc((uint64_t)span->embedding.token_count *
                                     3u * sizeof(*positions));
        if (!positions) {
            if (err && errlen) snprintf(err, errlen,
                                        "unable to allocate vision positions");
            return 1;
        }
        for (uint32_t i = 0; i < span->embedding.token_count; i++) {
            positions[i * 3u] = base;
            positions[i * 3u + 1u] = base + i / span->embedding.grid_width;
            positions[i * 3u + 2u] = base + i % span->embedding.grid_width;
        }
        uint32_t done = 0;
        p36_vulkan_runtime *rt = s->runtime;
        while (done < span->embedding.token_count) {
            if (s->cancel && s->cancel(s->cancel_ud)) {
                if (err && errlen) snprintf(err, errlen, "interrupted");
                free(positions);
                return P36_SESSION_SYNC_INTERRUPTED;
            }
            uint32_t n = span->embedding.token_count - done;
            if (n > rt->prefill_cap) n = rt->prefill_cap;
            if (!p36_session_reserve_kv(s, (uint32_t)pos + n,
                                        (uint32_t)s->checkpoint.len) ||
                !p36_forward_embeddings_vulkan(
                    s, prompt->v + pos,
                    span->embedding.data + (uint64_t)done * P36_N_EMBD,
                    positions + (uint64_t)done * 3u,
                    n, (uint32_t)pos,
                    pos + (int)n == prompt->len)) {
                if (err && errlen) snprintf(err, errlen,
                                             "vision prefill failed at token %d", pos);
                s->checkpoint_valid = false;
                free(positions);
                return 1;
            }
            for (uint32_t i = 0; i < n; i++)
                p36_tokens_push(&s->checkpoint, prompt->v[pos + (int)i]);
            s->checkpoint_valid = true;
            pos += (int)n;
            done += n;
            if (s->progress) s->progress(s->progress_ud, "prefill_chunk", pos, prompt->len);
            if (s->display_progress) s->display_progress(s->display_progress_ud, "prefill_chunk", pos, prompt->len);
        }
        free(positions);
        if (s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
            s->rope_delta = 0;
        } else {
            uint32_t extent = span->embedding.grid_width > span->embedding.grid_height ?
                              span->embedding.grid_width : span->embedding.grid_height;
            s->rope_delta = (int32_t)(base + extent) - pos;
        }
        s->vision_spans[k] = *span;
        s->vision_spans[k].embedding.data = NULL;
        s->vision_count = k + 1;
    }
    return p36_session_prefill_range(s, prompt, pos, err, errlen);
#else
    (void)previous_end;
    (void)pos;
    (void)first_image;
    return 1;
#endif
}

bool p36_session_has_vision_state(const p36_session *s) {
    return s && s->vision_state;
}

bool p36_session_rewrite_requires_rebuild(int live_len, int canonical_len, int common) {
    if (live_len < 0 || canonical_len < 0 || common < 0) return true;
    if (common > live_len || common > canonical_len) return true;
    return common < live_len;
}

p36_session_rewrite_result p36_session_rewrite_from_common(p36_session *s, const p36_tokens *prompt, int common,
                                                           char *err, size_t errlen) {
    if (!s || !prompt || common < 0 || common > prompt->len) {
        if (err && errlen) snprintf(err, errlen, "invalid rewrite arguments");
        return P36_SESSION_REWRITE_ERROR;
    }
    /* A live vision checkpoint cannot be extended or trimmed as text (the image
     * spans and rope_delta describe it); the caller owns the vision rebuild. */
    if (s->vision_state) return P36_SESSION_REWRITE_REBUILD_NEEDED;
    /* A BROKEN session (valid=false after a failed forward, len>0) holds a
     * half-written cache, and recurrent/conv state cannot be rewound when
     * common < live_len.  Signal rebuild-needed so callers can prefer an
     * earlier disk checkpoint over replaying from token zero. */
    if (p36_session_rewrite_requires_rebuild(s->checkpoint.len, prompt->len, common) ||
        (!s->checkpoint_valid && s->checkpoint.len > 0)) {
        if (err && errlen) snprintf(err, errlen,
                                    "rewrite requires rebuild (common=%d live=%d)",
                                    common, s->checkpoint.len);
        return P36_SESSION_REWRITE_REBUILD_NEEDED;
    }
    if (common == s->checkpoint.len && common == prompt->len) return P36_SESSION_REWRITE_OK;
    s->checkpoint.len = common;
    s->checkpoint_valid = true;
    if (p36_session_prefill_range(s, prompt, common, err, errlen) != 0) {
        return P36_SESSION_REWRITE_ERROR;
    }
    return P36_SESSION_REWRITE_OK;
}

int p36_session_common_prefix(p36_session *s, const p36_tokens *prompt) {
    int n;
    int i;
    if (!s || !prompt || !s->checkpoint_valid) return 0;
    n = s->checkpoint.len < prompt->len ? s->checkpoint.len : prompt->len;
    i = 0;
    while (i < n && s->checkpoint.v[i] == prompt->v[i]) i++;
    return i;
}

static bool p36_session_ensure_logits_host(p36_session *s) {
    if (!s || !s->logits) return false;
    if (s->logits_host_valid) return true;
#ifndef P36_NO_GPU
    if (p36_engine_uses_vulkan_runtime(s->engine)) {
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        if (rt && p36_gpu_tensor_read(
                rt->logits, 0, s->logits,
                (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) {
            s->logits_host_valid = true;
            return true;
        }
    }
#endif
    return false;
}

int p36_session_argmax(p36_session *s) {
    if (!s || !s->logits) return -1;
    if (s->gpu_top2_valid) return s->gpu_top2[0];
    if (!p36_session_ensure_logits_host(s)) return -1;
    return sample_argmax(s->logits, P36_N_VOCAB);
}

int p36_session_argmax_excluding(p36_session *s, int excluded_id) {
    int best = -1;
    float best_logit = P36_NEG_INF;
    if (!s || !s->logits) return -1;
    if (s->gpu_top2_valid) {
        return s->gpu_top2[0] == excluded_id
            ? s->gpu_top2[1] : s->gpu_top2[0];
    }
    if (!p36_session_ensure_logits_host(s)) return -1;
    for (uint32_t i = 0; i < P36_N_VOCAB; i++) {
        float v;
        if ((int)i == excluded_id) continue;
        v = s->logits[i];
        if (best < 0 || v > best_logit) {
            best = (int)i;
            best_logit = v;
        }
    }
    return best;
}

/* GPU min-p prefilter path for the default sampler: the same arithmetic as
 * p36_sample_full_vocab's `top_p >= 1.0f` branch, except that the max and the
 * `scaled > reject_scaled` cut are done on the GPU (vulkan/logits_minp_pack.comp)
 * and the host walks only the survivors. The expf, the sum and the draw stay
 * here so the token stream is bit-identical to the scalar path. Returns the
 * token, or -1 when the packed list cannot reproduce that arithmetic exactly
 * (a block over its cap, no survivor, a non-Vulkan backend), in which case the
 * caller falls back to the scalar path. */
static int p36_session_sample_packed(p36_session *s, float temperature,
                                     int top_k, float top_p, float min_p,
                                     uint64_t *rng) {
#ifndef P36_NO_GPU
    p36_vulkan_runtime *rt;
    const uint32_t nb = P36_GPU_MINP_NB(P36_N_VOCAB);
    const uint32_t cap = P36_GPU_MINP_CAP;
    const uint32_t words = P36_GPU_MINP_WORDS(P36_N_VOCAB);
    const uint32_t cnt0 = P36_GPU_MINP_HDR_WORDS + nb;
    const uint32_t idx0 = cnt0 + nb;
    const uint32_t scl0 = idx0 + nb * cap;
    uint32_t *w;
    float reject_scaled = P36_NEG_INF;
    float sum = 0.0f, best_p = -1.0f, r;
    int best = -1, n = 0;
    bool have_reject = false;

    if (top_k != 0 || !(top_p >= 1.0f)) return -1;
    if (!(min_p > 0.0f) || !(min_p <= 1.0f) || !isfinite(min_p)) return -1;
    if (!p36_engine_uses_vulkan_runtime(s->engine)) return -1;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->logits || !rt->minp_pack) return -1;

    /* Same retreated cutoff p36_sample_full_vocab derives. */
    {
        float cutoff = logf(min_p);
        for (int i = 0; i < 8 && isfinite(cutoff); i++) {
            cutoff = nextafterf(cutoff, -FLT_MAX);
            if (expf(cutoff) < min_p) {
                reject_scaled = cutoff;
                have_reject = true;
                break;
            }
        }
    }
    if (!have_reject) return -1;
    if (!p36_gpu_logits_minp_pack(rt->minp_pack, rt->logits, P36_N_VOCAB,
                                  temperature, reject_scaled)) return -1;

    w = xmalloc((size_t)words * sizeof(w[0]));
    if (!p36_gpu_tensor_read(rt->minp_pack, 0, w, (uint64_t)words * sizeof(w[0]))) {
        free(w);
        return -1;
    }
    for (uint32_t b = 0; b < nb; b++) {
        if (w[cnt0 + b] > cap) { free(w); return -1; }
    }
    for (uint32_t b = 0; b < nb; b++) {
        const uint32_t n_b = w[cnt0 + b];
        for (uint32_t k = 0; k < n_b; k++) {
            const uint32_t slot = b * cap + k;
            const uint32_t id = w[idx0 + slot];
            float scaled, p;
            memcpy(&scaled, &w[scl0 + slot], sizeof(scaled));
            p = -1.0f;
            if (scaled > reject_scaled) {
                p = expf(scaled);
                if (p < min_p) p = -1.0f;
            }
            s->sample_probs[id] = p;
            if (p >= 0.0f) { sum += p; n++; }
            if (p > best_p) { best_p = p; best = (int)id; }
        }
    }
    if (n == 0 || sum <= 0.0f || !isfinite(sum)) { free(w); return -1; }
    r = p36_sample_rng_f32(rng) * sum;
    for (uint32_t b = 0; b < nb; b++) {
        const uint32_t n_b = w[cnt0 + b];
        for (uint32_t k = 0; k < n_b; k++) {
            const uint32_t id = w[idx0 + b * cap + k];
            const float p = s->sample_probs[id];
            if (p < 0.0f) continue;
            r -= p;
            if (r <= 0.0f) { free(w); return (int)id; }
        }
    }
    free(w);
    return best;
#else
    (void)s; (void)temperature; (void)top_k; (void)top_p; (void)min_p; (void)rng;
    return -1;
#endif
}

static int p36_session_try_consume_spec_bonus(p36_session *s,
                                              float temperature, int top_k,
                                              float top_p, float min_p,
                                              const int *tokens, int n_tokens,
                                              float presence_penalty,
                                              float frequency_penalty,
                                              float repeat_penalty,
                                              const p36_logit_bias *bias) {
    if (!s || !s->spec_bonus_valid) return -1;
    s->spec_bonus_valid = false;
    const bool pen_active = (presence_penalty != 0.0f || frequency_penalty != 0.0f ||
                             repeat_penalty != 1.0f);
    const bool bonus_pen_active = (s->spec_bonus_presence != 0.0f ||
                                   s->spec_bonus_frequency != 0.0f ||
                                   s->spec_bonus_repeat != 1.0f);
    if (pen_active != bonus_pen_active) return -1;
    if (temperature <= 0.0f) {
        if (s->spec_bonus_temp > 0.0f) return -1;
    } else {
        if (s->spec_bonus_temp != temperature ||
            s->spec_bonus_top_k != top_k ||
            s->spec_bonus_top_p != top_p ||
            s->spec_bonus_min_p != min_p) return -1;
    }
    if (pen_active) {
        const int last_hist = (tokens && n_tokens > 0) ? tokens[n_tokens - 1] : -1;
        if (s->spec_bonus_presence != presence_penalty ||
            s->spec_bonus_frequency != frequency_penalty ||
            s->spec_bonus_repeat != repeat_penalty ||
            s->spec_bonus_n_history != n_tokens ||
            s->spec_bonus_last_hist != last_hist) return -1;
    }
    const int n_bias = bias ? bias->n : 0;
    const int *b_ids = (bias && n_bias > 0) ? bias->ids : NULL;
    const float *b_vals = (bias && n_bias > 0) ? bias->vals : NULL;
    if (s->spec_bonus_n_bias != n_bias ||
        s->spec_bonus_bias_ids != b_ids ||
        s->spec_bonus_bias_vals != b_vals) return -1;
    return s->spec_bonus_token;
}

int p36_session_sample(p36_session *s, float temperature, int top_k, float top_p, float min_p, uint64_t *rng) {
    if (!s || !s->logits) return -1;
    {
        const int bonus = p36_session_try_consume_spec_bonus(
            s, temperature, top_k, top_p, min_p, NULL, 0, 0.0f, 0.0f, 1.0f, NULL);
        if (bonus >= 0) return bonus;
    }
    if (!rng || temperature <= 0.0f) return p36_session_argmax(s);
#ifndef P36_NO_GPU
    /* top_k in [1,8]: skip the full P36_N_VOCAB logits readback entirely.
     * p36_gpu_topk8_tensor selects the exact top-8 on-device (see
     * topk8.comp) and only the 64-byte result crosses to host, instead of
     * the ~1 MB logits vector p36_session_ensure_logits_host would copy.
     * Falls through to the CPU path below on any GPU failure. */
    if (top_k > 0 && top_k <= 8 && p36_engine_uses_vulkan_runtime(s->engine)) {
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        struct { int32_t ids[8]; float vals[8]; } topk;
        if (rt && p36_gpu_topk8_tensor(rt->topk8, rt->logits, P36_N_VOCAB) &&
            p36_gpu_tensor_read(rt->topk8, 0, &topk, sizeof(topk))) {
            int ids[8];
            float vals[8];
            for (int i = 0; i < 8; i++) { ids[i] = topk.ids[i]; vals[i] = topk.vals[i]; }
            /* The GPU always returns the true top-8; a smaller requested
             * top_k just takes the prefix, since it's already sorted
             * descending and top_k <= 8 here. */
            return p36_sample_from_sorted_topk(ids, vals, top_k, temperature,
                                               top_p <= 0.0f || top_p > 1.0f ? 1.0f : top_p,
                                               min_p < 0.0f ? 0.0f : min_p, rng);
        }
    }
#endif
    {
        const int packed = p36_session_sample_packed(s, temperature, top_k,
                                                     top_p, min_p, rng);
        if (packed >= 0) return packed;
    }
    if (!p36_session_ensure_logits_host(s)) return -1;
    return p36_sample_top_p_min_p(s->logits, P36_N_VOCAB, temperature,
                                  top_k, top_p, min_p, rng, s->sample_probs);
}

int p36_session_sample_penalized(p36_session *s,
                                 float temperature, int top_k,
                                 float top_p, float min_p,
                                 const int *tokens, int n_tokens,
                                 float presence_penalty,
                                 float frequency_penalty,
                                 float repeat_penalty,
                                 const p36_logit_bias *bias,
                                 uint64_t *rng) {
    if (!s || !s->logits || !rng) return -1;
    {
        const int bonus = p36_session_try_consume_spec_bonus(
            s, temperature, top_k, top_p, min_p, tokens, n_tokens,
            presence_penalty, frequency_penalty, repeat_penalty, bias);
        if (bonus >= 0) return bonus;
    }
    /* Penalties and logit_bias need the full host logits; without either, keep
     * the GPU top-k/min-p fast paths untouched. */
    if ((!bias || bias->n <= 0) &&
        (!tokens || n_tokens <= 0 ||
         (presence_penalty == 0.0f && frequency_penalty == 0.0f &&
          repeat_penalty == 1.0f))) {
        return p36_session_sample(s, temperature, top_k, top_p, min_p, rng);
    }
    if (!p36_session_ensure_logits_host(s)) return -1;

    return p36_sample_logits_penalized(
        s->logits, P36_N_VOCAB, temperature, top_k, top_p, min_p,
        tokens, n_tokens, presence_penalty, frequency_penalty,
        repeat_penalty, bias, rng, s->sample_probs);
}

int p36_session_argmax_penalized_excluding(p36_session *s, int excluded_id,
                                           const int *tokens, int n_tokens,
                                           float presence, float frequency,
                                           float repeat_penalty,
                                           const p36_logit_bias *bias) {
    if (!s || excluded_id < 0 || excluded_id >= (int)P36_N_VOCAB ||
        !p36_session_ensure_logits_host(s)) return -1;
    float saved = s->logits[excluded_id];
    s->logits[excluded_id] = -INFINITY;
    uint64_t rng = 1;
    int token = p36_sample_logits_penalized(s->logits, P36_N_VOCAB,
        0, 0, 1, 0, tokens, n_tokens, presence, frequency, repeat_penalty,
        bias, &rng, s->sample_probs);
    s->logits[excluded_id] = saved;
    return token;
}

bool p36_session_in_think(p36_session *s) {
    if (!s || !s->checkpoint_valid) return false;
    const p36_vocab *vocab = &s->engine->vocab;
    for (int i = s->checkpoint.len - 1; i >= 0; i--) {
        int t = s->checkpoint.v[i];
        if (t == vocab->think_end_id) return false;
        if (t == vocab->think_start_id) return true;
    }
    return false;
}

/* An EOS while the transcript's <think> block is still unclosed would end the
 * reply with no visible text at all: quantized models near-tie </think> and
 * EOS right after the forced-open <think>.  Callers map that EOS to </think>
 * and keep decoding; at most one substitution per think block, since the
 * close itself ends the in-think state. */
int p36_session_eos_to_think_close(p36_session *s, int token) {
    if (!s || token != s->engine->vocab.eos_id) return token;
    int close = s->engine->vocab.think_end_id;
    if (close < 0 || !p36_session_in_think(s)) return token;
    return close;
}

/* Once a thinking budget is spent, every new think block is closed at once.  Inkling
 * can open a new thinking message right after the forced close, so the reply loops
 * "<think></think>" until the token cap and never answers.  Callers pass the sampled
 * token while the budget is spent: a new thinking message becomes a text message.
 * Models without that marker (text_start_id < 0) are unchanged. */
int p36_session_think_reopen_to_text(p36_session *s, int token) {
    if (!s || token < 0 || token != s->engine->vocab.think_start_id) return token;
    const int text = s->engine->vocab.text_start_id;
    return text >= 0 ? text : token;
}

int p36_session_token_rank(p36_session *s, int token, int max_rank) {
    if (!s || !s->logits || token < 0 || token >= (int)P36_N_VOCAB ||
        max_rank <= 0) return 0;
    if (s->gpu_top2_valid) {
        if (s->gpu_top2[0] == token) return 1;
        if (s->gpu_top2[1] == token) return max_rank >= 2 ? 2 : 0;
        if (max_rank <= 2) return 0;
    }
    if (!p36_session_ensure_logits_host(s)) return 0;
    float target = s->logits[token];
    if (!isfinite(target)) return 0;
    int rank = 1;
    for (uint32_t i = 0; i < P36_N_VOCAB; i++) {
        if ((int)i == token || !isfinite(s->logits[i])) continue;
        if (s->logits[i] > target ||
            (s->logits[i] == target && (int)i < token)) {
            if (++rank > max_rank) return 0;
        }
    }
    return rank;
}

int p36_session_top_logprobs(p36_session *s, p36_token_score *out, int k) {
    float max_logit = P36_NEG_INF;
    double sum = 0.0;
    if (!s || !out || !s->logits || k <= 0 ||
        !p36_session_ensure_logits_host(s)) return 0;
    if (k > (int)P36_N_VOCAB) k = (int)P36_N_VOCAB;
    for (int i = 0; i < k; i++) {
        out[i].id = -1;
        out[i].logit = P36_NEG_INF;
        out[i].logprob = P36_NEG_INF;
    }
    for (uint32_t i = 0; i < P36_N_VOCAB; i++) {
        float v = s->logits[i];
        if (!isfinite(v)) continue;
        if (v > max_logit) max_logit = v;
        for (int j = 0; j < k; j++) {
            if (out[j].id < 0 || v > out[j].logit) {
                for (int l = k - 1; l > j; l--) out[l] = out[l - 1];
                out[j].id = (int)i;
                out[j].logit = v;
                break;
            }
        }
    }
    if (!isfinite(max_logit)) return 0;
    for (uint32_t i = 0; i < P36_N_VOCAB; i++) {
        float v = s->logits[i];
        if (isfinite(v)) sum += exp((double)v - (double)max_logit);
    }
    {
        double logsum = (double)max_logit + log(sum);
        for (int i = 0; i < k && out[i].id >= 0; i++) {
            out[i].logprob = (float)((double)out[i].logit - logsum);
        }
    }
    return k;
}

static int p36_session_eval_internal(p36_session *s, int token, bool update_mtp,
                                     char *err, size_t errlen) {
    uint32_t pos;
    if (!s) {
        if (err && errlen) snprintf(err, errlen, "missing session");
        return 1;
    }
    if (s->checkpoint.len >= s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "context exhausted");
        return 1;
    }
    if (!p36_session_reserve_kv(s, (uint32_t)s->checkpoint.len + 1u,
                                (uint32_t)s->checkpoint.len)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow KV cache");
        return 1;
    }
    s->mtp_draft_valid = false;
    s->spec_bonus_valid = false;
    pos = (uint32_t)s->checkpoint.len;
    if (!(p36_engine_uses_vulkan_runtime(s->engine)
#ifndef P36_NO_GPU
          ? p36_forward_token_vulkan(s, token, pos, true)
#else
          ? false
#endif
          : p36_forward_token_cpu(s, token, pos, true))) {
        if (err && errlen) snprintf(err, errlen, "%s decode failed at pos %d",
                                     p36_backend_name(s->engine->backend),
                                     s->checkpoint.len);
        s->checkpoint_valid = false;
        return 1;
    }
#ifndef P36_NO_GPU
    if (update_mtp && p36_engine_has_mtp(s->engine) && p36_engine_uses_vulkan_runtime(s->engine)) {
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        if (!p36_mtp_eval_vulkan(s, token, pos, rt->norm)) {
            if (err && errlen) snprintf(err, errlen, "MTP draft failed at pos %u", pos);
            s->checkpoint_valid = false;
            return 1;
        }
        s->mtp_draft_token = sample_argmax_margin(s->mtp_logits, P36_N_VOCAB, &s->mtp_draft_margin);
        s->mtp_draft_valid = s->mtp_draft_token >= 0;
    }
#else
    (void)update_mtp;
#endif
    p36_tokens_push(&s->checkpoint, token);
    s->checkpoint_valid = true;
    return 0;
}

#ifndef P36_NO_GPU
#endif

int p36_session_eval(p36_session *s, int token, char *err, size_t errlen) {
    return p36_session_eval_internal(s, token, false, err, errlen);
}

#ifndef P36_NO_GPU
static bool p36_sessions_eval_batch_vulkan_supported(p36_decode_item *items,
                                                      int count,
                                                      p36_engine *e) {
    const char *enabled = getenv("P36_VK_SESSION_BATCH");
    if ((enabled && enabled[0] && !strcmp(enabled, "0")) ||
        !items || count < 2 || count > 8 || !e ||
        !p36_backend_uses_graph(e->backend) || e->ssd_streaming) {
        return false;
    }
    /* The Qwen batch driver (p36_sessions_eval_batch_vulkan) must never see Inkling:
     * the Inkling runtime leaves rt->full[] zeroed (0 == F16), so the KV-type check below
     * would pass, and that driver overruns a one-row embed stage and fails on
     * rt->hidden == NULL. Inkling has its own driver and its own support check. */
    if (e->variant == P36_VARIANT_INKLING2_LOOP)
        return p36_inkling2_sessions_batch_supported(items, count, e);
    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        if (s && s->vision_state) return false;
        p36_vulkan_runtime *rt = s ? s->runtime : NULL;
        if (!s || s->engine != e || !s->checkpoint_valid || !rt ||
            rt->prefill_cap < (uint32_t)count) {
            return false;
        }
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            if (!p36_layer_is_full_attention(il)) continue;
            p36_vulkan_full_attn_cache *cache = &rt->full[il];
            bool f16 = cache->type_k == P36_KV_CACHE_F16 &&
                       cache->type_v == P36_KV_CACHE_F16;
            bool resident = cache->type_k == P36_KV_CACHE_Q8_0 &&
                            cache->type_v == P36_KV_CACHE_Q4_0;
            if (!f16 && !resident) return false;
        }
    }
    return true;
}
#endif

int p36_sessions_eval_batch(p36_decode_item *items, int count,
                            char *err, size_t errlen) {
    if (!items || count <= 0) {
        if (err && errlen) snprintf(err, errlen, "empty decode batch");
        return 1;
    }
    if (count == 1) {
        return p36_session_eval(items[0].session, items[0].token, err, errlen);
    }

    p36_session *first = items[0].session;
    if (!first || !first->engine) {
        if (err && errlen) snprintf(err, errlen, "decode batch has no session");
        return 1;
    }
    p36_engine *e = first->engine;
    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        if (!s || s->engine != e) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d belongs to a different engine", i);
            }
            return 1;
        }
        if (items[i].token < 0 || items[i].token >= (int)P36_N_VOCAB) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d has an invalid token", i);
            }
            return 1;
        }
        if (s->checkpoint.len >= s->ctx_size) {
            if (err && errlen) {
                snprintf(err, errlen,
                         "decode batch item %d reached its context limit", i);
            }
            return 1;
        }
        if (!p36_session_reserve_kv(s, (uint32_t)s->checkpoint.len + 1u,
                                    (uint32_t)s->checkpoint.len)) {
            if (err && errlen) snprintf(err, errlen,
                                        "decode batch item %d failed to grow KV cache", i);
            return 1;
        }
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) {
                if (err && errlen) {
                    snprintf(err, errlen,
                             "decode batch repeats session at items %d and %d",
                             j, i);
                }
                return 1;
            }
        }
    }

#ifndef P36_NO_GPU
    if (p36_sessions_eval_batch_vulkan_supported(items, count, e)) {
        bool ok = e->variant == P36_VARIANT_INKLING2_LOOP
                      ? p36_inkling2_sessions_eval_batch_vulkan(items, count)
                      : p36_sessions_eval_batch_vulkan(items, count);
        if (!ok) {
            for (int i = 0; i < count; i++) p36_session_invalidate(items[i].session);
            if (err && errlen) {
                snprintf(err, errlen, "%s batched decode failed",
                         p36_backend_name(e->backend));
            }
            return 1;
        }
        for (int i = 0; i < count; i++) {
            p36_session *s = items[i].session;
            p36_tokens_push(&s->checkpoint, items[i].token);
            s->checkpoint_valid = true;
            s->mtp_draft_valid = false;
        }
        if (getenv("P36_VK_SESSION_BATCH_LOG")) {
            fprintf(stderr, "p36: %s session batch rows=%d native=1\n",
                    p36_backend_name(e->backend), count);
        }
        return 0;
    }
#endif

    for (int i = 0; i < count; i++) {
        if (p36_session_eval(items[i].session, items[i].token,
                             err, errlen) != 0) {
            for (int j = 0; j < count; j++) p36_session_invalidate(items[j].session);
            return 1;
        }
    }
    if (getenv("P36_VK_SESSION_BATCH_LOG")) {
        fprintf(stderr, "p36: session batch rows=%d native=0 ordered=1\n", count);
    }
    return 0;
}

int p36_sessions_eval_batch_with_prefill(
        p36_decode_item *items, int count,
        p36_session *prefill_session, const p36_tokens *prefill_prompt,
        char *err, size_t errlen) {
    if (!items || count <= 0 || !prefill_session || !prefill_prompt ||
        !prefill_session->engine) {
        if (err && errlen) snprintf(err, errlen, "invalid mixed model batch");
        return 1;
    }
    if (!prefill_session->checkpoint_valid ||
        prefill_prompt->len <= prefill_session->checkpoint.len ||
        prefill_prompt->len >= prefill_session->ctx_size ||
        !p36_tokens_starts_with(prefill_prompt, &prefill_session->checkpoint)) {
        if (err && errlen) {
            snprintf(err, errlen,
                     "mixed prefill must extend a valid session checkpoint");
        }
        return 1;
    }
    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        if (!s || s == prefill_session ||
            s->engine != prefill_session->engine ||
            !s->checkpoint_valid || s->checkpoint.len >= s->ctx_size ||
            items[i].token < 0 || items[i].token >= (int)P36_N_VOCAB) {
            if (err && errlen) snprintf(err, errlen, "invalid mixed decode item %d", i);
            return 1;
        }
        for (int j = 0; j < i; j++) {
            if (items[j].session == s) {
                if (err && errlen) {
                    snprintf(err, errlen,
                             "mixed decode repeats session at items %d and %d",
                             j, i);
                }
                return 1;
            }
        }
    }

    int rc = p36_session_sync(prefill_session, prefill_prompt, err, errlen);
    if (rc != 0) return rc;
    rc = p36_sessions_eval_batch(items, count, err, errlen);
    if (rc != 0) p36_session_invalidate(prefill_session);
    return rc;
}

/* P36_MTP_TIMING: one line per speculative cycle.  `drains` counts open-batch
 * flushes (each one stalls until the GPU queue is empty), and read_kb is what
 * the host pulled back in that same window. */
