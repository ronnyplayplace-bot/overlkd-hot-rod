static bool p36_forward_tokens_cpu(p36_session *s,
                                   const int *tokens,
                                   uint32_t n_tok,
                                   uint32_t pos0,
                                   bool compute_logits) {
    p36_engine *e;
    p36_cpu_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    e = s->engine;
    rt = (p36_cpu_runtime *)s->runtime;
    if (n_tok > rt->prefill_cap) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        if (!p36_embed_token(e, tokens[t], rt->batch_hidden + (uint64_t)t * P36_N_EMBD)) {
            fprintf(stderr, "p36: embed failed for token=%d pos=%u\n", tokens[t], pos0 + t);
            return false;
        }
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_rms_norm_rows(rt->batch_norm,
                          rt->batch_hidden,
                          (const float *)(e->model.map + l->attn_norm->abs_offset),
                          n_tok,
                          P36_N_EMBD,
                          P36_RMS_EPS,
                          e->n_threads);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            if (!p36_forward_full_attn_batch(e, l, il, pos0, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "p36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        } else {
            if (!p36_forward_recurrent_batch(e, l, il, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "p36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        }
        p36_directional_steering_project_rows(rt->batch_next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               e->directional_steering_attn_scale);
        if (!p36_all_finite(rt->batch_next_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at pos=%u layer=%u kind=%s\n",
                    pos0, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        p36_add_rows(rt->batch_next_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     P36_N_EMBD,
                     e->n_threads);
        p36_rms_norm_rows(rt->batch_norm,
                          rt->batch_next_hidden,
                          (const float *)(e->model.map + l->post_attention_norm->abs_offset),
                          n_tok,
                          P36_N_EMBD,
                          P36_RMS_EPS,
                          e->n_threads);
        if (!p36_forward_ffn_batch(e, l, rt->batch_norm, rt->batch_hidden, n_tok, rt)) {
            fprintf(stderr, "p36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        p36_directional_steering_project_rows(rt->batch_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               e->directional_steering_ffn_scale);
        if (!p36_all_finite(rt->batch_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        p36_add_rows(rt->batch_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     P36_N_EMBD,
                     e->n_threads);
        if (!p36_all_finite(rt->batch_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at pos=%u layer=%u\n", pos0, il);
            return false;
        }
    }
    p36_rms_norm_rows(rt->batch_norm,
                      rt->batch_hidden,
                      (const float *)(e->model.map + e->weights.output_norm->abs_offset),
                      n_tok,
                      P36_N_EMBD,
                      P36_RMS_EPS,
                      e->n_threads);
    if (!p36_all_finite(rt->batch_norm, n_tok * P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at pos=%u\n", pos0);
        return false;
    }
    if (compute_logits) {
        const float *last = rt->batch_norm + (uint64_t)(n_tok - 1u) * P36_N_EMBD;
        last = p36_hadamard_forward_rows(e->weights.output, last, rt->batch_had, P36_N_EMBD, 1u);
        if (!p36_tensor_matvec(e, e->weights.output, last, s->logits, rt->work1, P36_N_EMBD, P36_N_VOCAB)) {
            fprintf(stderr, "p36: output projection failed at pos=%u\n", pos0);
            return false;
        }
        p36_scale_inplace(s->logits, P36_N_VOCAB,
                          p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!p36_all_finite(s->logits, P36_N_VOCAB)) {
            fprintf(stderr, "p36: non-finite logits at pos=%u\n", pos0);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

#ifndef P36_NO_GPU
typedef struct {
    float *out;
    const float *shared;
    const float *scalar;
} p36_vulkan_ffn_tail_ctx;

static P36_MAYBE_UNUSED void p36_vulkan_ffn_tail_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vulkan_ffn_tail_ctx *ctx = (p36_vulkan_ffn_tail_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        float g = p36_sigmoidf(ctx->scalar[t]);
        const float *st = ctx->shared + t * P36_N_EMBD;
        float *ot = ctx->out + t * P36_N_EMBD;
        for (uint32_t j = 0; j < P36_N_EMBD; j++) ot[j] = fmaf(st[j], g, ot[j]);
    }
}

typedef struct {
    float *x;
    uint32_t n_head;
    uint32_t pos0;
    const uint32_t *positions;
} p36_vulkan_rope_ctx;

static void p36_vulkan_rope_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vulkan_rope_ctx *ctx = (p36_vulkan_rope_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        uint32_t pt = ctx->pos0 + (uint32_t)t;
        uint32_t ph = pt, pw = pt;
        if (ctx->positions) {
            pt = ctx->positions[t * 3u];
            ph = ctx->positions[t * 3u + 1u];
            pw = ctx->positions[t * 3u + 2u];
        }
        for (uint32_t h = 0; h < ctx->n_head; h++) {
            p36_apply_rope_axes(ctx->x + (t * ctx->n_head + h) * P36_N_HEAD_DIM,
                                P36_N_HEAD_DIM, pt, ph, pw);
        }
    }
}

static uint32_t p36_hadamard_total_signs(void) {
    uint32_t total = 0;
    for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
        total += g_p36_hadamard.widths[i];
    }
    return total;
}

static int p36_hadamard_sign_offset(uint32_t width, uint32_t *offset) {
    uint32_t off = 0;
    if (!g_p36_hadamard.enabled) return 0;
    for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
        if (g_p36_hadamard.widths[i] == width) {
            if (offset) *offset = off;
            return 1;
        }
        off += g_p36_hadamard.widths[i];
    }
    return 0;
}

/* Forward activation transform for a rotated weight: x' = H (s . x), quantized
 * directly to rt->had_q8 for the q8_K matmul path in a single fused dispatch.
 * rt->inp_q8 keeps the plain activation for the unrotated weights that share it. */
static bool p36_hadamard_prepare(p36_vulkan_runtime *rt,
                                 const p36_gpu_tensor *src,
                                 uint32_t width, uint32_t n_rows) {
    uint32_t offset = 0;
    /* DIAGNOSTIC: measures the fusion ceiling by leaving had_q8 stale. */
    if (getenv("P36_VK_SKIP_HADAMARD")) return true;
    /* DIAGNOSTIC: see p36_hadamard_prepare. */
    if (getenv("P36_VK_SKIP_HADAMARD")) return true;
    if (!rt || !rt->had_q8 || !rt->had_signs) return false;
    if (!p36_hadamard_sign_offset(width, &offset)) return false;
    return p36_gpu_hadamard_prepare_tensor(rt->had_q8, src, rt->had_signs,
                                           width, n_rows, offset,
                                           p36_hadamard_total_signs(),
                                           g_p36_hadamard.inv_sqrt_block, 0);
}

/* Opt-in only.  Measured on BC-250 / Ternary-Bonsai-2-27B at ctx 2048:
 * fused 27.8 t/s vs 28.4 t/s unfused (byte-identical output).  The standalone
 * prepare runs 5 workgroups for a 5120-wide row, the epilogue runs serialised
 * inside the norm's single decode workgroup, so fusing costs more GPU time
 * than the dispatch it removes.  P36_VK_SKIP_HADAMARD puts the whole rotation
 * at ~+5%, i.e. even a free fusion cannot pay for itself here. */
static bool p36_vk_use_fused_had(void) {
    return getenv("P36_VK_FUSED_HAD") != NULL;
}

/* Diagnostic: does the fused norm's Q8 output agree with a fresh quantization
 * of the same norm rows? A row-1 mismatch means the epilogue wrote the wrong
 * row; a match means the consumer selected the wrong row. */
static void p36_vk_layer0_q8_probe(p36_vulkan_runtime *rt, uint32_t n_tok) {
    const uint64_t row = (P36_N_EMBD / P36_QK_K) * P36_VK_Q8_K_BYTES;
    const uint64_t bytes = (uint64_t)n_tok * row;
    p36_gpu_tensor *tmp = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *ha = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *hb = p36_gpu_tensor_alloc(bytes);
    unsigned char *a = malloc((size_t)bytes);
    unsigned char *b = malloc((size_t)bytes);
    if (!tmp || !ha || !hb || !a || !b) {
        fprintf(stderr, "p36: q8 probe alloc failed rows=%u\n", n_tok);
        goto done;
    }
    if (!p36_gpu_quantize_q8_k_tensor(tmp, rt->norm, P36_N_EMBD, n_tok)) {
        fprintf(stderr, "p36: q8 probe quantize failed rows=%u\n", n_tok);
        goto done;
    }
    if (!p36_gpu_tensor_copy(ha, 0, tmp, 0, bytes) ||
        !p36_gpu_tensor_copy(hb, 0, rt->inp_q8, 0, bytes) ||
        !p36_gpu_tensor_read(ha, 0, a, bytes) ||
        !p36_gpu_tensor_read(hb, 0, b, bytes)) {
        fprintf(stderr, "p36: q8 probe read failed rows=%u\n", n_tok);
        goto done;
    }
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint8_t *ra = a + (uint64_t)t * row;
        const uint8_t *rb = b + (uint64_t)t * row;
        uint64_t i = 0;
        while (i < row && ra[i] == rb[i]) i++;
        fprintf(stderr, "p36: q8 probe row=%u %s at byte=%llu/%llu\n",
                t, i == row ? "match" : "MISMATCH",
                (unsigned long long)i, (unsigned long long)row);
    }
done:
    free(a); free(b);
    p36_gpu_tensor_free(tmp); p36_gpu_tensor_free(ha); p36_gpu_tensor_free(hb);
}

/* Diagnostic: pull one Vulkan tensor to disk so a batched forward and a
 * row-serialized forward can be diffed without guessing which kernel drifted.
 * Gated by P36_VK_DUMP_LAYER (or legacy P36_VK_DUMP_LAYER0); one file per
 * tensor under P36_VK_DUMP_DIR. P36_VK_DUMP_POS pins the token position. */
static bool p36_vk_dump_layer_hit(uint32_t il, uint32_t n_tok, uint32_t pos0) {
    const char *dl = getenv("P36_VK_DUMP_LAYER");
    const char *dp = getenv("P36_VK_DUMP_POS");
    uint32_t want;
    if (!(dl || getenv("P36_VK_DUMP_LAYER0"))) return false;
    if (n_tok < 2u || n_tok > 4u) return false;
    want = (dl && dl[0]) ? (uint32_t)strtoul(dl, NULL, 10) : 0u;
    if (il != want) return false;
    if (dp && dp[0] && pos0 != (uint32_t)strtoul(dp, NULL, 10)) return false;
    return true;
}

static void p36_vk_layer0_dump(const char *tag, const p36_gpu_tensor *t,
                               uint64_t bytes) {
    const char *dir = getenv("P36_VK_DUMP_DIR");
    char path[512];
    void *buf;
    FILE *f;
    if (!dir || !dir[0] || !t || bytes == 0) {
        fprintf(stderr, "p36: dump %s unavailable (bytes=%llu)\n", tag,
                (unsigned long long)bytes);
        return;
    }
    buf = malloc((size_t)bytes);
    if (!buf) return;
    {
        /* Scratch tensors (norm, qkv, conv) are device-local; bounce through
         * a host-visible allocation before reading. */
        p36_gpu_tensor *tmp = p36_gpu_tensor_alloc(bytes);
        int ok = tmp && p36_gpu_tensor_copy(tmp, 0, t, 0, bytes) &&
                 p36_gpu_tensor_read(tmp, 0, buf, bytes);
        p36_gpu_tensor_free(tmp);
        if (!ok) {
            fprintf(stderr, "p36: dump %s read failed (bytes=%llu tensor=%llu)\n", tag,
                    (unsigned long long)bytes,
                    (unsigned long long)p36_gpu_tensor_bytes(t));
            free(buf);
            return;
        }
    }
    snprintf(path, sizeof(path), "%s/%s.f32", dir, tag);
    f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, (size_t)bytes, f);
        fclose(f);
    }
    free(buf);
}

/* Same, for a folded weight whose rotation axis kept the training V order
 * (prism.hadamard.gdn_v_grouped): the runtime activation is tiled, so permute
 * tiled -> grouped inside the fused kernel before the signs and the transform. */
static bool p36_hadamard_prepare_grouped(p36_vulkan_runtime *rt,
                                         const p36_gpu_tensor *src,
                                         uint32_t width, uint32_t n_rows) {
    uint32_t offset = 0;
    uint32_t n_v = P36_N_SSM_DT_RANK;
    uint32_t n_k = P36_N_SSM_GROUP;
    if (!rt || !rt->had_q8 || !rt->had_signs) return false;
    if (!n_k || !n_v || (n_v % n_k) != 0 || (width % n_v) != 0) return false;
    if (!p36_hadamard_sign_offset(width, &offset)) return false;
    return p36_gpu_hadamard_prepare_tensor(rt->had_q8, src, rt->had_signs,
                                           width, n_rows, offset,
                                           p36_hadamard_total_signs(),
                                           g_p36_hadamard.inv_sqrt_block, 1);
}

static bool p36_forward_ffn_vulkan_model(p36_vulkan_runtime *rt,
                                         const p36_model *m,
                                         const p36_layer_weights *l,
                                         float expert_weights_scale,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out,
                                         const p36_gpu_tensor *inp_q8_rot,
                                         bool session_batch) {
    p36_gpu_moe_weight gate;
    p36_gpu_moe_weight up;
    p36_gpu_moe_weight down;
    const float *shared;
    const float *scalar;
    float *outp;
    if (!rt || !m || !l || !inp || !out) return false;
    if (P36_MODEL_DENSE) {
        const p36_gpu_tensor *ffn_in = inp;
        const p36_gpu_tensor *ffn_q8 = rt->inp_q8;
        bool gate_rot = p36_hadamard_rotate_enabled(l->ffn_gate_shexp) ||
                        p36_hadamard_rotate_enabled(l->ffn_up_shexp);
        if (gate_rot) {
            /* The fused norm can emit this rotation itself: same bytes, one
             * dispatch fewer, and it is already in LDS there. */
            if (inp_q8_rot) {
                ffn_q8 = inp_q8_rot;
            } else {
                if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) return false;
                /* The fused prepare writes only had_q8; folded weights always take
                 * the q8_K path, so ffn_in stays the f32 source and is unused.
                 * ponytail: a folded f32/f16/q8_0 weight would need the prepare
                 * kernel to also emit the f32 activation. */
                ffn_q8 = rt->had_q8;
            }
        } else if (!rt->inp_q8_valid && !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        bool pair_projected = false;
        /* Vulkan prefill pair: one dispatch decodes the gate and up tiles
         * against a single staged activation tile.  Small 2..4-row batches
         * (MTP verify) skip the 128-row tile and fall through to the
         * single-projection nx kernels, which stream each weight once for
         * the whole batch. */
        {
            const char *iq3_pair = getenv("P36_VK_DENSE_IQ3_PAIR");
            if (!pair_projected && n_tok > 4u &&
                (!iq3_pair || iq3_pair[0] != '0') &&
                l->ffn_gate_shexp->type == P36_TENSOR_IQ3_XXS &&
                l->ffn_up_shexp->type == P36_TENSOR_IQ3_XXS) {
                pair_projected = p36_gpu_matmul_iq3_xxs_pair_mmq_tensor(
                    rt->ffn_shared_gate, rt->ffn_shared_up,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    P36_N_EMBD, P36_N_FF_SHARED, ffn_q8, n_tok, 1.0f) != 0;
            }
        }
        if (!pair_projected &&
            (!p36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_gate_shexp, ffn_in, ffn_q8,
                 rt->ffn_shared_gate, P36_N_EMBD, P36_N_FF_SHARED,
                 n_tok, 1.0f) ||
             !p36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_up_shexp, ffn_in, ffn_q8,
                 rt->ffn_shared_up, P36_N_EMBD, P36_N_FF_SHARED,
                 n_tok, 1.0f))) {
            return false;
        }
        bool fused_swiglu_q8 = false;
        fused_swiglu_q8 = p36_gpu_swiglu_q8_k_tensor(
            rt->ffn_shared_mid, rt->inp_q8, rt->ffn_shared_gate,
            rt->ffn_shared_up, P36_N_FF_SHARED, n_tok, 0.0f, 1.0f);
        if (!fused_swiglu_q8 &&
            !p36_gpu_swiglu_tensor(
                 rt->ffn_shared_mid, rt->ffn_shared_gate,
                 rt->ffn_shared_up, n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        const p36_gpu_tensor *down_in = rt->ffn_shared_mid;
        const p36_gpu_tensor *down_q8 = rt->inp_q8;
        if (p36_hadamard_rotate_enabled(l->ffn_down_shexp)) {
            if (!p36_hadamard_prepare(rt, rt->ffn_shared_mid, P36_N_FF_SHARED, n_tok)) {
                return false;
            }
            down_q8 = rt->had_q8;
        } else if (!fused_swiglu_q8 &&
                   !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, rt->ffn_shared_mid,
                                                 P36_N_FF_SHARED, n_tok)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
                m, l->ffn_down_shexp, down_in, down_q8,
                out, P36_N_FF_SHARED, P36_N_EMBD, n_tok, 1.0f)) {
            return false;
        }
        return true;
    }
    if (!m->is_bcq) {
        gate.offset = l->ffn_gate_exps->abs_offset;
        gate.type = l->ffn_gate_exps->type;
        gate.scales_offset = l->ffn_gate_exps_scale ? l->ffn_gate_exps_scale->abs_offset : 0;
        gate.has_scales = l->ffn_gate_exps_scale != NULL;
        up.offset = l->ffn_up_exps->abs_offset;
        up.type = l->ffn_up_exps->type;
        up.scales_offset = l->ffn_up_exps_scale ? l->ffn_up_exps_scale->abs_offset : 0;
        up.has_scales = l->ffn_up_exps_scale != NULL;
        down.offset = l->ffn_down_exps->abs_offset;
        down.type = l->ffn_down_exps->type;
        down.scales_offset = l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0;
        down.has_scales = l->ffn_down_exps_scale != NULL;
    } else {
        memset(&gate, 0, sizeof(gate));
        memset(&up, 0, sizeof(up));
        memset(&down, 0, sizeof(down));
    }
    if (m->is_bcq) {
        rt->inp_q8_valid = false;
        /* Launch all independent inp-readers first so they overlap with zero barriers! */
        bool ok =
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp, inp, rt->ffn_gate_logits,
                                         P36_N_EMBD, P36_N_EXPERT, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp_shexp, inp, rt->ffn_scalar,
                                         P36_N_EMBD, 1, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_shexp, inp, rt->ffn_shared_gate,
                                         P36_N_EMBD, P36_N_FF_SHARED, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_up_shexp, inp, rt->ffn_shared_up,
                                         P36_N_EMBD, P36_N_FF_SHARED, n_tok, 1.0f) &&
            /* Next wave: router_topk and swiglu run in parallel! */
            p36_gpu_router_topk_tensor(rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                                       P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                                       expert_weights_scale) &&
            p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                  n_tok * P36_N_FF_SHARED, 0.0f, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                         P36_N_FF_SHARED, P36_N_EMBD, n_tok, 1.0f);
        if (!ok) return false;
        if (n_tok>=256 && getenv("HR04_ROUTES")) {
            const uint32_t *ids=p36_gpu_tensor_contents_named(rt->ffn_selected,"rod04_routes");
            if(!ids || P36_N_EXPERT!=256) return false;
            uint32_t cnt[256]={0}, padded=0,live=0,peak=0,tiles=0;
            for(uint32_t r=0;r<n_tok*P36_N_EXPERT_USED;r++){
                if(ids[r]>=256)return false;
                cnt[ids[r]]++;
            }
            for(uint32_t e=0;e<256;e++){
                if(cnt[e])live++;
                if(cnt[e]>peak)peak=cnt[e];
                padded+=(cnt[e]+15)&~15u;
                tiles+=(cnt[e]+63)/64;
            }
            fprintf(stderr,"HR04_ROUTES layer=%u rows=%u real=%u padded=%u live=%u peak=%u tiles=%u\n",
                il,n_tok,n_tok*P36_N_EXPERT_USED,padded,live,peak,tiles);
        }
        /* For small batches (M < 16), fuse ffn_tail directly into bcq_moe_down_tail! */
        if (n_tok < 16u) {
            return p36_gpu_bcq_moe_tensor(out, inp, rt->ffn_selected, rt->ffn_weights,
                                          rt->ffn_shared_out, rt->ffn_scalar,
                                          il, P36_N_EXPERT_USED, n_tok) != 0;
        }
        extern int p36_gpu_bcq_moe_tensor_fit(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                           const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                           const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                           uint32_t layer, uint32_t top_k, uint32_t M, const p36_gpu_tensor *loan);
        return p36_gpu_bcq_moe_tensor_fit(out, inp, rt->ffn_selected, rt->ffn_weights,
                                      NULL, NULL, il, P36_N_EXPERT_USED, n_tok,
            rt->q4_seq && p36_gpu_tensor_bytes(rt->q4_seq)==(uint64_t)rt->prefill_cap*16384u*4u && g_p36_shape.variant==P36_VARIANT_QWEN4EXP ? rt->q4_seq : NULL) != 0 &&
               p36_gpu_ffn_tail_tensor(out, rt->ffn_shared_out, rt->ffn_scalar,
                                       P36_N_EMBD, n_tok) != 0;
    }
    /* The router and the shared-expert gate scalar run on the host from the
     * host-written norm, and the shared-expert gate/up dispatches record
     * before the routed pass so the routed block's one flush completes them
     * too. */
    if (!p36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp, inp, rt->ffn_gate_logits,
            P36_N_EMBD, P36_N_EXPERT, n_tok, 1.0f) ||
        !(rt->clover_preview && n_tok > 1u
              ? p36_gpu_clover_router_topk_tensor(
                    rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                    P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                    expert_weights_scale, 0.9f)
              : p36_gpu_router_topk_tensor(
                    rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                    P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                    expert_weights_scale)) ||
        !p36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp_shexp, inp, rt->ffn_scalar,
            P36_N_EMBD, 1, n_tok, 1.0f)) {
        return false;
    }
    /* A non-Q8_0 shared expert never takes the fused decode branch below,
     * so record it before the routed pass: its gate/up only read the norm
     * q8, so they need no barrier after router_topk and overlap it and the
     * expert kernels instead of extending the per-layer dependency chain.
     * Same kernels, same inputs, same tail -- the order is the only change.
     * Decode/verify sized batches only: at prefill the shared GEMMs then
     * contend with the expert GEMMs and prefill measured ~3% slower. */
    const bool shared_first = n_tok <= 4u &&
                              (l->ffn_gate_shexp->type != P36_TENSOR_Q8_0 ||
                               l->ffn_up_shexp->type != P36_TENSOR_Q8_0 ||
                               l->ffn_down_shexp->type != P36_TENSOR_Q8_0);
    if (shared_first) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_gate_shexp, inp, rt->inp_q8, rt->ffn_shared_gate,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_up_shexp, inp, rt->inp_q8, rt->ffn_shared_up,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                   n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                          P36_N_FF_SHARED, P36_N_EMBD, n_tok,
                                          p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
            return false;
        }
    }
    /* Fast routed pass, decode and prefill: f32 activations straight into
     * the fused IQ2_XXS gate/up and Q2_K down kernels, expert schedule
     * built and consumed on GPU. When it runs, the q8_K input staging is
     * only needed for k-quant shared-expert projections, which this model
     * does not have. */
    bool tail_done = false;
    bool routed_done =
        p36_gpu_moe_ffn_f32_tail_tensor(out, m->map, m->size,
                                        &gate, &up, &down,
                                        rt->ffn_selected, rt->ffn_weights,
                                        il, P36_N_EXPERT_USED, inp, n_tok,
                                        P36_N_EMBD, P36_N_FF_EXP, P36_N_EMBD, P36_N_EXPERT,
                                        shared_first ? rt->ffn_shared_out : NULL,
                                        shared_first ? rt->ffn_scalar : NULL,
                                        &tail_done) != 0;
    /* Diagnostic only: why a layer left the fused f32 expert path. */
    if (!routed_done && getenv("P36_VK_MOE_ROUTE_DEBUG")) {
        fprintf(stderr, "p36: moe f32 route miss il=%u n_tok=%u gate=%u up=%u down=%u\n",
                il, n_tok, gate.type, up.type, down.type);
    }
    if (routed_done && (n_tok == 1 || session_batch) &&
        l->ffn_gate_shexp->type == P36_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == P36_TENSOR_Q8_0 &&
        l->ffn_down_shexp->type == P36_TENSOR_Q8_0) {
        const char *env = getenv("P36_VK_SHARED_FFN_DECODE");
        if (!env || !env[0] || env[0] != '0') {
            if (n_tok == 1 && p36_gpu_shared_ffn_decode_tensor(
                    out, rt->ffn_shared_mid, inp, rt->ffn_scalar,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    l->ffn_down_shexp->abs_offset,
                    P36_N_EMBD, P36_N_FF_SHARED, P36_N_EMBD,
                    p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
                return true;
            }
            bool ok = true;
            for (uint32_t row = 0; session_batch && row < n_tok && ok; row++) {
                p36_gpu_tensor *row_out = p36_gpu_tensor_view(
                    out, (uint64_t)row * P36_N_EMBD * sizeof(float),
                    (uint64_t)P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *row_mid = p36_gpu_tensor_view(
                    rt->ffn_shared_mid,
                    (uint64_t)row * P36_N_FF_SHARED * sizeof(float),
                    (uint64_t)P36_N_FF_SHARED * sizeof(float));
                p36_gpu_tensor *row_inp = p36_gpu_tensor_view(
                    inp, (uint64_t)row * P36_N_EMBD * sizeof(float),
                    (uint64_t)P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *row_scalar = p36_gpu_tensor_view(
                    rt->ffn_scalar, (uint64_t)row * sizeof(float),
                    sizeof(float));
                ok = row_out && row_mid && row_inp && row_scalar &&
                    p36_gpu_shared_ffn_decode_tensor(
                        row_out, row_mid, row_inp, row_scalar,
                        m->map, m->size,
                        l->ffn_gate_shexp->abs_offset,
                        l->ffn_up_shexp->abs_offset,
                        l->ffn_down_shexp->abs_offset,
                        P36_N_EMBD, P36_N_FF_SHARED, P36_N_EMBD,
                        p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                        p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                        p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f));
                p36_gpu_tensor_free(row_scalar);
                p36_gpu_tensor_free(row_inp);
                p36_gpu_tensor_free(row_mid);
                p36_gpu_tensor_free(row_out);
            }
            if (session_batch && ok) return true;
        }
    }
    if (!shared_first) {
        if ((!routed_done ||
             l->ffn_gate_shexp->type != P36_TENSOR_Q8_0 ||
             l->ffn_up_shexp->type != P36_TENSOR_Q8_0) &&
            !rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_gate_shexp, inp, rt->inp_q8, rt->ffn_shared_gate,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_up_shexp, inp, rt->inp_q8, rt->ffn_shared_up,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f))) {
            return false;
        }
    }
    if (!routed_done &&
        !p36_gpu_moe_ffn_q8_tensor(out, m->map, m->size,
                                   &gate, &up, &down,
                                   rt->ffn_selected, rt->ffn_weights,
                                   il, P36_N_EXPERT_USED, rt->inp_q8, n_tok,
                                   P36_N_EMBD, P36_N_FF_EXP, P36_N_EMBD, P36_N_EXPERT)) {
        return false;
    }
    if (!shared_first) {
        if (!p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                   n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                          P36_N_FF_SHARED, P36_N_EMBD, n_tok,
                                          p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
            return false;
        }
    }
    /* Shared-expert tail on the host: the CPU compiles "out += shared * g"
     * to one fma after the down projection's scale, so the fused rounding
     * must be reproduced with fmaf() on the unscaled-by-g down output. */
    (void)shared;
    (void)scalar;
    (void)outp;
    if (tail_done) return true;
    return p36_gpu_ffn_tail_tensor(out, rt->ffn_shared_out, rt->ffn_scalar, P36_N_EMBD, n_tok) != 0;
}

static bool p36_forward_ffn_vulkan(p36_session *s,
                                   const p36_layer_weights *l,
                                   uint32_t il,
                                   uint32_t n_tok,
                                   const p36_gpu_tensor *inp,
                                   p36_gpu_tensor *out,
                                   const p36_gpu_tensor *inp_q8_rot) {
    p36_engine *e;
    if (!s) return false;
    e = s->engine;
    return p36_forward_ffn_vulkan_model((p36_vulkan_runtime *)s->runtime,
                                        &e->model,
                                        l,
                                        e->expert_weights_scale,
                                        il,
                                        n_tok,
                                        inp,
                                        out,
                                        inp_q8_rot,
                                        false);
}

/* RoPE stays on the host even on the Vulkan path: the rotated values feed KV
 * storage, so they must match the CPU reference bit for bit, and only the
 * p36_apply_rope_one() body compiled in this unit guarantees that.
 * Token row t rotates at absolute position pos0 + t. */
static bool p36_vulkan_rope_heads(p36_gpu_tensor *x, uint32_t n_head,
                                  uint32_t pos0, uint32_t n_tok,
                                  const uint32_t *positions, bool quality) {
    const char *env = getenv("P36_VK_GPU_ROPE");
    bool use_gpu = !env || !env[0] || env[0] != '0';
    if (positions)
        return p36_gpu_rope_qwen_mrope_rows_tensor(x, n_head,
                                                    positions, n_tok) != 0;
    if (!positions && !quality && use_gpu)
        return p36_gpu_rope_qwen_rows_tensor(x, n_head, pos0, n_tok) != 0;
    p36_vulkan_rope_ctx ctx;
    float *xp;
    uint64_t bytes = (uint64_t)n_tok * n_head * P36_N_HEAD_DIM * sizeof(float);
    if (p36_gpu_tensor_bytes(x) < bytes) return false;
    xp = p36_gpu_tensor_contents_named(x, "submit_wait_host_rope");
    if (!xp) return false;
    ctx.x = xp;
    ctx.n_head = n_head;
    ctx.pos0 = pos0;
    ctx.positions = positions;
    if ((uint64_t)n_tok * n_head * P36_N_HEAD_DIM >= 4096u) p36_gpu_parallel_for_rows(n_tok, 2, p36_vulkan_rope_rows, &ctx);
    else p36_vulkan_rope_rows(&ctx, 0, n_tok);
    return true;
}

static bool p36_vulkan_prepare_attn_heads(p36_gpu_tensor *dst,
                                          const p36_gpu_tensor *src,
                                          const p36_model *m,
                                          const p36_tensor *norm,
                                          uint32_t src_stride,
                                          uint32_t n_head,
                                          uint32_t pos0,
                                          uint32_t n_tok,
                                          const uint32_t *positions,
                                          bool quality) {
    const char *env = getenv("P36_VK_NORM_ROPE");
    bool fused = !env || !env[0] || env[0] != '0';
    if (!positions && !quality && fused) {
        return p36_gpu_rms_norm_rope_qwen_rows_tensor(dst, src,
                                                       m->map, m->size,
                                                       norm->abs_offset,
                                                       src_stride, n_head,
                                                       pos0, n_tok,
                                                       P36_RMS_EPS) != 0;
    }
    if (dst != src && !p36_gpu_extract_full_attn_q_tensor(dst, src, n_tok)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(dst, dst,
                                             m->map, m->size, norm->abs_offset,
                                             P36_N_HEAD_DIM, n_tok * n_head,
                                             P36_RMS_EPS)) {
        return false;
    }
    return p36_vulkan_rope_heads(dst, n_head, pos0, n_tok, positions, quality);
}

/* Qwen4 compact profile only. The sidecar, image cache and M-RoPE are
 * unchanged. Never expand the advertised limit on an unsupported profile. */
static bool hr_vision_tier(void) {
    const char *tier = getenv("HR_VISION_TIER");
    const char *compact = getenv("HR_COMPACT_KV");
    return tier && !strcmp(tier, "1") && compact && !strcmp(compact, "1") &&
           hrt_on() && hrt.R == 3072 && hrt.C == 1024 && hrt.sync_pf;
}

static int hr_vision_limit(int ctx) {
    const char *setting = getenv("HR_VISION_CONTEXT");
    char *end = NULL;
    long limit = setting ? strtol(setting, &end, 10) : 65536;
    if ((setting && *end) || limit < 12288 || limit > 65536) limit = 12288;
    return ctx < limit ? ctx : (int)limit;
}

/* Called after hrt_forward_begin has persisted rows about to be overwritten.
 * K already has the image-grid or shifted text rotation. Split only if the
 * physical ring end bisects a batch. Views refer to the unquantized inputs,
 * never to cache memory (the cold slots follow the ring). */
static bool hr_vision_store(p36_vulkan_full_attn_cache *cache,
                            const p36_gpu_tensor *k, const p36_gpu_tensor *v,
                            uint32_t pos, uint32_t n, uint32_t ring) {
    if (!ring || ring > cache->cap || !n || n > ring) return false;
    const uint32_t kw = P36_N_HEAD_KV * P36_N_HEAD_DIM;
    const uint32_t vw = P36_N_HEAD_KV * P36_N_VALUE_DIM;
    const uint32_t start = pos % ring;
    const uint32_t first = n < ring - start ? n : ring - start;
    if (!p36_gpu_attn_kv_store_tensor(cache->k, cache->v, k, v, start, first, ring,
                                     kw, vw, cache->type_k, cache->type_v,
                                     cache->k_row_bytes, cache->v_row_bytes)) return false;
    if (first == n) return true;
    const uint64_t kb = kw * sizeof(float), vb = vw * sizeof(float);
    p36_gpu_tensor *kt = p36_gpu_tensor_view(k, first * kb, (n - first) * kb);
    p36_gpu_tensor *vt = p36_gpu_tensor_view(v, first * vb, (n - first) * vb);
    bool ok = kt && vt &&
              p36_gpu_attn_kv_store_tensor(cache->k, cache->v, kt, vt, 0, n - first, ring,
                                           kw, vw, cache->type_k, cache->type_v,
                                           cache->k_row_bytes, cache->v_row_bytes);
    p36_gpu_tensor_free(kt);
    p36_gpu_tensor_free(vt);
    return ok;
}

static bool p36_forward_full_attn_vulkan_model(p36_vulkan_runtime *rt,
                                               const p36_model *m,
                                               const p36_layer_weights *l,
                                               p36_vulkan_full_attn_cache *cache,
                                               bool quality,
                                               uint32_t il,
                                               uint32_t pos0,
                                               uint32_t rope_pos0,
                                               const uint32_t *positions,
                                               uint32_t n_tok,
                                               const p36_gpu_tensor *inp,
                                               p36_gpu_tensor *out) {
    if (!rt || !m || !l || !cache || !inp || !out) return false;
    const p36_gpu_tensor *qkv_in = inp;
    const p36_gpu_tensor *qkv_q8 = rt->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_q) ||
        p36_hadamard_rotate_enabled(l->attn_k) ||
        p36_hadamard_rotate_enabled(l->attn_v)) {
        if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) return false;
        qkv_q8 = rt->had_q8;
    } else if ((!p36_tensor_is_bcq(l->attn_q) && l->attn_q->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_k) && l->attn_k->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_v) && l->attn_v->type != P36_TENSOR_Q8_0)) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
    }
    rt->inp_q8_valid = false;
    /* rt->attn_kv_only (MTP KV fill): write this layer's K/V cache and QSA pooled index keys,
     * skip Q, attention and the output projection.  Nothing reads the slice's layer output. */
    const bool kv_only = rt->attn_kv_only;
    if (!kv_only &&
        !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, qkv_in, qkv_q8, rt->attn_qg,
                                                  P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_q_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_q failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, qkv_in, qkv_q8, rt->attn_k,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_k_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_k failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, qkv_in, qkv_q8, rt->attn_v,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_v_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_v failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!kv_only &&
        !p36_vulkan_prepare_attn_heads(rt->attn_q, rt->attn_qg, m, l->attn_q_norm,
                                       P36_N_HEAD_DIM * 2u, P36_N_HEAD,
                                       rope_pos0, n_tok, positions, quality)) return false;
    /* HR_KVTIER (core_12): ring + cold slots instead of one KV row per position */
    bool hr_tier = hrt_on() && !rt->clover_preview &&
                   ((il < P36_N_LAYER && cache == &rt->full[il]) ||
                    (il == P36_N_LAYER && cache == &rt->mtp_full && !getenv("HR_KVTIER_NO_MTP")));
    uint32_t hr_li = 0;
    const bool shifted = positions || rope_pos0 != pos0;
    const bool vision_tier = hr_tier && shifted && hr_vision_tier();
    if (vision_tier && (pos0 > 65536u || n_tok > 65536u - pos0)) return false;
    if (hr_tier && shifted && !vision_tier) {
        if (pos0 > 4u * hrt.R || n_tok > 4u * hrt.R - pos0 ||
            pos0 > cache->cap || n_tok > cache->cap - pos0) return false;
        hr_tier = false;
    }
    if (hr_tier) {
        if (quality ||
            cache->type_k != P36_KV_CACHE_Q8_0 || cache->type_v != P36_KV_CACHE_Q4_0) {
            fprintf(stderr, "HR_KVTIER: unsupported forward (needs the plain q8/q4 text path)\n");
            return false;
        }
        if (!hrt.n_layers && !hrt_init(rt, rt->hr_prefill_pair ? 512u : rt->prefill_cap)) return false;
        hr_tier = hrt.state == 2 && hrt.n_layers != 0;
    }
    if (hr_tier) {
        while (hr_li < hrt.n_layers && hrt.il_of[hr_li] != il) hr_li++;
        if (hr_li >= hrt.n_layers || (pos0 + n_tok > 4u * hrt.R && cache->cap < hrt_rows())) return false;
        if (hr_li == 0 && !hrt_forward_begin(rt, pos0, n_tok)) return false;
        /* below the ring size the cache is the production cache (row == position), grown on demand */
        p36_hr_tier_ring_rows = cache->cap >= 4u * hrt.R ? 4u * hrt.R : 0u;
    }
    {
        const char *env = getenv("P36_VK_NORM_ROPE_KV");
        bool fused_kv = !positions && rope_pos0 == pos0 && !quality &&
                        (!env || !env[0] || env[0] != '0') &&
                        cache->type_k == 0u && cache->type_v == 0u &&
                        cache->k_row_bytes == P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(uint16_t) &&
                        cache->v_row_bytes == P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(uint16_t);
        if (fused_kv) {
            if (!p36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    cache->k, cache->v, rt->attn_k, rt->attn_v,
                    m->map, m->size, l->attn_k_norm->abs_offset,
                    P36_N_HEAD_DIM, P36_N_HEAD_KV,
                    pos0, n_tok, cache->cap, P36_RMS_EPS)) {
                return false;
            }
        } else if (!positions && rope_pos0 == pos0 && !quality &&
                   (!env || !env[0] || env[0] != '0') &&
                   cache->type_k == P36_KV_CACHE_Q8_0 &&
                   cache->type_v == P36_KV_CACHE_Q4_0 &&
                   (P36_N_HEAD_DIM % 32u) == 0u &&
                   (P36_N_VALUE_DIM % 32u) == 0u &&
                   p36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor(
                       cache->k, cache->v, rt->attn_k, rt->attn_v,
                       m->map, m->size, l->attn_k_norm->abs_offset,
                       P36_N_HEAD_DIM, P36_N_HEAD_KV,
                       pos0, n_tok, cache->cap, P36_RMS_EPS,
                       cache->k_row_bytes, cache->v_row_bytes)) {
            /* Fused quantized KV store succeeded */
        } else {
            p36_hr_tier_ring_rows = 0;
            if (hr_tier && !vision_tier) return false;
            if (!p36_vulkan_prepare_attn_heads(rt->attn_k, rt->attn_k, m, l->attn_k_norm,
                                               P36_N_HEAD_DIM, P36_N_HEAD_KV,
                                               rope_pos0, n_tok, positions,
                                               quality)) return false;
            if (vision_tier) {
                if (!hr_tier || !hr_vision_store(cache, rt->attn_k, rt->attn_v,
                                                 pos0, n_tok, 4u * hrt.R)) return false;
            } else if (!p36_gpu_attn_kv_store_tensor(cache->k, cache->v,
                                              rt->attn_k, rt->attn_v,
                                              pos0, n_tok, cache->cap,
                                              P36_N_HEAD_KV * P36_N_HEAD_DIM,
                                              P36_N_HEAD_KV * P36_N_VALUE_DIM,
                                              cache->type_k,
                                              cache->type_v,
                                              cache->k_row_bytes,
                                              cache->v_row_bytes)) return false;
        }
    }
    p36_hr_tier_ring_rows = 0;
    if (rt->clover_preview) p36_gpu_set_attn_bidirectional(true);
    bool qsa_active = (g_p36_shape.variant == P36_VARIANT_QWEN4EXP &&
                       rt->qsa_max_blocks > 0u &&
                       rt->qsa_kpool_q8[il] != NULL &&
                       g_p36_qwen4.layer[il].idx_q_proj != NULL &&
                       g_p36_qwen4.layer[il].idx_q_norm != NULL &&
                       g_p36_qwen4.layer[il].idx_k_norm != NULL &&
                       (!shifted || vision_tier) && !quality && !rt->clover_preview);
    if (vision_tier && !qsa_active) return false;
    bool attn_ok = true;
    if (qsa_active) {
        const p36_qwen4_layer *ql = &g_p36_qwen4.layer[il];
        /* Populate index keys at logical sequence offsets from the first
         * image row. Keep dense image attention until the first eviction.
         * M-RoPE belongs to attention Q/K, never to the physical ring offset. */
        const bool qsa_need_sparse = pos0 + n_tok > 2048u &&
                                     (!vision_tier || hrt.ring_lo > 0u);
        const p36_gpu_tensor *q_in = rt->qsa_qk;
        const p36_gpu_tensor *k_in = rt->qsa_qk;
        uint32_t q_stride = 640u, k_stride = 640u, k_off = 512u;
        if (ql->idx_k_proj != NULL) {
            /* Split GGUF indexer weights: idx_q_proj [512, 2048], idx_k_proj [128, 2048] */
            q_stride = 512u; k_stride = 128u; k_off = 0u;
            k_in = rt->qsa_k;
            attn_ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_k_proj, qkv_in, rt->qsa_k,
                                                   P36_N_EMBD, 128u, n_tok, 1.0f);
            if (attn_ok && qsa_need_sparse) {
                attn_ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_q_proj, qkv_in, rt->qsa_qk,
                                                       P36_N_EMBD, 512u, n_tok, 1.0f);
            }
        } else {
            /* Fused BCQ indexer weight: index_qk_proj [640, 2048] = [Q(512) | K(128)] */
            attn_ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_q_proj, qkv_in, rt->qsa_qk,
                                                   P36_N_EMBD, 640u, n_tok, 1.0f);
        }
        if (attn_ok && il < P36_N_LAYER && !rt->clover_preview &&
            n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT && rt->qsa_spec_qk_rows[il]) {
            const p36_gpu_tensor *src_k = (ql->idx_k_proj != NULL) ? rt->qsa_k : rt->qsa_qk;
            const uint32_t k_w = (ql->idx_k_proj != NULL) ? 128u : 640u;
            attn_ok = p36_gpu_copy_f32_tensor(rt->qsa_spec_qk_rows[il], src_k, n_tok * k_w) != 0;
            rt->qsa_spec_pos0 = pos0;
        }
        if (attn_ok) {
            attn_ok = p36_gpu_qsa_pool_qrope_tensor(
                          rt->qsa_q, rt->qsa_kraw_tail[il], rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                          q_in, k_in, m->map, m->size,
                          ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                          pos0, n_tok, q_stride, k_stride, k_off,
                          (qsa_need_sparse && !kv_only) ? 1u : 0u, P36_RMS_EPS) != 0;
        }
        if (kv_only) {
            /* pooled index keys and kraw_tail are updated: done */
        } else if (attn_ok && qsa_need_sparse) {
            bool hr_synced = false;
            /* while nothing has left the ring (slot == block for every block) the production selection is exact:
             * the tier costs nothing until the context outgrows the ring, then it takes over without a new prefill */
            const bool hr_sel = hr_tier && hrt_lo(hr_li) > 0u;
            if (hr_sel) {
                if (rt->hr_prefill_pair && n_tok > 512u) return false;
                hrt_layer_bind(hr_li, pos0, n_tok);
                if ((n_tok > P36_MTP_MAX_DRAFT && hrt.sync_pf) || hrt.det) {
                    /* prefill chunk (or test switch): per score batch wish list -> fetch -> selection, scores once */
                    hrt.cb_rt = rt; hrt.cb_li = hr_li;
                    p36_hr_tier_batch_cb = hrt_batch_cb;
                    hr_synced = true;
                }
            } else if (il < P36_N_LAYER && !hr_tier) {
                /* HR_QSA_CORE=K[,TAU]: core selection alone (all KV resident) */
                static int hr_core_init = 0; static unsigned hr_core_k = 0; static float hr_core_tau = 0.0f;
                if (!hr_core_init) {
                    const char *ce = getenv("HR_QSA_CORE");
                    hr_core_init = 1;
                    if (ce && sscanf(ce, "%u,%f", &hr_core_k, &hr_core_tau) < 1) hr_core_k = 0;
                    if (hr_core_k > 512u) hr_core_k = 0;
                }
                p36_hr_core_k = hr_core_k; p36_hr_core_tau = hr_core_tau;
            }
            if (attn_ok) {
            attn_ok = p36_gpu_qsa_select_and_attn_tensor(
                              rt->attn_out, rt->qsa_scores, rt->qsa_sel_blk,
                              rt->qsa_q, rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                              rt->attn_q, rt->attn_qg, cache->k, cache->v,
                              pos0, n_tok, rt->qsa_max_blocks,
                              P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                              cache->type_k, cache->type_v,
                              cache->k_row_bytes, cache->v_row_bytes,
                              rt->qsa_split_verify ? 1u : 0u) != 0;
            }
            if (hr_sel) {
                if (!hr_synced) hrt.L[hr_li].want_rows = n_tok;
                hrt_layer_unbind();
                if (hrt.failed) attn_ok = false;
            } else {
                p36_hr_core_k = 0; p36_hr_core_tau = 0.0f;
            }
        } else if (attn_ok) {
            attn_ok = p36_gpu_attn_decode_tensor(rt->attn_out, rt->attn_q, rt->attn_qg,
                                                 cache->k, cache->v, rt->scores,
                                                 m->map, m->size,
                                                 l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                                                 l->attn_sinks != NULL,
                                                 pos0, n_tok,
                                                 P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                                                 cache->type_k, cache->type_v,
                                                 cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
    } else if (!kv_only) {
        attn_ok = p36_gpu_attn_decode_tensor(rt->attn_out,
                                             rt->attn_q,
                                             rt->attn_qg,
                                             cache->k,
                                             cache->v,
                                             rt->scores,
                                             m->map,
                                             m->size,
                                             l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                                             l->attn_sinks != NULL,
                                             pos0,
                                             n_tok,
                                             P36_N_HEAD,
                                             P36_N_HEAD_KV,
                                             P36_N_HEAD_DIM,
                                             cache->type_k,
                                             cache->type_v,
                                             cache->k_row_bytes,
                                             cache->v_row_bytes) != 0;
    }
    if (rt->clover_preview) p36_gpu_set_attn_bidirectional(false);
    if (!attn_ok) {
        return false;
    }
    if (kv_only) return true;
    if (p36_hadamard_rotate_enabled(l->attn_output)) {
        if (!p36_hadamard_prepare(rt, rt->attn_out, P36_N_SSM_INNER, n_tok) ||
            !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_output, rt->attn_out, rt->had_q8, out,
                                                      P36_N_SSM_INNER, P36_N_EMBD, n_tok,
                                                      p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f))) {
            fprintf(stderr, "p36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos0);
            return false;
        }
    } else if (!p36_gpu_tensor_matmul_scaled(m, l->attn_output, rt->attn_out, out,
                                             P36_N_SSM_INNER, P36_N_EMBD, n_tok,
                                             p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    return true;
}

static bool p36_forward_full_attn_vulkan(p36_session *s,
                                         const p36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t pos0,
                                         const uint32_t *positions,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    if (!s) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    return p36_forward_full_attn_vulkan_model(rt,
                                              &e->model,
                                              l,
                                              &rt->full[il],
                                              e->quality,
                                              il,
                                              pos0,
                                              (uint32_t)((int32_t)pos0 + s->rope_delta),
                                              positions,
                                              n_tok,
                                              inp,
                                              out);
}

/* K-quant alpha/beta on a MoE file can read the live q8_K input: the
 * float route would quantize the same row into identical bytes first. */
static bool p36_recur_q8_reuse(const p36_tensor *t, bool live) {
    return live && !P36_MODEL_DENSE && !p36_hadamard_rotate_enabled(t) &&
           (t->type == P36_TENSOR_Q2_K || t->type == P36_TENSOR_Q3_K ||
            t->type == P36_TENSOR_Q4_K || t->type == P36_TENSOR_Q5_K ||
            t->type == P36_TENSOR_Q6_K);
}

static bool p36_forward_recurrent_vulkan(p36_session *s,
                                         const p36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    p36_vulkan_recurrent_cache *cache;
    if (!s || !l || !inp || !out) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    cache = &rt->recurrent[il];
    const char *q8_pair_env = getenv("P36_VK_Q8_PAIR");
    bool q8_pair = !getenv("P36_VK_STRICT_PARITY") &&
                   (!q8_pair_env || q8_pair_env[0] != '0');
    const bool recur_need_q8 = (!p36_tensor_is_bcq(l->attn_qkv) && l->attn_qkv->type != P36_TENSOR_Q8_0) ||
                               (!p36_tensor_is_bcq(l->attn_gate) && l->attn_gate->type != P36_TENSOR_Q8_0);
    if (recur_need_q8 &&
        !rt->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
        return false;
    }
    rt->inp_q8_valid = false;
    /* rt->inp_q8 now holds q8_K(inp) and nothing below writes it before
     * the alpha/beta projections, so K-quant ones can read it directly
     * instead of quantizing inp again (MoE files route them float-side). */
    const bool inp_q8_live = recur_need_q8;
    const p36_gpu_tensor *qkv_in = inp;
    const p36_gpu_tensor *qkv_q8 = rt->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_qkv) ||
        p36_hadamard_rotate_enabled(l->attn_gate)) {
        if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) return false;
        qkv_q8 = rt->had_q8;
    }
    bool pair_projected = q8_pair && n_tok == 1u &&
                          l->attn_qkv->type == P36_TENSOR_Q8_0 &&
                          l->attn_gate->type == P36_TENSOR_Q8_0 &&
                          p36_gpu_matmul_q8_0_pair_scaled_tensor(
                              rt->recur_qkv, rt->recur_z,
                              e->model.map, e->model.size,
                              l->attn_qkv->abs_offset, l->attn_gate->abs_offset,
                              P36_N_EMBD, P36_N_SSM_CONV_DIM, P36_N_SSM_INNER, inp,
                              p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f),
                              p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
    if (!pair_projected) {
        bool serial_qkv = n_tok > 1u && n_tok <= 4u &&
                          getenv("P36_VK_SERIAL_QKV") != NULL;
        if (serial_qkv) {
            /* Diagnostic parity probe: project one row at a time into that
             * row's slot, so the batch dump compares equal-width rows. */
            for (uint32_t t = 0; t < n_tok; t++) {
                p36_gpu_tensor *in = p36_gpu_tensor_view(
                    qkv_in, (uint64_t)t * P36_N_EMBD * sizeof(float),
                    P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *q = p36_gpu_tensor_view(
                    rt->recur_qkv, (uint64_t)t * P36_N_SSM_CONV_DIM * sizeof(float),
                    P36_N_SSM_CONV_DIM * sizeof(float));
                p36_gpu_tensor *z = p36_gpu_tensor_view(
                    rt->recur_z, (uint64_t)t * P36_N_SSM_INNER * sizeof(float),
                    P36_N_SSM_INNER * sizeof(float));
                bool ok = in && q && z &&
                    p36_gpu_tensor_matmul_q8_or_float_scaled(
                        &e->model, l->attn_qkv, in, qkv_q8, q,
                        P36_N_EMBD, P36_N_SSM_CONV_DIM, 1,
                        p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f)) &&
                    p36_gpu_tensor_matmul_q8_or_float_scaled(
                        &e->model, l->attn_gate, in, qkv_q8, z,
                        P36_N_EMBD, P36_N_SSM_INNER, 1,
                        p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
                p36_gpu_tensor_free(in);
                p36_gpu_tensor_free(q);
                p36_gpu_tensor_free(z);
                if (!ok) {
                    fprintf(stderr, "p36: recurrent serial qkv failed at layer=%u row=%u\n",
                            il, t);
                    return false;
                }
            }
        } else {
            if (!p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_qkv, qkv_in, qkv_q8, rt->recur_qkv,
                                                          P36_N_EMBD, P36_N_SSM_CONV_DIM, n_tok,
                                                          p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f))) {
                fprintf(stderr, "p36: recurrent attn_qkv failed at layer=%u\n", il);
                return false;
            }
            /* The z gate dispatch records before the host conv step so the flush
             * the conv's qkv read triggers completes both projections. */
            if (!p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_gate, qkv_in, qkv_q8, rt->recur_z,
                                                          P36_N_EMBD, P36_N_SSM_INNER, n_tok,
                                                          p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f))) {
                fprintf(stderr, "p36: recurrent attn_gate failed at layer=%u\n", il);
                return false;
            }
        }
    }
    if (il == 0u && getenv("P36_VK_DUMP_QKV")) {
        static uint32_t qkv_call;
        char tag[48];
        p36_gpu_synchronize();
        snprintf(tag, sizeof(tag), "qkv_pre_%u", qkv_call++);
        p36_vk_layer0_dump(tag, rt->recur_qkv,
            (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
    }
    bool front=false;
    if (!rt->clover_preview && !e->quality && !e->ssd_streaming && n_tok==1u && rt->recur_conv_fused &&
        P36_N_SSM_STATE==128u && P36_N_SSM_CONV==4u &&
        l->ssm_alpha->type==P36_TENSOR_Q8_0 && l->ssm_beta->type==P36_TENSOR_Q8_0) {
        const uint64_t offsets[5]={l->ssm_conv1d->abs_offset,l->ssm_alpha->abs_offset,
            l->ssm_beta->abs_offset,l->ssm_dt->abs_offset,l->ssm_a->abs_offset};
        front=p36_gpu_gdn_front_tensor(cache->conv,rt->recur_qkv,inp,
            rt->recur_q,rt->recur_k,rt->recur_v,rt->recur_gb,
            e->model.map,e->model.size,offsets,P36_N_EMBD,P36_N_SSM_GROUP,P36_N_SSM_DT_RANK,
            p36_tensor_scalar_or(&e->model,l->ssm_alpha_scale,1.0f),
            p36_tensor_scalar_or(&e->model,l->ssm_beta_scale,1.0f),P36_RMS_EPS)!=0;
    }
    if (front) goto recurrent_update;
    /* alpha/beta read only inp (clean since the qkv barrier): issue them
     * before the conv step so they share qkv/gate's barrier epoch instead
     * of each draining the queue behind conv. */
    pair_projected = q8_pair && n_tok == 1u &&
                     l->ssm_beta->type == P36_TENSOR_Q8_0 &&
                     l->ssm_alpha->type == P36_TENSOR_Q8_0 &&
                     p36_gpu_matmul_q8_0_pair_scaled_tensor(
                         rt->recur_beta, rt->recur_alpha,
                         e->model.map, e->model.size,
                         l->ssm_beta->abs_offset, l->ssm_alpha->abs_offset,
                         P36_N_EMBD, P36_N_SSM_DT_RANK, P36_N_SSM_DT_RANK, inp,
                         p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f),
                         p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    /* Both IQ2_S (this file's shape): one shared Q8_K quantize instead of
     * the two the individual calls below would each do internally, plus
     * one dispatch instead of two -- ssm_alpha/beta are tiny (2048x32) so
     * dispatch/quantize overhead dominates their cost, not DRAM bandwidth
     * (see karpathy/evidence/raw/iq2m-reprofile-2026-09-21.md). */
    if (!pair_projected && n_tok == 1u &&
        l->ssm_beta->type == P36_TENSOR_IQ2_S &&
        l->ssm_alpha->type == P36_TENSOR_IQ2_S) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        pair_projected = p36_gpu_matmul_iq2s_pair_scaled_tensor(
            rt->recur_beta, rt->recur_alpha,
            e->model.map, e->model.size,
            l->ssm_beta->abs_offset, l->ssm_alpha->abs_offset,
            P36_N_EMBD, P36_N_SSM_DT_RANK, P36_N_SSM_DT_RANK, rt->inp_q8,
            p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f),
            p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    }
    if (!pair_projected) {
        if (!(p36_recur_q8_reuse(l->ssm_beta, inp_q8_live) ?
                  p36_gpu_tensor_matmul_q8_or_float_scaled :
                  p36_gpu_tensor_matmul_dense_q8_scaled)(
                &e->model, l->ssm_beta, inp, rt->inp_q8, rt->recur_beta,
                P36_N_EMBD, P36_N_SSM_DT_RANK, n_tok,
                p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f))) {
            fprintf(stderr, "p36: recurrent ssm_beta failed at layer=%u\n", il);
            return false;
        }
        if (!(p36_recur_q8_reuse(l->ssm_alpha, inp_q8_live) ?
                  p36_gpu_tensor_matmul_q8_or_float_scaled :
                  p36_gpu_tensor_matmul_dense_q8_scaled)(
                &e->model, l->ssm_alpha, inp, rt->inp_q8, rt->recur_alpha,
                P36_N_EMBD, P36_N_SSM_DT_RANK, n_tok,
                p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
            fprintf(stderr, "p36: recurrent ssm_alpha failed at layer=%u\n", il);
            return false;
        }
    }
    {
        if (rt->clover_preview && l->ssm_conv1d_right) {
            if (!p36_gpu_clover_conv_silu_tensor(
                    cache->conv, rt->recur_qkv, rt->recur_conv,
                    e->model.map, e->model.size,
                    l->ssm_conv1d->abs_offset, l->ssm_conv1d_right->abs_offset,
                    P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, n_tok)) {
                return false;
            }
        } else if (!rt->recur_conv_fused) {
            if (!p36_gpu_recurrent_conv_step_tensor(cache->conv, rt->recur_qkv,
                                                    rt->recur_window, n_tok)) return false;
            if (!p36_gpu_ssm_conv_silu_tensor(rt->recur_conv,
                                              rt->recur_window,
                                              e->model.map,
                                              e->model.size,
                                              l->ssm_conv1d->abs_offset,
                                              P36_N_SSM_CONV_DIM,
                                              P36_N_SSM_CONV,
                                              n_tok)) return false;
        } else if (!p36_gpu_recurrent_conv_silu_tensor(
                       cache->conv, rt->recur_qkv, rt->recur_conv,
                       e->model.map, e->model.size, l->ssm_conv1d->abs_offset,
                       P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, n_tok)) {
            return false;
        }
    }
    /* The gates read only alpha/beta, already behind the conv barrier, so
     * they ride that epoch instead of draining again after qkv_l2. */
    if (!p36_gpu_delta_net_gates_tensor(
            rt->recur_gb, rt->recur_alpha, rt->recur_beta,
            e->model.map, e->model.size, l->ssm_dt->abs_offset,
            l->ssm_a->abs_offset, P36_N_SSM_DT_RANK, n_tok)) {
        return false;
    }
    if (!rt->clover_preview && n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT &&
        rt->spec_recur_qkv[il] && rt->spec_recur_gb[il]) {
        if (!p36_gpu_copy_f32_tensor(rt->spec_recur_qkv[il], rt->recur_qkv,
                                     n_tok * P36_N_SSM_CONV_DIM) ||
            !p36_gpu_copy_f32_tensor(rt->spec_recur_gb[il], rt->recur_gb,
                                     n_tok * P36_N_SSM_DT_RANK * 2u)) {
            return false;
        }
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_conv, n_tok * P36_N_SSM_CONV_DIM)) {
        fprintf(stderr, "p36: recurrent conv non-finite at layer=%u\n", il);
        return false;
    }
    {
        const char *env = getenv("P36_VK_DELTA_QKV");
        bool fused = !e->quality && !e->ssd_streaming &&
                     (!env || !env[0] || env[0] != '0') &&
                     p36_gpu_delta_qkv_l2_norm_tensor(
                         rt->recur_q, rt->recur_k, rt->recur_v,
                         rt->recur_conv, P36_N_SSM_DT_RANK,
                         P36_N_SSM_GROUP, P36_N_SSM_STATE,
                         P36_N_SSM_CONV_DIM, n_tok, P36_RMS_EPS);
        if (!fused) {
            if (!p36_gpu_delta_qk_l2_norm_tensor(rt->recur_q,
                                                 rt->recur_k,
                                                 rt->recur_conv,
                                                 P36_N_SSM_DT_RANK,
                                                 P36_N_SSM_GROUP,
                                                 P36_N_SSM_STATE,
                                                 P36_N_SSM_CONV_DIM,
                                                 n_tok,
                                                 P36_RMS_EPS)) {
                return false;
            }
            if (!p36_gpu_extract_recurrent_v_tensor(rt->recur_v, rt->recur_conv, n_tok)) return false;
        }
    }
recurrent_update:
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_gb, n_tok * P36_N_SSM_DT_RANK * 2u)) {
        fprintf(stderr, "p36: recurrent gate non-finite at layer=%u\n", il);
        return false;
    }
    if (rt->clover_preview && l->ssm_bd_logit_scale &&
        l->ssm_bd_history_bias && l->ssm_bd_history_weight) {
        float log_ratio = logf((float)n_tok / (float)(rt->clover_block_size ? rt->clover_block_size : 32u));
        if (!p36_gpu_clover_bd_gdn_tensor(
                cache->state, rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_gb,
                rt->recur_proj, e->model.map, e->model.size,
                l->ssm_bd_logit_scale->abs_offset,
                l->ssm_bd_history_bias->abs_offset,
                l->ssm_bd_history_weight->abs_offset,
                P36_N_SSM_DT_RANK, P36_N_SSM_STATE,
                n_tok, log_ratio)) {
            return false;
        }

    } else if (rt->qsa_split_verify && rt->rod04_split_snapshot) {
        if (!p36_gpu_rod04_delta(cache->state, rt->spec_recurrent[il].state,
                                 rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_gb,
                                 rt->recur_proj, P36_N_SSM_DT_RANK, n_tok)) return false;
    } else if (!p36_gpu_delta_net_decode_tensor(cache->state,
                                                rt->recur_q,
                                                rt->recur_k,
                                                rt->recur_v,
                                                rt->recur_gb,
                                                rt->recur_proj,
                                                P36_N_SSM_DT_RANK,
                                                P36_N_SSM_STATE,
                                                n_tok, rt->hr_prefill_pair && n_tok == 1024u)) {
        return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_proj, n_tok * P36_N_SSM_INNER)) {
        fprintf(stderr, "p36: recurrent delta decode non-finite at layer=%u\n", il);
        return false;
    }
    bool norm_gate_q8 = false;
    if (!p36_tensor_is_bcq(l->ssm_out)) {
        norm_gate_q8 = !e->quality &&
            p36_gpu_recurrent_norm_gate_q8_k_tensor(
                rt->recur_proj, rt->inp_q8, rt->recur_z,
                e->model.map, e->model.size, l->ssm_norm->abs_offset,
                n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS);
    }
    bool norm_gate_fused = norm_gate_q8 || (!e->quality &&
        p36_gpu_recurrent_norm_gate_tensor(
            rt->recur_proj, rt->recur_z, e->model.map, e->model.size,
            l->ssm_norm->abs_offset, P36_N_SSM_STATE,
            n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS));
    /* qwen4exp gates the GDN output with sigmoid(z), qwen35 with silu(z);
     * the fused kernels follow p36_gpu_set_recurrent_gate_sigmoid. */
    if (!norm_gate_fused &&
        (!p36_gpu_rms_norm_weight_rows_tensor(
             rt->recur_proj, rt->recur_proj,
             e->model.map, e->model.size, l->ssm_norm->abs_offset,
             P36_N_SSM_STATE, n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS) ||
         !(e->variant == P36_VARIANT_QWEN4EXP ?
           p36_gpu_qwen4_sigmoid_mul_tensor(rt->recur_proj, rt->recur_proj, rt->recur_z,
                                            n_tok * P36_N_SSM_INNER) :
           p36_gpu_swiglu_tensor(
             rt->recur_proj, rt->recur_z, rt->recur_proj,
             n_tok * P36_N_SSM_INNER, 0.0f, 1.0f)))) {
        return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_proj, n_tok * P36_N_SSM_INNER)) {
        fprintf(stderr, "p36: recurrent gated proj non-finite at layer=%u\n", il);
        return false;
    }
    float out_scale = p36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f);
    if (p36_hadamard_rotate_enabled(l->ssm_out) &&
        !p36_hadamard_prepare_grouped(rt, rt->recur_proj, P36_N_SSM_INNER, n_tok)) {
        return false;
    }
    bool out_ok = p36_hadamard_rotate_enabled(l->ssm_out) ?
        p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, rt->recur_proj, rt->had_q8, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale) :
        norm_gate_q8 ?
        p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, rt->recur_proj, rt->inp_q8, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale) :
        p36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, rt->recur_proj, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale);
    if (!out_ok) {
        fprintf(stderr, "p36: recurrent ssm_out failed at layer=%u\n", il);
        return false;
    }
    return true;
}

/* Forward n_tok prompt tokens at positions pos0..pos0+n_tok-1 through the
 * Vulkan runtime, optionally leaving the last token's logits in s->logits.
 * Each token runs the exact arithmetic of the single-token path; batching
 * only widens the matmul dispatches and lets the host parity ops process
 * the whole chunk per GPU round-trip, which is where prefill time went. */
/* ---- qwen4exp (Qwen4-35B-A3B) -------------------------------------------
 * The residual is 4 streams (rt->q4_x).  Each block reads a gated mean of the
 * normalised streams (the "mix", which replaces attn_norm/post_attention_norm)
 * and its output is added back to every stream with a learned per-stream
 * weight (the "combine").  The GDN, attention and MoE blocks are the qwen35moe
 * ones, reading rt->norm and writing a pure block output.  Math reference:
 * llama-inkling2 src/models/qwen4exp.cpp (build_hc_mix / build_hc_combine /
 * build_ple); kernels in src/vulkan/vk_15_qwen4.inc. */

/* mix: out_dst = block input; rt->q4_inj = per-stream combine weights
 * (down_inject's last 4 rows), absent for the output head mixer. */
static bool p36_qwen4_mix_vulkan_into(p36_engine *e, p36_vulkan_runtime *rt,
                                      const p36_gpu_tensor *x_in, p36_gpu_tensor *out_dst,
                                      const p36_tensor *norm_w, const p36_tensor *down,
                                      const p36_tensor *up, uint32_t n_tok) {
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    const uint32_t ld = (uint32_t)down->dim[1];   /* 260 with inject, 256 head */
    rt->inp_q8_valid = false;
    if (e->model.is_bcq && (n_tok <= 4u || (n_tok <= 8u && rt->qsa_split_verify && rt->rod04_split_snapshot && rt->rod04_wide_tile)) && ld == 260u &&
        down->type == P36_TENSOR_BCQ_Q8R && up->type == P36_TENSOR_BCQ_Q8R) {
        return p36_gpu_qwen4_hc_norm_tensor(rt->q4_xn, x_in, e->model.map, e->model.size,
                                            norm_w->abs_offset, n_tok, P36_RMS_EPS) &&
               p36_gpu_bcq_hc_down_lo_tensor(rt->q4_lo, rt->q4_inj, rt->q4_xn, down->bcq_id, n_tok) != 0 &&
               p36_gpu_bcq_hc_up_mean_tensor(out_dst, rt->q4_lo, rt->q4_xn, up->bcq_id, n_tok) != 0;
    }
    return p36_gpu_qwen4_hc_norm_tensor(rt->q4_xn, x_in, e->model.map, e->model.size,
                                        norm_w->abs_offset, n_tok, P36_RMS_EPS) &&
           p36_gpu_tensor_matmul_scaled(&e->model, down, rt->q4_xn, rt->q4_li,
                                        hc_dim, ld, n_tok, 1.0f) &&
           p36_gpu_qwen4_hc_lo_tensor(rt->q4_lo, ld > P36_Q4_HC_LOW_RANK ? rt->q4_inj : NULL,
                                      rt->q4_li, ld, n_tok) &&
           p36_gpu_tensor_matmul_scaled(&e->model, up, rt->q4_lo, rt->q4_gate,
                                        P36_Q4_HC_LOW_RANK, hc_dim, n_tok, 1.0f) &&
           p36_gpu_qwen4_hc_mean_tensor(out_dst, rt->q4_xn, rt->q4_gate, n_tok);
}

static bool p36_qwen4_mix_vulkan(p36_engine *e, p36_vulkan_runtime *rt,
                                 const p36_tensor *norm_w, const p36_tensor *down,
                                 const p36_tensor *up, uint32_t n_tok) {
    return p36_qwen4_mix_vulkan_into(e, rt, rt->q4_x, rt->norm, norm_w, down, up, n_tok);
}

/* PLE n-gram rows for token t (0..n_tok-1 of this chunk at pos0): the
 * 2- and 3-gram ending at t, hashed into 8 heads each.  A predecessor that
 * is missing or EOS, and everything older, reads as EOS; t's own EOS does
 * not cut its context (llm_graph_input_qwen4exp_ple::set_input). */
static void p36_qwen4_ple_rows(const p36_session *s, const int *tokens, uint32_t t,
                               uint32_t pos0, uint64_t rows[P36_Q4_PLE_HEADS]) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    uint64_t ctx[P36_Q4_PLE_NGRAM];
    bool cut = false;
    ctx[0] = (uint64_t)(uint32_t)tokens[t];
    for (uint32_t k = 1; k < P36_Q4_PLE_NGRAM; k++) {
        int64_t tok = -1;
        if (k <= t) tok = tokens[t - k];
        else if (pos0 + t >= k && pos0 + t - k < (uint32_t)s->checkpoint.len)
            tok = s->checkpoint.v[pos0 + t - k];
        cut = cut || tok < 0 || tok == (int64_t)q->ple_eos_id;
        ctx[k] = cut ? q->ple_eos_id : (uint64_t)tok;
    }
    const uint32_t per_gram = P36_Q4_PLE_HEADS / (P36_Q4_PLE_NGRAM - 1u);
    for (uint32_t n = 2; n <= P36_Q4_PLE_NGRAM; n++) {
        uint64_t mixed = ctx[0] * q->ple_mult[0];          /* u64 wraparound, as the reference */
        for (uint32_t j = 1; j < n; j++) mixed ^= ctx[j] * q->ple_mult[j];
        for (uint32_t g = 0; g < per_gram; g++) {
            uint32_t h = (n - 2u) * per_gram + g;
            rows[h] = mixed % q->ple_vocab[h] + q->ple_offset[h];
        }
    }
}

/* HR_SD_DUMP=<file> (optional HR_SD_DUMP_SWITCH=F, HR_SD_DEPTH=3..7) - self-distillation data for the
 * drafter, written during normal decode cycles (see hr_sd_* in core_19).  While active the margin gate is ignored so
 * every cycle drafts the full chain; verification is unchanged, greedy output stays identical. */
static int hr_sd_on(void) {
    static int init, on;
    static const char *sw;
    if (!init) {
        const char *e = getenv("HR_SD_DUMP");
        init = 1;
        on = e && e[0];
        sw = getenv("HR_SD_DUMP_SWITCH");
        if (sw && !sw[0]) sw = NULL;
    }
    return on && (!sw || access(sw, F_OK) == 0);
}
static FILE *hr_sd_fp;
static uint32_t hr_sd_req, hr_sd_last_pos;
static p36_vulkan_runtime *hr_sd_rt;
static p36_gpu_tensor *hr_sd_chk_x;      /* v2 checkpoint: draft state after fc + embedding add */
static int hr_sd_chk_left = -1;
static int hr_sd_depth(void) {
    static int d = -1;
    if (d < 0) { const char *e = getenv("HR_SD_DEPTH"); d = e ? atoi(e) : 3; if (d < 3) d = 3; if (d > 7) d = 7; }
    return d;
}
/* HR_SD_V2=1: additionally "SDH1" (target residual h per position: prompt rows and committed rows), "SDG1" (draft
 * layer output state per in-window draft) and checkpoints "SDX1"/"SDI1" for the first HR_SD_CHK drafts (default 3000).
 * Each: tag, u32 req, u32 pos, i32 aux (token or depth), f16[8192]. */
static int hr_sd_v2(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("HR_SD_V2"), *c = getenv("HR_SD_CHK");
        v = e && e[0] == '1';
        hr_sd_chk_left = v ? (c ? atoi(c) : 3000) : 0;
    }
    return v;
}
static bool hr_sd_file(void) {
    if (!hr_sd_fp) {
        hr_sd_fp = fopen(getenv("HR_SD_DUMP"), "ab");
        if (hr_sd_fp) setvbuf(hr_sd_fp, NULL, _IOFBF, 1 << 20);
    }
    return hr_sd_fp != NULL;
}
static bool hr_sd_open(uint32_t start_pos) {
    if (!hr_sd_file()) return false;
    if (start_pos != hr_sd_last_pos) hr_sd_req++;   /* not the continuation of the last dumped cycle: new request */
    hr_sd_last_pos = start_pos;
    return true;
}
static void hr_sd_w8192(const char *tag, uint32_t pos, int aux, const p36_gpu_tensor *t) {
    enum { N = 8192 };   /* 4 streams x 2048 */
    static float f[N];
    static uint16_t h[N];
    const int32_t a = aux;
    if (!hr_sd_fp || !t || !p36_gpu_tensor_read(t, 0, f, sizeof(f))) return;
    for (uint32_t i = 0; i < N; i++) h[i] = p36_f32_to_f16(f[i]);
    fwrite(tag, 1, 4, hr_sd_fp); fwrite(&hr_sd_req, 4, 1, hr_sd_fp); fwrite(&pos, 4, 1, hr_sd_fp); fwrite(&a, 4, 1, hr_sd_fp);
    fwrite(h, 2, N, hr_sd_fp);
}
/* n rows of 4-stream residuals (rows[t] belongs to tokens[t] at pos0 + t) */
static void hr_sd_rows(const p36_gpu_tensor *rows, const int *tokens, uint32_t pos0, uint32_t n) {
    enum { N = 8192 };   /* 4 streams x 2048 */
    if (!n || !hr_sd_file()) return;
    float *f = malloc((size_t)n * N * sizeof(float));
    uint16_t *h = malloc((size_t)N * sizeof(uint16_t));
    if (f && h && p36_gpu_tensor_read(rows, 0, f, (uint64_t)n * N * sizeof(float))) {
        for (uint32_t t = 0; t < n; t++) {
            const uint32_t pos = pos0 + t;
            const int32_t tok = tokens[t];
            for (uint32_t i = 0; i < N; i++) h[i] = p36_f32_to_f16(f[(size_t)t * N + i]);
            fwrite("SDH1", 1, 4, hr_sd_fp); fwrite(&hr_sd_req, 4, 1, hr_sd_fp); fwrite(&pos, 4, 1, hr_sd_fp); fwrite(&tok, 4, 1, hr_sd_fp);
            fwrite(h, 2, N, hr_sd_fp);
        }
    }
    free(f); free(h);
}
/* HR_KICK=1 (optional HR_KICK_SWITCH=F) - submit the open batch early at two points where the host
 * still has work to record while the GPU would otherwise idle: after the first dispatches of an MTP draft and
 * before the PLE fetch of a verify window.  Timing only, values unchanged. */
static int hr_kick_on(void) {
    static int init, on;
    static const char *sw;
    if (!init) {
        const char *e = getenv("HR_KICK");
        init = 1;
        on = e && e[0] == '1';
        sw = getenv("HR_KICK_SWITCH");
        if (sw && !sw[0]) sw = NULL;
        if (on) fprintf(stderr, "p36: HR_KICK=1%s\n", sw ? " (switch file)" : "");
    }
    return on && (!sw || access(sw, F_OK) == 0);
}

/* HR_PLE_PREFETCH=N (optional HR_PLE_PREFETCH_SWITCH=F: mode = first digit in file F, off when
 * F is missing) - bring in the PLE pages (and the embedding row) of verify token t as soon as the token is
 * known, i.e. while the draft chain still runs, instead of after the last draft with the GPU idle.
 *   1: madvise(WILLNEED) per row + submit the open batch before the fetch (layer 0 overlaps);  3: same without
 *   that submit;  2/4: like 1/3, but 8 helper threads touch the pages (parallel page faults; the fetch
 * itself also queues its rows first, so a window never faults 64 pages one after another).
 * Values are unchanged in every mode.  HR_PLE_TRACE=F appends the row ids fetched (u64). */
static int hr_ple_prefetch_on(void) {
    static int init, on, cur;
    static const char *sw;
    static double last;
    if (!init) {
        const char *e = getenv("HR_PLE_PREFETCH");
        init = 1;
        on = e && e[0] >= '1' && e[0] <= '9' ? e[0] - '0' : 0;
        sw = getenv("HR_PLE_PREFETCH_SWITCH");
        if (sw && !sw[0]) sw = NULL;
        cur = sw ? 0 : on;
        if (on) fprintf(stderr, "p36: HR_PLE_PREFETCH=%d%s\n", on, sw ? " (switch file)" : "");
    }
    if (!on || !sw) return on;
    const double now = p36_now_sec();
    if (now - last > 0.02) {
        last = now;
        cur = 0;
        FILE *f = fopen(sw, "rb");
        if (f) {
            int c = fgetc(f);
            cur = (c >= '0' && c <= '9') ? c - '0' : on;
            fclose(f);
        }
    }
    return cur;
}

enum { HR_TOUCH_Q = 4096, HR_TOUCH_THREADS = 8 };
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    const volatile uint8_t *q[HR_TOUCH_Q];
    unsigned head, tail;
    int started;
} hr_touch = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, {0}, 0, 0, 0 };
static volatile unsigned hr_touch_sink;

static void *hr_touch_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&hr_touch.mu);
        while (hr_touch.head == hr_touch.tail) pthread_cond_wait(&hr_touch.cv, &hr_touch.mu);
        const volatile uint8_t *p = hr_touch.q[hr_touch.head % HR_TOUCH_Q];
        hr_touch.head++;
        pthread_mutex_unlock(&hr_touch.mu);
        hr_touch_sink += *p;
    }
    return NULL;
}

/* Queue the pages of [a, a+bytes) for a helper touch. */
static void hr_touch_range(uintptr_t a, uint64_t bytes) {
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    pthread_mutex_lock(&hr_touch.mu);
    if (!hr_touch.started) {
        hr_touch.started = 1;
        for (int i = 0; i < HR_TOUCH_THREADS; i++) {
            pthread_t th;
            if (pthread_create(&th, NULL, hr_touch_main, NULL) == 0) pthread_detach(th);
        }
    }
    for (uintptr_t p = a & ~(page - 1u); p < a + bytes; p += page) {
        if (hr_touch.tail - hr_touch.head >= HR_TOUCH_Q) break;
        hr_touch.q[hr_touch.tail % HR_TOUCH_Q] = (const volatile uint8_t *)(p < a ? a : p);
        hr_touch.tail++;
        pthread_cond_signal(&hr_touch.cv);
    }
    pthread_mutex_unlock(&hr_touch.mu);
}

static void hr_ple_prefetch(const p36_session *s, const int *tokens, uint32_t t, uint32_t pos0) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_tensor *tab = q->ple_table;
    const int mode = tab ? hr_ple_prefetch_on() : 0;
    if (!mode) return;
    uint64_t rows[P36_Q4_PLE_HEADS];
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    p36_qwen4_ple_rows(s, tokens, t, pos0, rows);
    for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
        uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset + rows[h] * row_bytes);
        if (mode == 2 || mode == 4) hr_touch_range(a, row_bytes);
        else {
            uintptr_t a0 = a & ~(page - 1u);
            madvise((void *)a0, (a + row_bytes) - a0, MADV_WILLNEED);
        }
    }
    const p36_engine *e = s->engine;
    const p36_tensor *te = e->weights.token_embd;
    if (te && tokens[t] >= 0 && tokens[t] < (int)P36_N_VOCAB) {
        const uint64_t rb = te->bytes / P36_N_VOCAB;
        uintptr_t a = (uintptr_t)(e->model.map + te->abs_offset + (uint64_t)tokens[t] * rb);
        if (mode == 2 || mode == 4) hr_touch_range(a, rb);
        else {
            uintptr_t a0 = a & ~(page - 1u);
            madvise((void *)a0, (a + rb) - a0, MADV_WILLNEED);
        }
    }
}

/* Layer-1 PLE: gather 16 table rows per token on the CPU (the 10.7 GiB table
 * never leaves the page cache), project to key/value on the GPU, then the
 * gate + dilated conv kernel adds into every residual stream. */
typedef struct {
    const uint64_t *rows;
    float *emb;
} p36_qwen4_ple_fetch_ctx;

/* IQ4_NL dequant of the hashed n-gram rows for tokens [t0, t1). */
static void p36_qwen4_ple_fetch_worker(void *vctx, uint64_t t0, uint64_t t1) {
    const p36_qwen4_ple_fetch_ctx *c = vctx;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    for (uint64_t t = t0; t < t1; t++) {
        const uint64_t *rows = c->rows + t * P36_Q4_PLE_HEADS;
        for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
            const uint8_t *raw = q->ple_model.map + tab->abs_offset + rows[h] * row_bytes;
            float *dst = c->emb + t * e_dim + h * P36_Q4_PLE_DIM;
            if (tab->type == P36_TENSOR_BCQ_PLE_Q4) {
                uint16_t s16;
                memcpy(&s16, raw, 2);
                const float sc = p36_f16_to_f32(s16);
                const uint8_t *nb = raw + 4;
                for (uint32_t j = 0; j < P36_Q4_PLE_DIM / 2u; j++) {
                    uint8_t b = nb[j];
                    dst[2u * j]      = ((float)(int)(b & 0x0Fu) - 8.0f) * sc;
                    dst[2u * j + 1u] = ((float)(int)(b >> 4u)   - 8.0f) * sc;
                }
            } else if (tab->type == P36_TENSOR_BCQ_PLE_Q8) {
                uint16_t s16;
                memcpy(&s16, raw, 2);
                const float sc = p36_f16_to_f32(s16);
                const int8_t *qb = (const int8_t *)(raw + 4);
                for (uint32_t j = 0; j < P36_Q4_PLE_DIM; j++) dst[j] = (float)qb[j] * sc;
            } else {
                p36_dequantize_row_iq4_nl((const p36_block_iq4_nl *)raw, dst, P36_Q4_PLE_DIM);
            }
        }
    }
}

#include "hr04_ple.h"

static bool p36_qwen4_ple_vulkan(p36_session *s, p36_vulkan_runtime *rt,
                                 const int *tokens, uint32_t n_tok, uint32_t pos0) {
    p36_engine *e = s->engine;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (!q->ple_table) return true;
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    p36_gpu_tensor *stage = rt->q4_e_stage[rt->q4_e_flip & 1u];
    rt->q4_e_flip ^= 1u;
    float *emb = hr04_ple_take(rt->hr04_ple, s, tokens, pos0, n_tok);
    if (!emb) {
        emb = xmalloc((size_t)n_tok * e_dim * sizeof(float));
        uint64_t *rows = xmalloc((size_t)n_tok * P36_Q4_PLE_HEADS * sizeof(uint64_t));
        /* Each row is a random page of the 10.7 GiB mmap that memory pressure
         * keeps evicting, so the fetch is disk-latency bound.  Hash every row
         * first and ask for all the pages at once (async readahead, deep queue)
         * instead of faulting them in one by one: decode 2.5 -> ~0.3 ms/token. */
        const p36_tensor *tab = q->ple_table;
        const uint64_t row_bytes = tab->bytes / tab->dim[1];
        const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_qwen4_ple_rows(s, tokens, t, pos0, rows + (uint64_t)t * P36_Q4_PLE_HEADS);
            for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
                uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset +
                                          rows[(uint64_t)t * P36_Q4_PLE_HEADS + h] * row_bytes);
                uintptr_t a0 = a & ~(page - 1u);
                if (n_tok <= 16u && (hr_ple_prefetch_on() & ~1) != 0 && (hr_ple_prefetch_on() == 2 || hr_ple_prefetch_on() == 4)) hr_touch_range(a, row_bytes);
                else madvise((void *)a0, (a + row_bytes) - a0, MADV_WILLNEED);
            }
        }
        static int hr_prof = -1;
        static FILE *hr_trace;
        if (hr_prof < 0) {
            const char *pe = getenv("HR_CYCPROF"), *tr = getenv("HR_PLE_TRACE");
            hr_prof = pe && pe[0] == '2';
            if (tr && tr[0]) hr_trace = fopen(tr, "ab");
        }
        if (hr_trace && n_tok <= 16u) fwrite(rows, sizeof(uint64_t), (size_t)n_tok * P36_Q4_PLE_HEADS, hr_trace);
        {
            const int hr_m = n_tok <= 16u ? hr_ple_prefetch_on() : 0;
            if (hr_m == 1 || hr_m == 2 || (n_tok <= 16u && hr_kick_on())) (void)p36_gpu_kick();   /* layer 0 runs during the fetch */
        }
        const double hr_t1 = hr_prof ? p36_now_sec() : 0.0;
        p36_qwen4_ple_fetch_ctx fctx = { rows, emb };
        p36_parallel_for_rows(n_tok, 8, e->n_threads, p36_qwen4_ple_fetch_worker, &fctx);
        if (hr_prof && n_tok <= 16u)
            fprintf(stderr, "p36: ple t=%.6f n=%u fetch=%.3f\n", hr_t1, n_tok, (p36_now_sec() - hr_t1) * 1e3);
        free(rows);
    }
    bool ok = p36_gpu_tensor_write(stage, 0, emb, (uint64_t)n_tok * e_dim * sizeof(float));
    free(emb);
    if (ok) hr04_ple_launch(rt->hr04_ple, s, pos0+n_tok, n_tok);
    /* key -> q4_gate and gated -> q4_xn: both are free until the next mix. */
    ok = ok &&
         p36_gpu_tensor_matmul_scaled(&e->model, q->ple_key, stage, rt->q4_gate,
                                      e_dim, P36_Q4_HC * P36_N_EMBD, n_tok, 1.0f) &&
         p36_gpu_tensor_matmul_scaled(&e->model, q->ple_value, stage, rt->q4_v,
                                      e_dim, P36_N_EMBD, n_tok, 1.0f) &&
         p36_gpu_qwen4_ple_tensor(rt->q4_x, rt->q4_gate, rt->q4_v, rt->q4_xn, rt->q4_seq,
                                  rt->q4_ple_state, e->model.map, e->model.size,
                                  q->ple_norm_key->abs_offset, q->ple_norm_query->abs_offset,
                                  q->ple_norm_conv->abs_offset, q->ple_conv1d->abs_offset,
                                  n_tok, P36_RMS_EPS);
    if (ok && n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT && rt->q4_ple_spec_seq) {
        ok = p36_gpu_copy_f32_tensor(rt->q4_ple_spec_seq, rt->q4_seq,
                                     (9u + n_tok) * P36_Q4_HC * P36_N_EMBD) != 0;
    }
    return ok;
}

/* HR_DRAFT_CORR=<file> (optional HR_DRAFT_CORR_SWITCH=F) - trained per-depth correction of the draft head
 * input, m' = m + Delta_d m + b_d, applied before FlashHead.  File "HRD2": u32 dim, u32 n_depths, then per depth
 * Delta f16 [2048 out][2048 in] and b f32 [2048] (trainer not included).  hr_mtp_depth is set by the decode
 * cycle (1 = first draft); 0 or a depth beyond the file: no correction.  The verifier is untouched. */
static int hr_mtp_depth;
static struct { int state; uint32_t n; int32_t id[8]; p36_gpu_tensor *tmp, *bias[8]; const char *sw; } hr_dc = { -1, 0, {0}, NULL, {0}, NULL };
static bool hr_draft_corr_apply(p36_gpu_tensor *m) {
    if (hr_dc.state == 0) return true;
    if (hr_dc.state < 0) {
        hr_dc.state = 0;
        const char *path = getenv("HR_DRAFT_CORR");
        if (!path || !path[0]) return true;
        const uint32_t d = P36_N_EMBD;
        const size_t per = (size_t)d * d * 2u + (size_t)d * 4u;
        FILE *f = fopen(path, "rb");
        uint8_t hd[12];
        bool ok = f && fread(hd, 1, 12, f) == 12 && !memcmp(hd, "HRD2", 4) && *(const uint32_t *)(hd + 4) == d;
        uint32_t n = ok ? *(const uint32_t *)(hd + 8) : 0u;
        if (n > 8u) n = 8u;
        uint8_t *buf = ok ? malloc(per) : NULL;
        hr_dc.tmp = p36_gpu_tensor_alloc((uint64_t)d * sizeof(float));
        for (uint32_t k = 0; ok && buf && hr_dc.tmp && k < n; k++) {
            ok = fread(buf, 1, per, f) == per;
            if (!ok) break;
            hr_dc.id[k] = p36_gpu_bcq_register_dense(buf, (uint64_t)d * d * 2u, 16u, d, d, 0u, 0u, 1u, 0u, false);
            hr_dc.bias[k] = p36_gpu_tensor_alloc((uint64_t)d * sizeof(float));
            ok = hr_dc.id[k] >= 0 && hr_dc.bias[k] &&
                 p36_gpu_tensor_write(hr_dc.bias[k], 0, buf + (size_t)d * d * 2u, (uint64_t)d * 4u);
            if (ok) hr_dc.n = k + 1u;
        }
        free(buf);
        if (f) fclose(f);
        hr_dc.sw = getenv("HR_DRAFT_CORR_SWITCH");
        if (hr_dc.sw && !hr_dc.sw[0]) hr_dc.sw = NULL;
        fprintf(stderr, "p36: HR_DRAFT_CORR %s: %u depth(s) loaded%s\n", path, hr_dc.n, hr_dc.sw ? " (switch file)" : "");
        if (hr_dc.n == 0u) return true;
        hr_dc.state = 1;
    }
    if (hr_mtp_depth < 1 || (uint32_t)hr_mtp_depth > hr_dc.n) return true;
    if (hr_dc.sw && access(hr_dc.sw, F_OK) != 0) return true;
    const uint32_t k = (uint32_t)hr_mtp_depth - 1u;
    return p36_gpu_bcq_dense_tensor(hr_dc.tmp, m, hr_dc.id[k], 1u) &&
           p36_gpu_add_tensor(m, m, hr_dc.tmp, P36_N_EMBD) &&
           p36_gpu_add_tensor(m, m, hr_dc.bias[k], P36_N_EMBD);
}

static bool p36_qwen4_mtp_forward_slice(p36_session *s, const int *tokens,
                                        const p36_gpu_tensor *h_in, uint32_t pos0,
                                        uint32_t n_tok, bool need_logits, bool kv_only,
                                        const p36_gpu_tensor *emb_rows, uint32_t emb_row0) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_layer_weights *ml = &q->mtp_layer;
    const p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    if (!q->mtp_bcq_ready || !rt->mtp_enabled || !n_tok) return false;
    rt->q4_mtp_fh_valid = false;
    rt->q4_mtp_fh_topk_valid = false;

    /* A prompt-fill slice copies its embedding rows from the main pass's staging buffer
     * (emb_rows: same values, no host write).  The host path below maps a staging buffer and
     * waits for the whole queue: once per 64-row slice, 31 drains per 4K prompt.  Short slices
     * (decode refresh) keep the staged host path: the BF16 BCQ table has no device row fetch,
     * and host-writing rows straight into views of q4_mtp_tok_embd changed MTP greedy output
     * (bisected 2026-12-07; likely a missed wait on the view). */
    const uint64_t erow_b = (uint64_t)P36_N_EMBD * sizeof(float);
    bool emb_ok;
    if (emb_rows) {
        emb_ok = p36_gpu_tensor_copy(rt->q4_mtp_tok_embd, 0, emb_rows,
                                     (uint64_t)emb_row0 * erow_b, (uint64_t)n_tok * erow_b) != 0;
    } else {
        p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
        emb_ok = p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage) &&
                 p36_gpu_copy_f32_tensor(rt->q4_mtp_tok_embd, stage, n_tok * P36_N_EMBD);
    }
    if (!emb_ok ||
        !p36_gpu_rms_norm_weight_rows_tensor(rt->q4_mtp_e_norm, rt->q4_mtp_tok_embd,
                                             e->model.map, e->model.size,
                                             q->mtp_pre_fc_norm_emb->abs_offset,
                                             P36_N_EMBD, n_tok, P36_RMS_EPS) ||
        !p36_gpu_tensor_matmul_scaled(&e->model, q->mtp_fc_emb, rt->q4_mtp_e_norm,
                                      rt->q4_mtp_e_proj, P36_N_EMBD, P36_N_EMBD, n_tok, 1.0f) ||
        !p36_gpu_qwen4_hc_norm_tensor(rt->q4_mtp_h_norm, h_in, e->model.map, e->model.size,
                                      q->mtp_pre_fc_norm_h->abs_offset, n_tok, P36_RMS_EPS) ||
        !p36_gpu_tensor_matmul_scaled(&e->model, q->mtp_fc_h, rt->q4_mtp_h_norm,
                                      rt->q4_mtp_x, P36_N_EMBD, P36_N_EMBD,
                                      n_tok * P36_Q4_HC, 1.0f) ||
        !p36_gpu_qwen4_mtp_add_tensor(rt->q4_mtp_x, rt->q4_mtp_e_proj, n_tok)) {
        return false;
    }
    if (n_tok == 1u && need_logits && hr_sd_on() && hr_sd_v2() && hr_sd_chk_left > 0) {
        if (!hr_sd_chk_x) hr_sd_chk_x = p36_gpu_tensor_alloc((uint64_t)hc_dim * sizeof(float));
        if (hr_sd_chk_x) (void)p36_gpu_tensor_copy(hr_sd_chk_x, 0, rt->q4_mtp_x, 0, (uint64_t)hc_dim * sizeof(float));
    }
    if (n_tok == 1u && need_logits && hr_kick_on()) (void)p36_gpu_kick();   /* GPU starts while the rest is recorded */

    if (!p36_qwen4_mix_vulkan_into(e, rt, rt->q4_mtp_x, rt->norm,
                                   mql->hc_attn_norm, mql->hc_attn_down_inject,
                                   mql->hc_attn_up, n_tok)) {
        return false;
    }
    /* kv_only (prompt KV fill, post-commit refresh): the MTP layer's K/V and QSA keys are all
     * these rows leave behind; the next draft starts from q4_last_h, not q4_mtp_cur. */
    rt->attn_kv_only = kv_only;
    const bool attn_ok = p36_forward_full_attn_vulkan_model(rt, &e->model, ml, &rt->mtp_full,
                                            e->quality, P36_N_LAYER, pos0,
                                            (uint32_t)((int32_t)pos0 + s->rope_delta),
                                            NULL, n_tok, rt->norm, rt->next_hidden);
    rt->attn_kv_only = false;
    if (!attn_ok) return false;
    if (kv_only) return true;
    if (!p36_gpu_qwen4_hc_combine_tensor(rt->q4_mtp_x, rt->next_hidden, rt->q4_inj, n_tok) ||
        !p36_qwen4_mix_vulkan_into(e, rt, rt->q4_mtp_x, rt->norm,
                                   mql->hc_ffn_norm, mql->hc_ffn_down_inject,
                                   mql->hc_ffn_up, n_tok) ||
        !p36_forward_ffn_vulkan_model(rt, &e->model, ml, e->mtp_expert_weights_scale,
                                      P36_N_LAYER, n_tok, rt->norm, rt->hidden, NULL, false) ||
        !p36_gpu_qwen4_hc_combine_tensor(rt->q4_mtp_x, rt->hidden, rt->q4_inj, n_tok)) {
        return false;
    }

    /* Save last row's 4-stream HC residual for recursive MTP drafting */
    if (!p36_gpu_tensor_copy(rt->q4_mtp_cur, 0, rt->q4_mtp_x,
                             (uint64_t)(n_tok - 1u) * hc_dim * sizeof(float),
                             (uint64_t)hc_dim * sizeof(float))) {
        return false;
    }
    if (!need_logits) return true;

    /* Final MTP head HC mixer -> rt->mtp_head [2048] */
    if (!p36_qwen4_mix_vulkan_into(e, rt, rt->q4_mtp_x, rt->mtp_head,
                                   q->mtp_head_hc_norm, q->mtp_head_hc_down,
                                   q->mtp_head_hc_up, 1u)) {
        return false;
    }

    if (!hr_draft_corr_apply(rt->mtp_head)) return false;

    /* BCQ-native FlashHead fast path (~0.12 ms vs ~1.6 ms full lm_head, 0 quality loss) */
    const char *fh_dis = getenv("P36_FH_DISABLE");
    if (p36_gpu_bcq_has_flashhead() && (!fh_dis || fh_dis[0] != '1')) {
        uint32_t top_p = 32u;
        const char *tp = getenv("P36_FH_TOPP");
        if (tp && tp[0]) {
            long v = strtol(tp, NULL, 10);
            if (v >= 1 && v <= 64) top_p = (uint32_t)v;
        }
        {
            /* HR_FH_ROUTER_SWITCH=F router only while F exists (no switch: always when loaded);
             * HR_FH_TOPP_ALT=N with HR_FH_TOPP_SWITCH=F: top_p N while F exists (A/B in one process). */
            static int init;
            static const char *rsw, *tsw;
            static uint32_t talt;
            if (!init) {
                init = 1;
                rsw = getenv("HR_FH_ROUTER_SWITCH"); if (rsw && !rsw[0]) rsw = NULL;
                tsw = getenv("HR_FH_TOPP_SWITCH"); if (tsw && !tsw[0]) tsw = NULL;
                const char *ta = getenv("HR_FH_TOPP_ALT");
                long v = ta ? strtol(ta, NULL, 10) : 0;
                talt = (v >= 1 && v <= 64) ? (uint32_t)v : 0u;
            }
            if (p36_gpu_bcq_fh_router_ready())
                p36_gpu_bcq_fh_use_router(!rsw || access(rsw, F_OK) == 0);
            if (tsw && talt && access(tsw, F_OK) == 0) top_p = talt;
        }
        if (hr_mtp_depth > 1 && (s->rod04.mode & 16u)) top_p = 8u;
        else if ((hr_mtp_depth > 1 && (s->rod04.mode & 2u)) ||
                 (hr_mtp_depth == 1 && (s->rod04.mode & 32u))) top_p = 16u;
        if (rt->q4_mtp_fh_want_topk) {
            int n = p36_gpu_bcq_flashhead_topk(rt->mtp_head, top_p,
                                               rt->q4_mtp_fh_topk_ids,
                                               rt->q4_mtp_fh_topk_vals,
                                               P36_GPU_FH_TOPK);
            if (n <= 0) return false;
            rt->q4_mtp_fh_topk_n = n;
            rt->q4_mtp_fh_topk_valid = true;
            return true;
        }
        int32_t t1 = -1, t2 = -1;
        float margin = 0.0f;
        if (!p36_gpu_bcq_flashhead_top2(rt->mtp_head, top_p, &t1, &t2, &margin)) return false;
        rt->q4_mtp_fh_top1 = t1;
        rt->q4_mtp_fh_top2 = t2;
        rt->q4_mtp_fh_margin = margin;
        rt->q4_mtp_fh_valid = (t1 >= 0);
        return true;
    }

    /* Fallback: full exact lm_head */
    if (!p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, rt->mtp_head,
                                      rt->mtp_logits, P36_N_EMBD, P36_N_VOCAB, 1u, 1.0f)) {
        return false;
    }
    return true;
}

/* Prefill / catch-up MTP KV cache for tokens[0..n_tok-1] at pos0..pos0+n_tok-1.
 * h_rows[0..n_tok-1] holds h[pos0..pos0+n_tok-1] (target 4-stream HC residual);
 * MTP pairs token[t] with h_prev = (t==0 ? h_before : h_rows[t-1]). */
static bool p36_qwen4_mtp_prefill_kv(p36_session *s, const int *tokens,
                                     const p36_gpu_tensor *h_before,
                                     const p36_gpu_tensor *h_rows,
                                     const p36_gpu_tensor *emb_rows,
                                     uint32_t pos0, uint32_t n_tok) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    const uint64_t row_b = (uint64_t)hc_dim * sizeof(float);
    if (hr_sd_on() && hr_sd_v2()) hr_sd_rows(h_rows, tokens, pos0, n_tok);   /* prompt / copy-run rows */
    const uint32_t mcap = rt->prefill_cap < 64u ? rt->prefill_cap : 64u;
    for (uint32_t off = 0; off < n_tok; off += mcap) {
        uint32_t sn = n_tok - off;
        if (sn > mcap) sn = mcap;
        /* Row 0 gets h[pos0 + off - 1] */
        if (off == 0u) {
            if (pos0 == 0u || !h_before) {
                if (!p36_gpu_tensor_fill_zero(rt->q4_mtp_h_in, 0, row_b)) return false;
            } else {
                if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, 0, h_before, 0, row_b)) return false;
            }
        } else {
            if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, 0, h_rows, (uint64_t)(off - 1u) * row_b, row_b))
                return false;
        }
        /* Rows 1..sn-1 get h_rows[off .. off + sn - 2] */
        if (sn > 1u) {
            if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, row_b, h_rows,
                                     (uint64_t)off * row_b, (uint64_t)(sn - 1u) * row_b))
                return false;
        }
        if (!p36_qwen4_mtp_forward_slice(s, tokens + off, rt->q4_mtp_h_in, pos0 + off, sn, false, true,
                                         emb_rows, off))
            return false;
    }
    return true;
}

/* Embedding -> 40 layers -> output head mixer, leaving the final hidden rows
 * in rt->norm for the shared logits projection. */
static bool p36_qwen4_layers_vulkan(p36_session *s, const int *tokens,
                                    const float *embeddings,
                                    const uint32_t *positions, uint32_t n_tok, uint32_t pos0,
                                    bool is_spec_verify) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
    rt->embed_flip ^= 1u;
    /* the residual starts as 4 copies of the token embedding; vision rows hand
     * us the merger output instead, while the PLE below still reads the real
     * prompt ids (image rows carry image_pad), exactly as in training */
    bool emb_ok = embeddings
        ? p36_gpu_tensor_write(stage, 0, embeddings,
                               (uint64_t)n_tok * P36_N_EMBD * sizeof(*embeddings))
        : p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage);
    if (!emb_ok ||
        !p36_gpu_copy_f32_tensor(rt->hidden, stage, n_tok * P36_N_EMBD) ||
        !p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, rt->hidden, NULL, n_tok)) {
        fprintf(stderr, "p36: qwen4 embed failed at pos=%u\n", pos0);
        return false;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        const p36_qwen4_layer *ql = &q->layer[il];
        bool ok = (il != P36_Q4_PLE_LAYER || p36_qwen4_ple_vulkan(s, rt, tokens, n_tok, pos0)) &&
                  p36_qwen4_mix_vulkan(e, rt, ql->hc_attn_norm, ql->hc_attn_down_inject,
                                       ql->hc_attn_up, n_tok) &&
                  (l->kind == P36_LAYER_FULL_ATTN
                       ? p36_forward_full_attn_vulkan(s, l, il, pos0, positions, n_tok,
                                                      rt->norm, rt->next_hidden)
                       : p36_forward_recurrent_vulkan(s, l, il, n_tok, rt->norm, rt->next_hidden)) &&
                  p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, rt->next_hidden, rt->q4_inj, n_tok) &&
                  p36_qwen4_mix_vulkan(e, rt, ql->hc_ffn_norm, ql->hc_ffn_down_inject,
                                       ql->hc_ffn_up, n_tok) &&
                  p36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, NULL) &&
                  p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, rt->hidden, rt->q4_inj, n_tok);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 layer %u failed at pos=%u\n", il, pos0);
            return false;
        }
    }
    /* Prefill Qwen4 BCQ MTP KV + QSA cache on prompt chunks (0 overhead when MTP off) */
    if (!is_spec_verify && !embeddings && rt->mtp_enabled && q->mtp_bcq_ready) {
        if (!p36_qwen4_mtp_prefill_kv(s, tokens, rt->q4_last_h, rt->q4_x, stage, pos0, n_tok)) {
            fprintf(stderr, "p36: qwen4 MTP KV prefill failed at pos=%u\n", pos0);
            return false;
        }
    }
    /* the head mixer is the output norm: there is no separate one */
    return p36_qwen4_mix_vulkan(e, rt, q->output_hc_norm, q->output_hc_down,
                                q->output_hc_up, n_tok);
}

static bool p36_forward_tokens_vulkan_into(p36_session *s,
                                           const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok,
                                           uint32_t pos0,
                                           p36_gpu_tensor *logits_out,
                                           bool logits_all_rows) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    s->spec_tail_valid = false;   /* any forward invalidates the rollback snapshot */
    s->copyrun_tail_valid = false;
    s->logits_stale = false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (e->variant == P36_VARIANT_INKLING2_LOOP) {
        return p36_forward_tokens_inkling2_vulkan(s, tokens, embeddings, n_tok, pos0,
                                                  logits_out, logits_all_rows);
    }
    if (n_tok > rt->prefill_cap) return false;
    p36_gpu_stream_expert_cache_note_tokens(n_tok);
    if (e->variant == P36_VARIANT_QWEN4EXP) {
        if (!p36_qwen4_layers_vulkan(s, tokens, embeddings, positions, n_tok, pos0, logits_all_rows)) return false;
        goto logits;   /* shares the output projection below */
    }
    /* Embed into the host-only stage, then a queued device copy into the
     * GPU-written hidden tensor: mapping hidden here would wait out the
     * previous chunk's whole in-flight batch. */
    {
        p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
        if (embeddings) {
            if (!p36_gpu_tensor_write(stage, 0, embeddings,
                    (uint64_t)n_tok * P36_N_EMBD * sizeof(*embeddings))) return false;
        } else if (!p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage)) {
            fprintf(stderr, "p36: embed failed for %u tokens at pos=%u\n", n_tok, pos0);
            return false;
        }
        if (!p36_gpu_copy_f32_tensor(rt->hidden, stage, n_tok * P36_N_EMBD)) return false;
    }
    /* Every residual add feeds the next RMS norm (post-attention norm, the
     * next layer's attn norm, or the final output norm), so both adds fuse
     * with their norm; only layer 0's input norm stands alone. */
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm, rt->hidden,
                                             e->model.map, e->model.size,
                                             e->weights.layer[0].attn_norm->abs_offset,
                                             P36_N_EMBD, n_tok, P36_RMS_EPS)) {
        return false;
    }
    /* This standalone norm writes only f32, never inp_q8.  The flag can still be
     * true from the previous pass (the n_tok == 1 shared-FFN decode path returns
     * without consuming it, and a failed pass returns mid-layer), which would
     * make layer 0's quantize-or-skip checks reuse a stale q8 activation. */
    rt->inp_q8_valid = false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        if (l->kind == P36_LAYER_FULL_ATTN) {
            bool serial_attn = n_tok > 1u && n_tok <= 4u &&
                               getenv("P36_VK_SERIAL_ATTN") != NULL;
            if (serial_attn) {
                for (uint32_t t = 0; t < n_tok; t++) {
                    uint64_t off = (uint64_t)t * P36_N_EMBD * sizeof(float);
                    p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, off,
                                                             P36_N_EMBD * sizeof(float));
                    p36_gpu_tensor *out = p36_gpu_tensor_view(rt->next_hidden, off,
                                                              P36_N_EMBD * sizeof(float));
                    bool row_ok = in && out && p36_forward_full_attn_vulkan(
                        s, l, il, pos0 + t, positions ? positions + t : NULL,
                        1, in, out);
                    p36_gpu_tensor_free(in);
                    p36_gpu_tensor_free(out);
                    if (!row_ok) {
                        fprintf(stderr, "p36: attention serial row failed at layer=%u row=%u\n",
                                il, t);
                        return false;
                    }
                    if (p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                        char tag[48];
                        p36_gpu_synchronize();
                        snprintf(tag, sizeof(tag), "attn_qg_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_qg,
                            (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * 2u * sizeof(float));
                        snprintf(tag, sizeof(tag), "attn_q_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_q,
                            (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "attn_out_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_out,
                            (uint64_t)P36_N_SSM_INNER * sizeof(float));
                    }
                }
            } else if (!p36_forward_full_attn_vulkan(s, l, il, pos0, positions,
                                                      n_tok, rt->norm, rt->next_hidden)) {
                fprintf(stderr, "p36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
            /* attn_qg aliases FFN scratch for dense layers, so snapshot the
             * attention intermediates before the FFN overwrites them. */
            if (!serial_attn && p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                p36_gpu_synchronize();
                p36_vk_layer0_dump("attn_qg", rt->attn_qg,
                                   (uint64_t)n_tok * P36_N_HEAD *
                                   P36_N_HEAD_DIM * 2u * sizeof(float));
                p36_vk_layer0_dump("attn_q", rt->attn_q,
                                   (uint64_t)n_tok * P36_N_HEAD *
                                   P36_N_HEAD_DIM * sizeof(float));
                p36_vk_layer0_dump("attn_out", rt->attn_out,
                                   (uint64_t)n_tok * P36_N_SSM_INNER * sizeof(float));
            }
        } else {
            bool serial_recur = n_tok > 1u && n_tok <= 4u &&
                                getenv("P36_VK_SERIAL_RECURRENT") != NULL;
            if (serial_recur) {
                /* Diagnostic parity probe: feed the recurrent block one row
                 * at a time so conv/scan state follows the exact serial
                 * order. Attention and FFN stay batched. */
                for (uint32_t t = 0; t < n_tok; t++) {
                    uint64_t off = (uint64_t)t * P36_N_EMBD * sizeof(float);
                    p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, off,
                                                             P36_N_EMBD * sizeof(float));
                    p36_gpu_tensor *out = p36_gpu_tensor_view(rt->next_hidden, off,
                                                              P36_N_EMBD * sizeof(float));
                    bool row_ok = in && out &&
                        p36_forward_recurrent_vulkan(s, l, il, 1, in, out);
                    p36_gpu_tensor_free(in);
                    p36_gpu_tensor_free(out);
                    if (!row_ok) {
                        fprintf(stderr, "p36: recurrent serial row failed at layer=%u row=%u\n",
                                il, t);
                        return false;
                    }
                    if (p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                        char tag[48];
                        p36_gpu_synchronize();
                        snprintf(tag, sizeof(tag), "recur_qkv_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_qkv,
                            (uint64_t)P36_N_SSM_CONV_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "recur_conv_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_conv,
                            (uint64_t)P36_N_SSM_CONV_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "recur_z_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_z,
                            (uint64_t)P36_N_SSM_INNER * sizeof(float));
                    }
                }
            } else if (!p36_forward_recurrent_vulkan(s, l, il, n_tok,
                                                     rt->norm, rt->next_hidden)) {
                fprintf(stderr, "p36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
            if (!serial_recur && rt->recur_qkv && p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                p36_gpu_synchronize();
                p36_vk_layer0_dump("recur_qkv_batch", rt->recur_qkv,
                    (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
                p36_vk_layer0_dump("recur_conv_batch", rt->recur_conv,
                    (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
                p36_vk_layer0_dump("recur_z_batch", rt->recur_z,
                    (uint64_t)n_tok * P36_N_SSM_INNER * sizeof(float));
            }
        }
        if (e->directional_steering_attn_scale != 0.0f &&
            !p36_gpu_directional_steering_project_tensor(
                rt->next_hidden,
                e->directional_steering_gpu,
                il,
                P36_N_EMBD,
                n_tok,
                e->directional_steering_attn_scale)) {
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->next_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at pos=%u layer=%u kind=%s\n",
                    pos0, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        /* Folded gate/up weights make the FFN consume the rotated activation,
         * so let the fused norm emit it while the rows are still in LDS.  The
         * pointer is advisory: if the FFN decides it wants no rotation it
         * simply ignores it, and if it does want one and the pointer is NULL it
         * falls back to the standalone prepare. */
        const p36_gpu_tensor *norm_rot_q8 = NULL;
        uint32_t rot_off = 0;
        bool want_rot = P36_MODEL_DENSE && rt->had_signs && rt->had_q8 &&
                        p36_vk_use_fused_had() &&
                        (p36_hadamard_rotate_enabled(l->ffn_gate_shexp) ||
                         p36_hadamard_rotate_enabled(l->ffn_up_shexp)) &&
                        p36_hadamard_sign_offset(P36_N_EMBD, &rot_off);
        bool fused_norm = want_rot &&
                          p36_gpu_add_rms_norm_q8_k_rot_tensor(
                              rt->norm, rt->inp_q8, rt->had_q8, rt->next_hidden,
                              rt->next_hidden, rt->hidden, rt->had_signs, rot_off,
                              g_p36_hadamard.inv_sqrt_block,
                              e->model.map, e->model.size,
                              l->post_attention_norm->abs_offset,
                              P36_N_EMBD, n_tok, P36_RMS_EPS) != 0;
        if (fused_norm) norm_rot_q8 = rt->had_q8;
        /* The plain fused norm writes rt->inp_q8 too; mark it so the FFN
         * reuses those bytes instead of quantizing the same row again. */
        bool norm_q8 = fused_norm;
        if (!norm_q8)
            norm_q8 = p36_gpu_add_rms_norm_q8_k_tensor(
                rt->norm, rt->inp_q8, rt->next_hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS) != 0;
        if (!norm_q8 &&
            !p36_gpu_add_rms_norm_tensor(
                rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS)) {
            return false;
        }
        rt->inp_q8_valid = norm_q8;
        if (!p36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, norm_rot_q8)) {
            fprintf(stderr, "p36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        if (e->directional_steering_ffn_scale != 0.0f &&
            !p36_gpu_directional_steering_project_tensor(
                rt->hidden,
                e->directional_steering_gpu,
                il,
                P36_N_EMBD,
                n_tok,
                e->directional_steering_ffn_scale)) {
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        {
            const p36_tensor *next_norm = il + 1u < P36_N_LAYER ?
                e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            p36_gpu_tensor *target_q8 = (il + 1u < P36_N_LAYER) ? rt->inp_q8 : NULL;
            bool fused_next = target_q8 && p36_gpu_add_rms_norm_q8_k_tensor(
                rt->norm, target_q8, rt->hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, next_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS);
            if (!fused_next && !p36_gpu_add_rms_norm_tensor(
                    rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size, next_norm->abs_offset,
                    P36_N_EMBD, n_tok, P36_RMS_EPS)) {
                return false;
            }
            rt->inp_q8_valid = fused_next;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        if (il == 0u && n_tok > 1u && getenv("P36_VK_Q8_CHECK")) {
            static bool q8_probed;
            if (!q8_probed) {
                q8_probed = true;
                fprintf(stderr, "p36: q8 probe at layer0 rows=%u kind=%u qkv=%u gate=%u\n",
                        n_tok, (unsigned)l->kind,
                        (unsigned)l->attn_qkv->type, (unsigned)l->attn_gate->type);
                p36_vk_layer0_q8_probe(rt, n_tok);
            }
        }
        {
            static bool dumped;
            if (p36_vk_dump_layer_hit(il, n_tok, pos0) && !dumped) {
                const uint64_t act = (uint64_t)n_tok * P36_N_EMBD * sizeof(float);
                const uint64_t ssm = (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float);
                const uint64_t q8 = p36_gpu_tensor_bytes(rt->inp_q8);
                dumped = true;
                p36_gpu_synchronize();
                p36_vk_layer0_dump("norm", rt->norm, act);
                p36_vk_layer0_dump("hidden", rt->hidden, act);
                p36_vk_layer0_dump("next_hidden", rt->next_hidden, act);
                p36_vk_layer0_dump("inp_q8", rt->inp_q8, q8);
                p36_vk_layer0_dump("recur_qkv", rt->recur_qkv, ssm);
                p36_vk_layer0_dump("recur_conv", rt->recur_conv, ssm);
                if (!p36_layer_is_full_attention(il)) {
                    p36_vk_layer0_dump("cache_conv", rt->recurrent[il].conv,
                                       p36_gpu_tensor_bytes(rt->recurrent[il].conv));
                    p36_vk_layer0_dump("cache_state", rt->recurrent[il].state,
                                       p36_gpu_tensor_bytes(rt->recurrent[il].state));
                } else {
                    p36_vk_layer0_dump("cache_k", rt->full[il].k,
                                       p36_gpu_tensor_bytes(rt->full[il].k));
                    p36_vk_layer0_dump("cache_v", rt->full[il].v,
                                       p36_gpu_tensor_bytes(rt->full[il].v));
                }
            }
        }
        if (getenv("P36_VK_SWEEP_LAYERS")) {
            const char *sp = getenv("P36_VK_SWEEP_POS");
            uint32_t want_pos = (sp && sp[0]) ? (uint32_t)strtoul(sp, NULL, 10) : 0u;
            if (pos0 == want_pos) {
                const uint64_t act = (uint64_t)n_tok * P36_N_EMBD * sizeof(float);
                char tag[32];
                p36_gpu_synchronize();
                snprintf(tag, sizeof(tag), "L%02u_hidden", il);
                p36_vk_layer0_dump(tag, rt->hidden, act);
                snprintf(tag, sizeof(tag), "L%02u_ffn", il);
                p36_vk_layer0_dump(tag, rt->next_hidden, act);
            }
        }
    }
logits:
    if (e->quality && !p36_gpu_tensor_all_finite(rt->norm, n_tok * P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at pos=%u\n", pos0);
        return false;
    }
    if (logits_out) {
        const float out_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
        bool rot = p36_hadamard_rotate_enabled(e->weights.output);
        bool ok = true;
        p36_gpu_tensor *last = NULL;
        const p36_gpu_tensor *out_in = rt->norm;
        uint32_t rows = n_tok;
        if (!logits_all_rows) {
            last = p36_gpu_tensor_view(rt->norm,
                                       (uint64_t)(n_tok - 1u) * P36_N_EMBD * sizeof(float),
                                       (uint64_t)P36_N_EMBD * sizeof(float));
            out_in = last;
            rows = 1;
        }
        if (rot) {
            ok = out_in && p36_hadamard_prepare(rt, out_in, P36_N_EMBD, rows) &&
                 p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                          out_in, rt->had_q8, logits_out,
                                                          P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
        } else {
            ok = out_in && p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output,
                                                        out_in, logits_out,
                                                        P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
        }
        p36_gpu_tensor_free(last);
        if (!ok) {
            fprintf(stderr, "p36: output projection failed at pos=%u\n", pos0);
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(logits_out, P36_N_VOCAB * (logits_all_rows ? n_tok : 1u))) {
            fprintf(stderr, "p36: non-finite logits at pos=%u\n", pos0);
            return false;
        }
    }
    return true;
}

static bool p36_vulkan_update_last_h(p36_vulkan_runtime *rt, uint32_t row) {
    if (!rt) return false;
    if (rt->ink) return true;
    if (!rt->last_h) return false;
    if (p36_gpu_tensor_copy(rt->last_h,
                            0,
                            rt->norm,
                            (uint64_t)row * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_N_EMBD * sizeof(float)) == 0) return false;
    if (rt->last_h_raw &&
        p36_gpu_tensor_copy(rt->last_h_raw,
                            0,
                            rt->next_hidden,
                            (uint64_t)row * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_N_EMBD * sizeof(float)) == 0) return false;
    if (rt->q4_last_h && rt->q4_x &&
        p36_gpu_tensor_copy(rt->q4_last_h,
                            0,
                            rt->q4_x,
                            (uint64_t)row * P36_Q4_HC * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float)) == 0) return false;
    return true;
}

static p36_gpu_tensor *p36_vulkan_row(p36_gpu_tensor *t, uint32_t row,
                                      uint64_t width) {
    uint64_t bytes = width * sizeof(float);
    return p36_gpu_tensor_view(t, (uint64_t)row * bytes, bytes);
}

static bool p36_sessions_full_attn_vulkan(p36_decode_item *items, int count,
                                          const p36_layer_weights *l,
                                          uint32_t il,
                                          p36_gpu_tensor *inp,
                                          p36_gpu_tensor *out) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_q->type != P36_TENSOR_Q8_0 ||
         l->attn_k->type != P36_TENSOR_Q8_0 ||
         l->attn_v->type != P36_TENSOR_Q8_0) &&
        !batch->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, P36_N_EMBD, rows)) {
        return false;
    }
    batch->inp_q8_valid = false;
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_q, inp, batch->inp_q8, batch->attn_qg,
            P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, rows,
            p36_tensor_scalar_or(&e->model, l->attn_q_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_k, inp, batch->inp_q8, batch->attn_k,
            P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_k_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_v, inp, batch->inp_q8, batch->attn_v,
            P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_v_scale, 1.0f))) {
        return false;
    }

    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = s->runtime;
        p36_vulkan_full_attn_cache *cache = &rt->full[il];
        uint32_t pos = (uint32_t)s->checkpoint.len;
        p36_gpu_tensor *qg = p36_vulkan_row(batch->attn_qg, (uint32_t)i,
                P36_N_HEAD * P36_N_HEAD_DIM * 2u);
        p36_gpu_tensor *q = p36_vulkan_row(batch->attn_q, (uint32_t)i,
                P36_N_HEAD * P36_N_HEAD_DIM);
        p36_gpu_tensor *k = p36_vulkan_row(batch->attn_k, (uint32_t)i,
                P36_N_HEAD_KV * P36_N_HEAD_DIM);
        p36_gpu_tensor *v = p36_vulkan_row(batch->attn_v, (uint32_t)i,
                P36_N_HEAD_KV * P36_N_VALUE_DIM);
        p36_gpu_tensor *attn = p36_vulkan_row(batch->attn_out, (uint32_t)i,
                P36_N_SSM_INNER);
        bool ok = qg && q && k && v && attn &&
            p36_vulkan_prepare_attn_heads(q, qg, &e->model, l->attn_q_norm,
                    P36_N_HEAD_DIM * 2u, P36_N_HEAD, pos, 1, NULL, e->quality);
        bool fused_kv = !e->quality && cache->type_k == P36_KV_CACHE_F16 &&
                        cache->type_v == P36_KV_CACHE_F16 &&
                        cache->k_row_bytes == P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(uint16_t) &&
                        cache->v_row_bytes == P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(uint16_t);
        const char *fused_env = getenv("P36_VK_NORM_ROPE_KV");
        fused_kv = fused_kv && (!fused_env || !fused_env[0] || fused_env[0] != '0');
        if (ok && fused_kv) {
            ok = p36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    cache->k, cache->v, k, v, e->model.map, e->model.size,
                    l->attn_k_norm->abs_offset, P36_N_HEAD_DIM,
                    P36_N_HEAD_KV, pos, 1, cache->cap, P36_RMS_EPS) != 0;
        } else if (ok) {
            ok = p36_vulkan_prepare_attn_heads(k, k, &e->model,
                    l->attn_k_norm, P36_N_HEAD_DIM, P36_N_HEAD_KV,
                    pos, 1, NULL, e->quality) &&
                 p36_gpu_attn_kv_store_tensor(
                    cache->k, cache->v, k, v, pos, 1, cache->cap,
                    P36_N_HEAD_KV * P36_N_HEAD_DIM,
                    P36_N_HEAD_KV * P36_N_VALUE_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        if (ok) {
            ok = p36_gpu_attn_decode_tensor(
                    attn, q, qg, cache->k, cache->v, rt->scores,
                    e->model.map, e->model.size,
                    l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                    l->attn_sinks != NULL, pos, 1,
                    P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        p36_gpu_tensor_free(attn);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        p36_gpu_tensor_free(qg);
        if (!ok) return false;
    }

    return p36_gpu_tensor_matmul_scaled(
            &e->model, l->attn_output, batch->attn_out, out,
            P36_N_SSM_INNER, P36_N_EMBD, rows,
            p36_tensor_scalar_or(&e->model, l->attn_output_scale, 1.0f));
}

static bool p36_sessions_recurrent_vulkan(p36_decode_item *items, int count,
                                          const p36_layer_weights *l,
                                          uint32_t il,
                                          p36_gpu_tensor *inp,
                                          p36_gpu_tensor *out) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_qkv->type != P36_TENSOR_Q8_0 ||
         l->attn_gate->type != P36_TENSOR_Q8_0) &&
        !batch->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, P36_N_EMBD, rows)) {
        return false;
    }
    batch->inp_q8_valid = false;
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_qkv, inp, batch->inp_q8, batch->recur_qkv,
            P36_N_EMBD, P36_N_SSM_CONV_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_gate, inp, batch->inp_q8, batch->recur_z,
            P36_N_EMBD, P36_N_SSM_INNER, rows,
            p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_beta, inp, batch->inp_q8, batch->recur_beta,
            P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_alpha, inp, batch->inp_q8, batch->recur_alpha,
            P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
        return false;
    }

    for (int i = 0; i < count; i++) {
        p36_vulkan_runtime *rt = items[i].session->runtime;
        p36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        p36_gpu_tensor *qkv = p36_vulkan_row(batch->recur_qkv, (uint32_t)i,
                P36_N_SSM_CONV_DIM);
        p36_gpu_tensor *conv = p36_vulkan_row(batch->recur_conv, (uint32_t)i,
                P36_N_SSM_CONV_DIM);
        p36_gpu_tensor *q = p36_vulkan_row(batch->recur_q, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *k = p36_vulkan_row(batch->recur_k, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *v = p36_vulkan_row(batch->recur_v, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *gb = p36_vulkan_row(batch->recur_gb, (uint32_t)i,
                P36_N_SSM_DT_RANK * 2u);
        p36_gpu_tensor *alpha = p36_vulkan_row(batch->recur_alpha, (uint32_t)i,
                P36_N_SSM_DT_RANK);
        p36_gpu_tensor *beta = p36_vulkan_row(batch->recur_beta, (uint32_t)i,
                P36_N_SSM_DT_RANK);
        p36_gpu_tensor *proj = p36_vulkan_row(batch->recur_proj, (uint32_t)i,
                P36_N_SSM_INNER);
        bool ok = qkv && conv && q && k && v && gb && alpha && beta && proj;
        if (ok) {
            if (rt->recur_conv_fused) {
                ok = p36_gpu_recurrent_conv_silu_tensor(
                        cache->conv, qkv, conv, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                        P36_N_SSM_CONV, 1) != 0;
            } else {
                ok = p36_gpu_recurrent_conv_step_tensor(
                        cache->conv, qkv, rt->recur_window, 1) != 0 &&
                     p36_gpu_ssm_conv_silu_tensor(
                        conv, rt->recur_window, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                        P36_N_SSM_CONV, 1) != 0;
            }
        }
        if (ok && !p36_gpu_delta_qkv_l2_norm_tensor(
                    q, k, v, conv, P36_N_SSM_DT_RANK, P36_N_SSM_GROUP,
                    P36_N_SSM_STATE, P36_N_SSM_CONV_DIM, 1, P36_RMS_EPS)) {
            ok = p36_gpu_delta_qk_l2_norm_tensor(
                    q, k, conv, P36_N_SSM_DT_RANK, P36_N_SSM_GROUP,
                    P36_N_SSM_STATE, P36_N_SSM_CONV_DIM, 1,
                    P36_RMS_EPS) != 0 &&
                 p36_gpu_extract_recurrent_v_tensor(v, conv, 1) != 0;
        }
        if (ok) {
            ok = p36_gpu_delta_net_gates_tensor(
                    gb, alpha, beta, e->model.map, e->model.size,
                    l->ssm_dt->abs_offset, l->ssm_a->abs_offset,
                    P36_N_SSM_DT_RANK, 1) != 0 &&
                 p36_gpu_delta_net_decode_tensor(
                    cache->state, q, k, v, gb, proj,
                    P36_N_SSM_DT_RANK, P36_N_SSM_STATE, 1, false) != 0;
        }
        p36_gpu_tensor_free(proj);
        p36_gpu_tensor_free(beta);
        p36_gpu_tensor_free(alpha);
        p36_gpu_tensor_free(gb);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        p36_gpu_tensor_free(conv);
        p36_gpu_tensor_free(qkv);
        if (!ok) return false;
    }

    if (!p36_gpu_rms_norm_weight_rows_tensor(
            batch->recur_proj, batch->recur_proj,
            e->model.map, e->model.size, l->ssm_norm->abs_offset,
            P36_N_SSM_STATE, rows * P36_N_SSM_DT_RANK, P36_RMS_EPS) ||
        !p36_gpu_swiglu_tensor(batch->recur_proj, batch->recur_z,
                               batch->recur_proj,
                               rows * P36_N_SSM_INNER, 0.0f, 1.0f)) {
        return false;
    }
    return p36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, batch->recur_proj, out,
            P36_N_SSM_INNER, P36_N_EMBD, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f));
}

static bool p36_sessions_eval_batch_vulkan(p36_decode_item *items, int count) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *rt = first->runtime;
    uint32_t rows = (uint32_t)count;
    int tokens[8];

    for (int i = 0; i < count; i++) tokens[i] = items[i].token;
    p36_gpu_stream_expert_cache_note_tokens(rows);
    if (!p36_gpu_embed_tokens(&e->model, e->weights.token_embd,
                              tokens, rows, rt->embed_stage[0]) ||
        !p36_gpu_copy_f32_tensor(rt->hidden, rt->embed_stage[0],
                                 rows * P36_N_EMBD) ||
        !p36_gpu_rms_norm_weight_rows_tensor(
                rt->norm, rt->hidden, e->model.map, e->model.size,
                e->weights.layer[0].attn_norm->abs_offset,
                P36_N_EMBD, rows, P36_RMS_EPS)) {
        return false;
    }
    rt->inp_q8_valid = false;   /* layer 0's norm leaves no q8; see the single-session path */

    p36_gpu_set_micro_batch(true);
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        bool ok = l->kind == P36_LAYER_FULL_ATTN
            ? p36_sessions_full_attn_vulkan(items, count, l, il,
                                            rt->norm, rt->next_hidden)
            : p36_sessions_recurrent_vulkan(items, count, l, il,
                                             rt->norm, rt->next_hidden);
        if (ok && e->directional_steering_attn_scale != 0.0f) {
            ok = p36_gpu_directional_steering_project_tensor(
                    rt->next_hidden, e->directional_steering_gpu, il,
                    P36_N_EMBD, rows,
                    e->directional_steering_attn_scale) != 0;
        }
        if (ok) {
            const p36_gpu_tensor *norm_rot_q8 = NULL;
            uint32_t rot_off = 0;
            bool want_rot = P36_MODEL_DENSE && rt->had_signs && rt->had_q8 &&
                            p36_vk_use_fused_had() &&
                            (p36_hadamard_rotate_enabled(l->ffn_gate_shexp) ||
                             p36_hadamard_rotate_enabled(l->ffn_up_shexp)) &&
                            p36_hadamard_sign_offset(P36_N_EMBD, &rot_off);
            bool fused_norm = want_rot &&
                              p36_gpu_add_rms_norm_q8_k_rot_tensor(
                                  rt->norm, rt->inp_q8, rt->had_q8, rt->next_hidden,
                                  rt->next_hidden, rt->hidden, rt->had_signs, rot_off,
                                  g_p36_hadamard.inv_sqrt_block,
                                  e->model.map, e->model.size,
                                  l->post_attention_norm->abs_offset,
                                  P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            if (fused_norm) norm_rot_q8 = rt->had_q8;
            if (!fused_norm) {
                fused_norm = p36_gpu_add_rms_norm_q8_k_tensor(
                        rt->norm, rt->inp_q8, rt->next_hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size,
                        l->post_attention_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
            if (fused_norm) {
                rt->inp_q8_valid = true;
            } else {
                ok = p36_gpu_add_rms_norm_tensor(
                        rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size,
                        l->post_attention_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
            if (ok) {
                ok = p36_forward_ffn_vulkan_model(
                        rt, &e->model, l, e->expert_weights_scale, il,
                        rows, rt->norm, rt->hidden, norm_rot_q8, true);
            }
        }
        if (ok && e->directional_steering_ffn_scale != 0.0f) {
            ok = p36_gpu_directional_steering_project_tensor(
                    rt->hidden, e->directional_steering_gpu, il,
                    P36_N_EMBD, rows,
                    e->directional_steering_ffn_scale) != 0;
        }
        if (ok) {
            const p36_tensor *next_norm = il + 1u < P36_N_LAYER
                ? e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            p36_gpu_tensor *target_q8 = (il + 1u < P36_N_LAYER) ? rt->inp_q8 : NULL;
            bool fused_next = target_q8 && p36_gpu_add_rms_norm_q8_k_tensor(
                    rt->norm, target_q8, rt->hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size, next_norm->abs_offset,
                    P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            if (fused_next) {
                rt->inp_q8_valid = true;
            } else {
                ok = p36_gpu_add_rms_norm_tensor(
                        rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size, next_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
        }
        if (!ok) {
            p36_gpu_set_micro_batch(false);
            return false;
        }
    }
    p36_gpu_set_micro_batch(false);

    if (e->session_batch_logits_cap < rows) {
        p36_gpu_tensor *logits = p36_gpu_tensor_alloc(
                (uint64_t)rows * P36_N_VOCAB * sizeof(float));
        if (!logits) return false;
        p36_gpu_tensor_free(e->session_batch_logits);
        e->session_batch_logits = logits;
        e->session_batch_logits_cap = rows;
    }
    if (!p36_gpu_tensor_matmul_scaled(
            &e->model, e->weights.output, rt->norm,
            e->session_batch_logits, P36_N_EMBD, P36_N_VOCAB, rows,
            p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f))) {
        return false;
    }
    for (int i = 0; i < count; i++) {
        p36_vulkan_runtime *dst = items[i].session->runtime;
        if (!p36_gpu_tensor_copy(
                dst->last_h, 0, rt->norm,
                (uint64_t)i * P36_N_EMBD * sizeof(float),
                (uint64_t)P36_N_EMBD * sizeof(float)) ||
            !p36_gpu_tensor_read(
                e->session_batch_logits,
                (uint64_t)i * P36_N_VOCAB * sizeof(float),
                items[i].session->logits,
                (uint64_t)P36_N_VOCAB * sizeof(float))) {
            return false;
        }
        items[i].session->logits_host_valid = true;
        items[i].session->gpu_top2_valid = false;
        items[i].session->spec_bonus_valid = false;
    }
    return true;
}

/* P36_HOST_PROF: per-token host breakdown of the sampling handoff.  The
 * handoff is where the GPU sits idle with nothing recorded, so the question
 * is always which of these four phases owns the stall. */
static uint64_t p36_hprof_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static bool p36_forward_tokens_vulkan(p36_session *s, const int *tokens, uint32_t n_tok,
                                      uint32_t pos0, bool compute_logits) {
    static bool hprof_on, hprof_init;
    static uint64_t hprof_prev_exit;
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    p36_vulkan_runtime *rt;
    if (!hprof_init) {
        hprof_init = true;
        hprof_on = getenv("P36_HOST_PROF") != NULL;
    }
    if (hprof_on) h0 = p36_hprof_ns();
    if (!s) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!p36_forward_tokens_vulkan_into(s,
                                        tokens,
                                        NULL,
                                        NULL,
                                        n_tok,
                                        pos0,
                                        compute_logits ? rt->logits : NULL,
                                        false)) {
        return false;
    }
    if (hprof_on) h1 = p36_hprof_ns();
    if (!p36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (hprof_on) h2 = p36_hprof_ns();
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
        /* Alternate buffers per token: the reader can still be waiting on
         * this result while the next token's dispatch writes the other. */
        p36_gpu_tensor *top2 = rt->top2[rt->top2_flip & 1u];
        s->gpu_top2_slot = (uint8_t)(rt->top2_flip & 1u);
        rt->top2_flip ^= 1u;
        if (p36_gpu_top2_tensor(top2, rt->logits, P36_N_VOCAB)) {
            int32_t ids[2] = {-1, -1};
            if (hprof_on) h3 = p36_hprof_ns();
            if (!p36_gpu_tensor_read(top2, 0, ids, sizeof(ids)))
                return false;
            if (hprof_on) h4 = p36_hprof_ns();
            s->gpu_top2[0] = ids[0];
            s->gpu_top2[1] = ids[1];
            s->gpu_top2_valid = ids[0] >= 0 && ids[1] >= 0;
        } else {
            if (!p36_gpu_tensor_read(
                    rt->logits, 0, s->logits,
                    (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) {
                return false;
            }
            s->logits_host_valid = true;
        }
    }
    if (hprof_on) {
        uint64_t h5 = p36_hprof_ns();
        fprintf(stderr,
                "hprof caller_gap=%.3f forward=%.3f last_h=%.3f top2=%.3f read=%.3f ms\n",
                (double)(h0 - hprof_prev_exit) / 1e6,
                (double)(h1 - h0) / 1e6,
                (double)(h2 - h1) / 1e6,
                (double)(h3 - h2) / 1e6,
                (double)(h4 - h3) / 1e6);
        hprof_prev_exit = h5;
    }
    return true;
}

static bool p36_forward_embeddings_vulkan(p36_session *s, const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok, uint32_t pos0,
                                           bool compute_logits) {
    p36_vulkan_runtime *rt = s ? s->runtime : NULL;
    if (!rt || !p36_forward_tokens_vulkan_into(
            s, tokens, embeddings, positions, n_tok, pos0,
            compute_logits ? rt->logits : NULL, false) ||
        !p36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

static bool p36_forward_token_vulkan(p36_session *s, int token, uint32_t pos, bool compute_logits) {
    return p36_forward_tokens_vulkan(s, &token, 1, pos, compute_logits);
}

static uint64_t p36_vulkan_recurrent_conv_bytes(void) {
    return (uint64_t)(P36_N_SSM_CONV - 1u) * P36_N_SSM_CONV_DIM * sizeof(float);
}

static bool p36_vulkan_spec_frontier_copy(p36_vulkan_recurrent_cache *dst,
                                          const p36_vulkan_recurrent_cache *src) {
    if (!dst || !src || !dst->conv || !src->conv || !dst->state || !src->state) return false;
    if (!p36_gpu_tensor_copy(dst->conv, 0, src->conv, 0, p36_vulkan_recurrent_conv_bytes())) return false;
    if (p36_gpu_tensor_bytes(dst->state) != p36_gpu_tensor_bytes(src->state) ||
        !p36_gpu_tensor_copy(dst->state, 0, src->state, 0,
                             p36_gpu_tensor_bytes(src->state))) return false;
    return true;
}

static bool hr04_snapshot(p36_vulkan_runtime *rt, bool split) {
    if (!rt) return false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il] && rt->qsa_spec_kraw_tail[il] &&
                !p36_gpu_tensor_copy(rt->qsa_spec_kraw_tail[il], 0, rt->qsa_kraw_tail[il], 0,
                                     4u * 128u * sizeof(float))) return false;
            continue;
        }

        if (split) {
            const p36_vulkan_recurrent_cache *a = &rt->recurrent[il], *b = &rt->spec_recurrent[il];
            if (!a->state || !b->state || a->state == b->state ||
                p36_gpu_tensor_bytes(a->state) != p36_gpu_tensor_bytes(b->state) ||
                !p36_gpu_tensor_copy(b->conv, 0, a->conv, 0, p36_vulkan_recurrent_conv_bytes()))
                return false;
            continue;
        }
        if (!p36_vulkan_spec_frontier_copy(&rt->spec_recurrent[il], &rt->recurrent[il])) return false;
    }
    if (rt->q4_ple_state && rt->q4_ple_spec_state &&
        !p36_gpu_tensor_copy(rt->q4_ple_spec_state, 0, rt->q4_ple_state, 0,
                             9u * P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;

    /* Publish the swap only after the entire snapshot succeeded. The old
     * recurrent state is now immutable in spec_recurrent. A failed verifier
     * restores every layer from there via the ordinary rollback path. */
    rt->rod04_split_snapshot = split;
    if (split) for (uint32_t il = 0; il < P36_N_LAYER; ++il) {
        if (p36_layer_is_full_attention(il)) continue;
        p36_gpu_tensor *prior = rt->recurrent[il].state;
        rt->recurrent[il].state = rt->spec_recurrent[il].state;
        rt->spec_recurrent[il].state = prior;
    }
    return true;
}

static bool p36_vulkan_spec_frontier_snapshot(p36_vulkan_runtime *rt) {
    return hr04_snapshot(rt, false);
}

static bool hr04_restore(p36_vulkan_runtime *rt, bool split) {
    if (!rt) return false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il] && rt->qsa_spec_kraw_tail[il] &&
                !p36_gpu_tensor_copy(rt->qsa_kraw_tail[il], 0, rt->qsa_spec_kraw_tail[il], 0,
                                     4u * 128u * sizeof(float))) return false;
            continue;
        }

        if (split) {
            if (!p36_gpu_tensor_copy(rt->recurrent[il].conv, 0, rt->spec_recurrent[il].conv,
                                     0, p36_vulkan_recurrent_conv_bytes())) return false;
            continue;
        }
        if (!p36_vulkan_spec_frontier_copy(&rt->recurrent[il], &rt->spec_recurrent[il])) return false;
    }
    if (rt->q4_ple_state && rt->q4_ple_spec_state &&
        !p36_gpu_tensor_copy(rt->q4_ple_state, 0, rt->q4_ple_spec_state, 0,
                             9u * P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;
    return true;
}

static bool p36_vulkan_spec_frontier_restore(p36_vulkan_runtime *rt) {
    return hr04_restore(rt, false);
}

static bool p36_vulkan_verify_suffix_forward(p36_session *s,
                                             const int *tokens,
                                             uint32_t n_tok,
                                             uint32_t pos0) {
    p36_vulkan_runtime *rt;
    if (!s || !tokens || n_tok == 0 || n_tok > P36_MTP_MAX_DRAFT) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits) return false;
    p36_gpu_set_micro_batch(true);
    rt->qsa_split_verify = true;   /* QSA layers: split-K attention per verify row */
    /* Project every row through the graph's own output path: it applies
     * the Hadamard rotation of the output weight when the loader pre-
     * rotated it, which a plain matmul on rt->norm would miss. */
    const bool wide = rt->rod04_split_snapshot && rt->rod04_wide_tile && n_tok >= 5u && n_tok <= 8u;
    const bool dec05 = (s->rod04.dec05 & 55u) && n_tok >= 2u && n_tok <= 4u &&
        s->engine->variant == P36_VARIANT_QWEN4EXP && s->engine->model.is_bcq &&
        rt->mtp_enabled && g_p36_qwen4.mtp_bcq_ready;
    if (dec05) hr05_decoder(s->rod04.dec05, s->rod04.block.dispatch05);
    if (wide) p36_gpu_rod04_wide(rt->rod04_wide_tile);
    bool fwd = p36_forward_tokens_vulkan_into(s, tokens, NULL, NULL,
                                              n_tok, pos0, rt->spec_logits, true);
    if (dec05) hr05_decoder(0, NULL);
    if (wide) p36_gpu_rod04_wide(0);
    rt->qsa_split_verify = false;
    p36_gpu_set_micro_batch(false);
    return fwd;
}

/* HR_REJLOG=1 (optional HR_REJLOG_SWITCH=F) - per-cycle draft/accept log for the rejection taxonomy;
 * the verifier then also reads each row's top-2 logit values (hr_tv). */
static int32_t hr_tv[4 * P36_MTP_MAX_DRAFT];
static uint32_t hr_tv_n;
static int hr_rejlog_on(void) {
    static int init, on;
    static const char *sw;
    if (!init) {
        const char *e = getenv("HR_REJLOG");
        init = 1;
        on = e && e[0] == '1';
        sw = getenv("HR_REJLOG_SWITCH");
        if (sw && !sw[0]) sw = NULL;
    }
    return on && (!sw || access(sw, F_OK) == 0);
}
static bool p36_vulkan_verify_suffix_tops(p36_session *s,
                                          const int *tokens,
                                          uint32_t n_tok,
                                          uint32_t pos0,
                                          int *row_tops) {
    p36_vulkan_runtime *rt;
    if (!s || !tokens || n_tok == 0 || n_tok > P36_MTP_MAX_DRAFT) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits || !rt->spec_tops) return false;
    const bool timed = getenv("P36_LOOKUP_TIME") != NULL;
    struct timespec t_start;
    if (timed) clock_gettime(CLOCK_MONOTONIC, &t_start);
    if (!p36_vulkan_verify_suffix_forward(s, tokens, n_tok, pos0)) return false;
    /* Top-2 of every row on the device, then one small read: pulling each
     * vocabulary row back on the host drains the queue once per draft and
     * costs more than the drafts can save.  The helper also leaves rt->logits
     * equal to the last row so later lazy host reads stay correct.
     * P36_VK_ARGMAX=0 keeps the plain per-row readback below. */
    if (p36_gpu_spec_verify_tops(rt->logits, rt->spec_tops, rt->spec_logits,
                                 n_tok, P36_N_VOCAB)) {
        int32_t tops[2 * P36_MTP_MAX_DRAFT];
        static p36_gpu_tensor *hr_vals_t;
        const bool hr_rj = hr_rejlog_on() || hr_sd_on();
        bool hr_vals = false;
        hr_tv_n = 0u;
        if (hr_rj) {
            if (!hr_vals_t) hr_vals_t = p36_gpu_tensor_alloc((uint64_t)P36_MTP_MAX_DRAFT * 4u * sizeof(int32_t));
            hr_vals = hr_vals_t && p36_gpu_spec_verify_tops_vals(hr_vals_t, rt->spec_logits, n_tok, P36_N_VOCAB);
        }
        if (!p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                                 (uint64_t)n_tok * 2u * sizeof(int32_t))) return false;
        if (hr_vals) {
            int32_t tv[4 * P36_MTP_MAX_DRAFT];
            if (p36_gpu_tensor_read(hr_vals_t, 0, tv, (uint64_t)n_tok * 4u * sizeof(int32_t))) {
                if (hr_rj) { memcpy(hr_tv, tv, (size_t)n_tok * 4u * sizeof(int32_t)); hr_tv_n = n_tok; }
            }
        }
        if (timed) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            fprintf(stderr, "verify n=%u ms=%.3f\n", n_tok,
                    (now.tv_sec - t_start.tv_sec) * 1e3 +
                    (now.tv_nsec - t_start.tv_nsec) / 1e6);
        }
        for (uint32_t i = 0; i + 1u < n_tok; i++) row_tops[i] = tops[2u * i];
        s->gpu_top2[0] = tops[2u * (n_tok - 1u)];
        s->gpu_top2[1] = tops[2u * (n_tok - 1u) + 1u];
        s->gpu_top2_valid = s->gpu_top2[0] >= 0 && s->gpu_top2[1] >= 0;
        s->spec_tail_tops_raw = true;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
        return true;
    }
    for (uint32_t i = 0; i + 1u < n_tok; i++) {
        if (!p36_gpu_tensor_read(rt->spec_logits,
                                 (uint64_t)i * P36_N_VOCAB * sizeof(*s->logits),
                                 s->logits,
                                 (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) return false;
        row_tops[i] = sample_argmax(s->logits, P36_N_VOCAB);
    }
    bool ok = p36_gpu_tensor_read(
        rt->spec_logits,
        (uint64_t)(n_tok - 1u) * P36_N_VOCAB * sizeof(*s->logits),
        s->logits, (uint64_t)P36_N_VOCAB * sizeof(*s->logits)) != 0;
    if (ok) {
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_tail_tops_raw = false;
        s->spec_bonus_valid = false;
    }
    return ok;
}

static bool p36_vulkan_spec_commit_partial(p36_session *s, uint32_t commit_n) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    int32_t ids[2] = {-1, -1};
    if (!s || commit_n == 0 || commit_n > P36_MTP_MAX_DRAFT) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !rt || !rt->recur_conv_fused || !rt->spec_logits || !rt->spec_tops) return false;
    if (s->spec_tail_tops_raw) {
        if (!p36_gpu_tensor_read(rt->spec_tops,
                                 (uint64_t)(commit_n - 1u) * 2u * sizeof(int32_t),
                                 ids, sizeof(ids))) return false;
    }
    if (!hr04_restore(rt, rt->rod04_split_snapshot)) return false;
    /* Restore Qwen4 PLE state directly to after commit_n tokens (1 copy, 0 recompute) */
    if (rt->q4_ple_state && rt->q4_ple_spec_seq) {
        const uint64_t row_b = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float);
        if (!p36_gpu_tensor_copy(rt->q4_ple_state, 0, rt->q4_ple_spec_seq,
                                 (uint64_t)commit_n * row_b, 9u * row_b)) return false;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            /* Replay QSA pooled keys / kraw_tail for the commit_n accepted rows */
            if (rt->qsa_max_blocks > 0u && rt->qsa_kpool_q8[il] && rt->qsa_spec_qk_rows[il] &&
                g_p36_qwen4.layer[il].idx_q_norm && g_p36_qwen4.layer[il].idx_k_norm) {
                const p36_qwen4_layer *ql = &g_p36_qwen4.layer[il];
                uint32_t k_stride = ql->idx_k_proj ? 128u : 640u;
                uint32_t k_off    = ql->idx_k_proj ? 0u   : 512u;
                if (!p36_gpu_qsa_pool_qrope_tensor(
                        rt->qsa_q, rt->qsa_kraw_tail[il], rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                        rt->qsa_spec_qk_rows[il], rt->qsa_spec_qk_rows[il],
                        e->model.map, e->model.size,
                        ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                        rt->qsa_spec_pos0, commit_n, k_stride, k_stride, k_off, 0u, P36_RMS_EPS)) {
                    return false;
                }
            }
            continue;
        }
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        if (!rt->spec_recur_qkv[il] || !rt->spec_recur_gb[il]) return false;
        if (!p36_gpu_recurrent_conv_silu_tensor(
                cache->conv, rt->spec_recur_qkv[il], rt->recur_conv,
                e->model.map, e->model.size, l->ssm_conv1d->abs_offset,
                P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, commit_n)) return false;
        if (!p36_gpu_delta_qkv_l2_norm_tensor(
                rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_conv,
                P36_N_SSM_DT_RANK, P36_N_SSM_GROUP, P36_N_SSM_STATE,
                P36_N_SSM_CONV_DIM, commit_n, P36_RMS_EPS)) return false;

        /* Replay requires each layer's saved gates. The live gate scratch
         * was overwritten by later layers of the speculative forward. */
        if (rt->rod04_split_snapshot) {
            if (!p36_gpu_rod04_delta(cache->state, rt->spec_recurrent[il].state,
                                     rt->recur_q, rt->recur_k, rt->recur_v, rt->spec_recur_gb[il],
                                     rt->recur_proj, P36_N_SSM_DT_RANK, commit_n)) return false;
            continue;
        }
        if (!p36_gpu_delta_net_decode_tensor(
                cache->state, rt->recur_q, rt->recur_k, rt->recur_v,
                rt->spec_recur_gb[il], rt->recur_proj,
                P36_N_SSM_DT_RANK, P36_N_SSM_STATE, commit_n, false)) return false;
    }
    if (!p36_vulkan_update_last_h(rt, commit_n - 1u)) return false;
    if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                             (uint64_t)(commit_n - 1u) * P36_N_VOCAB * sizeof(float),
                             (uint64_t)P36_N_VOCAB * sizeof(float))) return false;
    s->gpu_top2[0] = ids[0];
    s->gpu_top2[1] = ids[1];
    s->gpu_top2_valid = s->spec_tail_tops_raw && ids[0] >= 0 && ids[1] >= 0;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    return true;
}

/* Roll the session back to the first keep_n (>= 1) tokens of the last speculative step by
 * restoring the pre-verify snapshot and replaying only those rows' GDN state. */
static bool p36_vulkan_spec_rewind(p36_session *s, uint32_t keep_n) {
    p36_vulkan_runtime *rt;
    if (!s) return false;
    if (keep_n > 0) return p36_vulkan_spec_commit_partial(s, keep_n);
    /* Nothing of the verified tail is kept: the snapshot is exactly the state after the
     * last kept token.  Its logits are gone, so mark them stale (p36_session_sync then
     * refuses to reuse the state for an identical prompt). */
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !p36_vulkan_spec_frontier_restore(rt)) return false;
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    s->logits_stale = true;
    return true;
}

static int p36_clover_preview_draft(p36_session *s, int first_tok, uint32_t pos0,
                                    uint32_t block_len, int *draft_out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    int block_toks[P36_MTP_MAX_DRAFT];
    int32_t tops[2 * P36_MTP_MAX_DRAFT];
    int mask_id;
    bool fwd;
    if (!s || !draft_out || block_len <= 1u || block_len > P36_MTP_MAX_DRAFT) return 0;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !rt || !rt->spec_logits || !rt->spec_tops) return 0;
    mask_id = e->clover_mask_token_id > 0 ? e->clover_mask_token_id : 151669;
    block_toks[0] = first_tok;
    for (uint32_t i = 1; i < block_len; i++) block_toks[i] = mask_id;
    rt->clover_preview = true;
    p36_gpu_set_micro_batch(true);
    fwd = p36_forward_tokens_vulkan_into(s, block_toks, NULL, NULL,
                                         block_len, pos0, rt->spec_logits, true);
    p36_gpu_set_micro_batch(false);
    rt->clover_preview = false;
    if (!fwd) return 0;
    if (!p36_gpu_spec_verify_tops(rt->logits, rt->spec_tops, rt->spec_logits,
                                  block_len, P36_N_VOCAB)) return 0;
    if (!p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                             (uint64_t)block_len * 2u * sizeof(int32_t))) return 0;
    for (uint32_t i = 1; i < block_len; i++) {
        int32_t t0 = tops[2u * i];
        int32_t t1 = tops[2u * i + 1u];
        draft_out[i - 1u] = (t0 == mask_id && t1 >= 0) ? t1 : t0;
    }
    return (int)(block_len - 1u);
}

static bool p36_mtp_concat(p36_gpu_tensor *out,
                           const p36_gpu_tensor *a,
                           const p36_gpu_tensor *b) {
    /* Device copies: mapping these GPU-written tensors on the host would
     * drain the whole in-flight draft pipeline. */
    return p36_gpu_tensor_copy(out, 0, a, 0, (uint64_t)P36_N_EMBD * sizeof(float)) &&
           p36_gpu_tensor_copy(out, (uint64_t)P36_N_EMBD * sizeof(float),
                               b, 0, (uint64_t)P36_N_EMBD * sizeof(float));
}

static bool p36_mtp_forward_vulkan(p36_session *s,
                                   int token,
                                   uint32_t pos,
                                   const p36_gpu_tensor *h_in,
                                   bool need_logits) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    p36_mtp_weights *mw;
    p36_layer_weights *l;
    if (!s || !h_in) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !e->mtp_ready || !rt || !rt->mtp_enabled || !s->mtp_logits) return false;
    if (e->variant == P36_VARIANT_QWEN4EXP && g_p36_qwen4.mtp_bcq_ready) {
        return p36_qwen4_mtp_forward_slice(s, &token, h_in, pos, 1u, need_logits, false, NULL, 0u);
    }
    mw = &e->mtp_weights;
    l = &mw->block;

    if (!p36_gpu_embed_tokens(&e->model, mw->token_embd, &token, 1, rt->mtp_tok_embd)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_e_norm,
                                             rt->mtp_tok_embd,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->enorm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_h_norm,
                                             h_in,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->hnorm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_mtp_concat(rt->mtp_concat, rt->mtp_e_norm, rt->mtp_h_norm)) return false;
    if (!p36_gpu_tensor_matmul_scaled(&e->mtp_model,
                                      mw->eh_proj,
                                      rt->mtp_concat,
                                      rt->mtp_cur,
                                      P36_N_EMBD * 2u,
                                      P36_N_EMBD,
                                      1,
                                      1.0f)) return false;

    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->mtp_cur,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->attn_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_forward_full_attn_vulkan_model(rt,
                                            &e->mtp_model,
                                            l,
                                            &rt->mtp_full,
                                            e->quality,
                                            P36_N_LAYER,
                                            pos,
                                            (uint32_t)((int32_t)pos + s->rope_delta),
                                            NULL,
                                            1,
                                            rt->norm,
                                            rt->mtp_next)) return false;
    if (!p36_gpu_add_tensor(rt->mtp_next, rt->mtp_next, rt->mtp_cur, P36_N_EMBD)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->mtp_next,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->post_attention_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_forward_ffn_vulkan_model(rt,
                                      &e->mtp_model,
                                      l,
                                      e->mtp_expert_weights_scale,
                                      P36_N_LAYER,
                                      1,
                                      rt->norm,
                                      rt->mtp_cur,
                                      NULL,
                                      false)) return false;
    if (!p36_gpu_add_tensor(rt->mtp_cur, rt->mtp_next, rt->mtp_cur, P36_N_EMBD)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_head,
                                             rt->mtp_cur,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->shared_head_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!need_logits) {
        /* Filling the head's KV for a row we already know (a lookup draft that
         * the verifier accepted): stop before the 508 MB output projection. */
        return true;
    }
    /* The shared projection is the target's own output tensor, so it needs the
     * target's own recipe: a Prism-rotated (ternary) output weight is only
     * consumable through the prepared q8_k activation, never as a raw float
     * row.  Mirrors p36_forward_tokens' logits branch. */
    {
        const float head_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
        bool head_ok;
        if (p36_hadamard_rotate_enabled(e->weights.output)) {
            head_ok = p36_hadamard_prepare(rt, rt->mtp_head, P36_N_EMBD, 1) &&
                      p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                               rt->mtp_head, rt->had_q8,
                                                               rt->mtp_logits,
                                                               P36_N_EMBD, P36_N_VOCAB, 1,
                                                               head_scale);
        } else {
            head_ok = p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output,
                                                   rt->mtp_head, rt->mtp_logits,
                                                   P36_N_EMBD, P36_N_VOCAB, 1,
                                                   head_scale);
        }
        if (!head_ok) return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->mtp_logits, P36_N_VOCAB)) return false;
    /* The row stays on the device: the drafter only needs top-2, and pulling
     * 1 MB of logits back per draft costs more than the draft itself. */
    return true;
}

static bool p36_mtp_eval_vulkan(p36_session *s,
                                int token,
                                uint32_t pos,
                                const p36_gpu_tensor *h_in) {
    return p36_mtp_forward_vulkan(s, token, pos, h_in, true);
}

/* Top-2 of the head's logits without the 1 MB readback: one device reduction,
 * then 8 bytes of ids and (only when a gate wants it) the two logit values. */
static int p36_mtp_pick(p36_session *s, float *margin) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int32_t ids[2] = {-1, -1};
    if (!rt) return -1;
    if (rt->q4_mtp_fh_valid) {
        rt->q4_mtp_fh_valid = false;
        rt->q4_mtp_fh_topk_valid = false;
        if (margin) *margin = rt->q4_mtp_fh_margin;
        return rt->q4_mtp_fh_top1;
    }
    if (!rt->mtp_logits) return -1;
    if (p36_gpu_spec_verify_tops(rt->mtp_logits, rt->spec_tops, rt->mtp_logits,
                                 1u, P36_N_VOCAB) &&
        p36_gpu_tensor_read(rt->spec_tops, 0, ids, sizeof(ids)) != 0) {
        if (ids[0] < 0) return -1;
        if (margin) {
            float v0 = 0.0f, v1 = 0.0f;
            if (p36_gpu_tensor_read(rt->mtp_logits, (uint64_t)ids[0] * sizeof(float),
                                    &v0, sizeof(v0)) == 0) return -1;
            *margin = 0.0f;
            if (ids[1] >= 0) {
                if (p36_gpu_tensor_read(rt->mtp_logits, (uint64_t)ids[1] * sizeof(float),
                                        &v1, sizeof(v1)) == 0) return -1;
                *margin = v0 - v1;
            }
        }
        return ids[0];
    }
    /* Fallback for boards without the device reduction: read and sample. */
    if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                            (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
    return sample_argmax_margin(s->mtp_logits, P36_N_VOCAB, margin);
}
#endif

static bool p36_forward_token_cpu(p36_session *s, int token, uint32_t pos, bool compute_logits) {
    p36_engine *e;
    p36_cpu_runtime *rt;
    if (!s || !s->runtime) return false;
    e = s->engine;
    rt = (p36_cpu_runtime *)s->runtime;
    if (!p36_embed_token(e, token, rt->hidden)) {
        fprintf(stderr, "p36: embed failed for token=%d pos=%u\n", token, pos);
        return false;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + l->attn_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            if (!p36_forward_full_attn(e, l, il, pos, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "p36: full attention block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        } else {
            if (!p36_forward_recurrent(e, l, il, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "p36: recurrent block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        }
        p36_directional_steering_project_rows(rt->next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               e->directional_steering_attn_scale);
        if (!p36_all_finite(rt->next_hidden, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at token=%d pos=%u layer=%u kind=%s\n",
                    token, pos, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        for (uint32_t i = 0; i < P36_N_EMBD; i++) rt->next_hidden[i] += rt->hidden[i];
        p36_ref_rms_norm(rt->work0, rt->next_hidden, (const float *)(e->model.map + l->post_attention_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
        if (!p36_forward_ffn(e, l, rt->work0, rt->work1, rt)) {
            fprintf(stderr, "p36: ffn block failed for token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        p36_directional_steering_project_rows(rt->work1,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               e->directional_steering_ffn_scale);
        if (!p36_all_finite(rt->work1, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        for (uint32_t i = 0; i < P36_N_EMBD; i++) rt->hidden[i] = rt->next_hidden[i] + rt->work1[i];
        if (!p36_all_finite(rt->hidden, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
    }
    p36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + e->weights.output_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
    if (!p36_all_finite(rt->work0, P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at token=%d pos=%u\n", token, pos);
        return false;
    }
    if (compute_logits) {
        const float *out_in = p36_hadamard_forward_rows(e->weights.output, rt->work0, rt->batch_had, P36_N_EMBD, 1u);
        if (!p36_tensor_matvec(e, e->weights.output, out_in, s->logits, rt->work1, P36_N_EMBD, P36_N_VOCAB)) {
            fprintf(stderr, "p36: output projection failed for token=%d pos=%u\n", token, pos);
            return false;
        }
        p36_scale_inplace(s->logits, P36_N_VOCAB,
                          p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!p36_all_finite(s->logits, P36_N_VOCAB)) {
            fprintf(stderr, "p36: non-finite logits at token=%d pos=%u\n", token, pos);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

