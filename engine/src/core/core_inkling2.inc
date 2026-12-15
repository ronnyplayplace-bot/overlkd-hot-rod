/* =========================================================================
 * Inkling-2-Mini (inkling2_loop) model binding, Vulkan runtime, and forward.
 * ========================================================================= */

#define P36_INK_MAX_PHYS 32
#define P36_INK_MAX_LOGICAL 64
#define P36_INK_MAX_BLOCKS 8

typedef struct {
    uint32_t n_phys_layer;
    uint32_t n_logical_layer;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_vocab_padded;
    uint32_t n_vocab_unpadded;
    uint32_t n_swa;
    uint32_t n_relative;
    uint32_t n_relative_extent;
    uint32_t n_conv;
    uint32_t attn_res_block_size;
    uint32_t loop_start;
    uint32_t loop_end;
    uint32_t loop_count;
    uint32_t loop_gate_rank;
    float rms_eps;
    float qk_clip;
    float rel_clip;
    float log_scale_floor;
    float log_scale_alpha;
    float situ_beta;
    float situ_linear_beta;
    float expert_weights_scale;
    float final_logit_softcapping;
    bool is_swa[P36_INK_MAX_PHYS];
} p36_inkling2_hparams;

typedef struct {
    p36_tensor *attn_norm;
    p36_tensor *attn_q_inp_norm;
    p36_tensor *attn_k_inp_norm;
    p36_tensor *attn_v_inp_norm;
    p36_tensor *attn_k_conv_proj;
    p36_tensor *attn_v_conv_proj;
    p36_tensor *attn_q;
    p36_tensor *attn_k;
    p36_tensor *attn_v;
    p36_tensor *attn_output;
    p36_tensor *attn_gate;
    p36_tensor *attn_q_clip;
    p36_tensor *attn_sink_proj;
    p36_tensor *attn_rel;
    p36_tensor *attn_rel_bias;
    p36_tensor *attn_rel_clip;
    p36_tensor *attn_k_conv;
    p36_tensor *attn_v_conv;
    p36_tensor *attn_post_conv;
    p36_tensor *ffn_post_conv;
    p36_tensor *attn_res_query;
    p36_tensor *ffn_res_query;
    p36_tensor *ffn_norm;
    p36_tensor *ffn_gate_inp;
    p36_tensor *exp_probs_b;
    p36_tensor *ffn_gate_up_exps;
    p36_tensor *ffn_gate_up_exps_scale;
    p36_tensor *ffn_down_exps;
    p36_tensor *ffn_down_exps_scale;
    p36_tensor *loop_msg_query;
    p36_tensor *loop_down[4];
    p36_tensor *loop_forget[4];
    p36_tensor *loop_gain[4];
} p36_inkling2_layer_weights;

typedef struct {
    p36_tensor *token_embd;
    p36_tensor *token_embd_norm;
    p36_tensor *output;
    p36_tensor *output_norm;
    p36_tensor *output_res_query;
    p36_tensor *loop_res_query;
    p36_tensor *loop_kv_res_query;
    p36_inkling2_layer_weights layer[P36_INK_MAX_PHYS];
} p36_inkling2_weights;

static bool p36_inkling2_init_engine(p36_engine *e) {
    const p36_model *m = &e->model;
    p36_inkling2_hparams *hp = xcalloc(1, sizeof(*hp));
    p36_inkling2_weights *w = xcalloc(1, sizeof(*w));
    e->ink_hparams = hp;
    e->ink_weights = w;

    p36_str arch = {0};
    model_get_string(m, "general.architecture", &arch);
    bool is_inkling2_arch = p36_streq(arch, "inkling2");

#define INK_GET_U32(suf, dst) do { \
    if (!model_get_u32(m, "inkling2_loop." suf, &(dst))) \
        model_get_u32(m, "inkling2." suf, &(dst)); \
} while (0)
#define INK_GET_F32(suf, dst) do { \
    if (!model_get_f32_compat(m, "inkling2_loop." suf, &(dst))) \
        model_get_f32_compat(m, "inkling2." suf, &(dst)); \
} while (0)

    uint32_t block_count = is_inkling2_arch ? 48u : 24u;
    INK_GET_U32("block_count", block_count);
    hp->n_embd = 2304;
    INK_GET_U32("embedding_length", hp->n_embd);
    hp->n_head = 24;
    hp->n_head_kv = 8;
    hp->n_head_dim = 128;
    INK_GET_U32("attention.key_length", hp->n_head_dim);
    hp->n_expert = 128;
    INK_GET_U32("expert_count", hp->n_expert);
    hp->n_expert_used = 8;
    INK_GET_U32("expert_used_count", hp->n_expert_used);
    hp->n_ff_exp = 1152;
    INK_GET_U32("expert_feed_forward_length", hp->n_ff_exp);
    hp->n_vocab_padded = 201024;
    INK_GET_U32("vocab_size", hp->n_vocab_padded);
    hp->n_vocab_unpadded = 200058;
    INK_GET_U32("vocab_size_unpadded", hp->n_vocab_unpadded);
    hp->n_swa = 1024;
    INK_GET_U32("attention.sliding_window", hp->n_swa);
    hp->n_relative = 16;
    INK_GET_U32("attention.relative_length", hp->n_relative);
    hp->n_relative_extent = 1024;
    INK_GET_U32("attention.relative_extent", hp->n_relative_extent);
    hp->n_conv = 4;
    INK_GET_U32("shortconv.l_cache", hp->n_conv);
    hp->attn_res_block_size = 6;
    INK_GET_U32("attn_res.block_size", hp->attn_res_block_size);
    hp->loop_start = 6;
    if (!model_get_u32(m, "inkling2_loop.loop.start", &hp->loop_start))
        model_get_u32(m, "inkling2.loop.core_start", &hp->loop_start);
    hp->loop_end = 18;
    if (!model_get_u32(m, "inkling2_loop.loop.end", &hp->loop_end))
        model_get_u32(m, "inkling2.loop.core_end", &hp->loop_end);
    hp->loop_count = 3;
    if (!model_get_u32(m, "inkling2_loop.loop.count", &hp->loop_count))
        model_get_u32(m, "inkling2.num_loops", &hp->loop_count);
    hp->loop_gate_rank = 64;
    INK_GET_U32("loop.gate_rank", hp->loop_gate_rank);

    hp->rms_eps = 1.0e-6f;
    INK_GET_F32("attention.layer_norm_rms_epsilon", hp->rms_eps);
    hp->qk_clip = 22.6274166f;
    INK_GET_F32("attention.qk_clip", hp->qk_clip);
    hp->rel_clip = 8.0f;
    INK_GET_F32("attention.relative_clip", hp->rel_clip);
    hp->log_scale_floor = 8192.0f;
    INK_GET_F32("attention.log_scale_floor", hp->log_scale_floor);
    hp->log_scale_alpha = 0.1f;
    INK_GET_F32("attention.log_scale_alpha", hp->log_scale_alpha);
    hp->situ_beta = 4.0f;
    INK_GET_F32("activation.situ_beta", hp->situ_beta);
    hp->situ_linear_beta = 25.0f;
    INK_GET_F32("activation.situ_linear_beta", hp->situ_linear_beta);
    hp->expert_weights_scale = 8.0f;
    INK_GET_F32("expert_weights_scale", hp->expert_weights_scale);
    hp->final_logit_softcapping = 30.0f;
    INK_GET_F32("final_logit_softcapping", hp->final_logit_softcapping);

#undef INK_GET_U32
#undef INK_GET_F32

    uint32_t n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;
    uint32_t extra_core = n_core * (hp->loop_count > 1 ? (hp->loop_count - 1u) : 0u);
    if (is_inkling2_arch) {
        hp->n_logical_layer = block_count;
        hp->n_phys_layer = block_count - extra_core;
    } else {
        hp->n_phys_layer = block_count;
        hp->n_logical_layer = block_count + extra_core;
    }

    /* Read sliding_window_pattern array (or fallback to every 6th full-attn). */
    p36_array_ref pat;
    bool got_pat = model_get_array(m, "inkling2_loop.attention.sliding_window_pattern", &pat) ||
                   model_get_array(m, "inkling2.attention.sliding_window_pattern", &pat);
    if (got_pat && pat.len == hp->n_phys_layer && pat.type == GGUF_VALUE_BOOL) {
        p36_cursor c = cursor_at(m, pat.data_pos);
        for (uint32_t i = 0; i < hp->n_phys_layer; i++) {
            uint8_t b = 1;
            if (cursor_read(&c, &b, 1)) hp->is_swa[i] = (b != 0);
        }
    } else if (got_pat && pat.len == hp->n_logical_layer && pat.type == GGUF_VALUE_BOOL) {
        p36_cursor c = cursor_at(m, pat.data_pos);
        for (uint32_t il = 0; il < hp->n_logical_layer; il++) {
            uint8_t b = 1;
            if (!cursor_read(&c, &b, 1)) break;
            uint32_t ip;
            if (n_core > 0 && il >= hp->loop_start && il < hp->loop_start + n_core * hp->loop_count) {
                ip = hp->loop_start + ((il - hp->loop_start) % n_core);
            } else if (n_core > 0 && il >= hp->loop_start + n_core * hp->loop_count) {
                ip = hp->loop_end + (il - (hp->loop_start + n_core * hp->loop_count));
            } else {
                ip = il;
            }
            if (ip < P36_INK_MAX_PHYS) hp->is_swa[ip] = (b != 0);
        }
    } else {
        for (uint32_t i = 0; i < hp->n_phys_layer; i++) {
            hp->is_swa[i] = ((i % 6u) != 5u);
        }
    }

    w->token_embd = required_tensor(m, "token_embd.weight");
    w->token_embd_norm = required_tensor(m, "token_embd_norm.weight");
    w->output = required_tensor(m, "output.weight");
    w->output_norm = required_tensor(m, "output_norm.weight");
    w->output_res_query = required_tensor(m, "output_res_query.weight");
    w->loop_res_query = model_find_tensor(m, "loop_res_query.weight");
    w->loop_kv_res_query = model_find_tensor(m, "loop_kv_res_query.weight");

    /* Populate generic e->weights fields for helper compatibility. */
    e->weights.token_embd = w->token_embd;
    e->weights.output = w->output;
    e->weights.output_norm = w->output_norm;
    e->expert_weights_scale = hp->expert_weights_scale;

    for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
        p36_inkling2_layer_weights *l = &w->layer[ip];
        l->attn_q = required_tensorf(m, "blk.%u.attn_q.weight", ip);
        l->attn_k = required_tensorf(m, "blk.%u.attn_k.weight", ip);
        l->attn_v = required_tensorf(m, "blk.%u.attn_v.weight", ip);
        l->attn_output = required_tensorf(m, "blk.%u.attn_output.weight", ip);
        l->attn_gate = required_tensorf(m, "blk.%u.attn_gate.weight", ip);
        l->attn_q_clip = required_tensorf(m, "blk.%u.attn_q_clip.weight", ip);
        l->attn_sink_proj = required_tensorf(m, "blk.%u.attn_sink_proj.weight", ip);
        l->attn_rel = required_tensorf(m, "blk.%u.attn_rel.weight", ip);
        l->attn_rel_bias = required_tensorf(m, "blk.%u.attn_rel_bias.weight", ip);
        l->attn_rel_clip = required_tensorf(m, "blk.%u.attn_rel_clip.weight", ip);
        l->attn_k_conv = required_tensorf(m, "blk.%u.attn_k_conv.weight", ip);
        l->attn_v_conv = required_tensorf(m, "blk.%u.attn_v_conv.weight", ip);
        l->attn_post_conv = required_tensorf(m, "blk.%u.attn_post_conv.weight", ip);
        l->ffn_post_conv = required_tensorf(m, "blk.%u.ffn_post_conv.weight", ip);
        if (hp->is_swa[ip]) {
            l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", ip);
        } else {
            l->attn_q_inp_norm = required_tensorf(m, "blk.%u.attn_q_inp_norm.weight", ip);
            l->attn_k_inp_norm = required_tensorf(m, "blk.%u.attn_k_inp_norm.weight", ip);
            l->attn_v_inp_norm = required_tensorf(m, "blk.%u.attn_v_inp_norm.weight", ip);
            l->attn_k_conv_proj = required_tensorf(m, "blk.%u.attn_k_conv_proj.weight", ip);
            l->attn_v_conv_proj = required_tensorf(m, "blk.%u.attn_v_conv_proj.weight", ip);
        }
        if (ip > 0) {
            l->attn_res_query = required_tensorf(m, "blk.%u.attn_res_query.weight", ip);
        }
        l->ffn_res_query = required_tensorf(m, "blk.%u.ffn_res_query.weight", ip);
        l->ffn_norm = required_tensorf(m, "blk.%u.ffn_norm.weight", ip);
        l->ffn_gate_inp = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", ip);
        l->exp_probs_b = tensor_by_namef(m, "blk.%u.exp_probs_b.bias", ip);
        l->ffn_gate_up_exps = required_tensorf(m, "blk.%u.ffn_gate_up_exps.weight", ip);
        l->ffn_gate_up_exps_scale = tensor_by_namef(m, "blk.%u.ffn_gate_up_exps.scale", ip);
        l->ffn_down_exps = required_tensorf(m, "blk.%u.ffn_down_exps.weight", ip);
        l->ffn_down_exps_scale = tensor_by_namef(m, "blk.%u.ffn_down_exps.scale", ip);

        if (hp->loop_count > 1 && ip >= hp->loop_start && ip < hp->loop_end) {
            l->loop_msg_query = tensor_by_namef(m, "blk.%u.loop_msg_query.weight", ip);
            static const char *const m_apex[4] = { "q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl" };
            static const char *const m_pr[4]   = { "attn",   "k",      "v",      "mlp" };
            for (int k = 0; k < 4; k++) {
                char nm[96];
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_down.weight", ip, m_apex[k]);
                l->loop_down[k] = model_find_tensor(m, nm);
                if (!l->loop_down[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_down.weight", ip, m_pr[k]);
                    l->loop_down[k] = required_tensor(m, nm);
                }
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_forget.weight", ip, m_apex[k]);
                l->loop_forget[k] = model_find_tensor(m, nm);
                if (!l->loop_forget[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_forget.weight", ip, m_pr[k]);
                    l->loop_forget[k] = required_tensor(m, nm);
                }
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_gain.weight", ip, m_apex[k]);
                l->loop_gain[k] = model_find_tensor(m, nm);
                if (!l->loop_gain[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_gain.weight", ip, m_pr[k]);
                    l->loop_gain[k] = required_tensor(m, nm);
                }
            }
        }
    }
    e->routed_quant_bits = p36_quant_bits_from_type(w->layer[0].ffn_gate_up_exps->type);
#ifndef P36_NO_GPU
    /* IQ4_NL down experts re-laid out at upload so the decode kernel reads them in
     * DRAM-friendly order: bit-identical, +3.7% decode on MiniPlus-R2
     * (karpathy/evidence/raw/ink-moe-down-split-20261123).  Default on;
     * P36_INK_DOWN_SPLIT=0 keeps the GGUF layout.  Runs before prewarm. */
    const char *split_env = getenv("P36_INK_DOWN_SPLIT");
    if (!split_env || split_env[0] != '0') {
        uint32_t n_split = 0, n_iq4 = 0;
        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            const p36_tensor *t = w->layer[ip].ffn_down_exps;
            if (!t || t->type != P36_TENSOR_IQ4_NL || t->ndim < 3) continue;
            n_iq4++;
            n_split += (uint32_t)p36_gpu_inkling2_down_split_register(m->map, m->size, t->abs_offset, t->bytes,
                                                                     (uint32_t)t->dim[1], (uint32_t)t->dim[0]);
        }
        fprintf(stderr, "p36: Inkling IQ4_NL down experts in split layout: %u of %u tensors\n", n_split, n_iq4);
    }
    /* Same idea for gate_up Q4_K / IQ3_XXS (whole blocks, step-major): -7.7% / -2.6%
     * kernel time, bit-identical.  P36_INK_GU_STEPMAJOR=0 keeps the GGUF layout. */
    const char *gu_env = getenv("P36_INK_GU_STEPMAJOR");
    if (!gu_env || gu_env[0] != '0') {
        uint32_t n_sm = 0, n_cand = 0;
        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            const p36_tensor *t = w->layer[ip].ffn_gate_up_exps;
            if (!t || t->ndim < 3 || (t->type != P36_TENSOR_Q4_K && t->type != P36_TENSOR_IQ3_XXS)) continue;
            n_cand++;
            n_sm += (uint32_t)p36_gpu_inkling2_gate_up_sm_register(m->map, m->size, t->abs_offset, t->bytes,
                                                                  (uint32_t)t->dim[1], (uint32_t)t->dim[0], t->type);
        }
        fprintf(stderr, "p36: Inkling gate_up experts step-major: %u of %u Q4_K/IQ3_XXS tensors\n", n_sm, n_cand);
    }
#endif
    return true;
}

#ifndef P36_NO_GPU
typedef struct {
    uint32_t cap;
    p36_gpu_tensor *slab;              /* NULL for unaliased decode scratch; single aliased slab for prefill */
    p36_gpu_tensor *embed_stage;       /* host-visible [cap, D] f32 (prefill only; decode uses rt->embed_stage) */
    p36_gpu_tensor *embed_hidden;      /* [cap, D] f32 */
    p36_gpu_tensor *out_norm;          /* [cap, D] f32 */
    p36_gpu_tensor *cur;
    p36_gpu_tensor *ffn_inp;
    p36_gpu_tensor *prelude_cur;
    p36_gpu_tensor *blocks_normed;     /* [4, cap, n_embd] */
    p36_gpu_tensor *bank_normed;       /* [4, cap, n_embd] */
    p36_gpu_tensor *msg_buf;           /* [4, cap, n_embd] */
    p36_gpu_tensor *msg_view[4];
    p36_gpu_tensor *msg_view_12;       /* [2, cap, n_embd] view of slices 1..2 */
    p36_gpu_tensor *attn_in_buf;       /* [3, cap, n_embd] */
    p36_gpu_tensor *attn_in_view[3];
    p36_gpu_tensor *ctrl_in;           /* [cap, 2 * n_embd] */
    p36_gpu_tensor *ctrl_h_buf;        /* [3, cap, 64] contiguous */
    p36_gpu_tensor *ctrl_h[3];         /* 3x [cap, 64] views for parallel Q/K/V */
    p36_gpu_tensor *ctrl_out_buf;      /* [4, cap, n_embd] contiguous */
    p36_gpu_tensor *ctrl_out[4];       /* [cap, n_embd] views */
    p36_gpu_tensor *norm_buf;          /* [3, cap, n_embd] contiguous */
    p36_gpu_tensor *norm[3];           /* [cap, n_embd] views */
    p36_gpu_tensor *q8_buf;            /* [3, cap, q8_k(n_embd)] contiguous */
    p36_gpu_tensor *q8[3];             /* [cap, q8_k(n_embd)] views */
    p36_gpu_tensor *q_buf;             /* [cap, 3072] */
    p36_gpu_tensor *k_buf;             /* [cap, 1024] */
    p36_gpu_tensor *v_buf;             /* [cap, 1024] */
    p36_gpu_tensor *r_buf;             /* [cap, 384] */
    p36_gpu_tensor *sinks_buf;         /* [cap, 24] */
    p36_gpu_tensor *gate_buf;          /* [cap, 3072] */
    p36_gpu_tensor *k_dyn;             /* [cap, 32] */
    p36_gpu_tensor *v_dyn;             /* [cap, 32] */
    p36_gpu_tensor *attn_out;          /* [cap, 3072] */
    p36_gpu_tensor *wo_out;            /* [cap, 2304] */
    p36_gpu_tensor *swa_tmp_k;         /* [cap] KV rows, same format as kv_k/kv_v (prefill SWA staging) */
    p36_gpu_tensor *swa_tmp_v;         /* [cap] KV rows, same format as kv_k/kv_v (prefill SWA staging) */
    p36_gpu_tensor *router_logits;     /* [cap, 128] */
    p36_gpu_tensor *selected;          /* [cap, 8] u32 (host-visible) */
    p36_gpu_tensor *router_w;          /* [cap, 8] f32 */
    p36_gpu_tensor *moe_mid;           /* [cap * 8, 1152] */
    p36_gpu_tensor *moe_down;          /* [cap * 8, 2304] */
    p36_gpu_tensor *moe_out;           /* [cap, 2304] */
} p36_inkling2_scratch;

typedef struct {
    uint32_t prefill_cap;
    uint32_t full_kv_cap;
    uint32_t full_kv_init_cap;
    uint32_t full_kv_limit;
    uint32_t full_kv_layer_cap[P36_INK_MAX_LOGICAL];
    uint32_t swa_kv_cap;
    p36_gpu_tensor *kv_k[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *kv_v[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_k[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_v[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_attn_post[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_ffn_post[P36_INK_MAX_LOGICAL];
    bool is_swa_logical[P36_INK_MAX_LOGICAL];
    uint32_t n_logical;

    p36_inkling2_scratch decode;       /* permanent cap=1 (~0.3 MiB, zero false aliasing) */
    p36_inkling2_scratch prefill;      /* lazy aliased slab (freed on decode/reset) */
} p36_inkling2_runtime;

/* p36_ink_kv_mode() and p36_ink_kv_row_bytes() are defined in core_04_think_mode_for_context.inc. */

static inline uint64_t p36_ink_align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

static void p36_inkling2_scratch_free(p36_inkling2_scratch *sc) {
    if (!sc) return;
    for (int i = 0; i < 4; i++) {
        p36_gpu_tensor_free(sc->msg_view[i]);
        p36_gpu_tensor_free(sc->ctrl_out[i]);
    }
    p36_gpu_tensor_free(sc->msg_view_12);
    for (int i = 0; i < 3; i++) {
        p36_gpu_tensor_free(sc->attn_in_view[i]);
        p36_gpu_tensor_free(sc->ctrl_h[i]);
        p36_gpu_tensor_free(sc->norm[i]);
        p36_gpu_tensor_free(sc->q8[i]);
    }
    p36_gpu_tensor_free(sc->embed_hidden);
    p36_gpu_tensor_free(sc->out_norm);
    p36_gpu_tensor_free(sc->cur);
    p36_gpu_tensor_free(sc->ffn_inp);
    p36_gpu_tensor_free(sc->prelude_cur);
    p36_gpu_tensor_free(sc->blocks_normed);
    p36_gpu_tensor_free(sc->bank_normed);
    p36_gpu_tensor_free(sc->msg_buf);
    p36_gpu_tensor_free(sc->attn_in_buf);
    p36_gpu_tensor_free(sc->ctrl_in);
    p36_gpu_tensor_free(sc->ctrl_h_buf);
    p36_gpu_tensor_free(sc->ctrl_out_buf);
    p36_gpu_tensor_free(sc->norm_buf);
    p36_gpu_tensor_free(sc->q8_buf);
    p36_gpu_tensor_free(sc->q_buf);
    p36_gpu_tensor_free(sc->k_buf);
    p36_gpu_tensor_free(sc->v_buf);
    p36_gpu_tensor_free(sc->r_buf);
    p36_gpu_tensor_free(sc->sinks_buf);
    p36_gpu_tensor_free(sc->gate_buf);
    p36_gpu_tensor_free(sc->k_dyn);
    p36_gpu_tensor_free(sc->v_dyn);
    p36_gpu_tensor_free(sc->attn_out);
    p36_gpu_tensor_free(sc->wo_out);
    p36_gpu_tensor_free(sc->swa_tmp_k);
    p36_gpu_tensor_free(sc->swa_tmp_v);
    p36_gpu_tensor_free(sc->router_logits);
    p36_gpu_tensor_free(sc->selected);
    p36_gpu_tensor_free(sc->router_w);
    p36_gpu_tensor_free(sc->moe_mid);
    p36_gpu_tensor_free(sc->moe_down);
    p36_gpu_tensor_free(sc->moe_out);
    p36_gpu_tensor_free(sc->embed_stage);
    p36_gpu_tensor_free(sc->slab);
    memset(sc, 0, sizeof(*sc));
}

static bool p36_inkling2_scratch_init(p36_inkling2_scratch *sc, uint32_t cap, bool aliased) {
    memset(sc, 0, sizeof(*sc));
    const uint32_t D = 2304u;
    const uint32_t Q = 3072u;
    const uint32_t KV = 1024u;
    const uint64_t tok_embd_bytes = (uint64_t)cap * D * sizeof(float);
    const uint64_t q8_bytes = (uint64_t)cap * (D / 256u) * P36_VK_Q8_K_BYTES;
    const uint64_t h_slice_bytes = (uint64_t)cap * 64u * sizeof(float);
    const uint64_t q_bytes = (uint64_t)cap * Q * sizeof(float);
    const uint64_t kv_f32_bytes = (uint64_t)cap * KV * sizeof(float);
    const uint64_t kv_cache_bytes = (uint64_t)cap * p36_ink_kv_row_bytes();
    const uint64_t r_bytes = (uint64_t)cap * 384u * sizeof(float);
    const uint64_t sinks_bytes = (uint64_t)cap * 24u * sizeof(float);
    const uint64_t dyn_bytes = (uint64_t)cap * 32u * sizeof(float);
    const uint64_t rlog_bytes = (uint64_t)cap * 128u * sizeof(float);
    const uint64_t rw_bytes = (uint64_t)cap * 8u * sizeof(float);
    const uint64_t moe_mid_bytes = (uint64_t)cap * 8u * 1152u * sizeof(float);
    const uint64_t moe_down_bytes = (uint64_t)cap * 8u * D * sizeof(float);

    sc->cap = cap;
    sc->selected = p36_gpu_tensor_alloc((uint64_t)cap * 8u * sizeof(uint32_t));
    if (!sc->selected) goto fail;
    if (aliased) {
        sc->embed_stage = p36_gpu_tensor_alloc(tok_embd_bytes);
        if (!sc->embed_stage) goto fail;

        /* Region A: persistent across layers/passes within a forward call. */
        uint64_t off = 0;
        uint64_t o_cur = off;           off += p36_ink_align256(tok_embd_bytes);
        uint64_t o_prelude = off;       off += p36_ink_align256(tok_embd_bytes);
        uint64_t o_blocks = off;        off += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_bank = off;          off += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_ffn_inp = off;       off += p36_ink_align256(tok_embd_bytes);
        uint64_t reg_b = off;

        /* Region B: phase-aliased workspace.
         * - norm_buf[0..2] sits at reg_b (embed_hidden, out_norm, ctrl_in alias reg_b).
         * - q8_buf and msg_buf follow norm_buf (live through pre-attn & ctrl_ffn, dead during MoE).
         * - Sub-phase 1 (attn_in_buf + ctrl_out_buf + ctrl_h_buf) and Sub-phase 2 (Q/K/V/Attn/wo/swa_tmp)
         *   do not overlap and share b3.
         * - Sub-phase 3 (MoE: router_logits, router_w, moe_mid, moe_down, moe_out) starts right
         *   after norm[0] (reg_b + tok_embd_bytes), since norm[1..2]/q8/msg/attn are dead. */
        uint64_t o_norm = reg_b;
        uint64_t b1 = reg_b + p36_ink_align256(3u * tok_embd_bytes);
        uint64_t o_q8 = b1;             b1 += p36_ink_align256(3u * q8_bytes);
        uint64_t o_msg = b1;            b1 += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t b3 = b1;

        uint64_t p1 = b3;
        uint64_t o_attn_in = p1;        p1 += p36_ink_align256(3u * tok_embd_bytes);
        uint64_t o_ctrl_out = p1;       p1 += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_ctrl_h = p1;         p1 += p36_ink_align256(3u * h_slice_bytes);

        uint64_t p2 = b3;
        uint64_t o_q = p2;              p2 += p36_ink_align256(q_bytes);
        uint64_t o_k = p2;              p2 += p36_ink_align256(kv_f32_bytes);
        uint64_t o_v = p2;              p2 += p36_ink_align256(kv_f32_bytes);
        uint64_t o_r = p2;              p2 += p36_ink_align256(r_bytes);
        uint64_t o_sinks = p2;          p2 += p36_ink_align256(sinks_bytes);
        uint64_t o_gate = p2;           p2 += p36_ink_align256(q_bytes);
        uint64_t o_k_dyn = p2;          p2 += p36_ink_align256(dyn_bytes);
        uint64_t o_v_dyn = p2;          p2 += p36_ink_align256(dyn_bytes);
        uint64_t o_attn_out = p2;       p2 += p36_ink_align256(q_bytes);
        uint64_t o_wo_out = p2;         p2 += p36_ink_align256(tok_embd_bytes);
        uint64_t o_swa_k = p2;          p2 += p36_ink_align256(kv_cache_bytes);
        uint64_t o_swa_v = p2;          p2 += p36_ink_align256(kv_cache_bytes);

        uint64_t p3 = reg_b + p36_ink_align256(tok_embd_bytes);
        uint64_t o_rlog = p3;           p3 += p36_ink_align256(rlog_bytes);
        uint64_t o_rw = p3;             p3 += p36_ink_align256(rw_bytes);
        uint64_t o_moe_mid = p3;        p3 += p36_ink_align256(moe_mid_bytes);
        uint64_t o_moe_down = p3;       p3 += p36_ink_align256(moe_down_bytes);
        uint64_t o_moe_out = p3;        p3 += p36_ink_align256(tok_embd_bytes);

        uint64_t slab_bytes = p1;
        if (p2 > slab_bytes) slab_bytes = p2;
        if (p3 > slab_bytes) slab_bytes = p3;

        sc->slab = p36_gpu_tensor_alloc_scratch(slab_bytes);
        if (!sc->slab) goto fail;

        sc->cur = p36_gpu_tensor_view(sc->slab, o_cur, tok_embd_bytes);
        sc->prelude_cur = p36_gpu_tensor_view(sc->slab, o_prelude, tok_embd_bytes);
        sc->blocks_normed = p36_gpu_tensor_view(sc->slab, o_blocks, 4u * tok_embd_bytes);
        sc->bank_normed = p36_gpu_tensor_view(sc->slab, o_bank, 4u * tok_embd_bytes);
        sc->ffn_inp = p36_gpu_tensor_view(sc->slab, o_ffn_inp, tok_embd_bytes);

        sc->embed_hidden = p36_gpu_tensor_view(sc->slab, reg_b, tok_embd_bytes);
        sc->out_norm = p36_gpu_tensor_view(sc->slab, reg_b, tok_embd_bytes);
        sc->ctrl_in = p36_gpu_tensor_view(sc->slab, reg_b, 2u * tok_embd_bytes);
        sc->norm_buf = p36_gpu_tensor_view(sc->slab, o_norm, 3u * tok_embd_bytes);
        sc->q8_buf = p36_gpu_tensor_view(sc->slab, o_q8, 3u * q8_bytes);
        sc->msg_buf = p36_gpu_tensor_view(sc->slab, o_msg, 4u * tok_embd_bytes);

        sc->attn_in_buf = p36_gpu_tensor_view(sc->slab, o_attn_in, 3u * tok_embd_bytes);
        sc->ctrl_out_buf = p36_gpu_tensor_view(sc->slab, o_ctrl_out, 4u * tok_embd_bytes);
        sc->ctrl_h_buf = p36_gpu_tensor_view(sc->slab, o_ctrl_h, 3u * h_slice_bytes);

        sc->q_buf = p36_gpu_tensor_view(sc->slab, o_q, q_bytes);
        sc->k_buf = p36_gpu_tensor_view(sc->slab, o_k, kv_f32_bytes);
        sc->v_buf = p36_gpu_tensor_view(sc->slab, o_v, kv_f32_bytes);
        sc->r_buf = p36_gpu_tensor_view(sc->slab, o_r, r_bytes);
        sc->sinks_buf = p36_gpu_tensor_view(sc->slab, o_sinks, sinks_bytes);
        sc->gate_buf = p36_gpu_tensor_view(sc->slab, o_gate, q_bytes);
        sc->k_dyn = p36_gpu_tensor_view(sc->slab, o_k_dyn, dyn_bytes);
        sc->v_dyn = p36_gpu_tensor_view(sc->slab, o_v_dyn, dyn_bytes);
        sc->attn_out = p36_gpu_tensor_view(sc->slab, o_attn_out, q_bytes);
        sc->wo_out = p36_gpu_tensor_view(sc->slab, o_wo_out, tok_embd_bytes);
        sc->swa_tmp_k = p36_gpu_tensor_view(sc->slab, o_swa_k, kv_cache_bytes);
        sc->swa_tmp_v = p36_gpu_tensor_view(sc->slab, o_swa_v, kv_cache_bytes);

        sc->router_logits = p36_gpu_tensor_view(sc->slab, o_rlog, rlog_bytes);
        sc->router_w = p36_gpu_tensor_view(sc->slab, o_rw, rw_bytes);
        sc->moe_mid = p36_gpu_tensor_view(sc->slab, o_moe_mid, moe_mid_bytes);
        sc->moe_down = p36_gpu_tensor_view(sc->slab, o_moe_down, moe_down_bytes);
        sc->moe_out = p36_gpu_tensor_view(sc->slab, o_moe_out, tok_embd_bytes);
    } else {
        /* Separate tiny allocations for decode (cap=1, ~0.3 MiB total) so the
         * Vulkan hazard tracker never sees false aliasing between concurrent ops. */
        sc->embed_hidden = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->out_norm = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->cur = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->ffn_inp = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->prelude_cur = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->blocks_normed = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->bank_normed = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->msg_buf = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->attn_in_buf = p36_gpu_tensor_alloc_scratch(3u * tok_embd_bytes);
        sc->ctrl_in = p36_gpu_tensor_alloc_scratch(2u * tok_embd_bytes);
        sc->ctrl_out_buf = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->ctrl_h_buf = p36_gpu_tensor_alloc_scratch(3u * h_slice_bytes);
        sc->norm_buf = p36_gpu_tensor_alloc_scratch(3u * tok_embd_bytes);
        sc->q8_buf = p36_gpu_tensor_alloc_scratch(3u * q8_bytes);
        sc->q_buf = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->k_buf = p36_gpu_tensor_alloc_scratch(kv_f32_bytes);
        sc->v_buf = p36_gpu_tensor_alloc_scratch(kv_f32_bytes);
        sc->r_buf = p36_gpu_tensor_alloc_scratch(r_bytes);
        sc->sinks_buf = p36_gpu_tensor_alloc_scratch(sinks_bytes);
        sc->gate_buf = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->k_dyn = p36_gpu_tensor_alloc_scratch(dyn_bytes);
        sc->v_dyn = p36_gpu_tensor_alloc_scratch(dyn_bytes);
        sc->attn_out = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->wo_out = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->router_logits = p36_gpu_tensor_alloc_scratch(rlog_bytes);
        sc->router_w = p36_gpu_tensor_alloc_scratch(rw_bytes);
        sc->moe_mid = p36_gpu_tensor_alloc_scratch(moe_mid_bytes);
        sc->moe_down = p36_gpu_tensor_alloc_scratch(moe_down_bytes);
        sc->moe_out = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
    }

    if (!sc->embed_hidden || !sc->out_norm || !sc->cur || !sc->ffn_inp || !sc->prelude_cur ||
        !sc->blocks_normed || !sc->bank_normed || !sc->msg_buf || !sc->attn_in_buf ||
        !sc->ctrl_in || !sc->ctrl_out_buf || !sc->ctrl_h_buf || !sc->norm_buf || !sc->q8_buf ||
        !sc->q_buf || !sc->k_buf || !sc->v_buf || !sc->r_buf || !sc->sinks_buf ||
        !sc->gate_buf || !sc->k_dyn || !sc->v_dyn || !sc->attn_out || !sc->wo_out ||
        !sc->router_logits || !sc->router_w || !sc->moe_mid || !sc->moe_down || !sc->moe_out ||
        (aliased && (!sc->swa_tmp_k || !sc->swa_tmp_v))) {
        goto fail;
    }

    for (int i = 0; i < 4; i++) {
        sc->msg_view[i] = p36_gpu_tensor_view(sc->msg_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->ctrl_out[i] = p36_gpu_tensor_view(sc->ctrl_out_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        if (!sc->msg_view[i] || !sc->ctrl_out[i]) goto fail;
    }
    sc->msg_view_12 = p36_gpu_tensor_view(sc->msg_buf, tok_embd_bytes, 2u * tok_embd_bytes);
    if (!sc->msg_view_12) goto fail;
    for (int i = 0; i < 3; i++) {
        sc->attn_in_view[i] = p36_gpu_tensor_view(sc->attn_in_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->ctrl_h[i] = p36_gpu_tensor_view(sc->ctrl_h_buf, (uint64_t)i * h_slice_bytes, h_slice_bytes);
        sc->norm[i] = p36_gpu_tensor_view(sc->norm_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->q8[i] = p36_gpu_tensor_view(sc->q8_buf, (uint64_t)i * q8_bytes, q8_bytes);
        if (!sc->attn_in_view[i] || !sc->ctrl_h[i] || !sc->norm[i] || !sc->q8[i]) goto fail;
    }
    return true;

fail:
    p36_inkling2_scratch_free(sc);
    return false;
}

static bool p36_inkling2_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt,
                                                   uint32_t need,
                                                   uint32_t limit,
                                                   uint32_t rows) {
    if (!rt || !rt->ink || need > limit || rows > need) return false;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    /* Full-attention KV uses 32-token contiguous blocks [slot>>5, kvh, slot&31]; align capacities to 32. */
    uint32_t need_blk = (need + 31u) & ~31u;
    uint32_t limit_blk = (limit + 31u) & ~31u;
    if (need_blk <= ink->full_kv_cap) return true;

    const uint64_t row_bytes = p36_ink_kv_row_bytes();
    uint32_t target_cap = p36_kv_next_cap(ink->full_kv_cap, need_blk, limit_blk);
    if (!target_cap) return false;
    target_cap = (target_cap + 31u) & ~31u;

    /* Free lazy prefill scratch and drain pools before growing KV to minimize peak UMA usage. */
    if (ink->prefill.cap != 0) {
        p36_gpu_synchronize();
        p36_inkling2_scratch_free(&ink->prefill);
    }
    p36_gpu_trim_scratch();

    /* Grow one full-attention layer at a time (peak extra RAM = 1 layer <= 128 MiB at 32k,
     * instead of all 8 layers = 1024 MiB). Existing KV rows remain intact on OOM. */
    uint32_t min_cap = UINT32_MAX;
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        if (ink->is_swa_logical[il]) continue;
        if (ink->full_kv_layer_cap[il] >= need_blk) {
            if (ink->full_kv_layer_cap[il] < min_cap) min_cap = ink->full_kv_layer_cap[il];
            continue;
        }
        uint32_t try_cap = target_cap;
        p36_gpu_tensor *nk = p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes);
        p36_gpu_tensor *nv = nk ? p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes) : NULL;
        if ((!nk || !nv) && try_cap > need_blk) {
            p36_gpu_tensor_free(nk);
            p36_gpu_tensor_free(nv);
            p36_gpu_trim_scratch();
            try_cap = need_blk;
            nk = p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes);
            nv = nk ? p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes) : NULL;
        }
        if (!nk || !nv) {
            p36_gpu_tensor_free(nk);
            p36_gpu_tensor_free(nv);
            fprintf(stderr,
                    "p36: inkling2 KV cache OOM growing layer %u from %u to %u tokens (%.1f MiB needed)\n",
                    il, ink->full_kv_layer_cap[il], try_cap,
                    (double)(2ull * try_cap * row_bytes) / (1024.0 * 1024.0));
            return false;
        }
        if (rows > 0) {
            uint32_t copy_rows = (rows + 31u) & ~31u;
            if (copy_rows > ink->full_kv_layer_cap[il]) copy_rows = ink->full_kv_layer_cap[il];
            uint64_t copy_bytes = (uint64_t)copy_rows * row_bytes;
            if (!p36_gpu_tensor_copy(nk, 0, ink->kv_k[il], 0, copy_bytes) ||
                !p36_gpu_tensor_copy(nv, 0, ink->kv_v[il], 0, copy_bytes) ||
                !p36_gpu_synchronize()) {
                p36_gpu_tensor_free(nk);
                p36_gpu_tensor_free(nv);
                fprintf(stderr, "p36: inkling2 KV cache copy failed growing layer %u to %u tokens\n",
                        il, try_cap);
                return false;
            }
        }
        p36_gpu_tensor_free(ink->kv_k[il]);
        p36_gpu_tensor_free(ink->kv_v[il]);
        ink->kv_k[il] = nk;
        ink->kv_v[il] = nv;
        ink->full_kv_layer_cap[il] = try_cap;
        if (try_cap < min_cap) min_cap = try_cap;
    }
    if (min_cap != UINT32_MAX) ink->full_kv_cap = min_cap;
    return true;
}

static bool p36_inkling2_vulkan_runtime_reset(p36_vulkan_runtime *rt) {
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink) return false;
    rt->inp_q8_valid = false;
    if (ink->prefill.cap != 0) {
        p36_gpu_synchronize();
        p36_inkling2_scratch_free(&ink->prefill);
        p36_gpu_trim_scratch();
    }
    {
        bool any_grown = false;
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            if (!ink->is_swa_logical[il] && ink->full_kv_layer_cap[il] > ink->full_kv_init_cap) {
                any_grown = true;
                break;
            }
        }
        if (any_grown) {
            const uint64_t kv_bytes = (uint64_t)ink->full_kv_init_cap * p36_ink_kv_row_bytes();
            p36_gpu_synchronize();
            for (uint32_t il = 0; il < ink->n_logical; il++) {
                if (ink->is_swa_logical[il] || ink->full_kv_layer_cap[il] <= ink->full_kv_init_cap) continue;
                p36_gpu_tensor_free(ink->kv_k[il]);
                p36_gpu_tensor_free(ink->kv_v[il]);
                ink->kv_k[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
                ink->kv_v[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
                if (!ink->kv_k[il] || !ink->kv_v[il]) return false;
                ink->full_kv_layer_cap[il] = ink->full_kv_init_cap;
            }
            ink->full_kv_cap = ink->full_kv_init_cap;
        }
    }
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        if (!p36_gpu_tensor_zero(ink->conv_k[il]) ||
            !p36_gpu_tensor_zero(ink->conv_v[il]) ||
            !p36_gpu_tensor_zero(ink->conv_attn_post[il]) ||
            !p36_gpu_tensor_zero(ink->conv_ffn_post[il])) {
            return false;
        }
    }
    return true;
}

static void p36_inkling2_vulkan_runtime_free(p36_vulkan_runtime *rt) {
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (ink) {
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            p36_gpu_tensor_free(ink->kv_k[il]);
            p36_gpu_tensor_free(ink->kv_v[il]);
            p36_gpu_tensor_free(ink->conv_k[il]);
            p36_gpu_tensor_free(ink->conv_v[il]);
            p36_gpu_tensor_free(ink->conv_attn_post[il]);
            p36_gpu_tensor_free(ink->conv_ffn_post[il]);
        }
        p36_inkling2_scratch_free(&ink->decode);
        p36_inkling2_scratch_free(&ink->prefill);
        free(ink);
        rt->ink = NULL;
    }
    p36_gpu_tensor_free(rt->hidden);
    p36_gpu_tensor_free(rt->embed_stage[0]);
    p36_gpu_tensor_free(rt->embed_stage[1]);
    p36_gpu_tensor_free(rt->norm);
    p36_gpu_tensor_free(rt->last_h);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    p36_gpu_tensor_free(rt->topk8);
    p36_gpu_tensor_free(rt->minp_pack);
    free(rt);
}

static p36_vulkan_runtime *p36_inkling2_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap) {
    p36_vulkan_runtime *rt = xcalloc(1, sizeof(*rt));
    p36_inkling2_runtime *ink = xcalloc(1, sizeof(*ink));
    rt->ink = ink;
    if (prefill_cap < 1u) prefill_cap = 1u;
    if (prefill_cap > 4096u) prefill_cap = 4096u;
    rt->prefill_cap = prefill_cap;
    ink->prefill_cap = prefill_cap;
    ink->full_kv_limit = (uint32_t)ctx_size;
    uint32_t init_cap = (uint32_t)ctx_size < 2048u ? (uint32_t)ctx_size : 2048u;
    ink->full_kv_init_cap = (init_cap + 31u) & ~31u;
    ink->full_kv_cap = ink->full_kv_init_cap;
    ink->swa_kv_cap = 1024u;
    ink->n_logical = 48u;

    const uint32_t D = 2304u;
    const uint32_t KV = 1024u;

    /* Common rt buffers expected by p36 session/sampling (decode-sized embed_stage: 9 KiB each) */
    rt->embed_stage[0] = p36_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    rt->embed_stage[1] = p36_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    rt->last_h = p36_gpu_tensor_alloc_scratch((uint64_t)D * sizeof(float));
    rt->logits = p36_gpu_tensor_alloc((uint64_t)201024u * sizeof(float));
    rt->top2[0] = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->top2[1] = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->topk8 = p36_gpu_tensor_alloc(16u * sizeof(float));
    rt->minp_pack = p36_gpu_tensor_alloc(((uint64_t)P36_N_VOCAB * 2u + 4u) * sizeof(uint32_t));
    if (!rt->embed_stage[0] || !rt->embed_stage[1] || !rt->last_h ||
        !rt->logits || !rt->top2[0] || !rt->top2[1] || !rt->topk8 || !rt->minp_pack) {
        goto fail;
    }

    /* Permanent decode scratch (cap=1, ~0.3 MiB); prefill scratch is allocated lazily on n_tok > 1. */
    if (!p36_inkling2_scratch_init(&ink->decode, 1u, false)) goto fail;

    /* Per-logical-layer KV cache (int8 or F16, see p36_ink_kv_row_bytes) and shortconv state (F32, 3 history slots). */
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        uint32_t ip;
        if (il < 6u) ip = il;
        else if (il < 42u) ip = 6u + ((il - 6u) % 12u);
        else ip = 18u + (il - 42u);
        bool is_swa = ((ip % 6u) != 5u);
        ink->is_swa_logical[il] = is_swa;
        uint32_t cap = is_swa ? ink->swa_kv_cap : ink->full_kv_cap;
        if (!is_swa) ink->full_kv_layer_cap[il] = cap;
        uint64_t kv_bytes = (uint64_t)cap * p36_ink_kv_row_bytes();
        ink->kv_k[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
        ink->kv_v[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
        ink->conv_k[il] = p36_gpu_tensor_alloc(3u * KV * sizeof(float));
        ink->conv_v[il] = p36_gpu_tensor_alloc(3u * KV * sizeof(float));
        ink->conv_attn_post[il] = p36_gpu_tensor_alloc(3u * D * sizeof(float));
        ink->conv_ffn_post[il] = p36_gpu_tensor_alloc(3u * D * sizeof(float));
        if (!ink->kv_k[il] || !ink->kv_v[il] || !ink->conv_k[il] || !ink->conv_v[il] ||
            !ink->conv_attn_post[il] || !ink->conv_ffn_post[il]) {
            goto fail;
        }
    }

    if (!p36_inkling2_vulkan_runtime_reset(rt)) {
        fprintf(stderr, "p36: inkling2 runtime reset failed\n");
        goto fail;
    }
    return rt;

fail:
    fprintf(stderr, "p36: inkling2 runtime alloc failed (ctx=%d prefill=%u)\n", ctx_size, prefill_cap);
    p36_inkling2_vulkan_runtime_free(rt);
    return NULL;
}

/* Build the decode kernels' F16 loop-controller weights up front (byte sizes
 * match the decode wrappers' cache keys). Failure only means decode converts
 * lazily on first use. */
static void p36_inkling2_warm_f16_weights(const p36_engine *e) {
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    if (!hp || !w || hp->loop_count <= 1) return;
    const uint64_t dr = (uint64_t)hp->n_embd * hp->loop_gate_rank * sizeof(float);
    for (uint32_t ip = hp->loop_start; ip < hp->loop_end; ip++) {
        const p36_inkling2_layer_weights *l = &w->layer[ip];
        for (int k = 0; k < 4; k++) {
            if (!l->loop_down[k] || !l->loop_forget[k] || !l->loop_gain[k]) continue;
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_down[k]->abs_offset, 2u * dr);
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_forget[k]->abs_offset, dr);
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_gain[k]->abs_offset, dr);
        }
    }
}

static bool p36_inkling2_embed_tokens_host(const p36_model *m, const p36_tensor *t,
                                           const int *tokens, uint32_t n_tok,
                                           uint32_t n_embd, uint32_t n_vocab,
                                           p36_gpu_tensor *dst) {
    float *p = p36_gpu_tensor_contents_named(dst, "submit_wait_embed_tokens");
    if (!p) return false;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] < 0 || tokens[i] >= (int)n_vocab) return false;
        float *row = p + (uint64_t)i * n_embd;
        if (!p36_tensor_row_to_float(m, t, (uint64_t)tokens[i], row, n_embd)) return false;
        if (t->hadamard_inverse) p36_hadamard_inverse_host(row, n_embd);
    }
    return true;
}

static bool p36_inkling2_control_vk(const p36_model *m,
                                    const p36_inkling2_layer_weights *l,
                                    const p36_inkling2_hparams *hp,
                                    p36_inkling2_scratch *sc,
                                    p36_gpu_tensor *out,
                                    const p36_gpu_tensor *cur,
                                    const p36_gpu_tensor *msg,
                                    int mod,
                                    uint32_t n_tok) {
    bool down_ok;
    if (n_tok <= 4u) {
        down_ok = p36_gpu_inkling2_control_prep_down_batch_tensor(
                      sc->ctrl_h[0], m->map, m->size,
                      l->loop_down[mod]->abs_offset,
                      cur, msg, n_tok, hp->n_embd, hp->loop_gate_rank,
                      hp->n_embd, hp->n_embd, hp->loop_gate_rank) != 0;
        if (down_ok) {
            return p36_gpu_inkling2_control_gate_decode_batch_tensor(
                       out, m->map, m->size,
                       l->loop_forget[mod]->abs_offset,
                       l->loop_gain[mod]->abs_offset,
                       sc->ctrl_h[0], cur, msg,
                       n_tok, hp->n_embd, hp->loop_gate_rank,
                       hp->n_embd, hp->n_embd, hp->loop_gate_rank, hp->n_embd) != 0;
        }
        return false;
    } else {
        down_ok = p36_gpu_inkling2_control_prep_tensor(sc->ctrl_in, cur, msg, n_tok, hp->n_embd) &&
                  ((n_tok >= 16u && l->loop_down[mod]->type == P36_TENSOR_F32 && (hp->loop_gate_rank % 64u) == 0u)
                       ? (p36_gpu_inkling2_f32_gemm_tensor(sc->ctrl_h[0], m->map, m->size,
                                                           l->loop_down[mod]->abs_offset,
                                                           sc->ctrl_in, 2u * hp->n_embd, hp->loop_gate_rank, n_tok) != 0)
                       : p36_gpu_tensor_matmul_scaled(m, l->loop_down[mod], sc->ctrl_in, sc->ctrl_h[0],
                                                      2u * hp->n_embd, hp->loop_gate_rank, n_tok, 1.0f));
    }
    return down_ok &&
           p36_gpu_inkling2_control_gate_tensor(out, m->map, m->size,
                                                l->loop_forget[mod]->abs_offset,
                                                l->loop_gain[mod]->abs_offset,
                                                sc->ctrl_h[0], cur, msg,
                                                n_tok, hp->n_embd, hp->loop_gate_rank);
}

/* Row-descriptor forward.  One descriptor = one session's state (KV, conv
 * histories) plus the token rows that belong to it.  Single-session prefill or
 * decode passes ONE descriptor with n_tok rows; batched decode passes N
 * descriptors with one row each (row r = scratch row r).  Every op that only
 * reads weights runs once over all rows; the five ops that read or write
 * per-session state (conv_kv_store, clip_qr, attention + SWA commit,
 * attn_post conv, ffn_post conv) run once per descriptor. */
#define P36_INK_BATCH_MAX 4u

typedef struct {
    p36_inkling2_runtime *ink;  /* this session's KV + conv state */
    uint32_t pos0;              /* position of the descriptor's first row */
    uint32_t n_tok;             /* rows in this descriptor (1 in batched decode) */
    int ghost_of;               /* -1 = live row; >= 0 = E3 filler that mirrors row ghost_of */
} p36_ink_row;

/* Per-row views of the scratch buffers that the per-descriptor ops touch. */
enum {
    P36_INK_RV_Q, P36_INK_RV_K, P36_INK_RV_V, P36_INK_RV_R, P36_INK_RV_SINKS,
    P36_INK_RV_GATE, P36_INK_RV_KDYN, P36_INK_RV_VDYN, P36_INK_RV_ATTN_OUT,
    P36_INK_RV_WO_OUT, P36_INK_RV_CUR, P36_INK_RV_FFN_INP, P36_INK_RV_MOE_OUT,
    P36_INK_RV_COUNT
};

typedef struct {
    const p36_model *m;
    const p36_inkling2_hparams *hp;
    const p36_inkling2_weights *w;
    p36_inkling2_scratch *sc;
    const p36_ink_row *row;
    uint32_t n_row;
    uint32_t n_tok;                              /* scratch rows in use */
    p36_gpu_tensor *(*rv)[P36_INK_BATCH_MAX];    /* [P36_INK_RV_*][row]; used only when n_row > 1 */
    uint32_t n_core;
    uint32_t n_blocks;
    uint32_t prelude_n_blocks;
    uint32_t bank_n;
} p36_ink_fwd;

static inline p36_gpu_tensor *p36_ink_rv(const p36_ink_fwd *f, p36_gpu_tensor *base,
                                         int kind, uint32_t r) {
    return f->n_row == 1u ? base : f->rv[kind][r];
}

/* E3 filler rows copy their live row's per-descriptor output, so the
 * row-parallel kernels see N finite rows and no session state is written twice. */
static bool p36_ink_ghost_copy(const p36_ink_fwd *f, p36_gpu_tensor *base, uint64_t row_bytes) {
    if (f->n_row <= 1u) return true;
    for (uint32_t r = 0; r < f->n_row; r++) {
        int src = f->row[r].ghost_of;
        if (src < 0) continue;
        if (!p36_gpu_tensor_copy(base, (uint64_t)r * row_bytes, base, (uint64_t)src * row_bytes, row_bytes))
            return false;
    }
    return true;
}

#define INK_CHK(expr, tag) do { if (!(expr)) { fprintf(stderr, "p36: inkling2 fail at %s (il=%u ip=%u n_tok=%u)\n", (tag), il, ip, n_tok); return false; } } while (0)

static bool p36_inkling2_layer_rows(p36_ink_fwd *f, uint32_t il) {
    const p36_model *m = f->m;
    const p36_inkling2_hparams *hp = f->hp;
    const p36_inkling2_weights *w = f->w;
    p36_inkling2_scratch *sc = f->sc;
    const uint32_t n_tok = f->n_tok;
    const uint32_t n_core = f->n_core;
    const uint32_t D = hp->n_embd;
    const uint32_t Q = hp->n_head * hp->n_head_dim;
    const uint32_t KV = hp->n_head_kv * hp->n_head_dim;
    const uint32_t state_stride = sc->cap * D;
    const float inv_sqrt_5 = 1.0f / sqrtf(5.0f);
    const float inv_sqrt_9 = 1.0f / 3.0f;
    const float attn_scale = 1.0f / sqrtf((float)hp->n_head_dim);
    uint32_t n_blocks = f->n_blocks;
    uint32_t prelude_n_blocks = f->prelude_n_blocks;
    uint32_t bank_n = f->bank_n;

    uint32_t ip;
    int pass = -1;
    if (n_core > 0 && il >= hp->loop_start && il < hp->loop_start + n_core * hp->loop_count) {
        pass = (int)((il - hp->loop_start) / n_core);
        ip = hp->loop_start + ((il - hp->loop_start) % n_core);
    } else if (n_core > 0 && il >= hp->loop_start + n_core * hp->loop_count) {
        ip = hp->loop_end + (il - (hp->loop_start + n_core * hp->loop_count));
    } else {
        ip = il;
    }

    const p36_inkling2_layer_weights *l = &w->layer[ip];
    const bool is_swa = hp->is_swa[ip];

    /* Loop boundary handling */
    if (n_core > 0 && ip == hp->loop_start && pass >= 0) {
        if (pass == 0) {
            prelude_n_blocks = n_blocks;
            INK_CHK(p36_gpu_copy_f32_tensor(sc->prelude_cur, sc->cur, n_tok * D), "prelude_copy");
        } else {
            bank_n = 0;
            for (uint32_t bi = prelude_n_blocks + 1u; bi < n_blocks; bi++) {
                uint64_t src_off = (uint64_t)bi * state_stride * sizeof(float);
                uint64_t dst_off = (uint64_t)bank_n * state_stride * sizeof(float);
                INK_CHK(p36_gpu_tensor_copy(sc->bank_normed, dst_off, sc->blocks_normed, src_off,
                                            (uint64_t)n_tok * D * sizeof(float)), "bank_copy");
                bank_n++;
            }
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                0, 0, NULL, n_tok, D, 0, 1, 0, 0,
                                                state_stride, state_stride, bank_n), "bank_push");
            bank_n++;
            n_blocks = prelude_n_blocks;
            INK_CHK(p36_gpu_copy_f32_tensor(sc->cur, sc->prelude_cur, n_tok * D), "prelude_restore");
        }
    }

    /* Compute loop messages for pass > 0 */
    if (pass > 0) {
        if (l->loop_msg_query) {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                l->loop_msg_query->abs_offset, l->loop_msg_query->bytes,
                                                sc->msg_buf, n_tok, D, bank_n, 0, 4, 0,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg");
        } else {
            uint32_t row = 2u * (ip - hp->loop_start);
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_res_query->abs_offset, w->loop_res_query->bytes,
                                                sc->msg_view[0], n_tok, D, bank_n, 0, 1, row,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg0");
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_res_query->abs_offset, w->loop_res_query->bytes,
                                                sc->msg_view[3], n_tok, D, bank_n, 0, 1, row + 1u,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg3");
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_kv_res_query->abs_offset, w->loop_kv_res_query->bytes,
                                                sc->msg_view_12, n_tok, D, bank_n, 0, 2, row,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg12");
        }
    }

    /* Zero-copy inpSA: sc->cur is untouched until FFN mix overwrites sc->cur */
    p36_gpu_tensor *inp_sa_t = sc->cur;

    /* Depth-residual mix + loop control + RMSNorm + Q8_K for attention inputs */
    p36_gpu_tensor *n_in[3];
    p36_gpu_tensor *q8_in[3];
    if (is_swa && pass <= 0 && l->attn_res_query) {
        /* Fused mix + RMSNorm + Q8_K (1 dispatch instead of 3!) */
        INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                 l->attn_res_query->abs_offset, l->attn_res_query->bytes,
                                                 l->attn_norm->abs_offset,
                                                 sc->norm[0], sc->q8[0], n_tok, D, n_blocks, 1,
                                                 state_stride, hp->rms_eps), "attn_mix_norm_q8");
        n_in[0] = n_in[1] = n_in[2] = sc->norm[0];
        q8_in[0] = q8_in[1] = q8_in[2] = sc->q8[0];
    } else {
        p36_gpu_tensor *inp[3] = { inp_sa_t, inp_sa_t, inp_sa_t };
        if (l->attn_res_query) {
            uint32_t n_q = is_swa ? 1u : 3u;
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                l->attn_res_query->abs_offset, l->attn_res_query->bytes,
                                                sc->attn_in_buf, n_tok, D, n_blocks, 1, n_q, 0,
                                                state_stride, state_stride, 0xffffffffu), "attn_mix");
            if (is_swa) {
                inp[0] = inp[1] = inp[2] = sc->attn_in_view[0];
            } else {
                inp[0] = sc->attn_in_view[0];
                inp[1] = sc->attn_in_view[1];
                inp[2] = sc->attn_in_view[2];
            }
        }
        if (pass > 0) {
            if (n_tok <= 4u) {
                /* Fused 3-way Q/K/V loop controllers (1..4 rows): 2 dispatches instead of 6! */
                uint32_t cur_str = is_swa ? 0u : state_stride;
                uint32_t h_str = sc->cap * 64u;
                const p36_gpu_tensor *ctrl_cur = is_swa ? inp[0] : sc->attn_in_buf;
                INK_CHK(p36_gpu_inkling2_control_prep_down3_batch_tensor(
                            sc->ctrl_h_buf, m->map, m->size,
                            l->loop_down[0]->abs_offset, l->loop_down[1]->abs_offset, l->loop_down[2]->abs_offset,
                            ctrl_cur, sc->msg_buf, n_tok, D, hp->loop_gate_rank,
                            cur_str, state_stride, h_str,
                            D, D, hp->loop_gate_rank), "ctrl_pd3");
                INK_CHK(p36_gpu_inkling2_control_gate3_decode_batch_tensor(
                            sc->ctrl_out_buf, m->map, m->size,
                            l->loop_forget[0]->abs_offset, l->loop_gain[0]->abs_offset,
                            l->loop_forget[1]->abs_offset, l->loop_gain[1]->abs_offset,
                            l->loop_forget[2]->abs_offset, l->loop_gain[2]->abs_offset,
                            sc->ctrl_h_buf, ctrl_cur, sc->msg_buf, n_tok, D, hp->loop_gate_rank,
                            cur_str, state_stride, h_str, state_stride,
                            D, D, hp->loop_gate_rank, D), "ctrl_g3");
                inp[0] = sc->ctrl_out[0];
                inp[1] = sc->ctrl_out[1];
                inp[2] = sc->ctrl_out[2];
            } else {
                for (int j = 0; j < 3; j++) {
                    INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[j], inp[j], sc->msg_view[j], j, n_tok), "ctrl_qkv");
                    inp[j] = sc->ctrl_out[j];
                }
            }
        }
        if (is_swa && pass <= 0) {
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], sc->q8[0], inp[0],
                                                         m->map, m->size, l->attn_norm->abs_offset,
                                                         D, n_tok, hp->rms_eps), "attn_norm_q8_swa");
            n_in[0] = n_in[1] = n_in[2] = sc->norm[0];
            q8_in[0] = q8_in[1] = q8_in[2] = sc->q8[0];
        } else if (n_tok == 1u) {
            const p36_tensor *nw[3] = {
                is_swa ? l->attn_norm : l->attn_q_inp_norm,
                is_swa ? l->attn_norm : l->attn_k_inp_norm,
                is_swa ? l->attn_norm : l->attn_v_inp_norm,
            };
            p36_gpu_tensor *inp_base = (pass > 0) ? sc->ctrl_out_buf : sc->attn_in_buf;
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k3_tensor(
                        sc->norm_buf, sc->q8_buf, inp_base, m->map, m->size,
                        nw[0]->abs_offset, nw[1]->abs_offset, nw[2]->abs_offset,
                        D, state_stride, sc->cap * (D / 256u), hp->rms_eps), "attn_norm_q8_3");
            for (int j = 0; j < 3; j++) {
                n_in[j] = sc->norm[j];
                q8_in[j] = sc->q8[j];
            }
        } else {
            const p36_tensor *nw[3] = {
                is_swa ? l->attn_norm : l->attn_q_inp_norm,
                is_swa ? l->attn_norm : l->attn_k_inp_norm,
                is_swa ? l->attn_norm : l->attn_v_inp_norm,
            };
            for (int j = 0; j < 3; j++) {
                INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[j], sc->q8[j], inp[j],
                                                             m->map, m->size, nw[j]->abs_offset,
                                                             D, n_tok, hp->rms_eps), "attn_norm_q8_3");
                n_in[j] = sc->norm[j];
                q8_in[j] = sc->q8[j];
            }
        }
    }

    /* Attention projections */
    bool fused_gate = false;
    if (n_tok <= 4u &&
        l->attn_q->type == P36_TENSOR_Q4_K && l->attn_k->type == P36_TENSOR_Q4_K &&
        l->attn_v->type == P36_TENSOR_Q4_K && l->attn_rel->type == P36_TENSOR_Q4_K &&
        p36_gpu_inkling2_qkv_rel_q4k_decode_batch_tensor(sc->q_buf, sc->k_buf, sc->v_buf, sc->r_buf,
                                                         m->map, m->size,
                                                         l->attn_q->abs_offset, l->attn_k->abs_offset,
                                                         l->attn_v->abs_offset, l->attn_rel->abs_offset,
                                                         q8_in[0], q8_in[1], q8_in[2],
                                                         n_tok, D, Q, KV, KV, hp->n_head * hp->n_relative,
                                                         (D / 256u) * 74u, Q, KV, KV, hp->n_head * hp->n_relative)) {
        /* Fused 0%-tail Q4_K decode: Q + K + V + rel in 1 dispatch! (-144 disp/tok) */
    } else if (n_tok == 1u &&
        l->attn_q->type == P36_TENSOR_Q6_K && l->attn_k->type == P36_TENSOR_Q6_K &&
        l->attn_v->type == P36_TENSOR_Q6_K && l->attn_rel->type == P36_TENSOR_Q6_K &&
        p36_gpu_inkling2_qkv_rel_q6k_decode_tensor(sc->q_buf, sc->k_buf, sc->v_buf, sc->r_buf,
                                                   m->map, m->size,
                                                   l->attn_q->abs_offset, l->attn_k->abs_offset,
                                                   l->attn_v->abs_offset, l->attn_rel->abs_offset,
                                                   q8_in[0], q8_in[1], q8_in[2],
                                                   D, Q, KV, KV, hp->n_head * hp->n_relative)) {
        /* Fused 0%-tail Q6_K decode: Q + K + V + rel in 1 dispatch! (-144 disp/tok) */
    } else {
        if (n_tok <= 4u &&
            l->attn_q->type == P36_TENSOR_Q8_0 && l->attn_gate->type == P36_TENSOR_Q8_0 &&
            p36_gpu_matmul_q8_0_f32b_pair_batch(sc->q_buf, sc->gate_buf, m->map, m->size,
                                                l->attn_q->abs_offset, l->attn_gate->abs_offset,
                                                n_in[0], n_tok, D, Q, Q, 1.0f, 1.0f, D, Q, Q)) {
            fused_gate = true;
        } else {
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, n_in[0], q8_in[0], sc->q_buf, D, Q, n_tok, 1.0f), "attn_q");
        }
        if (n_tok <= 4u && n_in[1] == n_in[2] &&
            l->attn_k->type == P36_TENSOR_Q8_0 && l->attn_v->type == P36_TENSOR_Q8_0 &&
            p36_gpu_matmul_q8_0_f32b_pair_batch(sc->k_buf, sc->v_buf, m->map, m->size,
                                                l->attn_k->abs_offset, l->attn_v->abs_offset,
                                                n_in[1], n_tok, D, KV, KV, 1.0f, 1.0f, D, KV, KV)) {
            /* Fused Q8_0 pair: attn_k + attn_v on SWA pass 0 */
        } else {
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, n_in[1], q8_in[1], sc->k_buf, D, KV, n_tok, 1.0f), "attn_k");
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, n_in[2], q8_in[2], sc->v_buf, D, KV, n_tok, 1.0f), "attn_v");
        }
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_rel, n_in[0], q8_in[0], sc->r_buf, D, hp->n_head * hp->n_relative, n_tok, 1.0f), "attn_rel");
    }
    if (fused_gate) {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_sink_proj, n_in[0], q8_in[0], sc->sinks_buf, D, hp->n_head, n_tok, 1.0f), "attn_sink");
    } else if (n_tok <= 4u &&
        l->attn_gate->type == P36_TENSOR_Q8_0 && l->attn_sink_proj->type == P36_TENSOR_Q8_0 &&
        p36_gpu_matmul_q8_0_f32b_pair_batch(sc->gate_buf, sc->sinks_buf, m->map, m->size,
                                            l->attn_gate->abs_offset, l->attn_sink_proj->abs_offset,
                                            n_in[0], n_tok, D, Q, hp->n_head,
                                            1.0f, 1.0f, D, Q, hp->n_head)) {
        /* Fused Q8_0 pair: attn_gate + attn_sink_proj in 1 dispatch! (-48 disp/tok) */
    } else {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_gate, n_in[0], q8_in[0], sc->gate_buf, D, Q, n_tok, 1.0f), "attn_gate");
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_sink_proj, n_in[0], q8_in[0], sc->sinks_buf, D, hp->n_head, n_tok, 1.0f), "attn_sink");
    }
    if (!is_swa) {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k_conv_proj, n_in[1], q8_in[1], sc->k_dyn, D, hp->n_conv * hp->n_head_kv, n_tok, 1.0f), "k_dyn");
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v_conv_proj, n_in[2], q8_in[2], sc->v_dyn, D, hp->n_conv * hp->n_head_kv, n_tok, 1.0f), "v_dyn");
    }

    /* Per-descriptor: K/V short-conv + KV store, Q/R clip, attention, SWA commit.
     * These read or write the session's own state at the session's own position. */
    const float kv_conv_scale = is_swa ? inv_sqrt_5 : inv_sqrt_9;
    const bool batch_clip = (n_tok >= 2u && n_tok <= 4u && f->n_row == n_tok);
    if (batch_clip) {
        uint32_t pos_arr[4] = { 0, 0, 0, 0 };
        for (uint32_t r = 0; r < n_tok; r++) {
            uint32_t src_r = (f->row[r].ghost_of >= 0) ? (uint32_t)f->row[r].ghost_of : r;
            pos_arr[r] = f->row[src_r].pos0;
        }
        INK_CHK(p36_gpu_inkling2_clip_qr_batch_tensor(sc->q_buf, sc->r_buf, m->map, m->size,
                                                      l->attn_q_clip->abs_offset, l->attn_q_clip->bytes,
                                                      l->attn_rel_clip->abs_offset, l->attn_rel_clip->bytes,
                                                      hp->n_head, n_tok, pos_arr, is_swa ? 0u : 1u,
                                                      hp->qk_clip, hp->rel_clip,
                                                      hp->log_scale_floor, hp->log_scale_alpha), "clip_qr_b");
    }
    for (uint32_t r = 0; r < f->n_row; r++) {
        const p36_ink_row *rd = &f->row[r];
        if (rd->ghost_of >= 0) continue;
        p36_inkling2_runtime *ink = rd->ink;
        const uint32_t rn = rd->n_tok;
        const uint32_t pos0 = rd->pos0;
        const uint32_t kv_cap = is_swa ? ink->swa_kv_cap : ink->full_kv_cap;
        p36_gpu_tensor *q_r = p36_ink_rv(f, sc->q_buf, P36_INK_RV_Q, r);
        p36_gpu_tensor *k_r = p36_ink_rv(f, sc->k_buf, P36_INK_RV_K, r);
        p36_gpu_tensor *v_r = p36_ink_rv(f, sc->v_buf, P36_INK_RV_V, r);
        p36_gpu_tensor *r_r = p36_ink_rv(f, sc->r_buf, P36_INK_RV_R, r);
        p36_gpu_tensor *sinks_r = p36_ink_rv(f, sc->sinks_buf, P36_INK_RV_SINKS, r);
        p36_gpu_tensor *gate_r = p36_ink_rv(f, sc->gate_buf, P36_INK_RV_GATE, r);
        p36_gpu_tensor *kdyn_r = p36_ink_rv(f, sc->k_dyn, P36_INK_RV_KDYN, r);
        p36_gpu_tensor *vdyn_r = p36_ink_rv(f, sc->v_dyn, P36_INK_RV_VDYN, r);
        p36_gpu_tensor *ao_r = p36_ink_rv(f, sc->attn_out, P36_INK_RV_ATTN_OUT, r);

        /* Fused K/V short-conv + K clip + V rmsnorm + F16 KV store (1 dispatch instead of 3!)
         * For SWA prefill (rn > 1), stage new chunk in swa_tmp_k/v so swa_kv_cap=1024
         * ring slots aren't overwritten before attn_prefill reads past keys. */
        const bool swa_stage = is_swa && (rn > 1u);
        INK_CHK(p36_gpu_inkling2_conv_kv_store_tensor(k_r, v_r, m->map, m->size,
                                                      l->attn_k_conv->abs_offset, l->attn_v_conv->abs_offset,
                                                      ink->conv_k[il], ink->conv_v[il],
                                                      is_swa ? NULL : kdyn_r, is_swa ? NULL : vdyn_r,
                                                      swa_stage ? sc->swa_tmp_k : ink->kv_k[il],
                                                      swa_stage ? sc->swa_tmp_v : ink->kv_v[il],
                                                      hp->n_head_kv, rn,
                                                      swa_stage ? 0u : pos0,
                                                      kv_cap,
                                                      swa_stage ? 2u : (is_swa ? 1u : 0u),
                                                      kv_conv_scale, hp->qk_clip), "conv_kv");

        /* Fused Q clip + R clip (1 dispatch instead of 2!) */
        if (!batch_clip) {
            INK_CHK(p36_gpu_inkling2_clip_qr_tensor(q_r, r_r, m->map, m->size,
                                                    l->attn_q_clip->abs_offset, l->attn_q_clip->bytes,
                                                    l->attn_rel_clip->abs_offset, l->attn_rel_clip->bytes,
                                                    hp->n_head, rn, pos0, is_swa ? 0u : 1u,
                                                    hp->qk_clip, hp->rel_clip,
                                                    hp->log_scale_floor, hp->log_scale_alpha), "clip_qr");
        }

        /* FlashAttention + fused sigmoid gate */
        if (!batch_clip) {
            INK_CHK(p36_gpu_inkling2_attn_tensor(ao_r, q_r, r_r,
                                                 m->map, m->size, l->attn_rel_bias->abs_offset, l->attn_rel_bias->bytes,
                                                 sinks_r, gate_r, ink->kv_k[il], ink->kv_v[il],
                                                 swa_stage ? sc->swa_tmp_k : NULL, swa_stage ? sc->swa_tmp_v : NULL,
                                                 hp->n_head, hp->n_head_kv, rn, pos0, kv_cap,
                                                 is_swa ? 1u : 0u, hp->n_relative_extent, attn_scale), "attn");
        }

        /* Commit staged SWA prefill K/V into the 1024-slot ring buffer */
        if (swa_stage) {
            /* Only the last swa_kv_cap rows of the chunk survive in the ring. For rn <= swa_kv_cap
             * (cnt == rn, src_off == 0) this is identical to the original commit. */
            uint32_t cnt = rn > ink->swa_kv_cap ? ink->swa_kv_cap : rn;
            uint32_t src_off = rn - cnt;
            uint32_t start = (pos0 + src_off) & (ink->swa_kv_cap - 1u);
            uint32_t first = ink->swa_kv_cap - start;
            if (first > cnt) first = cnt;
            uint64_t kv_row_bytes = p36_ink_kv_row_bytes();
            INK_CHK(p36_gpu_tensor_copy(ink->kv_k[il], (uint64_t)start * kv_row_bytes,
                                        sc->swa_tmp_k, (uint64_t)src_off * kv_row_bytes, (uint64_t)first * kv_row_bytes), "swa_commit_k1");
            INK_CHK(p36_gpu_tensor_copy(ink->kv_v[il], (uint64_t)start * kv_row_bytes,
                                        sc->swa_tmp_v, (uint64_t)src_off * kv_row_bytes, (uint64_t)first * kv_row_bytes), "swa_commit_v1");
            if (cnt > first) {
                uint32_t second = cnt - first;
                INK_CHK(p36_gpu_tensor_copy(ink->kv_k[il], 0, sc->swa_tmp_k,
                                            (uint64_t)(src_off + first) * kv_row_bytes, (uint64_t)second * kv_row_bytes), "swa_commit_k2");
                INK_CHK(p36_gpu_tensor_copy(ink->kv_v[il], 0, sc->swa_tmp_v,
                                            (uint64_t)(src_off + first) * kv_row_bytes, (uint64_t)second * kv_row_bytes), "swa_commit_v2");
            }
        }
    }
    if (batch_clip) {
        const p36_gpu_tensor *ck[4] = { NULL, NULL, NULL, NULL };
        const p36_gpu_tensor *cv[4] = { NULL, NULL, NULL, NULL };
        uint32_t pos_a[4] = { 0, 0, 0, 0 };
        uint32_t cap_a[4] = { 0, 0, 0, 0 };
        uint32_t amask = 0u;
        for (uint32_t r = 0; r < n_tok; r++) {
            const p36_ink_row *rd = &f->row[r];
            if (rd->ghost_of >= 0) continue;
            amask |= (1u << r);
            ck[r] = rd->ink->kv_k[il];
            cv[r] = rd->ink->kv_v[il];
            pos_a[r] = rd->pos0;
            cap_a[r] = is_swa ? rd->ink->swa_kv_cap : rd->ink->full_kv_cap;
        }
        INK_CHK(p36_gpu_inkling2_attn_decode_batch_tensor(
                    sc->attn_out, sc->q_buf, sc->r_buf,
                    m->map, m->size, l->attn_rel_bias->abs_offset, l->attn_rel_bias->bytes,
                    sc->sinks_buf, sc->gate_buf, ck, cv,
                    hp->n_head, hp->n_head_kv, n_tok, pos_a, cap_a, amask,
                    is_swa ? 1u : 0u, hp->n_relative_extent, attn_scale), "attn_dec_b");
    }
    INK_CHK(p36_ink_ghost_copy(f, sc->attn_out, (uint64_t)Q * sizeof(float)), "ghost_attn");

    /* Output projection */
    if (n_tok <= 4u && l->attn_output->type == P36_TENSOR_Q4_K &&
        p36_gpu_inkling2_wo_q4k_decode_batch_tensor(sc->wo_out, m->map, m->size,
                                                    l->attn_output->abs_offset, sc->attn_out, n_tok, Q, D, Q, D)) {
        /* Direct F32->Q4_K decode: eliminates 40 quantize_q8_k dispatches + barriers/tok */
    } else {
        INK_CHK(p36_gpu_tensor_matmul_scaled(m, l->attn_output, sc->attn_out, sc->wo_out, Q, D, n_tok, 1.0f), "attn_out");
    }

    /* Block residual boundary + attn_post_conv + FFN mix (+ optional ffn_norm) */
    if (n_tok == 1u) {
        /* n_tok == 1 implies exactly one descriptor (single-session decode). */
        p36_inkling2_runtime *ink = f->row[0].ink;
        bool is_boundary = ((ip % hp->attn_res_block_size) == 0u);
        uint32_t push_slot = is_boundary ? n_blocks : 0xffffffffu;
        uint32_t has_res = is_boundary ? 0u : 1u;
        INK_CHK(p36_gpu_inkling2_post_attn_mix_tensor(sc->blocks_normed, sc->wo_out, inp_sa_t,
                                                      m->map, m->size,
                                                      l->attn_post_conv->abs_offset, ink->conv_attn_post[il],
                                                      sc->ffn_inp,
                                                      l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                      l->ffn_norm->abs_offset, pass <= 0,
                                                      pass <= 0 ? sc->norm[0] : sc->cur,
                                                      D, n_blocks, state_stride, push_slot, has_res,
                                                      inv_sqrt_5, hp->rms_eps), "post_attn_mix");
        if (is_boundary) n_blocks++;
        if (pass > 0) {
            INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[3], sc->cur, sc->msg_view[3], 3, 1u), "ctrl_ffn_1");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], NULL, sc->ctrl_out[3], m->map, m->size,
                                                         l->ffn_norm->abs_offset, D, 1u, hp->rms_eps), "ffn_norm_1");
        }
    } else {
        const bool is_boundary = ((ip % hp->attn_res_block_size) == 0u);
        if (is_boundary) {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                0, 0, NULL, n_tok, D, 0, 1, 0, 0,
                                                state_stride, state_stride, n_blocks), "blk_push");
            n_blocks++;
        }
        for (uint32_t r = 0; r < f->n_row; r++) {
            const p36_ink_row *rd = &f->row[r];
            if (rd->ghost_of >= 0) continue;
            p36_gpu_tensor *ffn_r = p36_ink_rv(f, sc->ffn_inp, P36_INK_RV_FFN_INP, r);
            p36_gpu_tensor *wo_r = p36_ink_rv(f, sc->wo_out, P36_INK_RV_WO_OUT, r);
            p36_gpu_tensor *cur_r = p36_ink_rv(f, sc->cur, P36_INK_RV_CUR, r);
            if (is_boundary) {
                INK_CHK(p36_gpu_inkling2_conv_tensor(ffn_r, wo_r, m->map, m->size,
                                                     l->attn_post_conv->abs_offset, rd->ink->conv_attn_post[il],
                                                     NULL, NULL, D, rd->n_tok, 0, 0, inv_sqrt_5), "post_conv_b");
            } else {
                INK_CHK(p36_gpu_inkling2_conv_tensor(ffn_r, wo_r, m->map, m->size,
                                                     l->attn_post_conv->abs_offset, rd->ink->conv_attn_post[il],
                                                     NULL, cur_r, D, rd->n_tok, 0, 0, inv_sqrt_5), "post_conv");
            }
        }
        INK_CHK(p36_ink_ghost_copy(f, sc->ffn_inp, (uint64_t)D * sizeof(float)), "ghost_post_conv");
        if (pass <= 0) {
            INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, sc->ffn_inp, m->map, m->size,
                                                     l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                     l->ffn_norm->abs_offset,
                                                     sc->norm[0], NULL, n_tok, D, n_blocks, 1,
                                                     state_stride, hp->rms_eps), "ffn_mix_norm");
        } else {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, sc->ffn_inp, m->map, m->size,
                                                l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                sc->cur, n_tok, D, n_blocks, 1, 1, 0,
                                                state_stride, state_stride, 0xffffffffu), "ffn_mix");
            INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[3], sc->cur, sc->msg_view[3], 3, n_tok), "ctrl_ffn");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], NULL, sc->ctrl_out[3], m->map, m->size,
                                                         l->ffn_norm->abs_offset, D, n_tok, hp->rms_eps), "ffn_norm");
        }
    }

    /* MoE router + top-k + gate_up/SITU + down + ffn_post_conv + residual add */
    if (n_tok >= 16u && l->ffn_gate_inp->type == P36_TENSOR_F32 && (hp->n_expert % 64u) == 0u) {
        INK_CHK(p36_gpu_inkling2_f32_gemm_tensor(sc->router_logits, m->map, m->size,
                                                 l->ffn_gate_inp->abs_offset,
                                                 sc->norm[0], D, hp->n_expert, n_tok), "router_gemm");
    } else {
        INK_CHK(p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp, sc->norm[0], sc->router_logits, D, hp->n_expert, n_tok, 1.0f), "router_mm");
    }
    INK_CHK(p36_gpu_inkling2_router_topk_tensor(sc->selected, sc->router_w, sc->router_logits,
                                                m->map, m->size,
                                                l->exp_probs_b ? l->exp_probs_b->abs_offset : 0,
                                                l->exp_probs_b != NULL,
                                                n_tok, hp->n_expert, hp->n_expert_used, hp->expert_weights_scale), "router_topk");
    /* The fused decode reduce+conv (n_tok == 1) reads the one descriptor's ffn_post
     * state; the multi-row path leaves conv_state unused and convolves per descriptor below. */
    if (n_tok >= 2u && n_tok <= 4u && f->n_row == n_tok) {
        p36_gpu_tensor *cs[4] = { NULL, NULL, NULL, NULL };
        for (uint32_t r = 0; r < n_tok; r++) {
            if (f->row[r].ghost_of < 0) cs[r] = f->row[r].ink->conv_ffn_post[il];
        }
        INK_CHK(p36_gpu_inkling2_moe_ffn_decode_batch_tensor(
                    sc->cur, sc->moe_mid, sc->moe_down,
                    m->map, m->size,
                    l->ffn_gate_up_exps->abs_offset, l->ffn_gate_up_exps->type, l->ffn_gate_up_exps->bytes,
                    l->ffn_gate_up_exps_scale ? l->ffn_gate_up_exps_scale->abs_offset : 0,
                    l->ffn_gate_up_exps_scale != NULL,
                    l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, l->ffn_down_exps->bytes,
                    l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0,
                    l->ffn_down_exps_scale != NULL,
                    l->ffn_post_conv->abs_offset, cs, sc->ffn_inp, inv_sqrt_5,
                    sc->norm[0], sc->selected, sc->router_w,
                    n_tok, D, hp->n_ff_exp, D, hp->n_expert, hp->n_expert_used,
                    hp->situ_beta, hp->situ_linear_beta), "moe_ffn_dec_b");
        INK_CHK(p36_ink_ghost_copy(f, sc->cur, (uint64_t)D * sizeof(float)), "ghost_conv_ffn");
    } else {
        INK_CHK(p36_gpu_inkling2_moe_ffn_tensor(n_tok == 1u ? sc->cur : sc->moe_out,
                                                sc->moe_mid, sc->moe_down,
                                                m->map, m->size,
                                                l->ffn_gate_up_exps->abs_offset, l->ffn_gate_up_exps->type, l->ffn_gate_up_exps->bytes,
                                                l->ffn_gate_up_exps_scale ? l->ffn_gate_up_exps_scale->abs_offset : 0,
                                                l->ffn_gate_up_exps_scale != NULL,
                                                l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, l->ffn_down_exps->bytes,
                                                l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0,
                                                l->ffn_down_exps_scale != NULL,
                                                l->ffn_post_conv->abs_offset, f->row[0].ink->conv_ffn_post[il], sc->ffn_inp, inv_sqrt_5,
                                                sc->norm[0], sc->selected, sc->router_w,
                                                n_tok, D, hp->n_ff_exp, D, hp->n_expert, hp->n_expert_used,
                                                hp->situ_beta, hp->situ_linear_beta), "moe_ffn");
        if (n_tok > 1u) {
            for (uint32_t r = 0; r < f->n_row; r++) {
                const p36_ink_row *rd = &f->row[r];
                if (rd->ghost_of >= 0) continue;
                p36_gpu_tensor *cur_r = p36_ink_rv(f, sc->cur, P36_INK_RV_CUR, r);
                p36_gpu_tensor *moe_r = p36_ink_rv(f, sc->moe_out, P36_INK_RV_MOE_OUT, r);
                p36_gpu_tensor *ffn_r = p36_ink_rv(f, sc->ffn_inp, P36_INK_RV_FFN_INP, r);
                INK_CHK(p36_gpu_inkling2_conv_tensor(cur_r, moe_r, m->map, m->size,
                                                     l->ffn_post_conv->abs_offset, rd->ink->conv_ffn_post[il],
                                                     NULL, ffn_r, D, rd->n_tok, 0, 0, inv_sqrt_5), "conv_ffn");
            }
            INK_CHK(p36_ink_ghost_copy(f, sc->cur, (uint64_t)D * sizeof(float)), "ghost_conv_ffn");
        }
    }

    f->n_blocks = n_blocks;
    f->prelude_n_blocks = prelude_n_blocks;
    f->bank_n = bank_n;
    return true;
}

/* Embed (+ token_embd_norm), all logical layers, final mix_norm, LM head.
 * stage: host-visible [n_tok, D] embedding stage. */
static bool p36_inkling2_forward_rows(p36_ink_fwd *f,
                                      const int *tokens,
                                      const float *embeddings,
                                      p36_gpu_tensor *stage,
                                      p36_gpu_tensor *logits_out,
                                      bool logits_all_rows) {
    const p36_model *m = f->m;
    const p36_inkling2_hparams *hp = f->hp;
    const p36_inkling2_weights *w = f->w;
    p36_inkling2_scratch *sc = f->sc;
    const uint32_t n_tok = f->n_tok;
    const uint32_t D = hp->n_embd;
    const uint32_t state_stride = sc->cap * D;

    /* 1. Embed (host mmap row lookup — avoids 248.5 MiB GPU embedding copy) + token_embd_norm */
    {
        uint32_t il = 0, ip = 0;
        if (embeddings) {
            /* Raw vision embeddings bypass token_embd_norm (matches llama-inkling2). */
            INK_CHK(p36_gpu_tensor_write(stage, 0, embeddings, (uint64_t)n_tok * D * sizeof(float)), "embed_write");
            INK_CHK(p36_gpu_copy_f32_tensor(sc->cur, stage, n_tok * D), "embed_copy_raw");
        } else {
            INK_CHK(p36_inkling2_embed_tokens_host(m, w->token_embd, tokens, n_tok, D, hp->n_vocab_padded, stage), "embed_tokens");
            INK_CHK(p36_gpu_copy_f32_tensor(sc->embed_hidden, stage, n_tok * D), "embed_copy");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->cur, NULL, sc->embed_hidden, m->map, m->size,
                                                         w->token_embd_norm->abs_offset, D, n_tok, hp->rms_eps), "tok_norm");
        }
    }

    f->n_blocks = 0;
    f->prelude_n_blocks = 0;
    f->bank_n = 0;
    f->n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;

    for (uint32_t il = 0; il < hp->n_logical_layer; il++) {
        if (!p36_inkling2_layer_rows(f, il)) return false;
    }

    /* Final fused depth-residual mix + output_norm (+ Q8_K on decode!) */
    {
        uint32_t il = hp->n_logical_layer, ip = 0;
        p36_gpu_tensor *out_q8 = (n_tok == 1u && logits_out) ? sc->q8[0] : NULL;
        INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, sc->cur, m->map, m->size,
                                                 w->output_res_query->abs_offset, w->output_res_query->bytes,
                                                 w->output_norm->abs_offset,
                                                 sc->out_norm, out_q8, n_tok, D, f->n_blocks, 1,
                                                 state_stride, hp->rms_eps), "out_mix_norm");

        /* Final LM head projection + softcapping */
        if (logits_out) {
            p36_gpu_tensor *last = NULL;
            const p36_gpu_tensor *out_in = sc->out_norm;
            uint32_t rows = n_tok;
            if (!logits_all_rows && n_tok > 1u) {
                last = p36_gpu_tensor_view(sc->out_norm, (uint64_t)(n_tok - 1u) * D * sizeof(float), (uint64_t)D * sizeof(float));
                out_in = last;
                rows = 1u;
            }
            bool ok = out_in && (out_q8
                ? p36_gpu_tensor_matmul_q8_or_float_scaled(m, w->output, out_in, out_q8, logits_out,
                                                           D, hp->n_vocab_padded, 1u, 1.0f)
                : p36_gpu_tensor_matmul_scaled(m, w->output, out_in, logits_out,
                                               D, hp->n_vocab_padded, rows, 1.0f));
            p36_gpu_tensor_free(last);
            INK_CHK(ok, "lm_head");
            if (hp->final_logit_softcapping > 0.0f) {
                /* Rows are n_vocab_padded apart; cover every row's real
                 * vocab (the padded tail in between is capped harmlessly).
                 * rows == 1 is unchanged: exactly n_vocab_unpadded. */
                const uint32_t cap_n = (rows - 1u) * hp->n_vocab_padded + hp->n_vocab_unpadded;
                INK_CHK(p36_gpu_inkling2_softcap_tensor(logits_out, cap_n, hp->final_logit_softcapping), "softcap");
            }
        }
    }
    return true;
}

static bool p36_forward_tokens_inkling2_vulkan(p36_session *s,
                                               const int *tokens,
                                               const float *embeddings,
                                               uint32_t n_tok,
                                               uint32_t pos0,
                                               p36_gpu_tensor *logits_out,
                                               bool logits_all_rows) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    const p36_model *m = &e->model;

    if (!ink || !hp || !w || n_tok == 0 || n_tok > ink->prefill_cap) {
        fprintf(stderr, "p36: inkling2 fwd bad args n_tok=%u cap=%u\n", n_tok, ink ? ink->prefill_cap : 0u);
        return false;
    }
    if (pos0 + n_tok > ink->full_kv_cap) {
        if (!p36_inkling2_vulkan_runtime_reserve_kv(rt, pos0 + n_tok, ink->full_kv_limit, pos0)) {
            fprintf(stderr, "p36: inkling2 failed to grow full KV cache to %u\n", pos0 + n_tok);
            return false;
        }
    }
    p36_inkling2_scratch *sc;
    if (n_tok == 1u) {
        if (ink->prefill.cap != 0) {
            p36_gpu_synchronize();
            p36_inkling2_scratch_free(&ink->prefill);
            p36_gpu_trim_scratch();
        }
        sc = &ink->decode;
    } else {
        uint32_t want_cap = 64u;
        while (want_cap < n_tok && want_cap < ink->prefill_cap) want_cap <<= 1u;
        if (want_cap > ink->prefill_cap) want_cap = ink->prefill_cap;
        if (ink->prefill.cap < want_cap) {
            if (ink->prefill.cap != 0) {
                p36_gpu_synchronize();
                p36_inkling2_scratch_free(&ink->prefill);
                p36_gpu_trim_scratch();
            }
            if (!p36_inkling2_scratch_init(&ink->prefill, want_cap, true)) {
                fprintf(stderr, "p36: inkling2 prefill scratch alloc failed (cap=%u)\n", want_cap);
                return false;
            }
        }
        sc = &ink->prefill;
    }

    p36_gpu_tensor *stage;
    if (n_tok == 1u) {
        stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
    } else {
        stage = sc->embed_stage;
    }

    const p36_ink_row row = { ink, pos0, n_tok, -1 };
    p36_ink_fwd f = {
        .m = m, .hp = hp, .w = w, .sc = sc,
        .row = &row, .n_row = 1u, .n_tok = n_tok, .rv = NULL,
    };
    return p36_inkling2_forward_rows(&f, tokens, embeddings, stage, logits_out, logits_all_rows);
}

/* ---- Batched decode across sessions (E2/E3) ------------------------------
 * N sessions, one new token each, one forward: row r = items[r].  Weight-only
 * ops run once over the N rows; the per-session ops run per row against that
 * session's KV and conv state (p36_inkling2_layer_rows).  Uses the existing
 * multi-row kernels only, so numerics follow the prefill path, not the fused
 * single-row decode kernels.
 *   P36_INK_SESSION_BATCH=0  -> ordered single-session fallback
 *   P36_INK_BATCH_SPLIT=1    -> same driver, one live row per forward (the
 *                               other N-1 rows mirror it): row-independence oracle */
typedef struct {
    p36_inkling2_scratch sc;                              /* cap = P36_INK_BATCH_MAX, unaliased */
    p36_gpu_tensor *stage[2];                             /* host-visible [MAX, D] embed stage */
    uint32_t stage_flip;
    p36_gpu_tensor *logits;                               /* [MAX, n_vocab_padded] */
    p36_gpu_tensor *rv[P36_INK_RV_COUNT][P36_INK_BATCH_MAX];
} p36_ink_batch_state;

static void p36_inkling2_batch_free(p36_engine *e) {
    p36_ink_batch_state *b = e ? (p36_ink_batch_state *)e->ink_batch : NULL;
    if (!b) return;
    for (int k = 0; k < P36_INK_RV_COUNT; k++)
        for (uint32_t r = 0; r < P36_INK_BATCH_MAX; r++) p36_gpu_tensor_free(b->rv[k][r]);
    p36_inkling2_scratch_free(&b->sc);
    p36_gpu_tensor_free(b->stage[0]);
    p36_gpu_tensor_free(b->stage[1]);
    p36_gpu_tensor_free(b->logits);
    free(b);
    e->ink_batch = NULL;
}

static p36_ink_batch_state *p36_inkling2_batch_get(p36_engine *e, const p36_inkling2_hparams *hp) {
    if (e->ink_batch) return (p36_ink_batch_state *)e->ink_batch;
    p36_ink_batch_state *b = xcalloc(1, sizeof(*b));
    e->ink_batch = b;
    const uint64_t D = hp->n_embd;
    const uint64_t Q = (uint64_t)hp->n_head * hp->n_head_dim;
    const uint64_t KV = (uint64_t)hp->n_head_kv * hp->n_head_dim;
    if (!p36_inkling2_scratch_init(&b->sc, P36_INK_BATCH_MAX, false)) goto fail;
    b->stage[0] = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * D * sizeof(float));
    b->stage[1] = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * D * sizeof(float));
    b->logits = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * hp->n_vocab_padded * sizeof(float));
    if (!b->stage[0] || !b->stage[1] || !b->logits) goto fail;
    {
        p36_gpu_tensor *base[P36_INK_RV_COUNT] = {
            [P36_INK_RV_Q] = b->sc.q_buf,          [P36_INK_RV_K] = b->sc.k_buf,
            [P36_INK_RV_V] = b->sc.v_buf,          [P36_INK_RV_R] = b->sc.r_buf,
            [P36_INK_RV_SINKS] = b->sc.sinks_buf,  [P36_INK_RV_GATE] = b->sc.gate_buf,
            [P36_INK_RV_KDYN] = b->sc.k_dyn,       [P36_INK_RV_VDYN] = b->sc.v_dyn,
            [P36_INK_RV_ATTN_OUT] = b->sc.attn_out, [P36_INK_RV_WO_OUT] = b->sc.wo_out,
            [P36_INK_RV_CUR] = b->sc.cur,          [P36_INK_RV_FFN_INP] = b->sc.ffn_inp,
            [P36_INK_RV_MOE_OUT] = b->sc.moe_out,
        };
        const uint64_t width[P36_INK_RV_COUNT] = {
            [P36_INK_RV_Q] = Q, [P36_INK_RV_K] = KV, [P36_INK_RV_V] = KV,
            [P36_INK_RV_R] = (uint64_t)hp->n_head * hp->n_relative,
            [P36_INK_RV_SINKS] = hp->n_head, [P36_INK_RV_GATE] = Q,
            [P36_INK_RV_KDYN] = (uint64_t)hp->n_conv * hp->n_head_kv,
            [P36_INK_RV_VDYN] = (uint64_t)hp->n_conv * hp->n_head_kv,
            [P36_INK_RV_ATTN_OUT] = Q, [P36_INK_RV_WO_OUT] = D,
            [P36_INK_RV_CUR] = D, [P36_INK_RV_FFN_INP] = D, [P36_INK_RV_MOE_OUT] = D,
        };
        for (int k = 0; k < P36_INK_RV_COUNT; k++) {
            const uint64_t bytes = width[k] * sizeof(float);
            for (uint32_t r = 0; r < P36_INK_BATCH_MAX; r++) {
                b->rv[k][r] = p36_gpu_tensor_view(base[k], (uint64_t)r * bytes, bytes);
                if (!b->rv[k][r]) goto fail;
            }
        }
    }
    return b;

fail:
    fprintf(stderr, "p36: inkling2 batch scratch alloc failed\n");
    p36_inkling2_batch_free(e);
    return NULL;
}

/* Vision sessions decode like text sessions on Inkling: p36_session_sync_vision forces
 * rope_delta to 0 for P36_VARIANT_INKLING2_LOOP and the forward pass ignores the 3-axis image
 * positions, so a row's decode position is checkpoint.len exactly as for a text row. The Qwen
 * driver needs rope_delta, which is why it excludes vision sessions. P36_INK_BATCH_VISION=0
 * puts image sessions back on the ordered path. */
static bool p36_ink_batch_vision_enabled(void) {
    const char *v = getenv("P36_INK_BATCH_VISION");
    return !(v && v[0] == '0');
}

static bool p36_inkling2_sessions_batch_supported(p36_decode_item *items, int count, p36_engine *e) {
    const char *en = getenv("P36_INK_SESSION_BATCH");
    if (en && en[0] && !strcmp(en, "0")) return false;
    if (!items || !e || count < 2 || count > (int)P36_INK_BATCH_MAX) return false;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    if (!hp || !e->ink_weights || hp->n_vocab_unpadded != (uint32_t)P36_N_VOCAB) return false;
    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
        if (!s || s->engine != e || (s->vision_state && !p36_ink_batch_vision_enabled()) ||
            !s->checkpoint_valid || !rt || !rt->ink)
            return false;
    }
    return true;
}

/* One forward over `count` rows.  live < 0: every row is live.  live >= 0:
 * only that row is live, the rest mirror it (E3 split mode). */
static bool p36_inkling2_batch_forward(p36_ink_batch_state *b, p36_engine *e,
                                       p36_decode_item *items, int count, int live) {
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    p36_ink_row row[P36_INK_BATCH_MAX];
    int tokens[P36_INK_BATCH_MAX];
    for (int r = 0; r < count; r++) {
        const int src = (live < 0) ? r : live;
        p36_session *s = items[src].session;
        row[r].ink = (p36_inkling2_runtime *)((p36_vulkan_runtime *)s->runtime)->ink;
        row[r].pos0 = (uint32_t)s->checkpoint.len;
        row[r].n_tok = 1u;
        row[r].ghost_of = (live < 0 || r == live) ? -1 : live;
        tokens[r] = items[src].token;
    }
    p36_gpu_tensor *stage = b->stage[b->stage_flip & 1u];
    b->stage_flip ^= 1u;
    p36_ink_fwd f = {
        .m = &e->model, .hp = hp, .w = (const p36_inkling2_weights *)e->ink_weights,
        .sc = &b->sc, .row = row, .n_row = (uint32_t)count, .n_tok = (uint32_t)count,
        .rv = b->rv,
    };
    return p36_inkling2_forward_rows(&f, tokens, NULL, stage, b->logits, true);
}

static bool p36_inkling2_batch_read_logits(p36_ink_batch_state *b, const p36_inkling2_hparams *hp,
                                           p36_session *s, int r) {
    /* Rows are n_vocab_padded apart in the LM-head output, not P36_N_VOCAB. */
    if (!p36_gpu_tensor_read(b->logits, (uint64_t)r * hp->n_vocab_padded * sizeof(float),
                             s->logits, (uint64_t)hp->n_vocab_unpadded * sizeof(float)))
        return false;
    s->logits_host_valid = true;
    s->gpu_top2_valid = false;
    s->spec_bonus_valid = false;
    return true;
}

/* Several planned sessions: an idle session must not keep its prefill slab (~250 MB at chunk 1024). */
static void p36_session_release_prefill_slab(p36_session *s) {
    if (!s || !s->engine || s->engine->planned_sessions <= 1u || !s->runtime) return;
    if (s->engine->variant != P36_VARIANT_INKLING2_LOOP) return;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink || ink->prefill.cap == 0) return;
    p36_gpu_synchronize();
    p36_inkling2_scratch_free(&ink->prefill);
    p36_gpu_trim_scratch();
}

static bool p36_inkling2_sessions_eval_batch_vulkan(p36_decode_item *items, int count) {
    p36_engine *e = items[0].session->engine;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    if (!hp || count < 1 || count > (int)P36_INK_BATCH_MAX) return false;
    p36_ink_batch_state *b = p36_inkling2_batch_get(e, hp);
    if (!b) return false;

    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
        const uint32_t pos = (uint32_t)s->checkpoint.len;
        if (pos + 1u > ink->full_kv_cap &&
            !p36_inkling2_vulkan_runtime_reserve_kv(rt, pos + 1u, ink->full_kv_limit, pos)) {
            fprintf(stderr, "p36: inkling2 batch failed to grow full KV cache to %u\n", pos + 1u);
            return false;
        }
        /* Same as the single-session decode path: drop the lazy prefill slab. */
        if (ink->prefill.cap != 0) {
            p36_gpu_synchronize();
            p36_inkling2_scratch_free(&ink->prefill);
            p36_gpu_trim_scratch();
        }
        s->spec_tail_valid = false;
        s->logits_stale = false;
    }

    const char *split_env = getenv("P36_INK_BATCH_SPLIT");
    const bool split = split_env && !strcmp(split_env, "1");
    if (getenv("P36_VK_SESSION_BATCH_LOG"))
        fprintf(stderr, "p36: inkling2 session batch rows=%d split=%d\n", count, split ? 1 : 0);
    bool ok = true;
    p36_gpu_set_q8_nx_rows(getenv("P36_INK_Q8_NX") ? getenv("P36_INK_Q8_NX")[0] != '0' : true);
    if (!split) {
        ok = p36_inkling2_batch_forward(b, e, items, count, -1);
        for (int i = 0; ok && i < count; i++)
            ok = p36_inkling2_batch_read_logits(b, hp, items[i].session, i);
    } else {
        for (int i = 0; ok && i < count; i++)
            ok = p36_inkling2_batch_forward(b, e, items, count, i) &&
                 p36_inkling2_batch_read_logits(b, hp, items[i].session, i);
    }
    p36_gpu_set_q8_nx_rows(false);
    return ok;
}
#undef INK_CHK
#endif
