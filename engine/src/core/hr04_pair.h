/* Transient FIT activations. Rebind only shape-dependent tensors. KV, index
 * tails, GDN state, PLE history, MTP and last_h never leave the session. */
typedef struct {
    p36_gpu_tensor **slot[64], *saved[64];
    unsigned count, mode, pairs;
    uint64_t bytes;
    p36_vulkan_runtime *rt;
    p36_gpu_tensor *mid16;
} hr04_pair;

static unsigned hr04_prefill_mode(void) {
    const char *path = getenv("HR04_PREFILL_FILE");
    const char *value = getenv("HR04_PREFILL");
    char buf[8] = {0};
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return 0;
        size_t n = fread(buf, 1, sizeof buf, f);
        fclose(f);
        while (n && (buf[n-1] == '\r' || buf[n-1] == '\n')) --n;
        if (n != 1) return 0;
        buf[n] = 0;
        value = buf;
    }
    return value && (value[0] >= '1' && value[0] <= '5') && !value[1] ?
           (unsigned)(value[0] - '0') : 0u;
}

static unsigned hr04_available(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    unsigned long kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %lu kB", &kb) == 1) break;
    fclose(f);
    return (unsigned)(kb / 1024u);
}

static bool hr04_bind(hr04_pair *a, p36_gpu_tensor **slot, p36_gpu_tensor *parent,
                      uint64_t offset, uint64_t bytes) {
    if (!*slot || !bytes || a->count >= sizeof a->slot / sizeof a->slot[0]) return false;
    p36_gpu_tensor *t = parent ? p36_gpu_tensor_view(parent, offset, bytes)
                               : p36_gpu_tensor_alloc_uninitialized(bytes);
    if (!t) return false;
    if (!parent) a->bytes += bytes;
    a->slot[a->count] = slot;
    a->saved[a->count++] = *slot;
    *slot = t;
    return true;
}

static void hr04_release(hr04_pair *a) {
    if (!a->rt) return;
    /* Views before owners. Vulkan retires in-flight roots by submission
     * number. Large host allocations bypass the <=1 MiB recycling pool. */
    if (a->rt->hr_prefill_pair) hr04_bcq_switch(0, NULL, NULL, NULL, NULL);
    if (a->mid16) p36_gpu_tensor_free(a->mid16);
    while (a->count) {
        unsigned i = --a->count;
        p36_gpu_tensor_free(*a->slot[i]);
        *a->slot[i] = a->saved[i];
    }
    a->rt->hr_prefill_pair = false;
    a->rt->prefill_cap = 512u;
    if (a->mode == 2) p36_gpu_trim_scratch();
    fprintf(stderr, "HR04_PREFILL mode=%u pairs=%u released_bytes=%llu cap=512 available_mib=%u\n",
            a->mode, a->pairs, (unsigned long long)a->bytes, hr04_available());
    a->rt = NULL;
    a->mode = 0;
}

static bool hr04_begin(hr04_pair *a, p36_vulkan_runtime *rt, int ctx) {
    if ((ctx != 131072 && ctx != 262144 && ctx != 524288 && ctx != 1048576) ||
        rt->prefill_cap != 512u ||
        g_p36_shape.variant != P36_VARIANT_QWEN4EXP || p36_hr_banked ||
        !rt->recur_state_f16 || !rt->recur_conv_fused || !rt->qsa_max_blocks ||
        !getenv("P36_BCQ_FIT") || strcmp(getenv("P36_BCQ_FIT"), "1") ||
        !getenv("HR_COMPACT_KV") || strcmp(getenv("HR_COMPACT_KV"), "1") ||
        !hrt_on() || hrt.R != 3072 || hrt.C != 1024 || hrt.K != 64 ||
        hrt.band != 128 || !hrt.sync_pf || hrt.det || hrt.ring_lo || hrt.head_lo ||
        getenv("P36_VK_STRICT_PARITY") || getenv("HR_QSA_SCORES_OWN") ||
        hr04_available() < 976u || !p36_gpu_prepare_prefill_pair()) return false;
    a->rt = rt;
    /* Mirror 512-row FIT aliasing. View offsets are in floats per row;
     * QSA scoring still batches 64 queries, independently of chunk size. */
#define ROOT(f) if (!hr04_bind(a, &rt->f, NULL, 0, 2u*p36_gpu_tensor_bytes(rt->f))) goto fail
#define VIEW(f,b,o) if (!hr04_bind(a, &rt->f, rt->b, (uint64_t)(o)*4096u, 2u*p36_gpu_tensor_bytes(rt->f))) goto fail
    /* The 512-row activation roots are idle for this entire interval.
     * Save their addresses before replacing slots. Only host-visible
     * F32 allocations back CPU staging, with both ping-pong halves intact. */
    p36_gpu_tensor *seq = rt->q4_seq, *residual = rt->q4_x;
    p36_gpu_tensor *conv = rt->recur_conv, *qg = rt->attn_qg, *output = rt->attn_out;
#define BORROW(f,b,off) if (!hr04_bind(a, &rt->f, b, (uint64_t)(off)<<20, 2u*p36_gpu_tensor_bytes(rt->f))) goto fail
    ROOT(q4_seq); ROOT(hidden);
    /* Qwen4 combines the previous output into q4_x before the next projection. */
    VIEW(next_hidden,hidden,0);
    BORROW(embed_stage[0],residual,0); BORROW(embed_stage[1],residual,8);
    BORROW(q4_e_stage[0],conv,0); BORROW(q4_e_stage[1],conv,8);
    BORROW(norm,output,0); BORROW(attn_out,qg,0); BORROW(q4_x,seq,0);
    ROOT(inp_q8);
    if (rt->had_q8) { ROOT(had_q8); }
    ROOT(attn_qg); ROOT(recur_conv);
    ROOT(recur_alpha); ROOT(recur_beta); ROOT(recur_gb); ROOT(q4_inj);
#undef BORROW
    VIEW(attn_q,q4_seq,12288); VIEW(attn_k,q4_seq,0); VIEW(attn_v,q4_seq,512);
    VIEW(recur_qkv,attn_qg,0); VIEW(recur_z,q4_seq,12288);
    VIEW(recur_q,q4_seq,0); VIEW(recur_k,q4_seq,4096); VIEW(recur_v,q4_seq,8192);
    VIEW(recur_proj,attn_out,0);
    VIEW(ffn_gate_logits,recur_conv,0); VIEW(ffn_selected,recur_conv,768);
    VIEW(ffn_weights,recur_conv,512); VIEW(ffn_scalar,recur_conv,256);
    VIEW(ffn_shared_gate,attn_qg,0); VIEW(ffn_shared_up,attn_qg,512);
    VIEW(ffn_shared_mid,attn_qg,1024); VIEW(ffn_shared_out,attn_qg,1536);
    VIEW(q4_xn,recur_conv,0); VIEW(q4_gate,attn_qg,0); VIEW(q4_li,q4_seq,0);
    VIEW(q4_lo,q4_seq,512); VIEW(q4_v,attn_out,0);
    VIEW(qsa_qk,q4_seq,1024); VIEW(qsa_k,q4_seq,1664);
    VIEW(qsa_q,q4_seq,1792); VIEW(qsa_sel_blk,q4_seq,7168);
    if (!hr04_bind(a, &rt->qsa_scores, rt->q4_seq, 2304u*4096u,
                   p36_gpu_tensor_bytes(rt->qsa_scores))) goto fail;
#undef VIEW
#undef ROOT
    /* MoE runs after attention and HC. attn_out has 16 MiB free, and
     * the live shared expert tensors end at 14 MiB within attn_qg. */
    a->mid16 = p36_gpu_tensor_view(rt->attn_qg, 16u<<20, 16u<<20);
    if (!a->mid16 || hr04_available() < 836u ||
        !hr04_bcq_switch(a->mode, rt->attn_out, a->mid16, residual, conv)) goto fail;
    fprintf(stderr, "HR04_PREFILL begin ctx=%d mtp=%d bytes=%llu available_mib=%u\n",
            ctx, (int)rt->mtp_enabled, (unsigned long long)a->bytes, hr04_available());
    rt->prefill_cap = 1024u;
    rt->hr_prefill_pair = true;
    return true;
fail:
    hr04_release(a);
    return false;
}

static bool hr04_chunk(hr04_pair *a, p36_session *s, int pos, int remaining, unsigned limit) {
    /* Keep the same final anchor and logits kernels. Never change selection
     * across 2048, the first MTP ring wrap, a rewind or a vision boundary. */
    if (!a->mode || remaining <= 1024 || (limit && limit < 1024) ||
        pos < 0 || pos % 512 || pos == 1536 || pos > (3072-8)*4-1024 ||
        s->vision_state || s->rope_delta || hrt.ring_lo || hrt.head_lo) return false;
    if (a->rt) return hr04_available() >= 816u;
    if (hr04_begin(a, (p36_vulkan_runtime *)s->runtime, s->ctx_size)) return true;
    fprintf(stderr, "HR04_PREFILL fallback pos=%d available_mib=%u\n", pos, hr04_available());
    a->mode = 0;
    return false;
}
