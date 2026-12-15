/* =========================================================================
 * BCQ (BC-250-native XCOAL weight format) Vulkan runtime.
 *
 * Owns:
 *   - 6 wave32 compute pipelines (bcq_wht32, bcq_dense_{nf4b,q6r,q8r},
 *     bcq_moe_gate_up, bcq_moe_down)
 *   - Dedicated planned DEVICE_LOCAL bump arena (packs ~12 GiB of weights
 *     into <= 8 amdgpu BOs with zero wasted padding)
 *   - Global codebooks (cb_gu, cb_dn), packed 1-bit WHT-32 sign masks,
 *     dense tensor registry, and per-layer MoE (blob + expert_table) registry
 *   - Lazily grown GPU-only activation scratch (x16, mid, mid16)
 * ========================================================================= */

#define P36_VK_BCQ_MAX_DENSE  1024u
#define P36_VK_BCQ_MAX_LAYERS 64u
#define P36_VK_BCQ_ARENA_CAP  (2ull << 30) /* 2 GiB max block */

typedef struct {
    p36_gpu_tensor *buf;
    p36_gpu_tensor *perm_buf; /* optional U32[N] row->vocab permutation (FlashHead lm_head) */
    uint32_t codec_id;     /* 6=nf4b, 7=q6r, 8=q8r, 16=f16 */
    uint32_t N;            /* out_dim */
    uint32_t K;            /* in_dim */
    uint32_t hi_off_w;
    uint32_t sc_off_w;
    uint32_t lpr;
    uint32_t signs_off;
    bool rotate;
} p36_vk_bcq_dense_entry;

typedef struct {
    p36_gpu_tensor *blob;
    p36_gpu_tensor *et;
    p36_gpu_tensor *signs_buf; /* optional per-layer signs override (e.g. MTP layer 40) */
    uint32_t K;            /* hidden_size (2048) */
    uint32_t I;            /* moe_intermediate_size (512) */
    uint32_t gu_signs_off;
    uint32_t dn_signs_off;
    bool gu_rot;
    bool dn_rot;
    bool ready;
} p36_vk_bcq_moe_entry;

typedef struct p36_vk_bcq_arena_block {
    p36_gpu_tensor *base;
    uint64_t used;
    struct p36_vk_bcq_arena_block *next;
} p36_vk_bcq_arena_block;

static struct {
    bool kernels_inited;
    p36_vk_kernel wht32;
    p36_vk_kernel dense_nf4b;
    p36_vk_kernel dense_nf4b_m8;
    p36_vk_kernel dense_nf4b_m16;
    p36_vk_kernel dense_q6r;
    p36_vk_kernel dense_q6r_m2;
    p36_vk_kernel dense_q6r_m4;
    p36_vk_kernel dense_q6r_m8;
    p36_vk_kernel dense_q6r_m16;
    p36_vk_kernel dense_q6r_mm;
    p36_vk_kernel dense_q8r;
    p36_vk_kernel dense_q8r_f32;
    p36_vk_kernel dense_q8r_f32_w64;
    p36_vk_kernel dense_q8r_f32_w64_m2;
    p36_vk_kernel dense_q8r_f32_w64_m4;
    p36_vk_kernel dense_q8r_f32_m2;
    p36_vk_kernel dense_q8r_f32_m4;
    p36_vk_kernel dense_q8r_f32_m8;
    p36_vk_kernel dense_q8r_f32_m16;
    p36_vk_kernel dense_q8r_mm;
    p36_vk_kernel dense_q8r_perm_m1;
    p36_vk_kernel dense_q8r_perm_m2;
    p36_vk_kernel dense_q8r_perm_m4;
    p36_vk_kernel dense_q8r_perm_m8;
    p36_vk_kernel dense_q8r_perm_mm;
    p36_vk_kernel hc_down_lo;
    p36_vk_kernel hc_down_lo_m2;
    p36_vk_kernel hc_down_lo_m4;
    p36_vk_kernel hc_up_mean;
    p36_vk_kernel hc_up_mean_m2;
    p36_vk_kernel hc_up_mean_m4;
    p36_vk_kernel dense_f16_f32;
    p36_vk_kernel dense_f16_f32_m2;
    p36_vk_kernel dense_f16_f32_m4;
    p36_vk_kernel dense_f16_f32_m8;
    p36_vk_kernel dense_f16_f32_m16;
    p36_vk_kernel fh_topp;
    p36_vk_kernel fh_lmhead;
    p36_vk_kernel fh_top2;
    p36_vk_kernel fh_topk;
    p36_vk_kernel moe_gu;
    p36_vk_kernel moe_dn;
    p36_vk_kernel moe_dn_tail;
    p36_vk_kernel moe_tiles;
    p36_vk_kernel moe_gu_grp;
    p36_vk_kernel moe_dn_grp;
    p36_vk_kernel moe_reduce;

    p36_vk_bcq_arena_block *arena;
    p36_vk_bcq_arena_block *arena_cur;
    uint64_t *plan_sizes;
    uint32_t plan_count;
    uint32_t plan_next;

    p36_gpu_tensor *cb_gu;
    p36_gpu_tensor *cb_dn;
    p36_gpu_tensor *signs;

    p36_vk_bcq_dense_entry dense[P36_VK_BCQ_MAX_DENSE];
    uint32_t n_dense;

    p36_vk_bcq_moe_entry moe[P36_VK_BCQ_MAX_LAYERS];

    p36_gpu_tensor *x16_buf;
    uint64_t x16_bytes;
    p36_gpu_tensor *mid_buf;
    uint64_t mid_bytes;
    p36_gpu_tensor *mid16_buf;
    uint64_t mid16_bytes;
    p36_gpu_tensor *sp_buf;
    uint64_t sp_bytes;
    p36_gpu_tensor *tm_buf;
    uint64_t tm_bytes;
    p36_gpu_tensor *thdr_buf;
    p36_gpu_tensor *dtmp_buf;
    uint64_t dtmp_bytes;

    /* BCQ-native FlashHead (cluster-sorted lm_head, zero weight duplication) */
    int32_t fh_lm_id;
    int32_t fh_cent_id;
    uint32_t fh_C;
    uint32_t fh_B;
    p36_gpu_tensor *fh_scores;
    p36_gpu_tensor *fh_topc;
    p36_gpu_tensor *fh_part;
    p36_gpu_tensor *fh_out4;
    p36_gpu_tensor *fh_out_topk;
    bool fh_ready;

    /* Cache of what currently lives in x16_buf so consecutive rotated dense
     * projections on the same activation (e.g. GDN in_proj_qkv + in_proj_z)
     * skip the duplicate bcq_wht32 dispatch. */
    const p36_gpu_tensor *x16_src_root;
    uint64_t x16_src_off;
    uint64_t x16_src_gen;
    uint32_t x16_M, x16_K, x16_do_rot, x16_signs_off;
} p36_vk_bcq;

static void p36_vk_bcq_init_kernels_unlocked(void) {
    if (p36_vk_bcq.kernels_inited) return;
    p36_vk_bcq.wht32             = P36_VK_KERNEL("vulkan/bcq_wht32.spv",             3, 16, 1u << 2);
    p36_vk_bcq.dense_nf4b        = P36_VK_KERNEL("vulkan/bcq_dense_nf4b.spv",        4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b_m8     = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_m8.spv",     4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b_m16    = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_m16.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r         = P36_VK_KERNEL("vulkan/bcq_dense_q6r.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m2      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m2.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m4      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m4.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m8      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m8.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m16     = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m16.spv",     4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_mm      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_mm.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r         = P36_VK_KERNEL("vulkan/bcq_dense_q8r.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_f32        = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32.spv",        3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64.spv",    3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m2 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m2.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m4 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m4.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m2     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m2.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m4     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m4.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m8     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m8.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m16    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m16.spv",    3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_mm         = P36_VK_KERNEL("vulkan/bcq_dense_q8r_mm.spv",         3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m1    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m1.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m2    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m2.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m4    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m4.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m8    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m8.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_mm    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_mm.spv",    4, 28, 1u << 2);
    p36_vk_bcq.hc_down_lo           = P36_VK_KERNEL("vulkan/bcq_hc_down_lo.spv",           4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m2        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m2.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m4        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m4.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_up_mean           = P36_VK_KERNEL("vulkan/bcq_hc_up_mean.spv",           4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m2        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m2.spv",        4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m4        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m4.spv",        4, 16, 1u << 3);
    p36_vk_bcq.dense_f16_f32     = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m2  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m2.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m4  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m4.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m8  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m8.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m16 = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m16.spv", 3, 28, 1u << 2);
    p36_vk_bcq.fh_topp           = P36_VK_KERNEL("vulkan/bcq_fh_topp.spv",           2, 8,  1u << 1);
    p36_vk_bcq.fh_lmhead         = P36_VK_KERNEL("vulkan/bcq_fh_lmhead.spv",         5, 32, 1u << 4);
    p36_vk_bcq.fh_top2           = P36_VK_KERNEL("vulkan/bcq_fh_top2.spv",           2, 4,  1u << 1);
    p36_vk_bcq.fh_topk           = P36_VK_KERNEL("vulkan/bcq_fh_topk.spv",           2, 4,  1u << 1);
    p36_vk_bcq.moe_gu            = P36_VK_KERNEL("vulkan/bcq_moe_gate_up.spv",       6, 16, 1u << 4);
    p36_vk_bcq.moe_dn            = P36_VK_KERNEL("vulkan/bcq_moe_down.spv",          7, 16, 1u << 5);
    p36_vk_bcq.moe_dn_tail       = P36_VK_KERNEL("vulkan/bcq_moe_down_tail.spv",     9, 16, 1u << 5);
    p36_vk_bcq.moe_tiles         = P36_VK_KERNEL("vulkan/bcq_moe_tiles.spv",         4, 16, (1u << 1) | (1u << 2) | (1u << 3));
    p36_vk_bcq.moe_gu_grp        = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_grp.spv",   8, 16, 1u << 6);
    p36_vk_bcq.moe_dn_grp        = P36_VK_KERNEL("vulkan/bcq_moe_down_grp.spv",      9, 16, 1u << 7);
    p36_vk_bcq.moe_reduce        = P36_VK_KERNEL("vulkan/bcq_moe_reduce.spv",        2, 16, 1u << 1);
    p36_vk_bcq.kernels_inited = true;
}

static void p36_vk_bcq_reset_resources_unlocked(void) {
    for (uint32_t i = 0; i < p36_vk_bcq.n_dense; i++) {
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dense[i].buf);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dense[i].perm_buf);
        p36_vk_bcq.dense[i].buf = NULL;
        p36_vk_bcq.dense[i].perm_buf = NULL;
    }
    p36_vk_bcq.n_dense = 0;
    for (uint32_t i = 0; i < P36_VK_BCQ_MAX_LAYERS; i++) {
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].blob);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].et);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].signs_buf);
        memset(&p36_vk_bcq.moe[i], 0, sizeof(p36_vk_bcq.moe[i]));
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_scores);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_topc);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_part);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out4);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out_topk);
    p36_vk_bcq.fh_scores = NULL; p36_vk_bcq.fh_topc = NULL;
    p36_vk_bcq.fh_part = NULL;   p36_vk_bcq.fh_out4 = NULL;
    p36_vk_bcq.fh_out_topk = NULL;
    p36_vk_bcq.fh_ready = false; p36_vk_bcq.fh_lm_id = -1; p36_vk_bcq.fh_cent_id = -1;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_gu);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_dn);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.signs);
    p36_vk_bcq.cb_gu = NULL;
    p36_vk_bcq.cb_dn = NULL;
    p36_vk_bcq.signs = NULL;

    p36_vk_tensor_free_unlocked(p36_vk_bcq.x16_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mid_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mid16_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.sp_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.tm_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.thdr_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.dtmp_buf);
    p36_vk_bcq.x16_buf = NULL;   p36_vk_bcq.x16_bytes = 0;
    p36_vk_bcq.mid_buf = NULL;   p36_vk_bcq.mid_bytes = 0;
    p36_vk_bcq.mid16_buf = NULL; p36_vk_bcq.mid16_bytes = 0;
    p36_vk_bcq.sp_buf = NULL;    p36_vk_bcq.sp_bytes = 0;
    p36_vk_bcq.tm_buf = NULL;    p36_vk_bcq.tm_bytes = 0;
    p36_vk_bcq.thdr_buf = NULL;
    p36_vk_bcq.dtmp_buf = NULL;  p36_vk_bcq.dtmp_bytes = 0;
    p36_vk_bcq.x16_src_root = NULL;

    p36_vk_bcq_arena_block *b = p36_vk_bcq.arena;
    while (b) {
        p36_vk_bcq_arena_block *next = b->next;
        p36_vk_tensor_free_unlocked(b->base);
        free(b);
        b = next;
    }
    p36_vk_bcq.arena = NULL;
    p36_vk_bcq.arena_cur = NULL;
    free(p36_vk_bcq.plan_sizes);
    p36_vk_bcq.plan_sizes = NULL;
    p36_vk_bcq.plan_count = 0;
    p36_vk_bcq.plan_next = 0;
}

static void p36_vk_bcq_cleanup_unlocked(void) {
    p36_vk_bcq_reset_resources_unlocked();
    if (!p36_vk_bcq.kernels_inited) return;
    p36_vk_kernel_destroy(&p36_vk_bcq.wht32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m1);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topp);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_lmhead);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_top2);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topk);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_tail);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_tiles);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_reduce);
    p36_vk_bcq.kernels_inited = false;
}

static p36_gpu_tensor *p36_vk_bcq_arena_alloc_unlocked(uint64_t bytes) {
    const uint64_t need = p36_round_up_u64(bytes ? bytes : 4u, 256u);
    p36_vk_bcq_arena_block *blk = NULL;
    while (p36_vk_bcq.arena_cur &&
           p36_vk_bcq.arena_cur->base->alloc_bytes - p36_vk_bcq.arena_cur->used < need) {
        p36_vk_bcq.arena_cur = NULL;
    }
    if (!p36_vk_bcq.arena_cur && p36_vk_bcq.plan_next < p36_vk_bcq.plan_count) {
        uint64_t bsz = p36_vk_bcq.plan_sizes[p36_vk_bcq.plan_next++];
        p36_gpu_tensor *base = p36_vk_tensor_alloc_kind_unlocked(bsz, true, false);
        p36_vk_bcq_arena_block *nb = base ? calloc(1, sizeof(*nb)) : NULL;
        if (nb) {
            base->weight_only = true;
            nb->base = base;
            nb->next = p36_vk_bcq.arena;
            p36_vk_bcq.arena = nb;
            p36_vk_bcq.arena_cur = nb;
        } else {
            p36_vk_tensor_free_unlocked(base);
            free(p36_vk_bcq.plan_sizes);
            p36_vk_bcq.plan_sizes = NULL;
            p36_vk_bcq.plan_count = 0;
            p36_vk_bcq.plan_next = 0;
        }
    }
    if (p36_vk_bcq.arena_cur) {
        blk = p36_vk_bcq.arena_cur;
    } else {
        uint64_t best_left = UINT64_MAX;
        for (p36_vk_bcq_arena_block *b = p36_vk_bcq.arena; b; b = b->next) {
            uint64_t left = b->base->alloc_bytes - b->used;
            if (left >= need && left - need < best_left) {
                blk = b;
                best_left = left - need;
            }
        }
    }
    if (!blk) {
        uint64_t bsz = need > (256ull << 20) ? need : (256ull << 20);
        p36_gpu_tensor *base = p36_vk_tensor_alloc_kind_unlocked(bsz, true, false);
        if (!base && bsz > need) base = p36_vk_tensor_alloc_kind_unlocked(need, true, false);
        if (!base) base = p36_vk_tensor_alloc_kind_unlocked(need, false, false);
        if (!base) return NULL;
        blk = calloc(1, sizeof(*blk));
        if (!blk) {
            p36_vk_tensor_free_unlocked(base);
            return NULL;
        }
        base->weight_only = true;
        blk->base = base;
        blk->next = p36_vk_bcq.arena;
        p36_vk_bcq.arena = blk;
    }
    p36_gpu_tensor *view = p36_gpu_tensor_view(blk->base, blk->used, bytes);
    if (view) blk->used += need;
    return view;
}

static void p36_vk_bcq_copy_into_tensor_unlocked(p36_gpu_tensor *t, uint64_t dst_off,
                                                 const void *src, uint64_t bytes) {
    uint64_t root_off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root(t, &root_off);
    unsigned char *dst = root->data + root_off + dst_off;
    if (bytes >= (4u << 20)) {
        p36_vk_weight_copy_ctx c = { dst, (const unsigned char *)src, bytes };
        p36_gpu_parallel_for_rows((bytes + ((1u << 20) - 1u)) >> 20, 4, p36_vk_weight_copy_rows, &c);
    } else if (bytes) {
        memcpy(dst, src, (size_t)bytes);
    }
}

void p36_gpu_bcq_reset(void) {
    pthread_mutex_lock(&p36_vk_mu);
    if (p36_vk.ready) {
        (void)p36_vk_flush_reason_unlocked("bcq_reset");
        p36_vk_bcq_reset_resources_unlocked();
    }
    pthread_mutex_unlock(&p36_vk_mu);
}

int p36_gpu_bcq_arena_plan(const uint64_t *sizes, uint32_t count) {
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    free(p36_vk_bcq.plan_sizes);
    p36_vk_bcq.plan_sizes = NULL;
    p36_vk_bcq.plan_count = 0;
    p36_vk_bcq.plan_next = 0;
    uint64_t *blocks = calloc(count ? count : 1u, sizeof(*blocks));
    if (!blocks) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    uint32_t nb = 0;
    uint64_t used = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t need = p36_round_up_u64(sizes[i] ? sizes[i] : 4u, 256u);
        if (used && (need > P36_VK_BCQ_ARENA_CAP || used > P36_VK_BCQ_ARENA_CAP - need)) {
            blocks[nb++] = used;
            used = 0;
        }
        if (need > P36_VK_BCQ_ARENA_CAP) blocks[nb++] = need;
        else used += need;
    }
    if (used) blocks[nb++] = used;
    p36_vk_bcq.plan_sizes = blocks;
    p36_vk_bcq.plan_count = nb;
    p36_vk_bcq.plan_next = 0;
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

int p36_gpu_bcq_set_codebooks(const uint32_t cb_gu[128], const uint32_t cb_dn[128]) {
    if (!cb_gu || !cb_dn) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_gu);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_dn);
    p36_vk_bcq.cb_gu = p36_vk_bcq_arena_alloc_unlocked(128u * sizeof(uint32_t));
    p36_vk_bcq.cb_dn = p36_vk_bcq_arena_alloc_unlocked(128u * sizeof(uint32_t));
    int ok = p36_vk_bcq.cb_gu != NULL && p36_vk_bcq.cb_dn != NULL;
    if (ok) {
        p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.cb_gu, 0, cb_gu, 128u * sizeof(uint32_t));
        p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.cb_dn, 0, cb_dn, 128u * sizeof(uint32_t));
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_set_signs(const uint32_t *words, uint32_t n_words) {
    uint32_t dummy[1] = {0};
    if (!words || n_words == 0) {
        words = dummy;
        n_words = 1;
    }
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.signs);
    uint64_t bytes = (uint64_t)n_words * sizeof(uint32_t);
    p36_vk_bcq.signs = p36_vk_bcq_arena_alloc_unlocked(bytes);
    int ok = p36_vk_bcq.signs != NULL;
    if (ok) p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.signs, 0, words, bytes);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int32_t p36_gpu_bcq_register_dense(const void *data, uint64_t bytes,
                                   uint32_t codec_id, uint32_t N, uint32_t K,
                                   uint32_t hi_off_w, uint32_t sc_off_w,
                                   uint32_t lpr, uint32_t signs_off, bool rotate) {
    if (!data || !bytes || (codec_id != 6u && codec_id != 7u && codec_id != 8u && codec_id != 16u)) return -1;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.n_dense >= P36_VK_BCQ_MAX_DENSE) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_gpu_tensor *buf = p36_vk_bcq_arena_alloc_unlocked(bytes);
    if (!buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(buf, 0, data, bytes);
    int32_t id = (int32_t)p36_vk_bcq.n_dense++;
    p36_vk_bcq.dense[id] = (p36_vk_bcq_dense_entry){
        .buf = buf,
        .codec_id = codec_id,
        .N = N,
        .K = K,
        .hi_off_w = hi_off_w,
        .sc_off_w = sc_off_w,
        .lpr = lpr,
        .signs_off = signs_off,
        .rotate = rotate,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return id;
}

/* Merge two row-major q8r tensors A [rows_a, K] and B [rows_b, K] (non-rotated)
 * into a single [rows_a + rows_b, K] q8r tensor in VRAM: codes=[A|B], scales=[A|B]. */
int32_t p36_gpu_bcq_register_dense_merged_q8r(const void *data_a, uint32_t rows_a, uint32_t sc_off_a_w,
                                              const void *data_b, uint32_t rows_b, uint32_t sc_off_b_w,
                                              uint32_t K) {
    if (!data_a || !data_b || !rows_a || !rows_b || (K & 127u) != 0u) return -1;
    const uint64_t codes_a = (uint64_t)sc_off_a_w * 4u;
    const uint64_t codes_b = (uint64_t)sc_off_b_w * 4u;
    const uint64_t ng = (uint64_t)(K >> 7u);
    const uint64_t sc_a = (uint64_t)rows_a * ng * 2u;
    const uint64_t sc_b = (uint64_t)rows_b * ng * 2u;
    if (codes_a != (uint64_t)rows_a * K || codes_b != (uint64_t)rows_b * K ||
        (sc_a & 3u) != 0u || (sc_b & 3u) != 0u) return -1;
    const uint64_t total_codes = codes_a + codes_b;
    const uint64_t total_bytes = total_codes + sc_a + sc_b;

    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.n_dense >= P36_VK_BCQ_MAX_DENSE) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_gpu_tensor *buf = p36_vk_bcq_arena_alloc_unlocked(total_bytes);
    if (!buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    const uint8_t *pa = (const uint8_t *)data_a;
    const uint8_t *pb = (const uint8_t *)data_b;
    p36_vk_bcq_copy_into_tensor_unlocked(buf, 0,                  pa,           codes_a);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, codes_a,            pb,           codes_b);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, total_codes,        pa + codes_a, sc_a);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, total_codes + sc_a, pb + codes_b, sc_b);
    int32_t id = (int32_t)p36_vk_bcq.n_dense++;
    p36_vk_bcq.dense[id] = (p36_vk_bcq_dense_entry){
        .buf = buf,
        .codec_id = 8u,
        .N = rows_a + rows_b,
        .K = K,
        .hi_off_w = (uint32_t)(total_codes >> 2u),
        .sc_off_w = (uint32_t)(total_codes >> 2u),
        .lpr = 1u,
        .signs_off = 0u,
        .rotate = false,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return id;
}

int p36_gpu_bcq_register_moe_layer(uint32_t layer, const void *blob, uint64_t blob_bytes,
                                   const uint32_t *et, uint32_t et_words,
                                   uint32_t K, uint32_t I,
                                   uint32_t gu_signs_off, bool gu_rot,
                                   uint32_t dn_signs_off, bool dn_rot) {
    if (layer >= P36_VK_BCQ_MAX_LAYERS || !blob || !blob_bytes || !et || !et_words) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].blob);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].et);
    p36_gpu_tensor *b = p36_vk_bcq_arena_alloc_unlocked(blob_bytes);
    p36_gpu_tensor *e = b ? p36_vk_bcq_arena_alloc_unlocked((uint64_t)et_words * sizeof(uint32_t)) : NULL;
    if (!b || !e) {
        p36_vk_tensor_free_unlocked(b);
        p36_vk_tensor_free_unlocked(e);
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(b, 0, blob, blob_bytes);
    p36_vk_bcq_copy_into_tensor_unlocked(e, 0, et, (uint64_t)et_words * sizeof(uint32_t));
    p36_vk_bcq.moe[layer] = (p36_vk_bcq_moe_entry){
        .blob = b,
        .et = e,
        .K = K,
        .I = I,
        .gu_signs_off = gu_signs_off,
        .dn_signs_off = dn_signs_off,
        .gu_rot = gu_rot,
        .dn_rot = dn_rot,
        .ready = true,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

static int p36_vk_bcq_ensure_scratch_unlocked(uint64_t need_x16, uint64_t need_mid, uint64_t need_mid16) {
    if (need_x16 > p36_vk_bcq.x16_bytes) {
        if (p36_vk_bcq.x16_buf && !p36_vk_flush_reason_unlocked("bcq_grow_x16")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.x16_buf);
        p36_vk_bcq.x16_buf = p36_vk_tensor_alloc_kind_unlocked(need_x16, true, false);
        p36_vk_bcq.x16_bytes = p36_vk_bcq.x16_buf ? need_x16 : 0;
        if (!p36_vk_bcq.x16_buf) return 0;
    }
    if (need_mid > p36_vk_bcq.mid_bytes) {
        if (p36_vk_bcq.mid_buf && !p36_vk_flush_reason_unlocked("bcq_grow_mid")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.mid_buf);
        p36_vk_bcq.mid_buf = p36_vk_tensor_alloc_kind_unlocked(need_mid, true, false);
        p36_vk_bcq.mid_bytes = p36_vk_bcq.mid_buf ? need_mid : 0;
        if (!p36_vk_bcq.mid_buf) return 0;
    }
    if (need_mid16 > p36_vk_bcq.mid16_bytes) {
        if (p36_vk_bcq.mid16_buf && !p36_vk_flush_reason_unlocked("bcq_grow_mid16")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.mid16_buf);
        p36_vk_bcq.mid16_buf = p36_vk_tensor_alloc_kind_unlocked(need_mid16, true, false);
        p36_vk_bcq.mid16_bytes = p36_vk_bcq.mid16_buf ? need_mid16 : 0;
        if (!p36_vk_bcq.mid16_buf) return 0;
    }
    return 1;
}

static int p36_vk_bcq_prep_x16_unlocked(const p36_gpu_tensor *x, uint32_t M, uint32_t K,
                                        uint32_t do_rot, uint32_t signs_off, const char *op) {
    uint64_t xoff = 0;
    const p36_gpu_tensor *xroot = p36_gpu_tensor_root(x, &xoff);
    if (xroot && xroot == p36_vk_bcq.x16_src_root &&
        xoff == p36_vk_bcq.x16_src_off &&
        xroot->write_gen == p36_vk_bcq.x16_src_gen &&
        M == p36_vk_bcq.x16_M && K == p36_vk_bcq.x16_K &&
        do_rot == p36_vk_bcq.x16_do_rot &&
        (!do_rot || signs_off == p36_vk_bcq.x16_signs_off)) {
        return 1;
    }
    struct { uint32_t M, K, do_rot, signs_off; } wpc = { M, K, do_rot, signs_off };
    const p36_gpu_tensor *wb[3] = {
        x,
        p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu,
        p36_vk_bcq.x16_buf
    };
    uint32_t n_blk = M * (K >> 5u);
    int ok = p36_vk_run_unlocked(op, &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                 (n_blk + 7u) >> 3u, 1u, 1u);
    if (ok) {
        p36_vk_bcq.x16_src_root = xroot;
        p36_vk_bcq.x16_src_off = xoff;
        p36_vk_bcq.x16_src_gen = xroot ? xroot->write_gen : 0;
        p36_vk_bcq.x16_M = M;
        p36_vk_bcq.x16_K = K;
        p36_vk_bcq.x16_do_rot = do_rot;
        p36_vk_bcq.x16_signs_off = signs_off;
    } else {
        p36_vk_bcq.x16_src_root = NULL;
    }
    return ok;
}

int p36_gpu_bcq_dense_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                             int32_t dense_id, uint32_t M) {
    if (!out || !x || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense || !p36_vk_bcq.cb_gu) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    const uint64_t x_bytes = (uint64_t)M * d->K * sizeof(float);
    const uint64_t y_bytes = (uint64_t)M * d->N * sizeof(float);
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, y_bytes);
    if (ok && ((d->codec_id == 8u && !d->rotate) || d->codec_id == 16u)) {
        /* Direct F32-input fast path: skips bcq_wht32 completely! */
        if (d->perm_buf && d->codec_id == 8u) {
            if (M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
                struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                    0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
                };
                const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
                p36_vk_prof_next_bytes = d->buf->bytes;
                ok = p36_vk_run_unlocked("bcq_dense_q8r_perm_mm", &p36_vk_bcq.dense_q8r_perm_mm, db, &dpc, sizeof(dpc),
                                         (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            const uint32_t bm = (M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u));
            p36_vk_kernel *k = (bm == 8u) ? &p36_vk_bcq.dense_q8r_perm_m8
                             : ((bm == 4u) ? &p36_vk_bcq.dense_q8r_perm_m4
                             : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_perm_m2
                             : &p36_vk_bcq.dense_q8r_perm_m1));
            const char *op = (bm == 8u) ? "bcq_dense_q8r_perm_m8"
                           : ((bm == 4u) ? "bcq_dense_q8r_perm_m4"
                           : ((bm == 2u) ? "bcq_dense_q8r_perm_m2"
                           : "bcq_dense_q8r_perm_m1"));
            const uint32_t lpr = (d->K >= 512u) ? 32u : ((d->K >= 256u) ? 16u : 8u);
            const uint32_t rn = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            const uint32_t rows_per_wg = (256u / lpr) * rn;
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                     (d->N + rows_per_wg - 1u) / rows_per_wg,
                                     (M + bm - 1u) / bm, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (d->codec_id == 8u && M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_q8r_mm", &p36_vk_bcq.dense_q8r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = (M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u)));
        if (d->codec_id == 8u && bm <= 4u && d->N <= 512u && d->K >= 2048u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_kernel *k1 = (bm == 4u) ? &p36_vk_bcq.dense_q8r_f32_w64_m4
                              : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_f32_w64_m2 : &p36_vk_bcq.dense_q8r_f32_w64);
            const char *op1 = (bm == 4u) ? "bcq_q8r_1row_m4"
                            : ((bm == 2u) ? "bcq_q8r_1row_m2" : "bcq_q8r_1row");
            const uint32_t rn1 = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(op1, k1, db, &dpc, sizeof(dpc),
                                     (d->N + rn1 - 1u) / rn1, (M + bm - 1u) / bm, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        p36_vk_kernel *k = (d->codec_id == 16u)
            ? (bm == 16u ? &p36_vk_bcq.dense_f16_f32_m16 : (bm == 8u ? &p36_vk_bcq.dense_f16_f32_m8
              : (bm == 4u ? &p36_vk_bcq.dense_f16_f32_m4 : (bm == 2u ? &p36_vk_bcq.dense_f16_f32_m2 : &p36_vk_bcq.dense_f16_f32))))
            : (bm == 16u ? &p36_vk_bcq.dense_q8r_f32_m16 : (bm == 8u ? &p36_vk_bcq.dense_q8r_f32_m8
              : (bm == 4u ? &p36_vk_bcq.dense_q8r_f32_m4 : (bm == 2u ? &p36_vk_bcq.dense_q8r_f32_m2 : &p36_vk_bcq.dense_q8r_f32))));
        const char *op = (d->codec_id == 16u)
            ? (bm == 16u ? "bcq_dense_f16_m16" : (bm == 8u ? "bcq_dense_f16_m8"
              : (bm == 4u ? "bcq_dense_f16_m4" : (bm == 2u ? "bcq_dense_f16_m2" : "bcq_dense_f16"))))
            : (bm == 16u ? "bcq_dense_q8r_m16" : (bm == 8u ? "bcq_dense_q8r_m8"
              : (bm == 4u ? "bcq_dense_q8r_m4" : (bm == 2u ? "bcq_dense_q8r_m2" : "bcq_dense_q8r"))));
        uint32_t lpr = d->codec_id == 16u
            ? (d->K >= 256u ? 32u : 16u)
            : (d->K >= 512u ? 32u : (d->K >= 256u ? 16u : 8u));
        const uint32_t rn = (d->codec_id == 8u)
            ? ((bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u)) : 1u;
        uint32_t rows_per_wg = (256u / lpr) * rn;
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    const uint64_t x16_need = (uint64_t)M * d->K * sizeof(uint16_t);
    ok = ok && p36_vk_bcq_ensure_scratch_unlocked(x16_need, 0, 0) &&
         p36_vk_bcq_prep_x16_unlocked(x, M, d->K, d->rotate ? 1u : 0u, d->signs_off, "bcq_wht32");
    if (ok) {
        if (d->codec_id == 7u && M >= 16u && d->N >= 32u && (d->lpr == 32u || d->lpr == 16u)) {
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_q6r_mm", &p36_vk_bcq.dense_q6r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = (d->codec_id == 7u)
            ? ((M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u))))
            : ((d->codec_id == 6u) ? ((M >= 16u) ? 16u : ((M >= 4u) ? 8u : 1u)) : 1u);
        p36_vk_kernel *k = d->codec_id == 6u
            ? (bm == 16u ? &p36_vk_bcq.dense_nf4b_m16 : (bm == 8u ? &p36_vk_bcq.dense_nf4b_m8 : &p36_vk_bcq.dense_nf4b))
            : (d->codec_id == 7u
                ? (bm == 16u ? &p36_vk_bcq.dense_q6r_m16 : (bm == 8u ? &p36_vk_bcq.dense_q6r_m8
                  : (bm == 4u ? &p36_vk_bcq.dense_q6r_m4 : (bm == 2u ? &p36_vk_bcq.dense_q6r_m2 : &p36_vk_bcq.dense_q6r))))
                : &p36_vk_bcq.dense_q8r);
        const char *op = d->codec_id == 6u
            ? (bm == 16u ? "bcq_dense_nf4b_m16" : (bm == 8u ? "bcq_dense_nf4b_m8" : "bcq_dense_nf4b"))
            : (d->codec_id == 7u
                ? (bm == 16u ? "bcq_dense_q6r_m16" : (bm == 8u ? "bcq_dense_q6r_m8"
                  : (bm == 4u ? "bcq_dense_q6r_m4" : (bm == 2u ? "bcq_dense_q6r_m2" : "bcq_dense_q6r"))))
                : "bcq_dense_q8r");
        uint32_t lpr = d->codec_id == 8u
            ? (d->K >= 512u ? 32u : (d->K >= 256u ? 16u : 8u))
            : d->lpr;
        uint32_t rows_per_wg = 256u / lpr;
        struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

static int p36_vk_bcq_ensure_grp_scratch_unlocked(uint64_t need_sp, uint64_t need_tm, uint64_t need_dtmp) {
    if (need_sp > p36_vk_bcq.sp_bytes) {
        if (p36_vk_bcq.sp_buf && !p36_vk_flush_reason_unlocked("bcq_grow_sp")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.sp_buf);
        p36_vk_bcq.sp_buf = p36_vk_tensor_alloc_kind_unlocked(need_sp, true, false);
        p36_vk_bcq.sp_bytes = p36_vk_bcq.sp_buf ? need_sp : 0;
        if (!p36_vk_bcq.sp_buf) return 0;
    }
    if (need_tm > p36_vk_bcq.tm_bytes) {
        if (p36_vk_bcq.tm_buf && !p36_vk_flush_reason_unlocked("bcq_grow_tm")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.tm_buf);
        p36_vk_bcq.tm_buf = p36_vk_tensor_alloc_kind_unlocked(need_tm, true, false);
        p36_vk_bcq.tm_bytes = p36_vk_bcq.tm_buf ? need_tm : 0;
        if (!p36_vk_bcq.tm_buf) return 0;
    }
    if (!p36_vk_bcq.thdr_buf) {
        p36_vk_bcq.thdr_buf = p36_vk_tensor_alloc_kind_unlocked(16u, true, false);
        if (!p36_vk_bcq.thdr_buf) return 0;
    }
    if (need_dtmp > p36_vk_bcq.dtmp_bytes) {
        if (p36_vk_bcq.dtmp_buf && !p36_vk_flush_reason_unlocked("bcq_grow_dtmp")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dtmp_buf);
        p36_vk_bcq.dtmp_buf = p36_vk_tensor_alloc_kind_unlocked(need_dtmp, true, false);
        p36_vk_bcq.dtmp_bytes = p36_vk_bcq.dtmp_buf ? need_dtmp : 0;
        if (!p36_vk_bcq.dtmp_buf) return 0;
    }
    return 1;
}

int p36_gpu_bcq_hc_down_lo_tensor(p36_gpu_tensor *lo, p36_gpu_tensor *inj,
                                  const p36_gpu_tensor *xn, int32_t dense_id, uint32_t M) {
    if (!lo || !inj || !xn || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    int ok = d->codec_id == 8u && !d->rotate && d->N == 260u && d->K == 8192u &&
             p36_gpu_tensor_range_ok(xn, 0, (uint64_t)M * 8192u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(lo, 0, (uint64_t)M * 256u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(inj, 0, (uint64_t)M * 4u * sizeof(float));
    if (ok) {
        const uint32_t bm = (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *kh = (bm == 4u) ? &p36_vk_bcq.hc_down_lo_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_down_lo_m2 : &p36_vk_bcq.hc_down_lo);
        const char *oph = (bm == 4u) ? "bcq_hc_down_lo_m4"
                        : ((bm == 2u) ? "bcq_hc_down_lo_m2" : "bcq_hc_down_lo");
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, xn, lo, inj };
        const uint32_t rnh = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(oph, kh, db, &dpc, sizeof(dpc),
                                 (d->N + rnh - 1u) / rnh, (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_hc_up_mean_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *lo,
                                  const p36_gpu_tensor *xn, int32_t dense_id, uint32_t M) {
    if (!out || !lo || !xn || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    int ok = d->codec_id == 8u && !d->rotate && d->N == 8192u && d->K == 256u &&
             p36_gpu_tensor_range_ok(lo, 0, (uint64_t)M * 256u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(xn, 0, (uint64_t)M * 8192u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(out, 0, (uint64_t)M * 2048u * sizeof(float));
    if (ok) {
        const uint32_t bm = (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *ku = (bm == 4u) ? &p36_vk_bcq.hc_up_mean_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_up_mean_m2 : &p36_vk_bcq.hc_up_mean);
        const char *opu = (bm == 4u) ? "bcq_hc_up_mean_m4"
                        : ((bm == 2u) ? "bcq_hc_up_mean_m2" : "bcq_hc_up_mean");
        struct { uint32_t base_w, sc_off_w, M, _pad; } pc = { 0u, d->sc_off_w, M, 0u };
        const p36_gpu_tensor *db[4] = { d->buf, lo, xn, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(opu, ku, db, &pc, sizeof(pc),
                                 128u, (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_moe_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                           const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                           const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                           uint32_t layer, uint32_t top_k, uint32_t M) {
    if (!out || !x || !topk_ids || !topk_wts || M == 0 || top_k == 0 ||
        layer >= P36_VK_BCQ_MAX_LAYERS) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_moe_entry *l = &p36_vk_bcq.moe[layer];
    if (!p36_vk.ready || !l->ready || !p36_vk_bcq.cb_gu || !p36_vk_bcq.cb_dn) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const uint64_t x_bytes     = (uint64_t)M * l->K * sizeof(float);
    const uint64_t tk_bytes    = (uint64_t)M * top_k * sizeof(uint32_t);
    const uint64_t x16_need    = (uint64_t)M * l->K * sizeof(uint16_t);
    const uint64_t mid_need    = (uint64_t)M * top_k * l->I * sizeof(float);
    const uint64_t mid16_need  = (uint64_t)M * top_k * l->I * sizeof(uint16_t);
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(topk_ids, 0, tk_bytes) &&
             p36_gpu_tensor_range_ok(topk_wts, 0, tk_bytes) &&
             p36_vk_bcq_ensure_scratch_unlocked(x16_need, mid_need, mid16_need);
    const p36_gpu_tensor *sgn = l->signs_buf ? l->signs_buf : (p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu);
    if (ok) {
        if (l->signs_buf) {
            /* Per-layer sign buffer (e.g. MTP layer): bypass global x16 cache to keep sign buffer unambiguous */
            struct { uint32_t M, K, do_rot, signs_off; } wpc = { M, l->K, l->gu_rot ? 1u : 0u, l->gu_signs_off };
            const p36_gpu_tensor *wb[3] = { x, sgn, p36_vk_bcq.x16_buf };
            uint32_t n_blk = M * (l->K >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_gu", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
            p36_vk_bcq.x16_src_root = NULL;
        } else {
            ok = p36_vk_bcq_prep_x16_unlocked(x, M, l->K, l->gu_rot ? 1u : 0u, l->gu_signs_off, "bcq_wht32_gu");
        }
    }
    const bool use_grp = (M >= 16u && top_k <= 16u);
    if (ok && use_grp) {
        const uint32_t n_pairs = M * top_k;
        uint32_t max_tiles = ((n_pairs + 63u) >> 6u) + 256u;
        if (max_tiles > n_pairs) max_tiles = n_pairs;
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)max_tiles * 16u,
            (uint64_t)n_pairs * l->K * sizeof(float));
        if (ok) {
            struct { uint32_t M, top_k, n_experts, _pad; } tpc = { M, top_k, 256u, 0u };
            const p36_gpu_tensor *tb[4] = {
                topk_ids, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf
            };
            ok = p36_vk_run_unlocked("bcq_moe_tiles", &p36_vk_bcq.moe_tiles, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *gb[8] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, p36_vk_bcq.cb_gu
            };
            ok = p36_vk_run_unlocked("bcq_moe_gu_grp", &p36_vk_bcq.moe_gu_grp, gb, &gpc, sizeof(gpc),
                                     (l->I + 63u) >> 6u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, do_rot, signs_off; } wpc = {
                M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
            };
            const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
            uint32_t n_blk = M * top_k * (l->I >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf, p36_vk_bcq.cb_dn
            };
            ok = p36_vk_run_unlocked("bcq_moe_dn_grp", &p36_vk_bcq.moe_dn_grp, db, &dpc, sizeof(dpc),
                                     (l->K + 127u) >> 7u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
            ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                     (l->K + 255u) >> 8u, M, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok) {
        struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
        const p36_gpu_tensor *gb[6] = {
            l->blob, l->et, topk_ids, p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, p36_vk_bcq.cb_gu
        };
        ok = p36_vk_run_unlocked("bcq_moe_gu", &p36_vk_bcq.moe_gu, gb, &gpc, sizeof(gpc),
                                 (l->I + 7u) >> 3u, top_k, M);
    }
    if (ok) {
        struct { uint32_t M, K, do_rot, signs_off; } wpc = {
            M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
        };
        const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
        uint32_t n_blk = M * top_k * (l->I >> 5u);
        ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                 (n_blk + 7u) >> 3u, 1u, 1u);
    }
    if (ok) {
        struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
        if (shared_out && shared_scalar) {
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, topk_ids, topk_wts, p36_vk_bcq.mid16_buf, out, p36_vk_bcq.cb_dn,
                shared_out, shared_scalar
            };
            ok = p36_vk_run_unlocked("bcq_moe_dn_tail", &p36_vk_bcq.moe_dn_tail, db, &dpc, sizeof(dpc),
                                     (l->K + 31u) >> 5u, M, 1u);
        } else {
            const p36_gpu_tensor *db[7] = {
                l->blob, l->et, topk_ids, topk_wts, p36_vk_bcq.mid16_buf, out, p36_vk_bcq.cb_dn
            };
            ok = p36_vk_run_unlocked("bcq_moe_dn", &p36_vk_bcq.moe_dn, db, &dpc, sizeof(dpc),
                                     (l->K + 31u) >> 5u, M, 1u);
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_set_moe_signs(uint32_t layer, const uint32_t *words, uint32_t n_words) {
    if (layer >= P36_VK_BCQ_MAX_LAYERS || !words || !n_words) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || !p36_vk_bcq.moe[layer].ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].signs_buf);
    uint64_t bytes = (uint64_t)n_words * sizeof(uint32_t);
    p36_gpu_tensor *sb = p36_vk_bcq_arena_alloc_unlocked(bytes);
    int ok = sb != NULL;
    if (ok) p36_vk_bcq_copy_into_tensor_unlocked(sb, 0, words, bytes);
    p36_vk_bcq.moe[layer].signs_buf = sb;
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_register_flashhead(int32_t lm_dense_id, const uint32_t *perm, uint32_t V,
                                   const void *centroids_f16, uint32_t C, uint32_t K) {
    if (lm_dense_id < 0 || !perm || !centroids_f16 || !V || !C || C > 512u || (V % C) != 0u || !K) return 0;
    int32_t cent_id = p36_gpu_bcq_register_dense(centroids_f16, (uint64_t)C * K * sizeof(uint16_t),
                                                 16u, C, K, 0u, 0u, 1u, 0u, false);
    if (cent_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)lm_dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[lm_dense_id];
    if (d->N != V || d->K != K || d->codec_id != 8u) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(d->perm_buf);
    d->perm_buf = p36_vk_bcq_arena_alloc_unlocked((uint64_t)V * sizeof(uint32_t));
    if (!d->perm_buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(d->perm_buf, 0, perm, (uint64_t)V * sizeof(uint32_t));

    const uint32_t B = V / C;
    const uint32_t gx = (B + 7u) >> 3u;
    const uint32_t max_p = 64u;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_scores);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_topc);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_part);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out4);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out_topk);
    p36_vk_bcq.fh_scores = p36_vk_tensor_alloc_kind_unlocked((uint64_t)C * sizeof(float), true, false);
    p36_vk_bcq.fh_topc   = p36_vk_tensor_alloc_kind_unlocked((uint64_t)max_p * sizeof(uint32_t), true, false);
    p36_vk_bcq.fh_part   = p36_vk_tensor_alloc_kind_unlocked((uint64_t)gx * max_p * 16u, true, false);
    p36_vk_bcq.fh_out4   = p36_vk_tensor_alloc_kind_unlocked(16u, true, true);
    p36_vk_bcq.fh_out_topk = p36_vk_tensor_alloc_kind_unlocked(
        (uint64_t)P36_GPU_FH_TOPK * (sizeof(int32_t) + sizeof(float)), true, true);
    int ok = p36_vk_bcq.fh_scores && p36_vk_bcq.fh_topc && p36_vk_bcq.fh_part &&
             p36_vk_bcq.fh_out4 && p36_vk_bcq.fh_out_topk;
    if (ok) {
        p36_vk_bcq.fh_lm_id = lm_dense_id;
        p36_vk_bcq.fh_cent_id = cent_id;
        p36_vk_bcq.fh_C = C;
        p36_vk_bcq.fh_B = B;
        p36_vk_bcq.fh_ready = true;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_has_flashhead(void) {
    return p36_vk_bcq.fh_ready ? 1 : 0;
}

int p36_gpu_bcq_flashhead_top2(const p36_gpu_tensor *h, uint32_t top_p,
                               int32_t *out_top1, int32_t *out_top2, float *out_margin) {
    if (!h || !out_top1 || !p36_vk_bcq.fh_ready) return 0;
    if (top_p == 0u) top_p = 24u;
    if (top_p > 64u) top_p = 64u;
    if (top_p > p36_vk_bcq.fh_C) top_p = p36_vk_bcq.fh_C;
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_vk_bcq.fh_cent_id, 1u)) return 0;

    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[p36_vk_bcq.fh_lm_id];
    const uint32_t gx = (p36_vk_bcq.fh_B + 7u) >> 3u;
    int ok = 1;
    {
        struct { uint32_t C, P; } tpc = { p36_vk_bcq.fh_C, top_p };
        const p36_gpu_tensor *tb[2] = { p36_vk_bcq.fh_scores, p36_vk_bcq.fh_topc };
        ok = p36_vk_run_unlocked("bcq_fh_topp", &p36_vk_bcq.fh_topp, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
    }
    if (ok) {
        struct { uint32_t base_w, N, K, sc_off_w, cluster_size, P, gx_tiles, _pad; } lpc = {
            0u, d->N, d->K, d->sc_off_w, p36_vk_bcq.fh_B, top_p, gx, 0u
        };
        const p36_gpu_tensor *lb[5] = { d->buf, h, p36_vk_bcq.fh_topc, d->perm_buf, p36_vk_bcq.fh_part };
        ok = p36_vk_run_unlocked("bcq_fh_lmhead", &p36_vk_bcq.fh_lmhead, lb, &lpc, sizeof(lpc),
                                 gx, top_p, 1u);
    }
    if (ok) {
        struct { uint32_t n_parts; } rpc = { gx * top_p };
        const p36_gpu_tensor *rb[2] = { p36_vk_bcq.fh_part, p36_vk_bcq.fh_out4 };
        ok = p36_vk_run_unlocked("bcq_fh_top2", &p36_vk_bcq.fh_top2, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;

    uint32_t raw[4] = {0, 0, 0, 0};
    if (!p36_gpu_tensor_read(p36_vk_bcq.fh_out4, 0, raw, sizeof(raw))) return 0;
    *out_top1 = (int32_t)raw[0];
    if (out_top2) *out_top2 = (int32_t)raw[1];
    if (out_margin) {
        float v1 = 0.0f, v2 = 0.0f;
        memcpy(&v1, &raw[2], sizeof(float));
        memcpy(&v2, &raw[3], sizeof(float));
        *out_margin = (raw[1] != 0xFFFFFFFFu) ? (v1 - v2) : 0.0f;
    }
    return 1;
}

int p36_gpu_bcq_flashhead_topk(const p36_gpu_tensor *h, uint32_t top_p,
                               int32_t *out_ids, float *out_vals, uint32_t max_k) {
    if (!h || !out_ids || !out_vals || max_k == 0u || !p36_vk_bcq.fh_ready ||
        !p36_vk_bcq.fh_out_topk) return 0;
    if (top_p == 0u) top_p = 24u;
    if (top_p > 64u) top_p = 64u;
    if (top_p > p36_vk_bcq.fh_C) top_p = p36_vk_bcq.fh_C;
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_vk_bcq.fh_cent_id, 1u)) return 0;

    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[p36_vk_bcq.fh_lm_id];
    const uint32_t gx = (p36_vk_bcq.fh_B + 7u) >> 3u;
    int ok = 1;
    {
        struct { uint32_t C, P; } tpc = { p36_vk_bcq.fh_C, top_p };
        const p36_gpu_tensor *tb[2] = { p36_vk_bcq.fh_scores, p36_vk_bcq.fh_topc };
        ok = p36_vk_run_unlocked("bcq_fh_topp", &p36_vk_bcq.fh_topp, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
    }
    if (ok) {
        struct { uint32_t base_w, N, K, sc_off_w, cluster_size, P, gx_tiles, _pad; } lpc = {
            0u, d->N, d->K, d->sc_off_w, p36_vk_bcq.fh_B, top_p, gx, 0u
        };
        const p36_gpu_tensor *lb[5] = { d->buf, h, p36_vk_bcq.fh_topc, d->perm_buf, p36_vk_bcq.fh_part };
        ok = p36_vk_run_unlocked("bcq_fh_lmhead", &p36_vk_bcq.fh_lmhead, lb, &lpc, sizeof(lpc),
                                 gx, top_p, 1u);
    }
    if (ok) {
        struct { uint32_t n_parts; } rpc = { gx * top_p };
        const p36_gpu_tensor *rb[2] = { p36_vk_bcq.fh_part, p36_vk_bcq.fh_out_topk };
        ok = p36_vk_run_unlocked("bcq_fh_topk", &p36_vk_bcq.fh_topk, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;

    struct {
        int32_t ids[P36_GPU_FH_TOPK];
        float   vals[P36_GPU_FH_TOPK];
    } raw;
    if (!p36_gpu_tensor_read(p36_vk_bcq.fh_out_topk, 0, &raw, sizeof(raw))) return 0;
    uint32_t lim = max_k < P36_GPU_FH_TOPK ? max_k : P36_GPU_FH_TOPK;
    int n = 0;
    for (uint32_t i = 0; i < lim; i++) {
        if (raw.ids[i] < 0) break;
        out_ids[n] = raw.ids[i];
        out_vals[n] = raw.vals[i];
        n++;
    }
    return n;
}
