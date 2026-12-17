/* =========================================================================
 * BCQ (BC-250-native XCOAL weight format) Vulkan runtime.
 *
 * Owns:
 *   - 6 wave32 compute pipelines (bcq_wht32, bcq_dense_{nf4b,q6r,q8r},
 *     bcq_moe_gate_up, bcq_moe_down)
 *   - Dedicated planned DEVICE_LOCAL bump arena (packs ~12 GiB of weights
 *     into exactly sized amdgpu BOs)
 *   - Global codebooks (cb_gu, cb_dn), packed 1-bit WHT-32 sign masks,
 *     dense tensor registry, and per-layer MoE (blob + expert_table) registry
 *   - Lazily grown GPU-only activation scratch (x16, mid, mid16)
 * ========================================================================= */

#define P36_VK_BCQ_MAX_DENSE  1024u
#define P36_VK_BCQ_MAX_LAYERS 64u
/* Placement on split UMA depends on individual allocation sizes. Never split
 * a tensor across buffers. Keep the 2 GiB baseline unless explicitly tuned. */
static uint64_t p36_bcq_arena_cap(void) {
    const char *s = getenv("HR_BCQ_BLOCK_MIB");
    if (s && !strcmp(s, "512")) return 512ull << 20;
    if (s && !strcmp(s, "1024")) return 1024ull << 20;
    return 2ull << 30;
}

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
    p36_vk_kernel hr04_q6;
    p36_vk_kernel hr04_p3;
    p36_vk_kernel hr04_p4;
    p36_vk_kernel hr04_fq8;
    p36_vk_kernel hr04_q8;
    p36_vk_kernel hr04_fperm;
    p36_vk_kernel hr04_perm;
    p36_vk_kernel hr04_small;
    p36_vk_kernel hr04_sr3;
    p36_vk_kernel hr04_sr4;
    p36_vk_kernel hr04_lo;
    p36_vk_kernel hr04_lr3;
    p36_vk_kernel hr04_lr4;
    p36_vk_kernel hr04_up;
    p36_vk_kernel dense_q6r_m4;
    p36_vk_kernel dense_q6r_m8;
    p36_vk_kernel dense_q6r_m16;
    p36_vk_kernel hr04_q6r_vec;
    p36_vk_kernel hr05_pfq6;
    p36_vk_kernel dense_q6r_mm;
    p36_vk_kernel dense_q6r_mm_pitch33;
    p36_vk_kernel dense_q6r_mm_pitch33_pingpong;
    p36_vk_kernel dense_q8r;
    p36_vk_kernel dense_q8r_f32;
    p36_vk_kernel dense_q8r_f32_w64;
    p36_vk_kernel dense_q8r_f32_w64_m2;
    p36_vk_kernel dense_q8r_f32_w64_m4;
    p36_vk_kernel dense_q8r_f32_m2;
    p36_vk_kernel dense_q8r_f32_m4;
    p36_vk_kernel dense_q8r_f32_m8, dense_q8r_f32_m8_wave;
    p36_vk_kernel dense_q8r_f32_m16;
    p36_vk_kernel hr04_q8r_vec;
    p36_vk_kernel strip05;
    p36_vk_kernel dense_q8r_mm;
    p36_vk_kernel dense_q8r_mm_pitch33;
    p36_vk_kernel dense_q8r_hc_64x32;
    p36_vk_kernel dense_q8r_mm_pitch33_pingpong;
    p36_vk_kernel dense_q8r_perm_m1;
    p36_vk_kernel dense_q8r_perm_m2;
    p36_vk_kernel dense_q8r_perm_m4;
    p36_vk_kernel dense_q8r_perm_m8, dense_q8r_perm_m8_wave;
    p36_vk_kernel dense_q8r_perm_mm;
    p36_vk_kernel dense_q8r_perm_mm_pitch33;
    p36_vk_kernel hc_down_lo;
    p36_vk_kernel hc_down_lo_m2;
    p36_vk_kernel hc_down_lo_m4, hc_down_lo_m8;
    p36_vk_kernel hc_up_mean;
    p36_vk_kernel hc_up_mean_m2;
    p36_vk_kernel hr05_hc;
    p36_vk_kernel hc_up_mean_m4, hc_up_mean_m8;
    /* split-K small-M GEMMs (P36_BCQ_SPLITK) */
    p36_vk_kernel sk_q8r;
    p36_vk_kernel sk_q8r_perm;
    p36_vk_kernel sk_q8r_w2;
    p36_vk_kernel sk_q8r_w4;
    p36_vk_kernel sk_q8r_b16;
    p36_vk_kernel sk_mm_q8r;
    p36_vk_kernel sk_q6r;
    p36_vk_kernel sk_red;
    p36_vk_kernel sk_red_hclo;
    p36_vk_kernel sk_hcup;
    p36_vk_kernel dense_f16_f32;
    p36_vk_kernel dense_f16_f32_m2;
    p36_vk_kernel dense_f16_f32_m4;
    p36_vk_kernel dense_f16_f32_m8;
    p36_vk_kernel dense_f16_f32_m16;
    p36_vk_kernel fh_topp;
    p36_vk_kernel fh_lmhead;
    p36_vk_kernel fh_top2;
    p36_vk_kernel fh_topk;
    p36_vk_kernel fh_topk_sort;
    p36_vk_kernel moe_gu;
    p36_vk_kernel moe_dn;
    p36_vk_kernel moe_dn_tail;
    p36_vk_kernel moe_tiles;
    p36_vk_kernel moe_gu_grp;
    p36_vk_kernel moe_gu_grp_pitch33;
    p36_vk_kernel hr04_wave;
    p36_vk_kernel hr05_pfgu, hr05_pfdn;
    p36_vk_kernel moe_dn_grp;
    p36_vk_kernel moe_dn_grp_pitch33;
    p36_vk_kernel moe_reduce;
    p36_vk_kernel moe_gu_mf;
    p36_vk_kernel hr05_gu;
    p36_vk_kernel hr05_dn;
    p36_vk_kernel hr05_q2;
    p36_vk_kernel hr05_q3;
    p36_vk_kernel hr05_p2;
    p36_vk_kernel hr05_p3;
    p36_vk_kernel hr05_q6;
    p36_vk_kernel hr04_vgu;
    p36_vk_kernel hr04_vd4;
    p36_vk_kernel hr04_vd8;
    p36_vk_kernel moe_dn_tail_mf;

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
    p36_gpu_tensor *sk_buf;   /* split-K partials / hc_up gates */
    uint64_t sk_bytes;
    /* PF2K 'x': RNE f16 copy of the last Q8R prefill input (cache key root/offset/gen/M/K) */
    p36_gpu_tensor *pfx_buf;
    uint64_t pfx_bytes;
    const p36_gpu_tensor *pfx_root;
    uint64_t pfx_off, pfx_gen;
    uint32_t pfx_M, pfx_K;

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
    p36_vk_bcq.hr04_q6 = P36_VK_KERNEL("vulkan/bcq_hr04_q6.spv", 4, 32, 4u);
    p36_vk_bcq.hr04_p3 = P36_VK_KERNEL("vulkan/bcq_hr04_p3.spv", 4, 32, 4u);
    p36_vk_bcq.hr04_p4 = P36_VK_KERNEL("vulkan/bcq_hr04_p4.spv", 4, 32, 4u);
    p36_vk_bcq.hr04_fq8 = P36_VK_KERNEL("vulkan/bcq_hr04_fq8.spv", 3, 28, 4u);
    p36_vk_bcq.hr04_q8 = P36_VK_KERNEL("vulkan/bcq_hr04_q8.spv", 3, 28, 4u);
    p36_vk_bcq.hr04_fperm = P36_VK_KERNEL("vulkan/bcq_hr04_fperm.spv", 4, 28, 4u);
    p36_vk_bcq.hr04_perm = P36_VK_KERNEL("vulkan/bcq_hr04_perm.spv", 4, 28, 4u);
    p36_vk_bcq.hr04_small = P36_VK_KERNEL("vulkan/bcq_hr04_small.spv", 3, 28, 4u);
    p36_vk_bcq.hr04_sr3 = P36_VK_KERNEL("vulkan/bcq_hr04_sr3.spv", 3, 28, 4u);
    p36_vk_bcq.hr04_sr4 = P36_VK_KERNEL("vulkan/bcq_hr04_sr4.spv", 3, 28, 4u);
    p36_vk_bcq.hr04_lo = P36_VK_KERNEL("vulkan/bcq_hr04_lo.spv", 4, 28, 12u);
    p36_vk_bcq.hr04_lr3 = P36_VK_KERNEL("vulkan/bcq_hr04_lr3.spv", 4, 28, 12u);
    p36_vk_bcq.hr04_lr4 = P36_VK_KERNEL("vulkan/bcq_hr04_lr4.spv", 4, 28, 12u);
    p36_vk_bcq.hr04_up = P36_VK_KERNEL("vulkan/bcq_hr04_up.spv", 4, 16, 8u);
    p36_vk_bcq.dense_q6r_m4      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m4.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m8      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m8.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m16     = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m16.spv",     4, 32, 1u << 2);
    p36_vk_bcq.hr04_q6r_vec = P36_VK_KERNEL("vulkan/bcq_hr04_q6r_vec.spv", 4, 32, 1u << 2);
    p36_vk_bcq.hr05_pfq6 = P36_VK_KERNEL("vulkan/bcq_hr05_pfq6.spv", 4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_mm      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_mm.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_mm_pitch33      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_mm_pitch33.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_mm_pitch33_pingpong      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_mm_pitch33_pingpong.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r         = P36_VK_KERNEL("vulkan/bcq_dense_q8r.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_f32        = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32.spv",        3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64.spv",    3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m2 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m2.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m4 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m4.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m2     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m2.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m4     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m4.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m8_wave = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m8_wave.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m8     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m8.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m16    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m16.spv",    3, 28, 1u << 2);
    p36_vk_bcq.hr04_q8r_vec = P36_VK_KERNEL("vulkan/bcq_hr04_q8r_vec.spv", 3, 28, 1u << 2);
    p36_vk_bcq.strip05 = P36_VK_KERNEL("vulkan/bcq_hr05_strip.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_mm         = P36_VK_KERNEL("vulkan/bcq_dense_q8r_mm.spv",         3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_mm_pitch33         = P36_VK_KERNEL("vulkan/bcq_dense_q8r_mm_pitch33.spv",         3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_hc_64x32 = P36_VK_KERNEL("vulkan/bcq_hr04_hc.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_mm_pitch33_pingpong         = P36_VK_KERNEL("vulkan/bcq_dense_q8r_mm_pitch33_pingpong.spv",         3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m1    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m1.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m2    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m2.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m4    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m4.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m8_wave = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m8_wave.spv", 4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m8    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m8.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_mm    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_mm.spv",    4, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_mm_pitch33    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_mm_pitch33.spv",    4, 28, 1u << 2);
    p36_vk_bcq.hc_down_lo           = P36_VK_KERNEL("vulkan/bcq_hc_down_lo.spv",           4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m2        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m2.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m8 = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m8.spv", 4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m4        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m4.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_up_mean           = P36_VK_KERNEL("vulkan/bcq_hc_up_mean.spv",           4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m2        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m2.spv",        4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m8 = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m8.spv", 4, 16, 1u << 3);
    p36_vk_bcq.hr05_hc = P36_VK_KERNEL("vulkan/bcq_hr05_hc.spv", 4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m4        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m4.spv",        4, 16, 1u << 3);
    p36_vk_bcq.sk_q8r      = P36_VK_KERNEL("vulkan/bcq_sk_q8r.spv",      3, 28, 1u << 2);
    p36_vk_bcq.sk_q8r_perm = P36_VK_KERNEL("vulkan/bcq_sk_q8r_perm.spv", 4, 28, 1u << 2);
    p36_vk_bcq.sk_q8r_w2   = P36_VK_KERNEL("vulkan/bcq_sk_q8r_w2.spv",   3, 28, 1u << 2);
    p36_vk_bcq.sk_q8r_w4   = P36_VK_KERNEL("vulkan/bcq_sk_q8r_w4.spv",   3, 28, 1u << 2);
    p36_vk_bcq.sk_q8r_b16  = P36_VK_KERNEL("vulkan/bcq_sk_q8r_b16.spv",  3, 28, 1u << 2);
    p36_vk_bcq.sk_mm_q8r   = P36_VK_KERNEL("vulkan/bcq_sk_mm_q8r.spv",   3, 28, 1u << 2);
    p36_vk_bcq.sk_q6r      = P36_VK_KERNEL("vulkan/bcq_sk_q6r.spv",      4, 36, 1u << 2);
    p36_vk_bcq.sk_red      = P36_VK_KERNEL("vulkan/bcq_sk_red.spv",      2, 16, 1u << 1);
    p36_vk_bcq.sk_red_hclo = P36_VK_KERNEL("vulkan/bcq_sk_red_hclo.spv", 3, 16, (1u << 1) | (1u << 2));
    p36_vk_bcq.sk_hcup     = P36_VK_KERNEL("vulkan/bcq_sk_hcup.spv",     3, 16, 1u << 2);
    p36_vk_bcq.dense_f16_f32     = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m2  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m2.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m4  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m4.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m8  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m8.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m16 = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m16.spv", 3, 28, 1u << 2);
    p36_vk_bcq.fh_topp           = P36_VK_KERNEL("vulkan/bcq_fh_topp.spv",           2, 8,  1u << 1);
    p36_vk_bcq.fh_lmhead         = P36_VK_KERNEL("vulkan/bcq_fh_lmhead.spv",         5, 32, 1u << 4);
    p36_vk_bcq.fh_top2           = P36_VK_KERNEL("vulkan/bcq_fh_top2.spv",           2, 4,  1u << 1);
    p36_vk_bcq.fh_topk           = P36_VK_KERNEL("vulkan/bcq_fh_topk.spv",           2, 4,  1u << 1);
    p36_vk_bcq.fh_topk_sort      = P36_VK_KERNEL("vulkan/bcq_fh_topk_sort.spv",      2, 4,  1u << 1);
    p36_vk_bcq.moe_gu            = P36_VK_KERNEL("vulkan/bcq_moe_gate_up.spv",       6, 16, 1u << 4);
    p36_vk_bcq.moe_dn            = P36_VK_KERNEL("vulkan/bcq_moe_down.spv",          7, 16, 1u << 5);
    p36_vk_bcq.moe_dn_tail       = P36_VK_KERNEL("vulkan/bcq_moe_down_tail.spv",     9, 16, 1u << 5);
    p36_vk_bcq.moe_tiles         = P36_VK_KERNEL("vulkan/bcq_moe_tiles.spv",         4, 16, (1u << 1) | (1u << 2) | (1u << 3));
    p36_vk_bcq.moe_gu_grp        = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_grp.spv",   8, 16, 1u << 6);
    p36_vk_bcq.moe_gu_grp_pitch33        = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_grp_pitch33.spv",   8, 16, 1u << 6);
    p36_vk_bcq.hr04_wave        = P36_VK_KERNEL("vulkan/bcq_hr04_wave.spv",   8, 16, 1u << 6);
    p36_vk_bcq.hr05_pfgu = P36_VK_KERNEL("vulkan/bcq_hr05_pfgu.spv", 8, 16, 1u << 6);
    p36_vk_bcq.hr05_pfdn = P36_VK_KERNEL("vulkan/bcq_hr05_pfdn.spv", 9, 16, 1u << 7);
    p36_vk_bcq.moe_dn_grp        = P36_VK_KERNEL("vulkan/bcq_moe_down_grp.spv",      9, 16, 1u << 7);
    p36_vk_bcq.moe_dn_grp_pitch33        = P36_VK_KERNEL("vulkan/bcq_moe_down_grp_pitch33.spv",      9, 16, 1u << 7);
    p36_vk_bcq.moe_reduce        = P36_VK_KERNEL("vulkan/bcq_moe_reduce.spv",        2, 16, 1u << 1);
    p36_vk_bcq.moe_gu_mf         = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_mf.spv",    6, 16, 1u << 4);
    p36_vk_bcq.hr05_gu = P36_VK_KERNEL("vulkan/bcq_hr05_gu.spv", 6, 16, 1u << 4);
    p36_vk_bcq.hr05_dn = P36_VK_KERNEL("vulkan/bcq_hr05_dn.spv", 9, 16, 1u << 5);
    p36_vk_bcq.hr05_q2 = P36_VK_KERNEL("vulkan/bcq_hr05_q2.spv", 3, 28, 1u << 2);
    p36_vk_bcq.hr05_q3 = P36_VK_KERNEL("vulkan/bcq_hr05_q3.spv", 3, 28, 1u << 2);
    p36_vk_bcq.hr05_p2 = P36_VK_KERNEL("vulkan/bcq_hr05_p2.spv", 4, 28, 1u << 2);
    p36_vk_bcq.hr05_p3 = P36_VK_KERNEL("vulkan/bcq_hr05_p3.spv", 4, 28, 1u << 2);
    p36_vk_bcq.hr05_q6 = P36_VK_KERNEL("vulkan/bcq_hr05_q6.spv", 4, 32, 1u << 2);
    p36_vk_bcq.hr04_vgu = P36_VK_KERNEL("vulkan/bcq_hr04_vgu.spv", 6, 16, 1u << 4);
    p36_vk_bcq.hr04_vd4 = P36_VK_KERNEL("vulkan/bcq_hr04_vd4.spv", 9, 16, 1u << 5);
    p36_vk_bcq.hr04_vd8 = P36_VK_KERNEL("vulkan/bcq_hr04_vd8.spv", 9, 16, 1u << 5);
    p36_vk_bcq.moe_dn_tail_mf    = P36_VK_KERNEL("vulkan/bcq_moe_down_tail_mf.spv",  9, 16, 1u << 5);
    p36_vk_bcq.kernels_inited = true;
}

/* Device-local BCQ scratch normally grows monotonically. Preserve the
 * actual decode allocations and discard the transient roots on retirement.
 * No global drain, weight moves or host reads of submitted work. */
static struct {
    unsigned mode;
    p36_gpu_tensor *loan_mid, *loan_mid16;
    p36_gpu_tensor *x16, *mid, *mid16, *sp, *tm, *dtmp, *sk;
} hr04_bcq;

static _Thread_local bool hr05_pf, hr05_down, hr05_routes;
void hr05_pf_set(bool enabled, bool down, bool routes) {
    hr05_down = down;
    hr05_pf = enabled;
    hr05_routes = routes;
}

/* Diagnostic only, after the Vulkan mutex is released. Count the current
 * layer's actual assignments, including split experts. 64 is a multiple of
 * both tier widths, so rounding the total per expert gives exact tier work.
 * Projection dispatches exclude the unchanged sorter, WHT and reduction. */
static void hr05_report(const p36_gpu_tensor *ids, uint32_t layer, bool active) {
    uint32_t id[4096], cnt[256] = {0};
    if (!p36_gpu_tensor_read(ids, 0, id, sizeof(id))) {
        fprintf(stderr, "HR05_ROUTE_ERROR layer=%u read\n", layer);
        return;
    }
    for (unsigned r = 0; r < 4096; ++r) {
        if (id[r] >= 256u) {
            fprintf(stderr, "HR05_ROUTE_ERROR layer=%u id\n", layer);
            return;
        }
        ++cnt[id[r]];
    }
    uint32_t p16 = 0, p8 = 0, tiny = 0, tiles = 0;
    char counts[256 * 5 + 1];
    size_t off = 0;
    for (unsigned e = 0; e < 256; ++e) {
        if (cnt[e] % 64u && cnt[e] % 64u <= 8u) ++tiny;
        p16 += (cnt[e] + 15u) & ~15u;
        p8 += (cnt[e] + 7u) & ~7u;
        tiles += (cnt[e] + 63u) / 64u;
        int n = snprintf(counts + off, sizeof(counts) - off, "%s%u", e ? "," : "", cnt[e]);
        if (n < 0 || (size_t)n >= sizeof(counts) - off) return;
        off += (size_t)n;
    }
    fprintf(stderr, "HR05_ROUTES layer=%u requested=%d active=%d rows=512 real=4096 "
            "p16=%u p8=%u executed=%u down=%u tiles=%u proj_dispatches=2 counts=%s\n",
            layer, hr05_pf, active, p16, p8, active && hr05_pf ? p16 - 8u*tiny : p16, active && hr05_down ? p8 : p16, tiles, counts);
}

static _Thread_local bool hr05_q6_on;
void hr05_q6_set(bool on) { hr05_q6_on = on; }

static _Thread_local bool strip05;
void hr05_strip_set(bool enabled) { strip05=enabled; }
static _Thread_local unsigned hr04_dense;
void hr04_dense_set(unsigned mode) { hr04_dense = mode; }
static _Thread_local unsigned hr05_mode;
static _Thread_local unsigned *hr05_counts;
void hr05_decoder(unsigned mode, unsigned *counts) {
    hr05_mode = mode;
    hr05_counts = counts;
}

bool hr04_bcq_switch(unsigned mode, p36_gpu_tensor *mid, p36_gpu_tensor *mid16,
                      p36_gpu_tensor *embed, p36_gpu_tensor *ple) {
    pthread_mutex_lock(&p36_vk_mu);
    if (mode) {
        p36_vk_bcq_init_kernels_unlocked();
        if (!embed || !ple || embed->owner || ple->owner || !embed->data || !ple->data ||
            hr04_bcq.mode || (mode >= 3 && !p36_vk.subgroup_size_control) ||
            ((mode == 3 || mode == 5) && !p36_vk_kernel_init(&p36_vk_bcq.hr04_wave)) ||
            ((mode == 4 || mode == 5) && !p36_vk_kernel_init(&p36_vk_bcq.dense_q8r_hc_64x32))) {
            pthread_mutex_unlock(&p36_vk_mu);
            return false;
        }
        /* Switch host access to the pending-reader check. The next host
         * write waits for all earlier uses, including previous GPU writes.
         * Recording a GPU write on the restored root sets gpu_written again. */
        embed->gpu_written = ple->gpu_written = false;
    } else if (!hr04_bcq.mode) {
        pthread_mutex_unlock(&p36_vk_mu);
        return false;
    }
#define HR04_SWITCH(f) do { \
        p36_gpu_tensor *old = p36_vk_bcq.f##_buf; \
        p36_gpu_tensor *next = mode ? NULL : hr04_bcq.f; \
        hr04_bcq.f = mode ? old : NULL; \
        p36_vk_bcq.f##_buf = next; \
        p36_vk_bcq.f##_bytes = next ? next->bytes : 0; \
        if (!mode) p36_vk_tensor_release_unlocked(old); \
    } while (0)
    HR04_SWITCH(x16); HR04_SWITCH(mid); HR04_SWITCH(mid16);
    HR04_SWITCH(sp); HR04_SWITCH(tm); HR04_SWITCH(dtmp); HR04_SWITCH(sk);
#undef HR04_SWITCH
    p36_vk_bcq.x16_src_root = NULL;
    p36_vk_bcq.pfx_root = NULL;
    hr04_bcq.loan_mid = mid;
    hr04_bcq.loan_mid16 = mid16;
    hr04_bcq.mode = mode;
    pthread_mutex_unlock(&p36_vk_mu);
    return true;
}


/* One choice per forward pass, protected by p36_vk_mu. Each kernel owns a
 * separate pipeline. Missing, unreadable or malformed file -> baseline. */
static const char *hr04_verify_mode(uint32_t layer) {
    const char *path = getenv("HR_VERIFY04_FILE");
    if (!path || !*path) return getenv("HR_VERIFY04");
    static char mode[16];
    static bool initialized;
    if (!layer || !initialized) {
        initialized = true;
        mode[0] = '\0';
        FILE *file = fopen(path, "r");
        if (file) {
            if (fgets(mode, sizeof(mode), file)) mode[strcspn(mode, "\r\n")] = '\0';
            fclose(file);
        }
    }
    return mode;
}

static bool p36_vk_bcq_rowfast(uint32_t M) {
    if (M < 2u || M >= 16u) return false;
    const char *v = getenv("P36_BCQ_ROWFAST");
    return !(v && v[0] == '0');
}

/* LAB. Loaded once under p36_vk_mu. The source mapping belongs to the bank
 * only after successful registration. All bytes stay at their XCOAL offsets.
 * Owner tags are 1-based. A 16 KiB block never straddles two expert records. */
#ifndef _WIN32
#include <sys/mman.h>
#endif
enum { HR_BLOCK = 16384, HR_CAP = 306970624, HR_LAYERS = 40 };
static const uint32_t hr_size[40]={306970624,295370752,302448640,286326784,295174144,282329088,279445504,277676032,286523392,288882688,286326784,287178752,290258944,289865728,295108608,284753920,280428544,280297472,281739264,276496384,265158656,263520256,254279680,264830976,258539520,253886464,249692160,249495552,252575744,252379136,243662848,241762304,243859456,242876416,241762304,251002880,242876416,251199488,254935040,251658240};
static const uint32_t hr_group[40]={0,0,0,0,0,0,1,1,1,1,1,1,2,2,2,2,2,2,2,3,3,3,3,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5};
static const uint32_t hr_base[40]={0,271384576,528482304,793706496,1042546688,1300824064,0,241762304,485097472,735772672,989790208,1239941120,0,254672896,508100608,766050304,1011154944,1255604224,1499922432,0,240254976,469434368,699269120,921829376,1152778240,1378418688,0,218431488,434569216,654573568,873660416,1085014016,1292828672,0,209584128,419495936,638058496,849739776,1069547520,1293615104};
static const uint32_t hr_end[40]={271384576,528482304,793706496,1042546688,1300824064,1544552448,241762304,485097472,735772672,989790208,1239941120,1492779008,254672896,508100608,766050304,1011154944,1255604224,1499922432,1746665472,240254976,469434368,699269120,921829376,1152778240,1378418688,1599537152,218431488,434569216,654573568,873660416,1085014016,1292828672,1502674944,209584128,419495936,638058496,849739776,1069547520,1293615104,1514799104};
static const uint32_t hr_tail[6]={1544552448,1492779008,1746665472,1599537152,1502674944,1514799104};
static const uint32_t hr_total[6]={1583153152,1530462208,1786314752,1635778560,1536688128,1548091392};
static const uint32_t hr_mask[40][8]={
{0u,687865856u,0u,528u,2147483648u,1090520196u,2160590848u,4286149781u},
{286269440u,536887296u,2692743168u,671092738u,1581312u,1048585u,1074098176u,4010283016u},
{16779264u,1048577u,33554433u,4096u,34996736u,541097986u,168872193u,4066383172u},
{134217792u,2654220u,1074266112u,67371044u,3229876232u,68161536u,1275101768u,27566209u},
{536870920u,302055432u,384u,526592u,537133057u,131328u,405046320u,1787975824u},
{143668232u,2147487744u,2097152u,8389632u,38u,11776u,69239041u,3350855938u},
{2148007936u,664064u,2147483648u,881345024u,134217773u,1115684892u,1816933120u,0u},
{671088640u,16u,33554464u,512u,2885681408u,135266560u,1092905293u,2442281064u},
{128u,32936u,0u,626816u,524800u,1140883458u,3760078976u,1617560170u},
{0u,268452866u,16384u,1u,4104u,2684420426u,136325520u,399806914u},
{0u,262144u,16782850u,3222290435u,545278475u,1251508224u,202491909u,0u},
{8388608u,16777216u,524288u,8519680u,135045640u,2617247778u,2164654664u,1124732u},
{262144u,2560u,167774208u,1073741952u,50331712u,218137856u,50547848u,236093977u},
{2147483649u,33559040u,134316544u,2228224u,4196354u,393217u,76611584u,3857401092u},
{65536u,268501016u,584u,4096u,20u,134744096u,21069976u,4128173056u},
{0u,822873152u,1082376u,25166084u,270139408u,606175272u,17171282u,0u},
{67108864u,2818588672u,525312u,8389008u,203718688u,1637894788u,2021793858u,0u},
{8240u,2684355584u,8523776u,2375748u,268566784u,16448u,581174304u,3095660696u},
{2u,557313u,1073741840u,0u,8421376u,2147551360u,1090667264u,4226374145u},
{8208u,2097666u,25231360u,2168717320u,269648938u,1087390403u,18848u,0u},
{138412040u,1074929668u,1074069504u,1082146818u,2695528592u,508184864u,1u,0u},
{536870914u,8389632u,256u,1050802u,139264u,1610662400u,566231296u,1553285411u},
{8388608u,0u,1097728u,516u,1079247372u,134217744u,1630085192u,2833434881u},
{4608u,1073741840u,67305472u,267266u,67649536u,41943056u,159688832u,2743601795u},
{1073750016u,4194432u,1048577u,16777216u,135430148u,17490u,88736302u,19379u},
{10485760u,536875136u,1024u,262144u,1077936832u,276824400u,817912064u,383861794u},
{256u,0u,0u,537922048u,2097681u,864059456u,335675424u,3426954926u},
{67110912u,2684489728u,1142949888u,4194560u,0u,337686530u,84068608u,872645936u},
{25165824u,2147483648u,4096u,2153775104u,407187968u,1084228760u,2726297608u,2596282377u},
{8u,18944u,1074266112u,33624320u,67141768u,16778816u,1141637248u,4236843266u},
{36u,131072u,2685403136u,1611661440u,16779264u,143794180u,135282816u,4287759620u},
{2624u,8u,8275u,1050704u,270599172u,67239936u,143673344u,3585900544u},
{134758928u,1026u,4u,536870912u,2290090060u,2147680520u,2148008448u,3471847436u},
{151519368u,524288u,1073742849u,1664u,2193621504u,1342177284u,12595489u,3959433984u},
{1050624u,1048580u,0u,33554448u,136314880u,1073776640u,539690240u,2146271586u},
{0u,33554432u,337905664u,168820754u,134144u,536871424u,134266884u,4291133640u},
{0u,532480u,67109381u,1217409024u,2164261888u,279217154u,69928080u,4028629024u},
{0u,0u,1073743968u,96u,270541986u,33554432u,88875016u,4285270280u},
{0u,32768u,35651584u,20480u,1216356864u,303302u,67240128u,4291706896u},
{0u,0u,815792128u,235063296u,9633802u,8704u,33685504u,4289746960u}};

typedef struct {
    const uint8_t *map, *src;
    uint64_t length;
    uint32_t pos[257], cold[256];
} hr_bank_source;

static struct {
    hr_bank_source source[HR_LAYERS];
    p36_gpu_tensor *slot[6];
    uint8_t owner[6][36 * 99];
    uint64_t calls, copied, requested;
    uint64_t stage_ns, copy_ns;   /* PF2K: time in hr_bank_stage / in its expert copies */
} hr_bank;

/* PF2K 'b': the cold-expert copies of one hr_bank_stage call run on several threads
 * (P36_PF2K_BANK_THREADS, default 6) instead of one memcpy loop under the mutex while the GPU idles.
 * Same bytes, same tags: only the copy is split by byte ranges. */
typedef struct { uint8_t *dst; const uint8_t *src; uint64_t len; } hr_copy_seg;
typedef struct { const hr_copy_seg *seg; uint32_t n; uint64_t from, to; } hr_copy_job;
static void *hr_copy_main(void *arg) {
    const hr_copy_job *j = arg;
    uint64_t pos = 0;
    for (uint32_t i = 0; i < j->n; i++) {
        const uint64_t a = pos, b = pos + j->seg[i].len;
        pos = b;
        const uint64_t lo = a > j->from ? a : j->from, hi = b < j->to ? b : j->to;
        if (lo < hi) memcpy(j->seg[i].dst + (lo - a), j->seg[i].src + (lo - a), hi - lo);
    }
    return NULL;
}
static void hr_copy_parallel(const hr_copy_seg *seg, uint32_t n, uint64_t total) {
    static int nt = -1;
    if (nt < 0) { const char *v = getenv("P36_PF2K_BANK_THREADS"); nt = (v && atoi(v) > 0) ? atoi(v) : 6; if (nt > 16) nt = 16; }
    pthread_t th[16]; hr_copy_job jobs[16]; int started[16] = {0};
    const uint64_t per = (total + (uint64_t)nt - 1u) / (uint64_t)nt;
    for (int t = 0; t < nt; t++) {
        jobs[t] = (hr_copy_job){ seg, n, (uint64_t)t * per, (uint64_t)(t + 1) * per > total ? total : (uint64_t)(t + 1) * per };
        if (t > 0) started[t] = pthread_create(&th[t], NULL, hr_copy_main, &jobs[t]) == 0;
    }
    hr_copy_main(&jobs[0]);
    for (int t = 1; t < nt; t++) { if (started[t]) pthread_join(th[t], NULL); else hr_copy_main(&jobs[t]); }
}

enum { HR_CUT=4096, HR_DRAIN=0, HR_CROSS=0 };
static const uint32_t hr_large[6]={1776074752,1713324032,2010284032,1849688064,1750597632,1743486976};
static const uint32_t hr_cache_group[22]={1,1,2,3,3,3,4,4,4,5,5,0,0,0,0,0,1,2,2,2,2,5};
static const uint32_t hr_cache_off[22]={1530462208,1601765376,1786314752,1635778560,1707081728,1778384896,1536688128,1607991296,1679294464,1548091392,1619394560,1583153152,1620901888,1658650624,1696399360,1734148096,1673068544,1857617920,1895366656,1933115392,1970864128,1690697728};
static const uint32_t hr_stride[22]={544,544,544,544,544,544,544,544,544,544,544,288,288,288,288,288,288,288,288,288,288,288};
static const uint32_t hr_move[40][256]={
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1629208576,0,0,1616773120,0,1615151104,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1613529088,0,0,0,0,1611907072,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1684602880,0,0,1694334976,0,0,0,0,1646608384,0,0,1645379584,0,0,0,0,0,0,0,0,0,0,0,0,0,1644150784,0,0,0,0,0,1683570688,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1775239168,0,0,1774403584,1773568000,0,0,0,0,0,0,0,1772732416,1771896832,0,1770422272,0,1769586688,0,0,1702985728,0,0,1768751104,0,1767915520,1767079936,1766244352,0,1765408768,0,0,1764573184,1763737600,1762902016,1762066432,0,1761230848,1760395264,1759559680,1758724096,1757888512,1757052928,1756217344,1755381760},
{0,0,0,0,0,0,0,0,0,0,0,0,0,1610285056,0,0,0,0,0,0,1608663040,0,0,0,1607041024,0,0,0,1605419008,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1603796992,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1642921984,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1602174976,0,0,0,0,0,1682538496,0,1641693184,0,1681506304,0,0,0,0,0,0,0,0,0,0,1680474112,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1640464384,0,1679441920,0,0,0,0,0,0,0,0,0,0,1678409728,0,0,0,0,1677377536,0,0,0,0,0,1676345344,1675313152,0,0,0,0,0,0,0,0,0,0,0,1674280960,0,0,1693368320,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1673248768,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1754546176,1753710592,1752875008,0,1702084608,0,1752039424,0,0,0,0,0,0,0,0,0,0,0,1751203840,0,0,0,0,1750368256,0,0,0,0,0,0,0,0,1749532672,0,0,0,0,0,0,1701183488,0,0,0,0,1700282368,1748697088,1747861504,1747025920,0,1746190336,1745354752,1744519168},
{0,0,0,0,0,0,0,0,0,0,0,1600552960,0,0,0,0,0,0,0,0,0,0,0,0,1627783168,0,0,0,0,0,0,0,1598930944,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1597308928,0,0,0,0,0,0,0,0,0,0,0,1595686912,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1672216576,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1671184384,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1670152192,0,0,0,0,0,0,0,1669120000,1639235584,0,1668087808,0,0,0,0,1667055616,0,0,0,0,0,0,0,1638006784,0,0,0,0,0,0,0,0,0,0,0,0,0,1666023424,0,0,0,0,0,0,1664991232,0,0,0,0,0,0,1663959040,0,0,1692401664,0,0,0,0,0,0,0,1691435008,0,0,1662926848,0,0,1661894656,1660862464,0,0,0,0,1743683584,0,0,0,0,1742848000,0,1742012416,0,0,0,0,0,0,1741176832,0,0,0,1740341248,0,1739505664,0,1738670080,0,1737834496,0,0,0,0,0,0,0,0,1736998912,1736163328,0,0,1735327744,0,0,1733132288,1732296704,1731461120,1730625536},
{0,0,0,0,0,0,1594064896,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1592442880,0,0,0,0,0,0,1590820864,1626357760,0,0,0,0,0,0,0,0,0,0,0,1589198848,0,0,0,1659830272,0,1624932352,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1657126912,0,0,0,0,0,0,0,0,0,0,1636777984,0,0,0,1656094720,0,0,1655062528,0,0,0,0,0,0,0,0,0,0,0,0,1654030336,0,0,0,0,0,0,0,1635549184,0,0,0,0,0,0,0,0,1652998144,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1651965952,0,0,0,0,1650933760,0,0,0,0,0,0,1649901568,1690468352,0,0,0,0,0,0,0,0,0,0,0,0,1689501696,0,0,0,0,0,0,0,1688535040,0,0,0,0,0,1729789952,0,0,0,0,0,0,0,0,1728954368,0,0,1699381248,0,0,1728118784,0,0,0,0,0,1727283200,0,0,0,0,0,0,0,0,0,0,1698480128,1726447616,0,0,1725612032,0,1724776448,0,0,0,0,0,0,1723940864,0,0,0,0,0,1723105280,0,1722269696,0,0,1721434112,0,0,1720598528,0,1719762944,1718927360,0,0,0,0,0,0,0},
{0,0,0,1587576832,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1585954816,0,0,0,0,0,1623506944,0,0,0,0,0,0,0,0,0,0,0,0,1584332800,0,0,0,0,0,0,0,0,1622081536,0,0,1618395136,0,0,0,0,0,0,0,0,0,0,1634320384,1633091584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1631862784,0,0,1648869376,0,0,0,0,0,0,0,1630633984,0,0,0,0,0,0,0,0,0,0,0,0,1687568384,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1647837184,0,0,0,0,0,0,0,0,0,0,1619820544,0,0,0,0,0,0,0,0,0,0,1686601728,0,0,0,0,0,0,0,0,1685635072,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1718091776,1717256192,0,0,0,0,1716420608,0,0,0,0,1715585024,0,0,1714749440,0,0,1697579008,0,0,0,0,0,1713913856,1695301632,0,0,0,0,0,0,0,1713078272,0,0,1712242688,0,0,0,1711407104,1710571520,0,1709735936,0,0,1708900352,0,0,1708064768,0,0,1707229184,0,1706393600,0,1705558016,0,1704722432,1703886848,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1693712384,0,1692090368,0,0,0,0,0,0,1690468352,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1578106880,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1577074688,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1576042496,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1575010304,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1573978112,1572945920,0,1584939008,0,1571913728,0,0,0,0,0,0,0,0,1583972352,0,0,0,0,0,0,0,0,0,0,0,1712488448,0,0,0,0,0,0,1711652864,0,0,0,0,1599422464,0,1598521344,1710817280,0,0,1671675904,0,1597620224,0,0,1670840320,0,1670004736,1596719104,0,0,0,1669169152,0,0,1668333568,0,0,1667497984,0,0,0,0,0,1666662400,0,0,0,0,1665826816,0,1664991232,1664155648,0,0,0,0,0,0,0,1663320064,0,0,1662484480,0,0,1661648896,0,0,1660813312,1659977728,0,0,0,1659142144,0,0,1658306560},
{0,0,0,0,0,0,0,1688846336,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1687224320,0,1685602304,0,1683980288,0,0,0,0,0,0,0,1682358272,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1570881536,0,0,0,0,1569849344,0,0,1568817152,1567784960,0,0,1566752768,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1565720576,0,0,0,0,0,0,0,0,0,1583005696,0,0,0,0,0,0,0,0,0,0,0,0,0,1582039040,0,0,0,0,0,0,0,0,0,0,0,0,0,1564688384,0,0,0,0,0,0,0,0,0,0,1595817984,0,0,0,1657470976,0,0,0,0,0,0,0,0,1656635392,0,0,0,0,0,0,1655799808,0,0,1654964224,1654128640,1653293056,1594916864,0,0,0,0,0,0,0,0,1652457472,1651621888,1650786304,0,1649950720,0,1649115136,0,1648279552,1647443968,0,0,1646608384,0,0,0,0,0,0,0,1645772800,0,1644937216,0,1644101632,1643266048,0,0,0,0,0,0,1642430464,1594015744,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1680736256,0,0,0,0,0,0,0,0,1679114240,0,0,0,1677492224,0,0,0,0,0,0,0,0,0,0,0,0,0,1703936000,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1702707200,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1701478400,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1563656192,0,0,0,0,0,0,0,0,1562624000,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1561591808,0,1560559616,0,0,1559527424,0,1641594880,0,0,0,0,0,0,0,1558495232,0,0,0,0,0,0,0,0,0,0,0,0,1640759296,0,1639923712,0,0,0,0,1639088128,0,0,1638252544,1593114624,0,0,1637416960,0,1636581376,0,0,0,0,0,0,0,1635745792,0,0,0,0,0,1634910208,0,0,0,0,0,1634074624,0,0,0,0,1633239040,1632403456,1631567872,0,0,0,1630732288,0,0,1629896704,0,0,1629061120,0,1628225536,0,1627389952,1626554368,1625718784,1624883200,1624047616,0,1623212032,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1675870208,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1700249600,0,0,0,0,0,0,0,1699020800,1697792000,0,1696563200,0,0,0,0,0,0,0,0,0,0,0,1557463040,0,0,0,0,0,0,0,1556430848,1555398656,0,0,0,0,0,0,0,0,0,0,0,0,1554366464,0,0,0,0,0,1553334272,0,0,0,0,0,0,0,0,0,1552302080,1551269888,1550237696,1549205504,0,1695334400,0,0,0,0,0,1548173312,0,1547141120,0,0,1581072384,0,0,0,0,0,0,0,0,1546108928,0,0,0,0,0,1545076736,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1544044544,0,0,0,1622376448,1543012352,0,0,1621540864,0,1592213504,0,1620705280,0,0,1619869696,0,1591312384,0,1619034112,0,0,0,0,0,0,0,0,1590411264,0,0,1618198528,1617362944,1616527360,0,0,0,1589510144,0,0,0,0,0,1615691776,1614856192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1674248192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1541980160,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1540947968,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1539915776,0,0,0,0,0,1538883584,0,0,0,0,0,0,0,0,0,0,0,1537851392,0,0,0,0,0,1536819200,0,0,0,1580105728,0,1535787008,0,0,1534754816,1533722624,0,0,0,0,0,0,0,1532690432,0,0,0,0,0,1709293568,0,0,0,1708261376,0,0,0,0,0,1579139072,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1707229184,1706196992,1705164800,0,0,1588609024,0,0,0,1614020608,0,0,1587707904,0,0,1586806784,0,0,0,0,0,0,0,1613185024,1612349440,0,0,0,0,0,1611513856,0,0,0,0,0,0,1610678272,0,0,1609842688,1585905664,1609007104,1608171520,1607335936,0,1606500352,0,0,1605664768,0,1604829184,0,0,1603993600,0,0,0,1600323584,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1889615872,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1887993856,0,1886371840,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1891237888,0,0,0,0,0,0,0,0,0,0,0,0,0,1916207104,0,1914978304,0,0,0,0,0,0,0,0,0,0,0,1961132032,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1978810368,0,0,0,0,0,0,0,1960099840,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1959067648,1958035456,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1957003264,0,1977843712,0,0,0,0,1976877056,0,0,0,0,0,0,0,0,1995997184,0,1995096064,1994194944,0,0,0,0,0,0,0,2009448448,0,0,0,1993293824,0,0,2008612864,1992392704,0,0,1991491584,0,1856225280,1855389696,0,0,0,0,0,0,1854554112,1853718528,0,0,0,0,0,0,1852882944,0,0,1852047360,1851211776,0,0,0,0,1850376192,0,0,0,0,0,1849540608,0,1848705024,0,0,1847869440,0,0,0,0,1847033856,1846198272,1845362688,0,0,0,0},
{1884749824,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1883127808,0,0,0,0,0,0,0,0,0,1881505792,0,0,1879883776,0,0,0,0,0,0,0,0,0,0,0,0,1878261760,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1955971072,0,0,0,0,0,1954938880,1953906688,0,0,0,0,0,0,0,0,0,0,1952874496,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1913749504,0,0,0,1912520704,0,0,0,0,0,0,0,0,0,0,0,1975910400,0,0,0,0,0,0,0,0,0,1951842304,0,0,0,0,0,0,0,0,0,0,1950810112,0,0,0,0,0,0,0,0,0,1974943744,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1844527104,1949777920,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1843691520,0,0,0,1842855936,0,0,1842020352,0,0,1841184768,0,0,0,0,0,0,0,1840349184,0,0,0,0,0,1839513600,0,1838678016,0,0,0,1837842432,0,1837006848,1836171264,0,1835335680,0,1834500096,1833664512,1832828928,1831993344,0,1831157760,0,0,1830322176,1829486592,1828651008},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1876639744,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1875017728,1873395712,0,0,0,0,0,0,0,0,0,0,0,1892663296,0,0,0,0,0,0,0,0,0,0,0,1911291904,0,0,0,0,0,0,1948745728,0,0,1910063104,0,0,1973977088,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1947713536,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1946681344,0,1945649152,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1973010432,0,0,0,0,0,1972043776,0,0,0,0,0,0,0,1944616960,0,0,0,0,0,0,0,1969897472,0,0,0,0,0,0,0,1943584768,1968930816,0,0,1942552576,0,0,0,0,0,0,0,1941520384,1908834304,0,0,0,0,0,1940488192,0,1907605504,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1827815424,1990590464,0,1989689344,1826979840,1826144256,0,1825308672,1988788224,1824473088,0,0,0,0,0,1823637504,1822801920,0,1821966336,1821130752,1820295168,1819459584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1871773696,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1870151680,0,0,0,0,0,0,0,0,0,0,0,0,1906376704,0,1939456000,0,1905147904,0,0,0,0,0,0,0,0,0,0,1903919104,0,0,0,0,0,0,0,0,1902690304,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1938423808,0,0,1937391616,1901461504,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1936359424,0,0,0,0,0,0,0,0,0,0,0,0,0,1935327232,0,0,0,0,0,0,0,0,0,1934295040,0,0,1931886592,0,0,1967964160,0,0,0,0,1966997504,1930854400,0,0,0,0,0,0,1987887104,0,0,0,0,1986985984,0,1929822208,0,1986084864,0,0,1818624000,0,0,0,0,0,0,1985183744,0,1817788416,1984282624,0,0,0,0,1816952832,1816117248,0,0,1815281664,0,0,0,0,1814446080,0,0,0,0,0,0,1813610496,0,0,0,1812774912,0,0,0,0,0,1811939328,0,0,0,1811103744,1810268160,1809432576,1808596992,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,1868529664,1866907648,0,0,0,0,0,0,0,1865285632,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1900232704,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1899003904,0,1928790016,0,0,0,0,0,0,0,0,0,0,0,0,1897775104,0,0,0,0,1896546304,0,0,0,0,0,1927757824,0,0,0,0,0,0,0,0,0,0,1926725632,0,0,0,1925693440,0,0,0,0,0,0,0,1924661248,0,0,0,1966030848,0,0,1923629056,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1965064192,0,0,0,0,0,0,0,0,1964097536,0,0,0,0,0,0,0,0,0,0,1807761408,0,0,0,0,0,0,0,0,0,1806925824,0,0,0,0,0,0,0,1922596864,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1963130880,0,0,0,0,1806090240,0,0,0,0,0,0,0,1983381504,0,0,1805254656,0,1804419072,0,1803583488,0,0,0,1802747904,0,0,0,0,0,1801912320,1801076736,0,0,1800241152,0,0,0,1799405568,0,0,0,0,0,0,1798569984,0,0,0,0,1797734400,0,0,0,1796898816,1796063232,1795227648,0,1794392064},
{0,1863663616,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1862041600,0,0,0,0,0,0,0,1860419584,0,0,0,0,0,0,1858797568,0,0,0,1894023168,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1921564672,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1920532480,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1919500288,0,0,0,0,0,0,0,1918468096,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1917435904,0,0,0,1962164224,0,0,0,0,1982480384,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1981579264,0,0,0,0,0,0,0,0,1980678144,1793556480,0,0,0,0,1979777024,0,0,1792720896,0,0,0,0,0,0,1791885312,0,0,0,0,0,1791049728,0,1790214144,0,0,0,0,0,0,0,0,1789378560,0,1788542976,2007760896,0,2006925312,0,2006089728,0,0,2005254144,0,2004418560,2003582976,2002747392,2001911808,2001076224,0,2000240640,1999405056,1998569472,1997733888,1996898304},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,1654226944,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1652604928,0,0,0,0,1650982912,0,0,0,0,0,0,1649360896,0,0,0,0,0,0,0,0,0,0,1664843776,0,0,0,1693941760,0,0,1692909568,0,0,0,0,0,0,0,0,0,1691877376,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1690845184,0,1689812992,0,0,0,0,0,0,0,0,0,0,0,1688780800,0,0,1663614976,0,0,0,0,0,0,0,0,0,0,0,0,1704640512,0,0,0,0,0,0,0,0,1703673856,0,0,0,0,0,0,1725530112,0,0,0,0,0,1724628992,0,0,1843281920,0,0,0,0,0,0,0,1723727872,0,1722826752,0,1842446336,0,1721925632,0,1841610752,0,0,0,0,0,1840775168,0,1839939584,0,0,0,0,0,1721024512,0,0,1720123392,0,0,1839104000,0,0,1838268416,0,0,1837432832,0,1836597248,0,0,1835761664,0,0,1834926080,1719222272,1834090496,1833254912,0,0,0,1832419328,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,1647738880,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1657274368,0,0,0,0,0,0,0,0,0,0,0,0,1687748608,0,0,0,0,0,0,0,0,0,0,0,0,1662386176,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1686716416,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1685684224,0,0,1684652032,1683619840,0,1682587648,0,0,0,1681555456,0,0,0,0,0,0,0,0,1680523264,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1718321152,0,0,0,1717420032,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1716518912,0,0,0,0,1831583744,1830748160,0,0,0,0,0,0,0,0,0,0,0,0,0,1829912576,1715617792,0,0,0,0,0,0,0,0,0,1829076992,0,0,0,0,0,0,0,0,0,0,0,0,0,1828241408,1827405824,1826570240,0,0,0,0,1825734656,0,0,1824899072,1824063488,0,0,0,1823227904,0,0,1822392320,0,0,0,0,0,1821556736,0,1820721152,0,1819885568,0,1819049984,0,0,1818214400,0,0,1817378816,1816543232,1815707648,0,1814872064,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1655848960,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1702707200,1701740544,0,0,0,0,1700773888,0,0,0,0,0,0,0,0,0,0,0,0,0,1699807232,0,0,0,0,0,0,1698840576,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1697873920,1696907264,0,0,0,0,0,1695940608,0,0,0,0,0,0,0,0,1814036480,0,1813200896,0,1812365312,0,0,0,0,0,0,0,1811529728,0,0,0,0,0,1810694144,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1809858560,0,0,0,0,0,0,0,1809022976,0,0,1808187392,0,0,0,0,0,0,1807351808,0,0,1806516224,0,0,1805680640,0,1804845056,0,0,1804009472,0,0,0,0,1803173888,1802338304,0,1801502720,0,0,0,0,0,0,0,1800667136,0,0,1799831552,0,0,1798995968,1798160384,0,1797324800,0,0,0,1796489216,1795653632,1794818048,0,0,0,1793982464,0,1793146880,0,1792311296},
{0,0,0,0,0,0,0,0,0,1646116864,0,0,1644494848,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1679491072,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1678458880,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1661157376,1677426688,0,0,0,0,0,0,0,0,1676394496,0,0,0,0,0,0,1675362304,0,0,0,0,0,0,0,0,1674330112,0,1659928576,0,0,0,0,0,1673297920,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1791475712,0,0,0,0,1714716672,0,0,0,0,0,0,1790640128,0,0,0,0,0,0,0,0,0,1789804544,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1788968960,0,1788133376,0,0,0,0,0,0,0,0,0,0,0,0,0,1787297792,0,0,0,1786462208,0,1785626624,0,1784791040,0,0,1783955456,0,0,0,0,1783119872,1782284288,0,0,1781448704,0,0,0,0,1780613120,1777401856,0,0,0,0,0,1776566272,0,1775730688,0,1774895104,0,0,0,0,0,0,0,1774059520,0,0,0,1773223936,1772388352,1771552768,0,0,0,1770717184,0,1769881600},
{0,0,0,0,0,0,0,0,0,0,0,0,0,1642872832,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1641250816,0,0,0,0,0,0,0,0,1672265728,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1658699776,0,0,0,0,0,0,0,0,0,1671233536,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1694973952,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1670201344,0,0,0,0,0,0,0,0,0,1769046016,0,0,0,0,0,0,0,0,0,0,0,0,1713815552,0,1768210432,0,0,1767374848,0,0,0,0,0,0,1766539264,0,0,0,0,0,1765703680,0,0,1712914432,0,1764868096,0,0,0,1764032512,0,0,0,1763196928,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1762361344,1761525760,1760690176,0,1759854592,0,0,0,1759019008,0,0,0,0,0,0,0,1758183424,0,1757347840,0,0,1756512256,0,1755676672,0,1754841088,0,0,0,0,0,1754005504,1753169920,0,0,1752334336,1751498752,0,1750663168,1749827584,1748992000,0,1748156416,0,0,1747320832,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1639628800,0,1638006784,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1669169152,0,0,0,0,1668136960,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1667104768,0,0,0,0,0,0,0,0,0,0,0,0,1666072576,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1712013312,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1746485248,1711112192,0,1710211072,0,0,0,0,0,0,0,0,0,0,0,0,1745649664,0,0,0,0,0,0,0,1709309952,0,0,0,0,0,1744814080,0,1743978496,0,1705607168,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1743142912,0,0,0,0,1742307328,0,0,0,0,0,0,0,0,0,0,0,1741471744,0,0,1740636160,1739800576,0,1738964992,0,0,0,0,0,0,0,1738129408,1737293824,0,0,0,0,1736458240,1735622656,0,0,0,1734787072,0,0,0,1733951488,0,0,0,0,1733115904,0,0,0,1732280320,0,1731444736,0,0,0,0,1730609152,1729773568,1728937984,0,1728102400,1727266816,0,1726431232,0,0,0},
{0,0,0,0,0,0,0,0,1553514496,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1740013568,0,1582956544,0,0,0,0,0,0,0,0,1739177984,0,0,0,0,0,0,0,0,1738342400,0,0,1613824000,0,0,0,1612922880,0,0,0,0,1612021760,0,0,0,0,0,0,0,0,0,0,0,1737506816,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1736671232,0,0,0,0,0,0,0,0,1735835648,0,0,0,0,0,0,0,1735000064,1734164480,1733328896,0,0,1732493312,1731657728,0,0,0,0,0,0,0,1730822144,0,0,0,0,0,0,0,0,0,0,0,1729986560,0,0,0,0,0,0,0,0,1729150976,0,1728315392,0,0,0,0,1727479808,1726644224,1725808640,0,1724973056,0,1724137472,0,1723301888,1722466304,1721630720,0,1720795136,0,0,1719959552,1719123968,0,0,0,0,1718288384,0,0,0,1717452800,1716617216,0,0,1715781632,1714946048},
{0,0,0,0,0,0,0,0,0,0,0,1551892480,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1560051712,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1581924352,0,0,0,0,1580892160,0,0,0,0,0,0,0,0,0,0,0,1579859968,0,1558822912,0,0,0,0,0,0,0,0,0,0,0,1578827776,0,0,0,0,0,0,0,0,0,1577795584,0,0,0,0,1576763392,0,0,0,1575731200,0,0,0,0,0,0,0,0,0,1574699008,0,0,0,0,0,0,0,0,0,0,0,0,0,1611120640,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1714110464,0,0,0,0,0,0,0,0,0,0,1713274880,1712439296,0,1711603712,0,0,0,0,0,1710768128,0,0,0,0,1709932544,0,1709096960,0,0,0,0,0,0,0,0,0,0,0,1708261376,0,0,1707425792,0,0,1610219520,1706590208,0,1705754624,0,0,0,0,0,0,1704919040,0,1704083456,0,0,0,0,0,0,0,0,0,1703247872,1702412288,0,0,1701576704,0,1700741120,0,0,0,0,1699905536,1699069952,1698234368,0,0,0,0,0,0,0,0,1697398784,0,1696563200,1695727616,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1550270464,1548648448,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1583988736,0,0,0,0,0,0,0,0,0,0,0,0,1573666816,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1606582272,1605681152,0,0,0,0,0,0,0,0,1604780032,0,0,0,0,0,0,0,0,0,1694892032,0,0,1603878912,1602977792,0,0,1602076672,0,1694056448,0,0,0,1601175552,0,0,0,0,1693220864,1600274432,0,0,0,0,0,0,1692385280,1691549696,0,0,1690714112,0,0,1689878528,0,0,0,0,0,0,0,0,0,0,1689042944,0,1688207360,0,0,0,0,0,0,1687371776,0,0,0,0,1686536192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1599373312,0,1685700608,0,0,0,1684865024,0,1684029440,1683193856,0,0,1682358272,0,0,0,0,0,0,0,0,0,1681522688,0,0,0,0,0,0,0,0,1678229504,1677393920,0,1676558336,0,1675722752,1674887168,0,0,1674051584},
{0,0,0,1547026432,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1557594112,0,1572634624,0,0,1556365312,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1571602432,0,0,0,0,0,0,0,0,0,0,1570570240,0,0,0,0,0,0,0,0,0,1569538048,0,0,0,1568505856,0,0,0,1567473664,0,0,0,0,0,0,0,0,1598472192,0,0,0,0,0,0,0,0,0,1597571072,0,0,0,1673216000,0,0,0,0,0,0,0,1596669952,0,0,0,0,0,0,0,0,0,0,1595768832,0,0,0,0,0,0,0,0,0,0,0,1594867712,0,0,1672380416,1593966592,0,0,0,0,0,0,0,0,0,0,0,0,0,1671544832,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1670709248,0,0,0,0,0,0,0,0,0,0,1669873664,1593065472,0,0,0,0,0,0,1669038080,0,0,0,1668202496,0,0,1667366912,0,0,0,0,0,0,1666531328,0,0,1665695744,1664860160,0,0,0,1664024576,0,0,1663188992,0,0,0,1662353408,0,0,1661517824,1660682240,1659846656,1659011072,1658175488,1657339904},
{0,0,1545404416,0,0,1543782400,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1566441472,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1592164352,0,0,0,0,0,0,0,0,1656504320,0,1591263232,0,0,0,0,0,0,0,1590362112,0,0,0,0,0,0,0,0,0,0,0,0,1589460992,0,0,0,0,0,0,0,0,1588559872,1655668736,0,0,0,0,0,0,0,0,0,0,0,0,1654833152,0,0,0,0,0,0,0,0,0,0,0,0,1653997568,0,0,0,0,0,0,0,0,0,1587658752,0,0,0,0,0,0,0,0,0,0,1653161984,0,0,0,1652326400,0,0,1586757632,0,0,1651490816,0,0,0,1650655232,0,0,0,0,0,0,0,0,0,0,0,1649819648,0,0,0,0,0,0,1648984064,0,0,0,0,0,1648148480,0,0,0,0,0,0,1647312896,0,0,0,0,0,0,1646477312,0,0,0,0,0,1645641728,0,1644806144,0,0,0,0,0,0,1643970560,0,0,1643134976,0,0,1642299392,1641463808,1640628224,1639792640,1638957056,1638121472,1637285888,1636450304,1635614720},
{0,0,0,0,0,0,1542160384,0,0,1540538368,0,1538916352,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1555136512,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1565409280,1564377088,0,0,1563344896,0,1562312704,0,0,0,0,0,0,1561280512,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1585856512,0,1634779136,0,0,0,0,1633943552,0,0,0,0,0,0,0,0,1633107968,0,0,0,0,0,0,0,0,0,0,0,0,0,1584955392,0,0,0,0,0,0,0,1632272384,0,0,0,0,0,1631436800,0,0,0,0,1630601216,0,0,0,0,0,0,1629765632,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1628930048,0,0,0,0,0,0,0,0,1628094464,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1627258880,0,0,1626423296,0,0,0,0,0,1625587712,0,0,1624752128,0,0,0,1623916544,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1623080960,0,0,1622245376,1621409792,1620574208,1619738624,0,1618903040,1618067456,0,1617231872,0,1616396288,0,1615560704,1614725120},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,1691877376,0,0,0,0,0,0,0,0,1694728192,0,0,0,0,0,0,0,0,0,0,0,0,0,1715634176,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1714601984,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1561133056,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1560231936,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1742651392,0,0,0,0,0,1741815808,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1740980224,0,0,0,1740144640,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1739309056,0,0,0,0,0,0,0,0,0,1738473472,0,1559330816,0,0,0,0,0,1737637888,1736802304,0,1735966720,0,1735131136,0,0,0,0,0,0,0,1734295552,0,0,0,1733459968,0,0,0,1732624384,1731788800,0,1730953216,0,0,0,0,0,0,1730117632,1729282048,0,1728446464,1689305088,0,1688469504,1687633920,1686798336,1685962752,1685127168,1684291584,1683456000,1682620416,1681784832,1680949248,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1713569792,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1712537600,0,0,0,0,0,0,1711505408,0,0,1693499392,0,0,0,0,1710473216,0,1709441024,0,0,0,0,1708408832,0,0,1707376640,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1695956992,0,0,0,0,1723432960,0,1558429696,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1557528576,1680113664,0,0,0,0,0,1556627456,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1679278080,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1678442496,0,0,0,0,1677606912,0,0,0,0,0,0,0,0,0,0,0,1676771328,1675935744,0,0,0,0,0,0,0,0,0,0,0,1675100160,0,0,0,0,0,0,0,1674264576,0,0,1673428992,1672593408,0,0,0,0,0,0,0,1671757824,1670922240,0,1670086656,0,0,0,1669251072,1668415488,1667579904,1666744320,1665908736,1665073152,1664237568,1663401984,1662566400,1661730816},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1706344448,0,0,0,0,0,1705312256,0,0,0,0,0,0,0,0,0,0,0,0,1704280064,0,1722466304,0,0,0,0,0,0,1721499648,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1720532992,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1719566336,1660895232,0,0,0,0,0,0,1660059648,0,0,1659224064,0,0,0,1658388480,0,0,1657552896,0,0,0,0,0,0,0,0,0,0,0,1656717312,0,0,0,0,0,0,0,0,0,0,0,0,0,1655881728,0,0,0,0,0,0,1655046144,0,1654210560,0,0,0,0,0,0,0,0,1653374976,0,0,0,0,1652539392,0,0,1651703808,0,0,1650868224,0,1650032640,0,0,0,0,1649197056,0,0,0,0,0,0,0,1648361472,0,0,1647525888,0,0,1646690304,0,0,0,0,0,1645854720,1645019136,0,1644183552,0,1643347968,0,0,0,0,1642512384,0,0,0,0,0,0,0,0,0,0,1641676800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1640841216,0,0,0,0,0,0,1640005632,1639170048,1638334464,1637498880},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1703247872,1702215680,0,0,0,0,1701183488,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1555726336,0,0,0,0,0,0,1700151296,1554825216,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1553924096,0,0,0,1553022976,0,1636663296,0,0,1635827712,0,0,1634992128,0,0,0,0,0,0,0,1552121856,0,0,0,0,0,0,1634156544,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1633320960,0,0,0,0,0,0,0,0,0,1551220736,0,0,0,0,0,0,0,0,0,1550319616,0,0,0,0,1632485376,1631649792,0,0,1630814208,0,1629978624,0,1727102976,0,0,0,0,0,0,0,0,1629143040,0,0,0,0,1628307456,0,0,1627471872,0,0,0,0,0,0,1626636288,1625800704,0,1624965120,1624129536,0,1623293952,1622458368,1621622784,1618018304,1617182720,1616347136,1615511552,1614675968},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1699119104,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1698086912,0,0,0,1697054720,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1726201856,0,1613840384,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1613004800,0,0,0,1612169216,0,0,0,0,0,0,0,0,0,1611333632,0,0,0,1725300736,0,0,1610498048,0,0,1609662464,1608826880,0,0,0,1724399616,1607991296,0,0,0,0,0,1607155712,0,1606320128,0,0,1605484544,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1604648960,1603813376,0,0,0,0,0,0,0,0,0,1602977792,0,0,0,0,0,0,0,0,1602142208,0,0,0,0,0,0,0,0,0,1601306624,0,0,0,0,0,0,0,0,0,1600471040,0,0,1599635456,1598799872,1597964288,0,0,1597128704,1596293120,1595457536,1594621952,1593786368,1592950784,1592115200,1591279616,1590444032,1589608448},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1588772864,0,1718599680,0,0,0,0,1717633024,1587937280,0,0,0,0,0,0,0,0,0,0,0,0,0,1587101696,0,0,1586266112,1716666368,0,1585430528,0,0,0,0,0,0,0,1584594944,1583759360,1582923776,0,0,0,0,0,1582088192,0,1581252608,0,0,0,0,0,0,0,0,0,0,0,0,1580417024,1579581440,0,0,1578745856,0,0,1577910272,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1577074688,0,0,0,1576239104,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1575403520,0,0,0,0,0,0,0,1574567936,0,0,0,0,0,0,0,0,0,0,1573732352,0,0,0,0,0,0,1572896768,1572061184,0,1571225600,0,0,0,0,0,1570390016,1569554432,0,1568718848,1567883264,1567047680,1566212096,1565376512,1564540928,1563705344,1562869760,1562034176}};
static const uint32_t hr_extent[40][256]={
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1425408,0,0,1622016,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,966656,0,0,0,0,1228800,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,835584,0,0,0,0,0,0,0,835584,835584,0,835584,0,835584,0,0,901120,0,0,835584,0,835584,835584,835584,0,835584,0,0,835584,835584,835584,835584,0,835584,835584,835584,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,1622016,0,0,0,1622016,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,1032192,0,1228800,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,0,0,0,1032192,1032192,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,835584,0,901120,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,901120,0,0,0,0,901120,835584,835584,835584,0,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,1425408,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,1032192,1228800,0,1032192,0,0,0,0,1032192,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,1032192,0,0,0,0,0,0,1032192,0,0,966656,0,0,0,0,0,0,0,966656,0,0,1032192,0,0,1032192,1032192,0,0,0,0,835584,0,0,0,0,835584,0,835584,0,0,0,0,0,0,835584,0,0,0,835584,0,835584,0,835584,0,835584,0,0,0,0,0,0,0,0,835584,835584,0,0,835584,0,0,835584,835584,835584,835584},
{0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,1622016,1425408,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,1032192,0,1425408,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,1032192,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,0,0,0,0,1032192,966656,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,966656,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,901120,0,0,835584,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,901120,835584,0,0,835584,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,835584,0,0,835584,0,0,835584,0,835584,835584,0,0,0,0,0,0,0},
{0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,1425408,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,1425408,0,0,1425408,0,0,0,0,0,0,0,0,0,0,1228800,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,1032192,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,0,0,0,0,835584,0,0,0,0,835584,0,0,835584,0,0,901120,0,0,0,0,0,835584,901120,0,0,0,0,0,0,0,835584,0,0,835584,0,0,0,835584,835584,0,835584,0,0,835584,0,0,835584,0,0,835584,0,835584,0,835584,0,835584,835584,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,1622016,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,1032192,0,966656,0,1032192,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,901120,0,901120,835584,0,0,835584,0,901120,0,0,835584,0,835584,901120,0,0,0,835584,0,0,835584,0,0,835584,0,0,0,0,0,835584,0,0,0,0,835584,0,835584,835584,0,0,0,0,0,0,0,835584,0,0,835584,0,0,835584,0,0,835584,835584,0,0,0,835584,0,0,835584},
{0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,1622016,0,1622016,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,1032192,1032192,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,835584,835584,835584,901120,0,0,0,0,0,0,0,0,835584,835584,835584,0,835584,0,835584,0,835584,835584,0,0,835584,0,0,0,0,0,0,0,835584,0,835584,0,835584,835584,0,0,0,0,0,0,835584,901120,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,1622016,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,1032192,0,0,1032192,0,835584,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,835584,0,0,0,0,835584,0,0,835584,901120,0,0,835584,0,835584,0,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,835584,835584,835584,0,0,0,835584,0,0,835584,0,0,835584,0,835584,0,835584,835584,835584,835584,835584,0,835584,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,1228800,1228800,0,1228800,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,1032192,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,1032192,1032192,1032192,0,1228800,0,0,0,0,0,1032192,0,1032192,0,0,966656,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,835584,1032192,0,0,835584,0,901120,0,835584,0,0,835584,0,901120,0,835584,0,0,0,0,0,0,0,0,901120,0,0,835584,835584,835584,0,0,0,901120,0,0,0,0,0,835584,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,966656,0,1032192,0,0,1032192,1032192,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,1032192,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,1032192,1032192,0,0,901120,0,0,0,835584,0,0,901120,0,0,901120,0,0,0,0,0,0,0,835584,835584,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,835584,901120,835584,835584,835584,0,835584,0,0,835584,0,835584,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1425408,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,1228800,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,966656,0,0,0,0,966656,0,0,0,0,0,0,0,0,901120,0,901120,901120,0,0,0,0,0,0,0,835584,0,0,0,901120,0,0,835584,901120,0,0,901120,0,835584,835584,0,0,0,0,0,0,835584,835584,0,0,0,0,0,0,835584,0,0,835584,835584,0,0,0,0,835584,0,0,0,0,0,835584,0,835584,0,0,835584,0,0,0,0,835584,835584,835584,0,0,0,0},
{1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,1622016,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,835584,0,0,835584,0,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,835584,0,0,0,835584,0,835584,835584,0,835584,0,835584,835584,835584,835584,0,835584,0,0,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,1622016,0,0,0,0,0,0,0,0,0,0,0,1359872,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,1032192,0,0,1228800,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,966656,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,1032192,966656,0,0,1032192,0,0,0,0,0,0,0,1032192,1228800,0,0,0,0,0,1032192,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,901120,0,901120,835584,835584,0,835584,901120,835584,0,0,0,0,0,835584,835584,0,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,1032192,0,1228800,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,1032192,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,0,0,1032192,0,0,966656,0,0,0,0,966656,1032192,0,0,0,0,0,0,901120,0,0,0,0,901120,0,1032192,0,901120,0,0,835584,0,0,0,0,0,0,901120,0,835584,901120,0,0,0,0,835584,835584,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,835584,0,0,0,0,0,835584,0,0,0,835584,835584,835584,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,1622016,1622016,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,1228800,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,1032192,0,0,0,0,0,0,0,1032192,0,0,0,966656,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,835584,0,0,0,0,0,0,0,901120,0,0,835584,0,835584,0,835584,0,0,0,835584,0,0,0,0,0,835584,835584,0,0,835584,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,835584,835584,835584,0,835584},
{0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,1622016,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,966656,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,901120,835584,0,0,0,0,901120,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,835584,0,835584,835584,0,835584,0,835584,0,0,835584,0,835584,835584,835584,835584,835584,0,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,1622016,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,1032192,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,1032192,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,901120,0,0,0,0,0,901120,0,0,835584,0,0,0,0,0,0,0,901120,0,901120,0,835584,0,901120,0,835584,0,0,0,0,0,835584,0,835584,0,0,0,0,0,901120,0,0,901120,0,0,835584,0,0,835584,0,0,835584,0,835584,0,0,835584,0,0,835584,901120,835584,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1425408,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,1032192,1032192,0,1032192,0,0,0,1032192,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,835584,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,901120,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,835584,0,0,0,0,835584,0,0,835584,835584,0,0,0,835584,0,0,835584,0,0,0,0,0,835584,0,835584,0,835584,0,835584,0,0,835584,0,0,835584,835584,835584,0,835584,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1425408,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,966656,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,966656,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,835584,0,835584,0,835584,0,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,835584,0,0,835584,0,0,0,0,0,0,835584,0,0,835584,0,0,835584,0,835584,0,0,835584,0,0,0,0,835584,835584,0,835584,0,0,0,0,0,0,0,835584,0,0,835584,0,0,835584,835584,0,835584,0,0,0,835584,835584,835584,0,0,0,835584,0,835584,0,835584},
{0,0,0,0,0,0,0,0,0,1622016,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,1032192,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,1032192,0,1228800,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,901120,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,835584,0,835584,0,0,835584,0,0,0,0,835584,835584,0,0,835584,0,0,0,0,835584,835584,0,0,0,0,0,835584,0,835584,0,835584,0,0,0,0,0,0,0,835584,0,0,0,835584,835584,835584,0,0,0,835584,0,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,835584,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,901120,0,835584,0,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,835584,0,835584,0,0,0,835584,0,0,0,0,0,0,0,835584,0,835584,0,0,835584,0,835584,0,835584,0,0,0,0,0,835584,835584,0,0,835584,835584,0,835584,835584,835584,0,835584,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,901120,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,901120,0,0,0,0,0,835584,0,835584,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,835584,0,835584,0,0,0,0,0,0,0,835584,835584,0,0,0,0,835584,835584,0,0,0,835584,0,0,0,835584,0,0,0,0,835584,0,0,0,835584,0,835584,0,0,0,0,835584,835584,835584,0,835584,835584,0,835584,0,0,0},
{0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,1032192,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,901120,0,0,0,901120,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,835584,835584,835584,0,0,835584,835584,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,835584,0,0,0,0,835584,835584,835584,0,835584,0,835584,0,835584,835584,835584,0,835584,0,0,835584,835584,0,0,0,0,835584,0,0,0,835584,835584,0,0,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,1032192,0,1228800,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,1032192,0,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,835584,835584,0,835584,0,0,0,0,0,835584,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,0,0,901120,835584,0,835584,0,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,0,835584,835584,0,0,835584,0,835584,0,0,0,0,835584,835584,835584,0,0,0,0,0,0,0,0,835584,0,835584,835584,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1622016,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,901120,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,835584,0,0,901120,901120,0,0,901120,0,835584,0,0,0,901120,0,0,0,0,835584,901120,0,0,0,0,0,0,835584,835584,0,0,835584,0,0,835584,0,0,0,0,0,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,835584,0,0,0,835584,0,835584,835584,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,835584,0,835584,0,835584,835584,0,0,835584},
{0,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,1032192,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,1032192,0,0,0,1032192,0,0,0,1032192,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,901120,0,0,0,835584,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,835584,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,835584,901120,0,0,0,0,0,0,835584,0,0,0,835584,0,0,835584,0,0,0,0,0,0,835584,0,0,835584,835584,0,0,0,835584,0,0,835584,0,0,0,835584,0,0,835584,835584,835584,835584,835584,835584},
{0,0,1622016,0,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,835584,0,901120,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,901120,835584,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,901120,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,835584,0,0,835584,0,0,835584,835584,835584,835584,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,1622016,0,0,1622016,0,1622016,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,1032192,0,0,1032192,0,1032192,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,0,0,0,0,0,835584,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,835584,835584,835584,0,835584,835584,0,835584,0,835584,0,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,1622016,0,0,0,0,0,0,0,0,1228800,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,901120,0,0,0,0,0,835584,835584,0,835584,0,835584,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,0,835584,835584,0,835584,0,0,0,0,0,0,835584,835584,0,835584,835584,0,835584,835584,835584,835584,835584,835584,835584,835584,835584,835584,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,1032192,0,0,1228800,0,0,0,0,1032192,0,1032192,0,0,0,0,1032192,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1097728,0,0,0,0,966656,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,835584,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,835584,0,0,835584,835584,0,0,0,0,0,0,0,835584,835584,0,835584,0,0,0,835584,835584,835584,835584,835584,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,966656,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,966656,835584,0,0,0,0,0,0,835584,0,0,835584,0,0,0,835584,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,835584,0,0,835584,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,835584,0,0,835584,0,0,835584,0,0,0,0,0,835584,835584,0,835584,0,835584,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,1032192,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,1032192,901120,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,0,0,901120,0,835584,0,0,835584,0,0,835584,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,0,0,0,0,0,901120,0,0,0,0,835584,835584,0,0,835584,0,835584,0,901120,0,0,0,0,0,0,0,0,835584,0,0,0,0,835584,0,0,835584,0,0,0,0,0,0,835584,835584,0,835584,835584,0,835584,835584,835584,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1032192,0,0,0,1032192,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,901120,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,901120,0,0,835584,0,0,835584,835584,0,0,0,901120,835584,0,0,0,0,0,835584,0,835584,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,835584,0,0,835584,835584,835584,0,0,835584,835584,835584,835584,835584,835584,835584,835584,835584,835584},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,966656,0,0,0,0,966656,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,835584,966656,0,835584,0,0,0,0,0,0,0,835584,835584,835584,0,0,0,0,0,835584,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,835584,835584,0,0,835584,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,0,0,0,0,835584,0,0,0,0,0,0,835584,835584,0,835584,0,0,0,0,0,835584,835584,0,835584,835584,835584,835584,835584,835584,835584,835584,835584}};
static void p36_vk_bcq_copy_into_tensor_unlocked(p36_gpu_tensor *t, uint64_t dst_off,
                                                 const void *src, uint64_t bytes);

/* Single-user, single-engine BCQ128 diagnostic. Called with the Vulkan lock
 * except for the public entry points. No view is live across engine reset.
 * The 11 K views precede 11 V views. In each list the last is MTP.
 * All named offsets are slot-relative byte offsets. */
static struct {
    const void *owner;
    p36_gpu_tensor *view[22];
    uint32_t original[40][2048];
    unsigned sessions;
    bool retired;
    uint64_t bypass, drained;
} hr_loan;

/* HR_LADDER=1 (LAB switch, default off): graded loan instead of the one-way
 * retirement at 4096 positions. The same experts are parked in the KV views,
 * but placed per group in victim order (vk_16_bcq_ladder.inc). A growing
 * context evicts only the experts whose parking range the KV now needs; a
 * shrinking context (new session) moves them back. A layer drains only while
 * one of its cold-mapped experts is not resident in the shared cold region
 * (owner tags), so untouched layers never wait for the host. */
#include "vk_16_bcq_ladder.inc"
enum { HR_LADDER_STEP = 1024, HR_LADDER_HYST = 4096, HR_LADDER_RESTORE_MAX = 4096 };
static struct {
    bool on;
    uint32_t cap;                 /* KV positions currently backed by the views */
    uint32_t loan[40][256];       /* parking offset in the slot, 0 = none */
    uint32_t thr[40][256];        /* parked expert is evicted iff cap > thr */
    uint8_t absent[40][256];      /* evicted: table points at the cold region */
    uint16_t nabsent[40];
    uint8_t home[40];             /* layer keeps its cold experts in the cold region */
    uint64_t grows, shrinks, evicted, reloaned, reloan_bytes, checks_skipped;
    uint64_t home_drains, home_bytes, victim_drains, victim_hits, victim_bytes;
    uint64_t small_drains, small_hits;
    uint32_t restore_max;         /* HR_LADDER_RESTORE_MAX: absent experts per group */
    bool restore;                 /* home layer restores all its experts (HR_LADDER_HOME!=0) */
    bool probe;                   /* HR_LADDER_PROBE=<file>: count decode routes of all layers */
    uint32_t use[40][256], probe_calls[40];
} hr_lad;

static void hr_ladder_stat(const char *tag) {
    fprintf(stderr, "HR_LADDER_STAT %s cap=%u victim_drains=%llu victim_hits=%llu victim_mb=%.1f "
            "home_drains=%llu home_mb=%.1f decode_drains=%llu decode_hits=%llu\n", tag, hr_lad.cap,
            (unsigned long long)hr_lad.victim_drains, (unsigned long long)hr_lad.victim_hits,
            hr_lad.victim_bytes / 1048576.0, (unsigned long long)hr_lad.home_drains,
            hr_lad.home_bytes / 1048576.0, (unsigned long long)hr_lad.small_drains,
            (unsigned long long)hr_lad.small_hits);
}

static bool hr_ladder_env(void) {
    const char *v = getenv("HR_LADDER");
    return v && v[0] && strcmp(v, "0");
}

static uint32_t hr_ladder_target(uint32_t need) {
    uint64_t t = ((uint64_t)need + HR_LADDER_STEP - 1u) / HR_LADDER_STEP * HR_LADDER_STEP;
    if (t < HR_CUT) t = HR_CUT;
    if (t > 131072u) t = 131072u;
    return (uint32_t)t;
}

static int hr_mapped(const p36_gpu_tensor *view, uint64_t bytes) {
    uint64_t off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root(view, &off);
    uint64_t align = p36_vk.props.limits.minStorageBufferOffsetAlignment;
    return root && root->data && align && !(off % align) && bytes == view->bytes &&
           bytes <= p36_vk.props.limits.maxStorageBufferRange &&
           p36_gpu_tensor_range_ok(root, off, bytes);
}

/* Only after every mapped buffer, table, range and fence has passed. No
 * allocator and no fallible operation between publishing the old offsets and
 * granting the first write to any late row. The former hot regions never moved. */
static bool hr_retire_unlocked(void) {
    if (hr_loan.retired) return true;
    for (unsigned i=0;i<40;i++) {
        const p36_vk_bcq_moe_entry *l = &p36_vk_bcq.moe[i];
        if (!l->ready || !hr_mapped(l->et, 8192u)) return false;
    }
    for (unsigned i=0;i<22;i++) {
        p36_gpu_tensor *v = hr_loan.view[i];
        if (!v || v->owner != hr_bank.slot[hr_cache_group[i]] ||
            v->offset != hr_cache_off[i] ||
            !hr_mapped(v, HR_CUT * hr_stride[i]) ||
            !p36_gpu_tensor_range_ok(v->owner, v->offset, 131072u * hr_stride[i]))
            return false;
    }
    if (p36_vk_device_lost || !p36_vk_flush_reason_unlocked("hr_loan_return") ||
        p36_vk_device_lost) return false;
    for (unsigned i=0;i<40;i++)
        p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.moe[i].et,0,
                                            hr_loan.original[i],8192u);
    memset(hr_bank.owner,0,sizeof(hr_bank.owner));
    for (unsigned i=0;i<22;i++) hr_loan.view[i]->bytes = 131072u * hr_stride[i];
    hr_loan.retired = true;
    return true;
}

/* Is every cold-mapped expert of this layer resident in the cold region? */
static bool hr_ladder_needs_unlocked(uint32_t layer) {
    if (!hr_lad.home[layer] && !hr_lad.nabsent[layer]) return false;
    const hr_bank_source *s = &hr_bank.source[layer];
    const unsigned g = hr_group[layer];
    const uint8_t *tags = hr_bank.owner[g];
    for (unsigned i = 0; i < 256; ++i) {
        if (!s->cold[i] || !(hr_lad.home[layer] || hr_lad.absent[layer][i])) continue;
        uint32_t begin = (s->cold[i] - hr_tail[g]) / HR_BLOCK;
        uint32_t end = begin + (s->pos[i+1] - s->pos[i]) / HR_BLOCK;
        for (uint32_t k = begin; k < end; ++k)
            if (tags[k] != layer + 1u) return true;
    }
    return false;
}

static void hr_ladder_entry_unlocked(unsigned layer, unsigned i, uint32_t off) {
    const uint32_t *o = hr_loan.original[layer];
    uint32_t w1 = off ? off / 4u : o[8*i+1];
    uint32_t w5 = off ? off / 4u + (o[8*i+5] - o[8*i+1]) : o[8*i+5];
    p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.moe[layer].et, (8u*i+1u)*4u, &w1, 4u);
    p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.moe[layer].et, (8u*i+5u)*4u, &w5, 4u);
}

/* Grow: evict parked experts the KV now needs. Shrink (rows and need well
 * below the current cap): copy evicted experts back from the source map.
 * Both after a full queue drain; tables are host-visible words. */
static uint32_t hr_ladder_reserve_unlocked(uint32_t need, uint32_t rows) {
    uint32_t cap = hr_lad.cap;
    if (rows > cap) return 0;
    uint32_t want = hr_ladder_target(need > rows ? need : rows);
    if (want <= cap && want + HR_LADDER_HYST > cap) return cap;
    /* Shrink only on a decode step (need-rows small): a fresh prompt reserves
     * chunk by chunk from 512 and would otherwise reload and evict again. */
    if (want < cap && need - rows > 64u) return cap;
    uint32_t hi = want > cap ? want : cap;
    for (unsigned i = 0; i < 22; i++) {
        p36_gpu_tensor *v = hr_loan.view[i];
        if (!v || v->owner != hr_bank.slot[hr_cache_group[i]] || v->offset != hr_cache_off[i] ||
            !p36_gpu_tensor_range_ok(v->owner, v->offset, (uint64_t)hi * hr_stride[i]))
            return 0;
    }
    for (unsigned l = 0; l < 40; l++) {
        const p36_vk_bcq_moe_entry *m = &p36_vk_bcq.moe[l];
        if (!m->ready || !hr_mapped(m->et, 8192u) || !hr_bank.source[l].map) return 0;
    }
    uint64_t t0 = p36_vk_now_ns();
    if (p36_vk_device_lost || !p36_vk_flush_reason_unlocked("hr_ladder") || p36_vk_device_lost)
        return 0;
    unsigned moved = 0, layers = 0;
    uint64_t bytes = 0;
    for (unsigned l = 0; l < 40; l++) {
        const hr_bank_source *s = &hr_bank.source[l];
        unsigned before = moved;
        for (unsigned i = 0; i < 256; i++) {
            const uint32_t off = hr_lad.loan[l][i];
            if (!off) continue;
            if (want > cap && !hr_lad.absent[l][i] && hr_lad.thr[l][i] < want) {
                hr_ladder_entry_unlocked(l, i, 0);
                hr_lad.absent[l][i] = 1;
                ++hr_lad.nabsent[l];
                ++moved;
            } else if (want < cap && hr_lad.absent[l][i] && hr_lad.thr[l][i] >= want) {
                uint64_t base = 0;
                p36_gpu_tensor *bank = p36_gpu_tensor_root(hr_bank.slot[hr_group[l]], &base);
                uint32_t n = s->pos[i+1] - s->pos[i];
                memcpy(bank->data + base + off, s->src + s->pos[i], n);
                bytes += n;
                hr_ladder_entry_unlocked(l, i, off);
                hr_lad.absent[l][i] = 0;
                --hr_lad.nabsent[l];
                ++moved;
            }
        }
        layers += moved != before;
    }
    for (unsigned i = 0; i < 22; i++) hr_loan.view[i]->bytes = (uint64_t)want * hr_stride[i];
    if (want > cap) { ++hr_lad.grows; hr_lad.evicted += moved; }
    else { ++hr_lad.shrinks; hr_lad.reloaned += moved; hr_lad.reloan_bytes += bytes; }
    unsigned victims = 0;
    for (unsigned l = 0; l < 40; l++) victims += hr_lad.nabsent[l] != 0;
    fprintf(stderr, "HR_LADDER cap %u->%u need=%u rows=%u %s=%u layers=%u victims=%u bytes=%llu ms=%.1f\n",
            cap, want, need, rows, want > cap ? "evicted" : "reloaned", moved, layers, victims,
            (unsigned long long)bytes, (double)(p36_vk_now_ns() - t0) / 1e6);
    hr_ladder_stat(want > cap ? "grow" : "shrink");
    hr_lad.cap = want;
    return want;
}

uint32_t hr_loan_acquire(const void *owner) {
    uint32_t cap=0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!owner || hr_loan.owner || p36_vk_device_lost) goto done;
    for (unsigned i=0;i<40;i++)
        if (!p36_vk_bcq.moe[i].ready || !hr_bank.source[i].map) goto done;
    hr_loan.owner = owner;
    ++hr_loan.sessions;
    cap = hr_lad.on ? hr_lad.cap : hr_loan.retired ? 131072u : HR_CUT;
done:
    pthread_mutex_unlock(&p36_vk_mu);
    return cap;
}

void hr_loan_drop(const void *owner) {
    pthread_mutex_lock(&p36_vk_mu);
    if (owner && owner==hr_loan.owner) {
        memset(hr_loan.view,0,sizeof(hr_loan.view));
        hr_loan.owner=NULL;
    }
    pthread_mutex_unlock(&p36_vk_mu);
}

p36_gpu_tensor *hr_loan_kv(const void *owner,unsigned i) {
    p36_gpu_tensor *v = NULL;
    pthread_mutex_lock(&p36_vk_mu);
    if (owner && owner==hr_loan.owner && i<22 && !hr_loan.view[i]) {
        uint32_t bytes = (hr_lad.on ? hr_lad.cap : hr_loan.retired ? 131072u : HR_CUT) * hr_stride[i];
        p36_gpu_tensor *slot = hr_bank.slot[hr_cache_group[i]];
        v = p36_gpu_tensor_view(slot,hr_cache_off[i],bytes);
        if (!hr_mapped(v,bytes)) {
            p36_vk_tensor_free_unlocked(v);
            v = NULL;
        }
        hr_loan.view[i]=v;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return v;
}

uint32_t hr_loan_reserve(const void *owner, uint32_t need, uint32_t rows) {
    uint32_t cap=0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!owner || hr_loan.owner != owner || need > 131072u || rows > need ||
        p36_vk_device_lost) goto done;
    if (hr_lad.on) {
        cap = hr_ladder_reserve_unlocked(need, rows);
        goto done;
    }
    if (!hr_loan.retired && rows > HR_CUT) goto done;
    if ((need > HR_CUT || (HR_CROSS && hr_loan.sessions==HR_CROSS && need>2064u)) &&
        !hr_retire_unlocked()) goto done;
    cap=hr_loan.retired ? 131072u : HR_CUT;
done:
    pthread_mutex_unlock(&p36_vk_mu);
    return cap;
}

static void hr_bank_release(void) {
    if (hr_lad.on)
        fprintf(stderr, "HR_LADDER cap=%u grows=%llu shrinks=%llu evicted=%llu reloaned=%llu reloan_bytes=%llu bypass=%llu drained=%llu\n",
                hr_lad.cap, (unsigned long long)hr_lad.grows, (unsigned long long)hr_lad.shrinks,
                (unsigned long long)hr_lad.evicted, (unsigned long long)hr_lad.reloaned,
                (unsigned long long)hr_lad.reloan_bytes, (unsigned long long)hr_loan.bypass,
                (unsigned long long)hr_loan.drained);
    if (hr_lad.on) hr_ladder_stat("end");
    if (hr_lad.on && hr_lad.probe) {
        FILE *f = fopen(getenv("HR_LADDER_PROBE"), "w");
        for (unsigned l = 0; f && l < 40; l++) {
            fprintf(f, "%u", hr_lad.probe_calls[l]);
            for (unsigned i = 0; i < 256; i++) fprintf(f, " %u", hr_lad.use[l][i]);
            fputc('\n', f);
        }
        if (f) fclose(f);
    }
    memset(&hr_lad,0,sizeof(hr_lad));
    memset(&hr_loan,0,sizeof(hr_loan));
    for (unsigned i = 0; i < HR_LAYERS; ++i) {
        hr_bank_source *s = &hr_bank.source[i];
        if (s->map) munmap((void *)s->map, (size_t)s->length);
    }
    if (hr_bank.slot[0]) {
        fprintf(stderr, "HR_BANK calls=%llu requested=%llu copied=%llu stage_ms=%.1f copy_ms=%.1f\n",
            (unsigned long long)hr_bank.calls, (unsigned long long)hr_bank.requested,
            (unsigned long long)hr_bank.copied, (double)hr_bank.stage_ns / 1e6, (double)hr_bank.copy_ns / 1e6);
        for (unsigned g=0;g<6;++g) p36_vk_tensor_free_unlocked(hr_bank.slot[g]);
    }
    memset(&hr_bank, 0, sizeof(hr_bank));
}

/* The expert table offsets are U32 words. Validate both projections before
 * allowing the first shader read from a partially populated blob. */
static bool hr_bank_layout(hr_bank_source *s, const uint32_t *et, uint64_t bytes) {
    uint32_t cursor = 0;
    for (unsigned i = 0; i < 256; ++i) {
        s->pos[i] = cursor * 4u;
        for (unsigned j = 0; j < 2; ++j) {
            const uint32_t *a = et + i * 8u + j * 4u;
            const uint32_t weights = j ? 2048u * 512u : 1024u * 2048u;
            const uint32_t hi = weights / (a[0] == 6u ? 8u : 16u);
            const uint32_t sc = hi + (a[0] == 3u ? weights / 64u : 0u);
            if ((a[0] != 2u && a[0] != 3u && a[0] != 6u) ||
                a[1] != cursor || a[2] != hi || a[3] != sc) return false;
            cursor += sc + weights / 256u;
        }
        if ((cursor * 4u) % HR_BLOCK) return false;
    }
    s->pos[256] = cursor * 4u;
    return s->pos[256] == bytes && bytes <= HR_CAP;
}


/* Dedicated ownership island. Replay the exact upload spans, including merged
 * Q8R projections, from the original read-only inode. No host weight copy. */
typedef struct {
    const void *src;
    uint64_t dst, bytes;
} hrdyn04_span;
static struct {
    const void *map;
    uint64_t size, cap, used;
    p36_gpu_tensor *base, *view[64], detached;
    unsigned views, spans;
    hrdyn04_span span[96];
    uint32_t signs[80];
    bool uploading;
} hr04;

static p36_gpu_tensor *hrdyn04_alloc(void) {
    p36_gpu_tensor *t = p36_vk_tensor_alloc_kind_unlocked(hr04.cap, true, false);
    if (!t) t = p36_vk_tensor_alloc_kind_unlocked(hr04.cap, false, false);
    if (t) t->weight_only = true;
    return t;
}

int hrdyn04_begin(const void *map, uint64_t size) {
    pthread_mutex_lock(&p36_vk_mu);
    if (!hr04.map && size && size < (1ull << 31)) {
        hr04.map = map;
        hr04.size = size;
        hr04.cap = size + 64u * 256u;
        hr04.base = hrdyn04_alloc();
        hr04.uploading = hr04.base != NULL;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return hr04.uploading;
}

static void hrdyn04_note(uint64_t dst, const void *src, uint64_t bytes) {
    uintptr_t off = (uintptr_t)src - (uintptr_t)hr04.map;
    if (off >= hr04.size || bytes > hr04.size - off) {
        /* Only the concatenated expert signs originate on the loader stack. */
        if (bytes != sizeof(hr04.signs)) abort();
        memcpy(hr04.signs, src, bytes);
        src = hr04.signs;
    }
    if (hr04.spans >= 96 || dst > hr04.cap || bytes > hr04.cap - dst) abort();
    hr04.span[hr04.spans++] = (hrdyn04_span){src, dst, bytes};
}

void hrdyn04_end(void) {
    hr04.uploading = false;
    madvise((void *)hr04.map, hr04.size, MADV_DONTNEED);
}

static void hrdyn04_reset(void) {
    p36_vk_tensor_free_unlocked(hr04.base);
    if (hr04.map) munmap((void *)hr04.map, hr04.size);
    memset(&hr04, 0, sizeof(hr04));
}

/* Called only by the single-slot inference owner, between requests. */
uint64_t hrdyn04_weights(int enable) {
    pthread_mutex_lock(&p36_vk_mu);
    uint64_t ok = 0;
    if (!hr04.map || hr04.uploading || !hr04.views || !hr04.spans) goto out;
    if (enable == -1) { ok = hr04.cap; goto out; }
    if (!p36_vk_flush_reason_unlocked("hrdyn04_weights") || p36_vk_device_lost ||
        vkDeviceWaitIdle(p36_vk.device) != VK_SUCCESS) goto out;
    if (enable && !hr04.base) {
        hr04.base = hrdyn04_alloc();
        if (!hr04.base) goto out;
        for (unsigned i = 0; i < hr04.spans; ++i) {
            hrdyn04_span *sp = &hr04.span[i];
            memcpy(hr04.base->data + sp->dst, sp->src, sp->bytes);
        }
        madvise((void *)hr04.map, hr04.size, MADV_DONTNEED);
    }
    for (unsigned i = 0; i < hr04.views; ++i)
        hr04.view[i]->owner = enable ? hr04.base : &hr04.detached;
    p36_vk_bcq.moe[40].ready = enable != 0;
    if (!enable) {
        p36_vk_tensor_free_unlocked(hr04.base);
        hr04.base = NULL;
    }
    ok = hr04.cap;
out:
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Persistent, non-aliased tensors only. Avoid the normal recycling pool. */
void hrdyn04_destroy(p36_gpu_tensor *t) {
    pthread_mutex_lock(&p36_vk_mu);
    if (t && (t->owner || t->private_scratch)) abort();
    p36_vk_tensor_free_unlocked(t);
    pthread_mutex_unlock(&p36_vk_mu);
}

static void p36_vk_bcq_reset_resources_unlocked(void) {
    hrdyn04_reset();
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
    hr_bank_release();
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
    p36_vk_tensor_free_unlocked(p36_vk_bcq.sk_buf);
    p36_vk_bcq.sk_buf = NULL;  p36_vk_bcq.sk_bytes = 0;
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
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_q6);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_p3);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_p4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_fq8);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_q8);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_fperm);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_perm);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_small);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_sr3);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_sr4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_lo);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_lr3);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_lr4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_up);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_q6r_vec);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_pfq6);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_mm_pitch33);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_mm_pitch33_pingpong);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m8_wave);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_q8r_vec);
    p36_vk_kernel_destroy(&p36_vk_bcq.strip05);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_mm_pitch33);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_hc_64x32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_mm_pitch33_pingpong);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m1);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m8_wave);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_mm_pitch33);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_hc);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q8r);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q8r_perm);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q8r_w2);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q8r_w4);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q8r_b16);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_mm_q8r);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_q6r);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_red);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_red_hclo);
    p36_vk_kernel_destroy(&p36_vk_bcq.sk_hcup);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topp);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_lmhead);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_top2);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topk);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topk_sort);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_gu);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_dn);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_q2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_q3);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_p2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_p3);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_q6);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_vgu);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_vd4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_vd8);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_tail);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_tiles);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_grp_pitch33);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr04_wave);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_pfgu);
    p36_vk_kernel_destroy(&p36_vk_bcq.hr05_pfdn);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_grp_pitch33);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_reduce);
    p36_vk_bcq.kernels_inited = false;
}

static p36_gpu_tensor *p36_vk_bcq_arena_alloc_unlocked(uint64_t bytes) {
    const uint64_t need = p36_round_up_u64(bytes ? bytes : 4u, 256u);
    if (hr04.uploading) {
        if (hr04.views >= 64 || need > hr04.cap - hr04.used) return NULL;
        p36_gpu_tensor *v = p36_gpu_tensor_view(hr04.base, hr04.used, bytes);
        if (!v) return NULL;
        hr04.view[hr04.views++] = v;
        hr04.used += need;
        return v;
    }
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
        if (hr_bank.slot[0]) bsz = need;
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
    if (hr04.uploading) hrdyn04_note(root_off + dst_off, src, bytes);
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
    const uint64_t cap = p36_bcq_arena_cap();
    for (uint32_t i = 0; i < count; i++) {
        uint64_t need = p36_round_up_u64(sizes[i] ? sizes[i] : 4u, 256u);
        if (used && (need > cap || used > cap - need)) {
            blocks[nb++] = used;
            used = 0;
        }
        if (need > cap) blocks[nb++] = need;
        else used += need;
    }
    if (used) blocks[nb++] = used;
    fprintf(stderr, "BCQ planned weight arena: %u blocks, cap %llu MiB\n",
            nb, (unsigned long long)(cap >> 20));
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


/* Compile-time plan from open calibration routes. One group has resident
 * disjoint expert bands followed by one shared cold region. Every descriptor
 * starts at the group base. Only absolute base words in the table change. */
int hr_bank_register(uint32_t layer, const uint8_t *map, uint64_t length,
                     const uint8_t *blob, uint64_t bytes, const uint32_t *et,
                     uint32_t gu, bool gu_rot, uint32_t dn, bool dn_rot) {
    hr_bank_source tmp = {0};
    if (layer >= HR_LAYERS || !et || !blob || !map || blob < map ||
        bytes > length || (uint64_t)(blob - map) > length - bytes ||
        !hr_bank_layout(&tmp, et, bytes) || hr_size[layer] != bytes) return 0;
    uint32_t table[2048];
    memcpy(table, et, sizeof(table));
    const unsigned g = hr_group[layer];
    uint32_t hot = hr_base[layer], cold = hr_tail[g];
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t n = tmp.pos[i+1] - tmp.pos[i];
        uint32_t *dst = (hr_mask[layer][i >> 5] >> (i & 31)) & 1u ? &cold : &hot;
        table[8*i+1] = *dst / 4u;
        table[8*i+5] = table[8*i+1] + (et[8*i+5] - et[8*i+1]);
        if (dst == &cold) tmp.cold[i] = *dst;
        *dst += n;
    }
    if (hot != hr_end[layer] || cold > hr_total[g]) return 0;
    int ok = 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.moe[layer].ready || hr_bank.source[layer].map) goto done;
    if (hr_large[g] > p36_vk.props.limits.maxStorageBufferRange) {
        fprintf(stderr, "HR_COLD descriptor too large group=%u bytes=%u limit=%u\n",
                g, hr_large[g], p36_vk.props.limits.maxStorageBufferRange);
        goto done;
    }
    if (!hr_bank.slot[g] && !hr_base[layer])
        hr_bank.slot[g] = p36_vk_bcq_arena_alloc_unlocked(hr_large[g]);
    if (!hr_bank.slot[g]) goto done;
    if (!hr_mapped(hr_bank.slot[g],hr_large[g])) goto done;
    /* Arena roots were upload-only. From here on they must participate in
     * normal P36 read/write hazard tracking, including all view offsets. */
    p36_gpu_tensor_root(hr_bank.slot[g],NULL)->weight_only = false;
    memcpy(hr_loan.original[layer],table,sizeof(table));
    const bool ladder = hr_ladder_env();
    if (ladder != hr_lad.on && layer) goto done; /* one placement for all layers */
    hr_lad.on = ladder;
    hr_lad.restore_max = getenv("HR_LADDER_RESTORE_MAX") ? (uint32_t)atoi(getenv("HR_LADDER_RESTORE_MAX")) : HR_LADDER_RESTORE_MAX;
    hr_lad.restore = !getenv("HR_LADDER_HOME") || strcmp(getenv("HR_LADDER_HOME"), "0");
    hr_lad.probe = ladder && getenv("HR_LADDER_PROBE") && getenv("HR_LADDER_PROBE")[0];
    if (!hr_lad.cap) hr_lad.cap = HR_CUT;
    const uint32_t *mv = ladder ? hr_ladder_move[layer] : hr_move[layer];
    bool parked = false;
    for (unsigned i=0;i<256;i++) {
        const uint32_t off=mv[i], n=tmp.pos[i+1]-tmp.pos[i];
        hr_lad.loan[layer][i] = 0;
        hr_lad.absent[layer][i] = 0;
        if (!off) continue;
        if (!tmp.cold[i] || off<hr_total[g] || off%HR_BLOCK ||
            n!=hr_extent[layer][i] || !p36_gpu_tensor_range_ok(hr_bank.slot[g],off,n))
            goto done;
        table[8*i+1]=off/4u;
        table[8*i+5]=off/4u+(et[8*i+5]-et[8*i+1]);
        uint32_t thr = UINT32_MAX;
        for (unsigned v = 0; ladder && v < 22; v++) {
            const uint64_t a = hr_cache_off[v], b = a + 131072ull * hr_stride[v];
            if (hr_cache_group[v] != g || off >= b || (uint64_t)off + n <= a) continue;
            thr = (uint32_t)((off - a) / hr_stride[v]);
            if (off < a || thr < HR_CUT) goto done; /* never inside the resident 4096 rows */
        }
        hr_lad.loan[layer][i] = off;
        hr_lad.thr[layer][i] = thr;
        parked = true;
    }
    hr_lad.nabsent[layer] = 0;
    hr_lad.home[layer] = !parked;
    p36_gpu_tensor *b = p36_gpu_tensor_view(hr_bank.slot[g], 0, hr_large[g]);
    p36_gpu_tensor *e = b ? p36_vk_bcq_arena_alloc_unlocked(8192u) : NULL;
    if (!b || !e) {
        p36_vk_tensor_free_unlocked(b);
        goto done;
    }
    for (unsigned i = 0; i < 256; ++i) {
        p36_vk_bcq_copy_into_tensor_unlocked(hr_bank.slot[g], 4u * table[8*i+1],
                blob + tmp.pos[i], tmp.pos[i+1] - tmp.pos[i]);
    }
    p36_vk_bcq_copy_into_tensor_unlocked(e, 0, table, 8192u);
    tmp.map = map;
    tmp.length = length;
    tmp.src = blob;
    hr_bank.source[layer] = tmp;
    if (hr_lad.on && hr_lad.home[layer]) {
        /* The home layer's cold experts were just written to the cold region. */
        for (unsigned i = 0; i < 256; ++i) {
            if (!tmp.cold[i]) continue;
            uint32_t begin = (tmp.cold[i] - hr_tail[g]) / HR_BLOCK;
            memset(hr_bank.owner[g] + begin, (int)layer + 1,
                   (tmp.pos[i+1] - tmp.pos[i]) / HR_BLOCK);
        }
    }
    if (hr_lad.on && layer == HR_LAYERS - 1)
        fprintf(stderr, "HR_LADDER on step=%u hyst=%u\n",
                (unsigned)HR_LADDER_STEP, (unsigned)HR_LADDER_HYST);
    p36_vk_bcq.moe[layer] = (p36_vk_bcq_moe_entry){
        .blob = b, .et = e, .K = 2048u, .I = 512u,
        .gu_signs_off = gu, .dn_signs_off = dn,
        .gu_rot = gu_rot, .dn_rot = dn_rot, .ready = true
    };
    ok = 1;
done:
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}
/* Already under the Vulkan mutex. Flush submits a HOST_READ barrier and
 * waits every ring fence before reading IDs or touching the previous bank.
 * Never re-enter a public API taking this mutex. Host-coherent writes finish
 * before the next queue submission. */
static int hr_bank_stage(uint32_t layer, const p36_gpu_tensor *ids,
                         uint32_t top_k, uint32_t rows) {
    if (layer >= HR_LAYERS || !hr_bank.source[layer].map) return 1;
    if (top_k != 8 || !rows || rows > 1024 || !hr_bank.slot[hr_group[layer]] ||
        !p36_gpu_tensor_range_ok(ids, 0, (uint64_t)rows * 32u)) return 0;
    if (!hr_loan.owner || p36_vk_device_lost) return 0;
    const bool probe = hr_lad.on && hr_lad.probe && rows <= 16u;
    const bool needs = hr_lad.on && hr_ladder_needs_unlocked(layer);
    if (hr_lad.on && !needs && !probe) {
        ++hr_bank.calls;
        ++hr_loan.bypass;
        return 1;
    }
    if (!hr_lad.on && !hr_loan.retired && !HR_DRAIN) {
        ++hr_bank.calls;
        ++hr_loan.bypass;
        return 1;
    }
    const hr_bank_source *s = &hr_bank.source[layer];
    const uint64_t hr_t0 = p36_vk_now_ns();
    uint64_t off = 0;
    const p36_gpu_tensor *root = p36_gpu_tensor_root(ids, &off);
    if (!root || !root->data || off % 4u ||
        !p36_gpu_tensor_range_ok(root, off, (uint64_t)rows * 32u) ||
        p36_vk_device_lost || !p36_vk_flush_reason_unlocked("hr_bank_ids") ||
        p36_vk_device_lost) return 0;
    /* Do not borrow the startup upload worker pool while holding the mutex
     * during inference. It can already be busy with host compute. */
    uint64_t base = 0;
    p36_gpu_tensor *bank = p36_gpu_tensor_root(hr_bank.slot[hr_group[layer]], &base);
    if (!bank || !bank->data || !p36_gpu_tensor_range_ok(bank, base, hr_total[hr_group[layer]])) return 0;
    uint8_t used[256] = {0};
    const uint32_t *values = (const uint32_t *)(root->data + off);
    for (uint32_t j = 0; j < rows * 8u; ++j) {
        uint32_t id = values[j];
        if (id >= 256u) return 0;
        used[id] = 1;
    }
    if (probe) {
        for (unsigned i = 0; i < 256; ++i) hr_lad.use[layer][i] += used[i];
        ++hr_lad.probe_calls[layer];
        if (!needs) { ++hr_bank.calls; ++hr_loan.bypass; return 1; }
    }
    ++hr_bank.calls;
    ++hr_loan.drained;
    if (!hr_lad.on && !hr_loan.retired) { hr_bank.stage_ns += p36_vk_now_ns() - hr_t0; return 1; } /* wait + ID read, same resident tables */
    const unsigned g = hr_group[layer];
    const bool par = p36_pf2k_on('b');
    static hr_copy_seg segs[4096];
    uint32_t nseg = 0;
    uint64_t seg_bytes = 0;
    const uint64_t hr_c0 = p36_vk_now_ns();
    const bool home = hr_lad.on && hr_lad.home[layer];
    unsigned gabs = 0;
    for (unsigned l = 0; home && l < HR_LAYERS; ++l) if (hr_group[l] == hr_group[layer]) gabs += hr_lad.nabsent[l];
    /* Restore-all pays only while the victims' misses are rare; with a large
     * absent set the home layer copies only what it routes (retired policy). */
    const bool restore = home && hr_lad.restore && gabs <= hr_lad.restore_max;
    const uint64_t copied0 = hr_bank.copied;
    for (unsigned i = 0; i < 256; ++i) {
        if (!s->cold[i]) continue;
        /* Ladder: only cold-mapped experts; the home layer restores all of
         * its experts while the queue is drained anyway. */
        if (hr_lad.on ? !(restore || (used[i] && (home || hr_lad.absent[layer][i]))) : !used[i]) continue;
        uint32_t n = s->pos[i+1] - s->pos[i];
        hr_bank.requested += n;
        uint32_t begin = (s->cold[i] - hr_tail[g]) / HR_BLOCK;
        uint32_t end = begin + n / HR_BLOCK;
        uint8_t *tags = hr_bank.owner[g];
        for (uint32_t k = begin; k < end;) {
            if (tags[k] == layer + 1u) { ++k; continue; }
            uint32_t start = k;
            do { ++k; } while (k < end && tags[k] != layer + 1u);
            uint32_t off = (start - begin) * HR_BLOCK;
            uint32_t len = (k - start) * HR_BLOCK;
            if (par && nseg < 4096u) {
                segs[nseg++] = (hr_copy_seg){ bank->data + base + s->cold[i] + off, s->src + s->pos[i] + off, len };
                seg_bytes += len;
            } else {
                memcpy(bank->data + base + s->cold[i] + off, s->src + s->pos[i] + off, len);
            }
            memset(tags + start, (int)layer + 1, k - start);
            hr_bank.copied += len;
        }
    }
    if (nseg) hr_copy_parallel(segs, nseg, seg_bytes);
    const uint64_t hr_t1 = p36_vk_now_ns();
    hr_bank.copy_ns += hr_t1 - hr_c0;
    hr_bank.stage_ns += hr_t1 - hr_t0;
    if (hr_lad.on) {
        const uint64_t c = hr_bank.copied - copied0;
        if (home) { ++hr_lad.home_drains; hr_lad.home_bytes += c; }
        else { ++hr_lad.victim_drains; hr_lad.victim_hits += c != 0; hr_lad.victim_bytes += c; }
        if (!home && rows <= 16) ++hr_lad.small_drains, hr_lad.small_hits += c != 0;
    }
    return 1;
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

static bool p36_vk_bcq_pitch33_enabled(const char *family) {
    if (!p36_vk.bc250 || p36_gpu_quality) return false;
    const char *opt = getenv("P36_BCQ_LDS_PITCH33");
    return opt && (!strcmp(opt, family) || !strcmp(opt, "all"));
}

static bool p36_vk_bcq_dense_pingpong_enabled(void) {
    const char *opt = getenv("P36_BCQ_DENSE_PINGPONG");
    return opt && !strcmp(opt, "1");
}

/* ---- split-K small-M dense path (P36_BCQ_SPLITK) -------------------------------------------
 * Lane = output row; the 8 waves of a workgroup split K, X is read wave-uniform (scalar loads),
 * weights are staged through LDS. F32 math for Q8R (production Q8R precision), the production FP16
 * formula for Q6R. Token tiles of 8 (grid.z).
 * P36_BCQ_SPLITK (read per call, so probes can switch arms in one process):
 *   unset/0 = production;  1 = all parts;  otherwise any of the letters
 *   8 = Q8R dense, p = permuted lm_head, h = HC down/up mixers, 6 = Q6R dense,
 *   m = MoE stays on the per-row row-fast expert kernels up to _MAX rows (instead of grp from 16),
 *   k = Q8R/Q6R choice for 17..P36_BCQ_SPLITK_BIG_MAX rows (see p36_vk_bcq_sk_big_q8r_unlocked).
 * P36_BCQ_SPLITK_MIN/_MAX: window rows using it (default 5..16, read once).
 * P36_BCQ_SPLITK_SWITCH=F: switch file, re-read at most every 100 ms. No file = production
 * path; a file holding letters uses those letters (A/B of letter sets in one process); an empty
 * file uses P36_BCQ_SPLITK. */
static int p36_vk_bcq_sk_env(const char *name, int def) {
    const char *v = getenv(name);
    return (v && v[0]) ? atoi(v) : def;
}

/* Callers hold p36_vk_mu (all split-K decisions are taken inside the locked GPU entry points). */
static const char *p36_vk_bcq_sk_letters(void) {
    static int init = 0, state = 0;          /* state: 0 = no file, 1 = empty file, 2 = letters in buf */
    static const char *sw = NULL;
    static char buf[32];
    static uint64_t next_ns = 0;
    const char *env = getenv("P36_BCQ_SPLITK");
    if (!init) {
        init = 1;
        sw = getenv("P36_BCQ_SPLITK_SWITCH");
        if (sw && !sw[0]) sw = NULL;
    }
    if (!sw) return env;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const uint64_t now = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    if (now >= next_ns) {
        next_ns = now + 100000000ull;
        FILE *f = fopen(sw, "r");
        if (!f) {
            state = 0;
        } else {
            char raw[32];
            const size_t n = fread(raw, 1, sizeof(raw) - 1u, f);
            size_t j = 0;
            fclose(f);
            for (size_t i = 0; i < n; i++)
                if ((raw[i] >= '0' && raw[i] <= '9') || (raw[i] >= 'a' && raw[i] <= 'z')) buf[j++] = raw[i];
            buf[j] = '\0';
            state = j > 0 ? 2 : 1;
        }
    }
    return state == 0 ? NULL : (state == 2 ? buf : env);
}

static bool p36_vk_bcq_sk_on(uint32_t M, char part) {
    static int inited = 0, mn = 5, mx = 16;
    const char *v = p36_vk_bcq_sk_letters();
    if (!v || !v[0] || !strcmp(v, "0")) return false;
    if (!inited) {
        inited = 1;
        mn = p36_vk_bcq_sk_env("P36_BCQ_SPLITK_MIN", 5);
        mx = p36_vk_bcq_sk_env("P36_BCQ_SPLITK_MAX", 16);
        fprintf(stderr, "p36: P36_BCQ_SPLITK=%s for M=%d..%d\n", v, mn, mx);
    }
    /* letters '3'/'4' lower the window minimum to 3/4 rows (A/B in one process) */
    const int mn_eff = strchr(v, '3') ? 3 : (strchr(v, '4') ? 4 : mn);
    if ((int)M < mn_eff || (int)M > mx) return false;
    return !strcmp(v, "1") || strchr(v, part) != NULL;
}

/* 17..P36_BCQ_SPLITK_BIG_MAX rows (default 256; copy-run / long verify windows): letter 'k' (or 1). */
static bool p36_vk_bcq_sk_big_on(uint32_t M) {
    static int bigmax = -1;
    const char *v = p36_vk_bcq_sk_letters();
    if (!v || !v[0] || !strcmp(v, "0") || M < 17u) return false;
    if (bigmax < 0) bigmax = p36_vk_bcq_sk_env("P36_BCQ_SPLITK_BIG_MAX", 256);
    if ((int)M > bigmax) return false;
    return !strcmp(v, "1") || strchr(v, 'k') != NULL;
}

static int p36_vk_bcq_sk_scratch_unlocked(uint64_t need) {
    if (need <= p36_vk_bcq.sk_bytes) return 1;
    if (p36_vk_bcq.sk_buf && !p36_vk_flush_reason_unlocked("bcq_grow_sk")) return 0;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.sk_buf);
    p36_vk_bcq.sk_buf = p36_vk_tensor_alloc_kind_unlocked(need, true, false);
    p36_vk_bcq.sk_bytes = p36_vk_bcq.sk_buf ? need : 0;
    return p36_vk_bcq.sk_buf != NULL;
}

/* Q8R F32-input GEMM. Waves per workgroup = K/128 up to 8 (K = 256/512/1024k); matrices with few
 * row blocks (< 64 workgroups, e.g. the HC down mixer 260 x 8192) are split S-fold along K into
 * scratch partials and summed by bcq_sk_red in fixed order. Returns -1 if the shape does not fit. */
static int p36_vk_bcq_sk_q8r_unlocked(const p36_vk_bcq_dense_entry *d, const p36_gpu_tensor *x,
                                      p36_gpu_tensor *out, uint32_t M, bool perm) {
    if (d->N < 32u || (d->K & 255u) != 0u) return -1;
    const uint32_t waves = (d->K & 1023u) == 0u ? 8u : ((d->K & 511u) == 0u ? 4u : 2u);
    if (waves != 8u && perm) return -1;
    p36_vk_kernel *k = waves == 8u ? (perm ? &p36_vk_bcq.sk_q8r_perm : &p36_vk_bcq.sk_q8r)
                     : (waves == 4u ? &p36_vk_bcq.sk_q8r_w4 : &p36_vk_bcq.sk_q8r_w2);
    const uint32_t blocks = (d->N + 31u) >> 5u;
    uint32_t S = 1u;
    while (!perm && blocks * S < 64u && d->K / (waves * 128u * S * 2u) >= 1u &&
           d->K % (waves * 128u * S * 2u) == 0u) S *= 2u;
    struct { uint32_t base_w, N, K, M, sc_off_w, S, flags; } pc = { 0u, d->N, d->K, M, d->sc_off_w, S, 0u };
    p36_vk_prof_next_bytes = d->buf->bytes;
    if (perm) {
        const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
        return p36_vk_run_unlocked("bcq_sk_q8r_perm", k, db, &pc, sizeof(pc), blocks, 1u, (M + 7u) >> 3u);
    }
    if (S == 1u) {
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        return p36_vk_run_unlocked("bcq_sk_q8r", k, db, &pc, sizeof(pc), blocks, 1u, (M + 7u) >> 3u);
    }
    if (!p36_vk_bcq_sk_scratch_unlocked((uint64_t)S * M * d->N * sizeof(float))) return 0;
    const p36_gpu_tensor *db[3] = { d->buf, x, p36_vk_bcq.sk_buf };
    if (!p36_vk_run_unlocked("bcq_sk_q8r_split", k, db, &pc, sizeof(pc), blocks, S, (M + 7u) >> 3u)) return 0;
    struct { uint32_t N, M, S, flags; } rpc = { d->N, M, S, 0u };
    const p36_gpu_tensor *rb[2] = { p36_vk_bcq.sk_buf, out };
    return p36_vk_run_unlocked("bcq_sk_red", &p36_vk_bcq.sk_red, rb, &rpc, sizeof(rpc), (M * d->N + 255u) >> 8u, 1u, 1u);
}

/* Q8R for 17..256 rows (chosen from a microbenchmark on the BC-250):
 *  - N >= 4096 and K % 1024 == 0: split-K kernel with 16-row tiles (F32; <= q8r_mm up to 256 rows);
 *  - else if the production 128x64 mm grid has < 32 workgroups: the same mm with S K-slices
 *    (S = next pow2 of 64 / workgroups, K/S >= 128) + fixed-order reduce;
 *  - else -1 (production q8r_mm). */
static int p36_vk_bcq_sk_big_q8r_unlocked(const p36_vk_bcq_dense_entry *d, const p36_gpu_tensor *x,
                                          p36_gpu_tensor *out, uint32_t M) {
    if (d->N < 32u || (d->K & 127u) != 0u) return -1;
    struct { uint32_t base_w, N, K, M, sc_off_w, S, flags; } pc = { 0u, d->N, d->K, M, d->sc_off_w, 1u, 0u };
    p36_vk_prof_next_bytes = d->buf->bytes;
    if (d->N >= 4096u && (d->K & 1023u) == 0u) {
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        return p36_vk_run_unlocked("bcq_sk_q8r_b16", &p36_vk_bcq.sk_q8r_b16, db, &pc, sizeof(pc),
                                   (d->N + 31u) >> 5u, 1u, (M + 15u) >> 4u);
    }
    const uint32_t wgs = ((d->N + 127u) >> 7u) * ((M + 63u) >> 6u);
    if (wgs >= 32u) return -1;
    uint32_t S = 1u;
    while (S * wgs < 64u && (d->K / (S * 2u)) >= 128u && (d->K % (S * 2u * 128u)) == 0u) S *= 2u;
    if (S == 1u) return -1;
    if (!p36_vk_bcq_sk_scratch_unlocked((uint64_t)S * M * d->N * sizeof(float))) return 0;
    pc.S = S;   /* bcq_sk_mm_q8r reads S from the lpr slot */
    const p36_gpu_tensor *db[3] = { d->buf, x, p36_vk_bcq.sk_buf };
    if (!p36_vk_run_unlocked("bcq_sk_mm_q8r", &p36_vk_bcq.sk_mm_q8r, db, &pc, sizeof(pc),
                             (d->N + 127u) >> 7u, (M + 63u) >> 6u, S)) return 0;
    struct { uint32_t N, M, S, flags; } rpc = { d->N, M, S, 0u };
    const p36_gpu_tensor *rb[2] = { p36_vk_bcq.sk_buf, out };
    return p36_vk_run_unlocked("bcq_sk_red", &p36_vk_bcq.sk_red, rb, &rpc, sizeof(rpc), (M * d->N + 255u) >> 8u, 1u, 1u);
}

/* Q6R on the production x16 buffer. Returns -1 if the shape does not fit. */
static int p36_vk_bcq_sk_q6r_unlocked(const p36_vk_bcq_dense_entry *d, p36_gpu_tensor *out, uint32_t M) {
    if ((d->K & 1023u) != 0u || d->N < 32u || (d->lpr != 32u && d->lpr != 16u)) return -1;
    struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags, S; } pc = {
        0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u, 1u };
    const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
    p36_vk_prof_next_bytes = d->buf->bytes;
    return p36_vk_run_unlocked("bcq_sk_q6r", &p36_vk_bcq.sk_q6r, db, &pc, sizeof(pc),
                               (d->N + 31u) >> 5u, 1u, (M + 7u) >> 3u);
}

/* PF2K 's': the production 128x64 q8r_mm grid ceil(N/128)*ceil(M/64) leaves most of the 40 CUs
 * idle for small N even in full prefill chunks (HC down 260x8192: 3 row blocks; in_proj_a/b 32x2048: 1).
 * Same kernel with S K-slices (bcq_sk_mm_q8r) + fixed-order reduce. S = smallest power of two with
 * S*wgs >= P36_PF2K_SK_TARGET (default 384), K/S >= P36_PF2K_SK_MINK (default 256); only when
 * wgs < P36_PF2K_SK_BELOW (default 32).  Microbench mb2 (M=512): HC down 260x8192 0.459 -> 0.272 ms (S16),
 * in_proj_a/b 32x2048 0.124 -> 0.043 (S8), router 256x2048 0.126 -> 0.069 (S4) / 0.088 (S8); N >= 512
 * gains nothing (wgs >= 32).  Returns -1 to fall back to production. */
static int p36_vk_bcq_pf_ksplit_q8r_unlocked(const p36_vk_bcq_dense_entry *d, const p36_gpu_tensor *x,
                                             p36_gpu_tensor *out, uint32_t M) {
    static int target = -1, mink = -1, below = -1;
    if (target < 0) {
        target = p36_vk_bcq_sk_env("P36_PF2K_SK_TARGET", 384);
        mink = p36_vk_bcq_sk_env("P36_PF2K_SK_MINK", 256);
        below = p36_vk_bcq_sk_env("P36_PF2K_SK_BELOW", 32);
    }
    if (d->N < 32u || (d->K & 127u) != 0u) return -1;
    const uint32_t wgs = ((d->N + 127u) >> 7u) * ((M + 63u) >> 6u);
    if ((int)wgs >= below) return -1;
    uint32_t S = 1u;
    while ((int)(S * wgs) < target && (int)(d->K / (S * 2u)) >= mink && (d->K % (S * 2u * 128u)) == 0u) S *= 2u;
    if (S == 1u) return -1;
    if (!p36_vk_bcq_sk_scratch_unlocked((uint64_t)S * M * d->N * sizeof(float))) return 0;
    struct { uint32_t base_w, N, K, M, sc_off_w, S, flags; } pc = { 0u, d->N, d->K, M, d->sc_off_w, S, 0u };
    p36_vk_prof_next_bytes = d->buf->bytes;
    const p36_gpu_tensor *db[3] = { d->buf, x, p36_vk_bcq.sk_buf };
    if (!p36_vk_run_unlocked("bcq_pf_ksplit_q8r", &p36_vk_bcq.sk_mm_q8r, db, &pc, sizeof(pc),
                             (d->N + 127u) >> 7u, (M + 63u) >> 6u, S)) return 0;
    struct { uint32_t N, M, S, flags; } rpc = { d->N, M, S, 0u };
    const p36_gpu_tensor *rb[2] = { p36_vk_bcq.sk_buf, out };
    return p36_vk_run_unlocked("bcq_pf_ksplit_red", &p36_vk_bcq.sk_red, rb, &rpc, sizeof(rpc),
                               (M * d->N + 255u) >> 8u, 1u, 1u);
}

/* PF2K 'x': Q8R prefill GEMM on an f16 X converted once per activation with RNE (bit-identical to
 * the production per-tile float16_t() conversion); q_proj/k/v/indexer and HC up share one conversion. */
static int p36_vk_bcq_pf_q8r_x16_unlocked(const p36_vk_bcq_dense_entry *d, const p36_gpu_tensor *x,
                                          p36_gpu_tensor *out, uint32_t M) {
    static p36_vk_kernel kconv, kmm;
    if (!kconv.path) {
        kconv = P36_VK_KERNEL("vulkan/bcq_pf_f32_to_f16.spv", 2, 4, 1u << 1);
        kmm = P36_VK_KERNEL("vulkan/bcq_pf_q8r_mm_x16.spv", 3, 28, 1u << 2);
    }
    uint64_t xoff = 0;
    const p36_gpu_tensor *xroot = p36_gpu_tensor_root(x, &xoff);
    const uint64_t need = (uint64_t)M * d->K * 2u;
    const bool hit = xroot && xroot == p36_vk_bcq.pfx_root && xoff == p36_vk_bcq.pfx_off &&
                     xroot->write_gen == p36_vk_bcq.pfx_gen && M == p36_vk_bcq.pfx_M && d->K == p36_vk_bcq.pfx_K &&
                     p36_vk_bcq.pfx_buf && need <= p36_vk_bcq.pfx_bytes;
    if (!hit) {
        if (need > p36_vk_bcq.pfx_bytes) {
            if (p36_vk_bcq.pfx_buf && !p36_vk_flush_reason_unlocked("bcq_grow_pfx")) return 0;
            p36_vk_tensor_free_unlocked(p36_vk_bcq.pfx_buf);
            p36_vk_bcq.pfx_buf = p36_vk_tensor_alloc_kind_unlocked(need, true, false);
            p36_vk_bcq.pfx_bytes = p36_vk_bcq.pfx_buf ? need : 0;
            if (!p36_vk_bcq.pfx_buf) return 0;
        }
        const uint32_t n_pairs = (uint32_t)((uint64_t)M * d->K / 2u);
        const p36_gpu_tensor *cb_[2] = { x, p36_vk_bcq.pfx_buf };
        if (!p36_vk_run_unlocked("bcq_pf_f32_to_f16", &kconv, cb_, &n_pairs, sizeof(n_pairs), (n_pairs + 255u) >> 8u, 1u, 1u)) {
            p36_vk_bcq.pfx_root = NULL;
            return 0;
        }
        p36_vk_bcq.pfx_root = xroot; p36_vk_bcq.pfx_off = xoff; p36_vk_bcq.pfx_gen = xroot ? xroot->write_gen : 0;
        p36_vk_bcq.pfx_M = M; p36_vk_bcq.pfx_K = d->K;
    }
    struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = { 0u, d->N, d->K, M, d->sc_off_w, 32u, 0u };
    const p36_gpu_tensor *db[3] = { d->buf, p36_vk_bcq.pfx_buf, out };
    p36_vk_prof_next_bytes = d->buf->bytes;
    return p36_vk_run_unlocked("bcq_pf_q8r_mm_x16", &kmm, db, &dpc, sizeof(dpc),
                               (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
}

/* HR_Q8R_RN=8 (optional HR_Q8R_RN_SWITCH=F: only while F exists) - the M=3..4 Q8R F32 decode kernels
 * (plain and lm_head-permuted) built with 8 instead of 4 rows per lane group (same source, -DRN=8: X stays in
 * registers for twice as many weight rows; per-row arithmetic and order unchanged = bit-identical).
 * Needs bcq_dense_q8r_f32_m4_rn8.spv / bcq_dense_q8r_perm_m4_rn8.spv in the shader directory. */
static p36_vk_kernel p36_hr_q8r_f32_m4_rn8, p36_hr_q8r_perm_m4_rn8;
static bool p36_hr_q8r_rn8(void) {
    static int init, on;
    static const char *sw;
    if (!init) {
        const char *e = getenv("HR_Q8R_RN");
        init = 1;
        on = e && atoi(e) == 8;
        sw = getenv("HR_Q8R_RN_SWITCH");
        if (sw && !sw[0]) sw = NULL;
        if (on) {
            p36_hr_q8r_f32_m4_rn8  = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m4_rn8.spv",  3, 28, 1u << 2);
            p36_hr_q8r_perm_m4_rn8 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m4_rn8.spv", 4, 28, 1u << 2);
            fprintf(stderr, "p36: HR_Q8R_RN=8%s\n", sw ? " (switch file)" : "");
        }
    }
    return on && (!sw || access(sw, F_OK) == 0);
}

/* All callers hold p36_vk_mu. No pipeline changes under an existing key. */
static bool hr04_dense_on(uint32_t M, char arm) {
    if ((M != 3u && M != 4u) || !p36_vk.subgroup_size_control) return false;
    static const char *path, *env;
    static bool init;
    static uint64_t next;
    static char mode[16];
    if (!init) {
        path = getenv("HR_DENSE04_FILE");
        env = getenv("HR_DENSE04");
        init = true;
    }
    if (!path || !*path) return env && strchr(env, arm);
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t now = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    if (now >= next) {
        next = now + 50000000ull;
        mode[0] = 0;
        FILE *f = fopen(path, "r");
        if (f) {
            if (fgets(mode, sizeof(mode), f)) {
                mode[strcspn(mode, "\r\n")] = 0;
                if (mode[strspn(mode, "68hprf")]) mode[0] = 0;
            }
            fclose(f);
        }
    }
    return strchr(mode, arm) != NULL;
}

void p36_gpu_rod04_wide(unsigned tile) { hr04_wide_tile = tile; }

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
    const unsigned wide = M >= 5u && M <= 8u ? (hr04_wide_tile & 15u) : 0;
    if (ok && ((d->codec_id == 8u && !d->rotate) || d->codec_id == 16u)) {
        /* Direct F32-input fast path: skips bcq_wht32 completely! */
        if (d->codec_id == 8u && !d->perm_buf && p36_vk_bcq_sk_big_on(M)) {
            const int r = p36_vk_bcq_sk_big_q8r_unlocked(d, x, out, M);
            if (r >= 0) { pthread_mutex_unlock(&p36_vk_mu); return r; }
        }
        if (!wide && d->codec_id == 8u && p36_vk_bcq_sk_on(M, d->perm_buf ? 'p' : '8')) {
            const int r = p36_vk_bcq_sk_q8r_unlocked(d, x, out, M, d->perm_buf != NULL);
            if (r >= 0) { pthread_mutex_unlock(&p36_vk_mu); return r; }
        }
        /* PF2K 'r' (explicit letter only, measurement): every non-permuted Q8R GEMM with M >= 16 runs
         * the F32-input F32-math row kernel (dense_q8r_f32_m16, the decode-style precise path) as a reference
         * for the prefill quality comparison.  Slow. */
        const bool pf_ref = d->codec_id == 8u && !d->perm_buf && M >= 16u && strchr(p36_pf2k_letters(), 'r') != NULL;
        /* 'S' (explicit letter): the K-split without the router (N = 256), to separate its effect on routing */
        if (!pf_ref && d->codec_id == 8u && !d->perm_buf && M >= 16u &&
            (p36_pf2k_on('s') || (strchr(p36_pf2k_letters(), 'S') != NULL && d->N != 256u))) {
            const int r = p36_vk_bcq_pf_ksplit_q8r_unlocked(d, x, out, M);
            if (r >= 0) { pthread_mutex_unlock(&p36_vk_mu); return r; }
        }
        if (d->perm_buf && d->codec_id == 8u) {
            if (M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
                struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                    0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
                };
                const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
                p36_vk_prof_next_bytes = d->buf->bytes;
                const bool use_alt = p36_vk_bcq_pitch33_enabled("dense");
                ok = p36_vk_run_unlocked(use_alt ? "bcq_dense_q8r_perm_mm_pitch33" : "bcq_dense_q8r_perm_mm",
                    use_alt ? &p36_vk_bcq.dense_q8r_perm_mm_pitch33 : &p36_vk_bcq.dense_q8r_perm_mm, db, &dpc, sizeof(dpc),
                                         (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            const uint32_t bm = wide ? wide : (M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u));
            p36_vk_kernel *k = (bm == 8u) ? &p36_vk_bcq.dense_q8r_perm_m8
                             : ((bm == 4u) ? &p36_vk_bcq.dense_q8r_perm_m4
                             : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_perm_m2
                             : &p36_vk_bcq.dense_q8r_perm_m1));
            const char *op = (bm == 8u) ? "bcq_dense_q8r_perm_m8"
                           : ((bm == 4u) ? "bcq_dense_q8r_perm_m4"
                           : ((bm == 2u) ? "bcq_dense_q8r_perm_m2"
                           : "bcq_dense_q8r_perm_m1"));
            const uint32_t lpr = (d->K >= 512u) ? 32u : ((d->K >= 256u) ? 16u : 8u);
            uint32_t rn = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            if (wide && bm == 8u) { k = &p36_vk_bcq.dense_q8r_perm_m8_wave; rn = 4u; op = "bcq_dense_q8r_perm_m8_wave"; }
            if (bm == 4u && lpr == 32u && p36_hr_q8r_rn8()) { k = &p36_hr_q8r_perm_m4_rn8; rn = 8u; }
            if (d->codec_id == 8u && M == 3u && lpr == 32u && hr04_dense_on(M, '8')) {
                k = &p36_vk_bcq.hr04_perm; op = "bcq_hr04_perm"; rn = 8u;
            } else if (d->codec_id == 8u && M == 4u && lpr == 32u && hr04_dense_on(M, 'f')) {
                k = &p36_vk_bcq.hr04_fperm; op = "bcq_hr04_fperm"; rn = 8u;
            }
            bool folded05 = false;
            if ((hr05_mode & 4u) && (M == 2u || M == 3u) && d->codec_id == 8u && lpr == 32u &&
                p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality && d->N >= 1024u) {
                p36_vk_kernel *trial = M == 2u ? &p36_vk_bcq.hr05_p2 : &p36_vk_bcq.hr05_p3;
                if (p36_vk_kernel_init(trial)) {
                    k = trial;
                    op = M == 2u ? "bcq_hr05_p2" : "bcq_hr05_p3";
                    rn = 8u;
                    folded05 = true;
                }
            }
            const uint32_t rows_per_wg = (256u / lpr) * rn;
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                     (d->N + rows_per_wg - 1u) / rows_per_wg,
                                     (M + bm - 1u) / bm, 1u);
            if (ok && folded05) ++hr05_counts[2];
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (!pf_ref && d->codec_id == 8u && M >= 16u && d->N >= 32u && (d->K & 127u) == 0u && p36_pf2k_on('x')) {
            const int r = p36_vk_bcq_pf_q8r_x16_unlocked(d, x, out, M);
            pthread_mutex_unlock(&p36_vk_mu);
            return r;
        }
        if (!pf_ref && d->codec_id == 8u && M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_prof_next_bytes = d->buf->bytes;
            if (p36_vk.bc250 && !p36_gpu_quality && d->N == 260u && d->K == 8192u &&
                ((M == 1024u && (hr04_bcq.mode == 4u || hr04_bcq.mode == 5u)) ||
                    (M == 512u && (hr04_dense == 4u || hr04_dense == 6u) &&
                     p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                     p36_vk_kernel_init(&p36_vk_bcq.dense_q8r_hc_64x32)))) {
                ok = p36_vk_run_unlocked("bcq_dense_q8r_mm_hc_64x32",
                    &p36_vk_bcq.dense_q8r_hc_64x32, db, &dpc, sizeof(dpc),
                    (d->N + 63u) >> 6u, (M + 31u) >> 5u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            const bool use_alt = p36_vk_bcq_pitch33_enabled("dense");
            const bool pingpong = use_alt && p36_vk_bcq_dense_pingpong_enabled();
            if ((hr04_dense < 4u && (hr04_dense & 1u)) && (M == 512u || M == 1024u) &&
                p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                !pingpong && p36_vk_kernel_init(&p36_vk_bcq.hr04_q8r_vec)) {
                ok = p36_vk_run_unlocked("bcq_hr04_q8r_vec", &p36_vk_bcq.hr04_q8r_vec,
                    db, &dpc, sizeof(dpc), (d->N + 127u) >> 7u, M >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            if (strip05 && M == 512u && !(d->N & 127u) && !dpc.flags &&
                p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                !pingpong && p36_vk_kernel_init(&p36_vk_bcq.strip05)) {
                ok = p36_vk_run_unlocked("bcq_hr05_strip", &p36_vk_bcq.strip05,
                                         db, &dpc, sizeof(dpc), d->N >> 5u, 2u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            ok = p36_vk_run_unlocked(pingpong ? "bcq_dense_q8r_mm_pitch33_pingpong"
                : use_alt ? "bcq_dense_q8r_mm_pitch33" : "bcq_dense_q8r_mm",
                pingpong ? &p36_vk_bcq.dense_q8r_mm_pitch33_pingpong
                : use_alt ? &p36_vk_bcq.dense_q8r_mm_pitch33 : &p36_vk_bcq.dense_q8r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = wide ? ((d->codec_id == 16u || (d->N <= 512u && d->K >= 2048u)) ? 4u : wide)
                                 : (M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u)));
        if (d->codec_id == 8u && bm <= 4u && d->N <= 512u && d->K >= 2048u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_kernel *k1 = (bm == 4u) ? &p36_vk_bcq.dense_q8r_f32_w64_m4
                              : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_f32_w64_m2 : &p36_vk_bcq.dense_q8r_f32_w64);
            const char *op1 = (bm == 4u) ? "bcq_q8r_1row_m4"
                            : ((bm == 2u) ? "bcq_q8r_1row_m2" : "bcq_q8r_1row");
            uint32_t rn1 = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            if (hr04_dense_on(M, 'r')) {
                k1 = M == 3u ? &p36_vk_bcq.hr04_sr3 : &p36_vk_bcq.hr04_sr4;
                op1 = M == 3u ? "bcq_hr04_sr3" : "bcq_hr04_sr4";
                rn1 = 2u;
            } else if (M == 3u && hr04_dense_on(M, '8')) {
                k1 = &p36_vk_bcq.hr04_small; op1 = "bcq_hr04_small";
            }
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
        uint32_t rn = (d->codec_id == 8u)
            ? ((bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u)) : 1u;
        if (wide && bm == 8u) { k = &p36_vk_bcq.dense_q8r_f32_m8_wave; rn = 4u; op = "bcq_dense_q8r_f32_m8_wave"; }
        if (d->codec_id == 8u && bm == 4u && lpr == 32u && d->N >= 1024u && p36_hr_q8r_rn8()) { k = &p36_hr_q8r_f32_m4_rn8; rn = 8u; }
        if (d->codec_id == 8u && M == 3u && lpr == 32u && hr04_dense_on(M, '8')) {
            k = &p36_vk_bcq.hr04_q8; op = "bcq_hr04_q8"; rn = 8u;
        } else if (d->codec_id == 8u && M == 4u && lpr == 32u && hr04_dense_on(M, 'f')) {
            k = &p36_vk_bcq.hr04_fq8; op = "bcq_hr04_fq8"; rn = 8u;
        }
        bool folded05 = false;
        if ((hr05_mode & 4u) && (M == 2u || M == 3u) && d->codec_id == 8u && lpr == 32u &&
            p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality && d->N >= 1024u) {
            p36_vk_kernel *trial = M == 2u ? &p36_vk_bcq.hr05_q2 : &p36_vk_bcq.hr05_q3;
            if (p36_vk_kernel_init(trial)) {
                k = trial;
                op = M == 2u ? "bcq_hr05_q2" : "bcq_hr05_q3";
                rn = 8u;
                folded05 = true;
            }
        }
        uint32_t rows_per_wg = (256u / lpr) * rn;
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
        if (ok && folded05) ++hr05_counts[2];
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    const uint64_t x16_need = (uint64_t)M * d->K * sizeof(uint16_t);
    ok = ok && p36_vk_bcq_ensure_scratch_unlocked(x16_need, 0, 0) &&
         p36_vk_bcq_prep_x16_unlocked(x, M, d->K, d->rotate ? 1u : 0u, d->signs_off, "bcq_wht32");
    if (ok) {
        if (d->codec_id == 7u && M >= 17u && M <= 32u && p36_vk_bcq_sk_big_on(M)) {   /* sk6 beats q6r_mm up to 32 rows */
            const int r = p36_vk_bcq_sk_q6r_unlocked(d, out, M);
            if (r >= 0) { pthread_mutex_unlock(&p36_vk_mu); return r; }
        }
        if (d->codec_id == 7u && M >= 9u && p36_vk_bcq_sk_on(M, '6')) {   /* Q6R gains only from 9 rows on (microbench) */
            const int r = p36_vk_bcq_sk_q6r_unlocked(d, out, M);
            if (r >= 0) { pthread_mutex_unlock(&p36_vk_mu); return r; }
        }
        if (d->codec_id == 7u && M >= 128u && d->N >= 128u && (d->lpr == 32u || d->lpr == 16u) &&
            (d->K & 31u) == 0u && (d->N >= 8192u || d->K >= 4096u) && p36_pf2k_on('q')) {
            /* microbenchmark (M=512): 8192x2048 +2.6 %, 2048x4096 +5.5 %, 4096x2048 -4.2 % -> not for the z gate */
            /* PF2K 'q': mm16 (8x8 register tile per thread, double-buffered LDS panels, one barrier
             * per 32-K step), same buffers/push constants, bit-identical output (microbenchmark). */
            static p36_vk_kernel k16;
            if (!k16.path) k16 = P36_VK_KERNEL("vulkan/bcq_pf_mm16_q6r.spv", 4, 32, 1u << 2);
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_pf_mm16_q6r", &k16, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 127u) >> 7u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (d->codec_id == 7u && M >= 16u && d->N >= 32u && (d->lpr == 32u || d->lpr == 16u)) {
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            const bool use_alt = p36_vk_bcq_pitch33_enabled("dense");
            const bool pingpong = use_alt && p36_vk_bcq_dense_pingpong_enabled();
            if (hr05_q6_on && M >= 128u && M <= 512u && d->lpr == 32u &&
                ((d->K == 2048u && (d->N == 8192u || d->N == 4096u)) ||
                 (d->K == 4096u && d->N == 2048u)) &&
                p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                !pingpong && p36_vk_kernel_init(&p36_vk_bcq.hr05_pfq6)) {
                ok = p36_vk_run_unlocked("bcq_hr05_pfq6", &p36_vk_bcq.hr05_pfq6,
                    db, &dpc, sizeof(dpc), d->N >> 7u, (M + 63u) >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            if ((hr04_dense < 4u && (hr04_dense & 2u)) && (M == 512u || M == 1024u) &&
                p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                !pingpong && p36_vk_kernel_init(&p36_vk_bcq.hr04_q6r_vec)) {
                ok = p36_vk_run_unlocked("bcq_hr04_q6r_vec", &p36_vk_bcq.hr04_q6r_vec,
                    db, &dpc, sizeof(dpc), (d->N + 127u) >> 7u, M >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            ok = p36_vk_run_unlocked(pingpong ? "bcq_dense_q6r_mm_pitch33_pingpong"
                : use_alt ? "bcq_dense_q6r_mm_pitch33" : "bcq_dense_q6r_mm",
                pingpong ? &p36_vk_bcq.dense_q6r_mm_pitch33_pingpong
                : use_alt ? &p36_vk_bcq.dense_q6r_mm_pitch33 : &p36_vk_bcq.dense_q6r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = wide && d->codec_id == 7u ? 4u : (d->codec_id == 7u)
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
        if (d->codec_id == 7u && lpr == 32u && !(d->N & 1u) && hr04_dense_on(M, 'p')) {
            k = M == 3u ? &p36_vk_bcq.hr04_p3 : &p36_vk_bcq.hr04_p4;
            op = M == 3u ? "bcq_hr04_p3" : "bcq_hr04_p4";
            rows_per_wg *= 2u;
        } else if (d->codec_id == 7u && M == 3u && hr04_dense_on(M, '6')) {
            k = &p36_vk_bcq.hr04_q6;
            op = "bcq_hr04_q6";
        }
        const bool q605 = (hr05_mode & 16u) && p36_vk.bc250 && p36_vk.subgroup_size_control &&
            !p36_gpu_quality && d->codec_id == 7u && lpr == 32u && (M == 3u || M == 4u) &&
            (d->K == 2048u || d->K == 4096u) && d->N >= 1024u && !(d->N & 15u) &&
            p36_vk_kernel_init(&p36_vk_bcq.hr05_q6);
        if (q605) {
            k = &p36_vk_bcq.hr05_q6;
            op = "bcq_hr05_q6";
            rows_per_wg = 16u;
        }
        struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
        if (ok && q605) ++hr05_counts[3];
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
    if (ok && p36_vk_bcq_sk_on(M, 'h')) {
        /* split-K S=8 (K=8192 -> 128 per wave), fixed-order reduce with the HC_LO epilogue */
        const uint32_t S = 8u;
        ok = p36_vk_bcq_sk_scratch_unlocked((uint64_t)S * M * d->N * sizeof(float));
        if (ok) {
            struct { uint32_t base_w, N, K, M, sc_off_w, S, flags; } pc = { 0u, d->N, d->K, M, d->sc_off_w, S, 0u };
            const p36_gpu_tensor *db[3] = { d->buf, xn, p36_vk_bcq.sk_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_sk_hc_down", &p36_vk_bcq.sk_q8r, db, &pc, sizeof(pc),
                                     (d->N + 31u) >> 5u, S, (M + 7u) >> 3u);
        }
        if (ok) {
            struct { uint32_t N, M, S, flags; } rpc = { d->N, M, S, 0u };
            const p36_gpu_tensor *rb[3] = { p36_vk_bcq.sk_buf, lo, inj };
            ok = p36_vk_run_unlocked("bcq_sk_red_hclo", &p36_vk_bcq.sk_red_hclo, rb, &rpc, sizeof(rpc),
                                     (M * d->N + 255u) >> 8u, 1u, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok) {
        const uint32_t bm = M >= 5u && M <= 8u && (hr04_wide_tile & 16u) ? 8u :
                            (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *kh = bm == 8u ? &p36_vk_bcq.hc_down_lo_m8 : (bm == 4u) ? &p36_vk_bcq.hc_down_lo_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_down_lo_m2 : &p36_vk_bcq.hc_down_lo);
        const char *oph = bm == 8u ? "bcq_hc_down_lo_m8" : (bm == 4u) ? "bcq_hc_down_lo_m4"
                        : ((bm == 2u) ? "bcq_hc_down_lo_m2" : "bcq_hc_down_lo");
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, xn, lo, inj };
        uint32_t rnh = bm == 8u ? 2u : (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
        if (hr04_dense_on(M, 'r')) {
            kh = M == 3u ? &p36_vk_bcq.hr04_lr3 : &p36_vk_bcq.hr04_lr4;
            oph = M == 3u ? "bcq_hr04_lr3" : "bcq_hr04_lr4";
            rnh = 2u;
        } else if (M == 3u && hr04_dense_on(M, 'h')) {
            kh = &p36_vk_bcq.hr04_lo; oph = "bcq_hr04_lo";
        }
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
    if (ok && p36_vk_bcq_sk_on(M, 'h')) {
        /* gates g[M][8192] with the 2-wave split-K GEMM (K=256 -> 128 per wave), then the mean epilogue */
        ok = p36_vk_bcq_sk_scratch_unlocked((uint64_t)M * d->N * sizeof(float));
        if (ok) {
            struct { uint32_t base_w, N, K, M, sc_off_w, S, flags; } pc = { 0u, d->N, d->K, M, d->sc_off_w, 1u, 0u };
            const p36_gpu_tensor *db[3] = { d->buf, lo, p36_vk_bcq.sk_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_sk_hc_up", &p36_vk_bcq.sk_q8r_w2, db, &pc, sizeof(pc),
                                     (d->N + 31u) >> 5u, 1u, (M + 7u) >> 3u);
        }
        if (ok) {
            struct { uint32_t M, p0, p1, p2; } epc = { M, 0u, 0u, 0u };
            const p36_gpu_tensor *eb[3] = { p36_vk_bcq.sk_buf, xn, out };
            ok = p36_vk_run_unlocked("bcq_sk_hcup", &p36_vk_bcq.sk_hcup, eb, &epc, sizeof(epc),
                                     (M * 2048u + 255u) >> 8u, 1u, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok) {
        const uint32_t bm = M >= 5u && M <= 8u && (hr04_wide_tile & 32u) ? 8u :
                            (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *ku = bm == 8u ? &p36_vk_bcq.hc_up_mean_m8 : (bm == 4u) ? &p36_vk_bcq.hc_up_mean_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_up_mean_m2 : &p36_vk_bcq.hc_up_mean);
        const char *opu = bm == 8u ? "bcq_hc_up_mean_m8" : (bm == 4u) ? "bcq_hc_up_mean_m4"
                        : ((bm == 2u) ? "bcq_hc_up_mean_m2" : "bcq_hc_up_mean");
        struct { uint32_t base_w, sc_off_w, M, _pad; } pc = { 0u, d->sc_off_w, M, 0u };
        const p36_gpu_tensor *db[4] = { d->buf, lo, xn, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        if (M == 3u && hr04_dense_on(M, 'h')) {
            ku = &p36_vk_bcq.hr04_up; opu = "bcq_hr04_up";
        }
        if ((hr05_mode & 32u) && (M == 3u || M == 4u) && p36_vk.bc250 &&
            p36_vk.subgroup_size_control && !p36_gpu_quality && p36_vk_kernel_init(&p36_vk_bcq.hr05_hc)) {
            ku = &p36_vk_bcq.hr05_hc; opu = "bcq_hr05_hc";
        }
        ok = p36_vk_run_unlocked(opu, ku, db, &pc, sizeof(pc),
                                 128u, (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_moe_tensor_fit(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                           const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                           const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                           uint32_t layer, uint32_t top_k, uint32_t M, const p36_gpu_tensor *loan) {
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
    const bool borrow = M == 1024u && loan && hr04_bcq.mode &&
        p36_gpu_tensor_range_ok(hr04_bcq.loan_mid, 0, mid_need) &&
        p36_gpu_tensor_range_ok(hr04_bcq.loan_mid16, 0, mid16_need);
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(topk_ids, 0, tk_bytes) &&
             p36_gpu_tensor_range_ok(topk_wts, 0, tk_bytes) &&
             p36_vk_bcq_ensure_scratch_unlocked(x16_need, borrow ? 0 : mid_need, borrow ? 0 : mid16_need);
    const p36_gpu_tensor *mid = borrow ? hr04_bcq.loan_mid : p36_vk_bcq.mid_buf;
    const p36_gpu_tensor *mid16 = borrow ? hr04_bcq.loan_mid16 : p36_vk_bcq.mid16_buf;
    if (ok) ok = hr_bank_stage(layer, topk_ids, top_k, M);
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
    /* P36_BCQ_SPLITK letter 'm' (or 1): keep the per-row row-fast expert kernels (decode math) for
     * windows up to P36_BCQ_SPLITK_MAX rows instead of switching to the prefill grp GEMM at 16 */
    const char *verify_mode = M <= 4u && top_k == 8u && l->K == 2048u &&
        l->I == 512u && p36_vk.subgroup_size_control ? hr04_verify_mode(layer) : NULL;
    const bool small05 = hr05_mode && p36_vk.bc250 && p36_vk.subgroup_size_control &&
        !p36_gpu_quality && M >= 2u && M <= 4u && top_k == 8u && l->K == 2048u && l->I == 512u;
    const bool verify_gate = verify_mode && (!strcmp(verify_mode, "g") ||
        !strcmp(verify_mode, "g4") || !strcmp(verify_mode, "g8"));
    const unsigned teams = !verify_mode ? 0u :
        (!strcmp(verify_mode, "4") || !strcmp(verify_mode, "g4")) ? 4u :
        (!strcmp(verify_mode, "8") || !strcmp(verify_mode, "g8")) ? 8u : 0u;
    const bool mf_ext = M >= 2u && p36_vk_bcq_sk_on(M, 'm');
    const bool use_grp = (M >= 16u && top_k <= 16u) && !mf_ext;
    if (ok && use_grp) {
        const bool fit05 = M == 512u && top_k == 8u && l->K == 2048u && l->I == 512u &&
            p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality;
        const bool wave8 = fit05 && (hr05_pf || hr05_down) &&
            p36_vk_kernel_init(&p36_vk_bcq.hr05_pfgu) && p36_vk_kernel_init(&p36_vk_bcq.hr05_pfdn);
        const uint32_t n_pairs = M * top_k;
        uint32_t max_tiles = ((n_pairs + 63u) >> 6u) + 256u;
        if (max_tiles > n_pairs) max_tiles = n_pairs;
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)max_tiles * 16u,
            loan ? 0u : (uint64_t)n_pairs * l->K * sizeof(float));
        const p36_gpu_tensor *fit_tmp=loan ? loan : p36_vk_bcq.dtmp_buf;
        if(!fit_tmp || !p36_gpu_tensor_range_ok(fit_tmp,0,(uint64_t)n_pairs*l->K*sizeof(float)))ok=0;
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
                p36_vk_bcq.x16_buf, mid, p36_vk_bcq.cb_gu
            };
            const bool use_alt = p36_vk_bcq_pitch33_enabled("moe");
            if (wave8 && hr05_pf) {
                ok = p36_vk_run_unlocked("bcq_hr05_pfgu", &p36_vk_bcq.hr05_pfgu, gb,
                    &gpc, sizeof(gpc), l->I >> 6u, max_tiles, 1u);
            } else if (((M == 1024u && (hr04_bcq.mode == 3u || hr04_bcq.mode == 5u)) ||
                    (M == 512u && (hr04_dense == 5u || hr04_dense == 6u) &&
                     p36_vk.bc250 && p36_vk.subgroup_size_control && !p36_gpu_quality &&
                     p36_vk_kernel_init(&p36_vk_bcq.hr04_wave)))) {
                ok = p36_vk_run_unlocked("bcq_hr04_wave", &p36_vk_bcq.hr04_wave,
                    gb, &gpc, sizeof(gpc), (l->I + 63u) >> 6u, max_tiles, 1u);
            } else if (p36_pf2k_on('m')) {
                /* PF2K 'm': 128 gate + 128 up rows per workgroup, bit-identical (microbenchmark) */
                static p36_vk_kernel k128;
                if (!k128.path) k128 = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_g128.spv", 8, 16, 1u << 6);
                ok = p36_vk_run_unlocked("bcq_moe_gu_g128", &k128, gb, &gpc, sizeof(gpc),
                                         (l->I + 127u) >> 7u, max_tiles, 1u);
            } else
            ok = p36_vk_run_unlocked(use_alt ? "bcq_moe_gu_grp_pitch33" : "bcq_moe_gu_grp",
                use_alt ? &p36_vk_bcq.moe_gu_grp_pitch33 : &p36_vk_bcq.moe_gu_grp, gb, &gpc, sizeof(gpc),
                                     (l->I + 63u) >> 6u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, do_rot, signs_off; } wpc = {
                M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
            };
            const p36_gpu_tensor *wb[3] = { mid, sgn, mid16 };
            uint32_t n_blk = M * top_k * (l->I >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                topk_wts, mid16, fit_tmp, p36_vk_bcq.cb_dn
            };
            const bool use_alt = p36_vk_bcq_pitch33_enabled("moe");
            if (wave8 && hr05_down) {
                ok = p36_vk_run_unlocked("bcq_hr05_pfdn", &p36_vk_bcq.hr05_pfdn, db,
                    &dpc, sizeof(dpc), l->K >> 7u, max_tiles, 1u);
            } else
            ok = p36_vk_run_unlocked(use_alt ? "bcq_moe_dn_grp_pitch33" : "bcq_moe_dn_grp",
                use_alt ? &p36_vk_bcq.moe_dn_grp_pitch33 : &p36_vk_bcq.moe_dn_grp, db, &dpc, sizeof(dpc),
                                     (l->K + 127u) >> 7u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            const p36_gpu_tensor *rb[2] = { fit_tmp, out };
            ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                     (l->K + 255u) >> 8u, M, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        if (ok && fit05 && hr05_routes) hr05_report(topk_ids, layer, wave8);
        return ok;
    }
    if (ok) {
        struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
        const p36_gpu_tensor *gb[6] = {
            l->blob, l->et, topk_ids, p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, p36_vk_bcq.cb_gu
        };
        if (small05 && (hr05_mode & 1u) && p36_vk_kernel_init(&p36_vk_bcq.hr05_gu)) {
            ok = p36_vk_run_unlocked("bcq_hr05_gu", &p36_vk_bcq.hr05_gu, gb, &gpc,
                                     sizeof(gpc), M * 8u, 64u, 1u);
            if (ok) ++hr05_counts[0];
        } else if (verify_gate)
            ok = p36_vk_run_unlocked("bcq_hr04_vgu", &p36_vk_bcq.hr04_vgu, gb, &gpc,
                                     sizeof(gpc), M * 8u, 64u, 1u);
        else if (p36_vk_bcq_rowfast(M) || mf_ext)
            ok = p36_vk_run_unlocked("bcq_moe_gu", &p36_vk_bcq.moe_gu_mf, gb, &gpc, sizeof(gpc),
                                     M * top_k, (l->I + 7u) >> 3u, 1u);
        else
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
            if (small05 && (hr05_mode & 2u) && p36_vk_kernel_init(&p36_vk_bcq.hr05_dn)) {
                ok = p36_vk_run_unlocked("bcq_hr05_dn", &p36_vk_bcq.hr05_dn, db, &dpc,
                                         sizeof(dpc), M, 64u, 1u);
                if (ok) ++hr05_counts[1];
            } else if (teams)
                ok = p36_vk_run_unlocked(teams == 4u ? "bcq_hr04_vd4" : "bcq_hr04_vd8",
                    teams == 4u ? &p36_vk_bcq.hr04_vd4 : &p36_vk_bcq.hr04_vd8,
                    db, &dpc, sizeof(dpc), M, 64u * teams, 1u);
            else if (p36_vk_bcq_rowfast(M) || mf_ext)
                ok = p36_vk_run_unlocked("bcq_moe_dn_tail", &p36_vk_bcq.moe_dn_tail_mf, db, &dpc, sizeof(dpc),
                                         M, (l->K + 31u) >> 5u, 1u);
            else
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

static int32_t p36_fh_router_id = -1;
static int p36_fh_router_on;

int p36_gpu_bcq_register_fh_router(const void *f16, uint32_t C, uint32_t K) {
    if (!f16 || !p36_vk_bcq.fh_ready || C != p36_vk_bcq.fh_C || !K) return 0;
    /* Own device buffer, not the BCQ weight arena: the 128K loan profile plans that arena to the byte. */
    const uint64_t bytes = (uint64_t)C * K * sizeof(uint16_t);
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.n_dense >= P36_VK_BCQ_MAX_DENSE) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_gpu_tensor *buf = p36_vk_tensor_alloc_kind_unlocked(bytes, true, false);
    if (!buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(buf, 0, f16, bytes);
    int32_t id = (int32_t)p36_vk_bcq.n_dense++;
    p36_vk_bcq.dense[id] = (p36_vk_bcq_dense_entry){ .buf = buf, .codec_id = 16u, .N = C, .K = K, .lpr = 1u };
    pthread_mutex_unlock(&p36_vk_mu);
    p36_fh_router_id = id;
    return 1;
}

int p36_gpu_bcq_fh_router_ready(void) { return p36_fh_router_id >= 0; }
void p36_gpu_bcq_fh_use_router(int on) { p36_fh_router_on = on && p36_fh_router_id >= 0; }
int p36_gpu_bcq_fh_router_active(void) { return p36_fh_router_on; }
static int32_t p36_fh_score_id(void) { return p36_fh_router_on ? p36_fh_router_id : p36_vk_bcq.fh_cent_id; }

int p36_gpu_bcq_has_flashhead(void) {
    return p36_vk_bcq.fh_ready ? 1 : 0;
}

int p36_gpu_bcq_flashhead_top2(const p36_gpu_tensor *h, uint32_t top_p,
                               int32_t *out_top1, int32_t *out_top2, float *out_margin) {
    if (!h || !out_top1 || !p36_vk_bcq.fh_ready) return 0;
    if (top_p == 0u) top_p = 24u;
    if (top_p > 64u) top_p = 64u;
    if (top_p > p36_vk_bcq.fh_C) top_p = p36_vk_bcq.fh_C;
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_fh_score_id(), 1u)) return 0;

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
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_fh_score_id(), 1u)) return 0;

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
        /* Shared-memory bitonic top-32 (same output) when the candidates fit;
         * P36_FH_TOPK_SORT=0 keeps the register-list kernel. */
        static int sort_on = -1;
        if (sort_on < 0) {
            const char *e = getenv("P36_FH_TOPK_SORT");
            sort_on = !(e && e[0] == '0');
        }
        ok = 0;
        if (sort_on && 2u * rpc.n_parts <= 4096u) {
            ok = p36_vk_run_unlocked("bcq_fh_topk_sort", &p36_vk_bcq.fh_topk_sort, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
            if (!ok) sort_on = 0;   /* e.g. .spv missing from an older shader dir */
        }
        if (!ok)
            ok = p36_vk_run_unlocked("bcq_fh_topk", &p36_vk_bcq.fh_topk, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;

    struct {
        int32_t ids[P36_GPU_FH_TOPK];
        float   vals[P36_GPU_FH_TOPK];
    } raw;
    if (!p36_gpu_tensor_read(p36_vk_bcq.fh_out_topk, 0, &raw, sizeof(raw))) return 0;
    {
        /* P36_FH_TOPK_CHECK=1: rerun the reference kernel on the same parts
         * and compare bit for bit (diagnostic, costs a second drain). */
        static int check = -1;
        static uint64_t n_checked = 0, n_bad = 0;
        if (check < 0) check = getenv("P36_FH_TOPK_CHECK") != NULL;
        if (check) {
            struct { int32_t ids[P36_GPU_FH_TOPK]; float vals[P36_GPU_FH_TOPK]; } ref;
            struct { uint32_t n_parts; } rpc = { gx * top_p };
            const p36_gpu_tensor *rb[2] = { p36_vk_bcq.fh_part, p36_vk_bcq.fh_out_topk };
            pthread_mutex_lock(&p36_vk_mu);
            int rok = p36_vk_run_unlocked("bcq_fh_topk", &p36_vk_bcq.fh_topk, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            if (rok && p36_gpu_tensor_read(p36_vk_bcq.fh_out_topk, 0, &ref, sizeof(ref))) {
                n_checked++;
                if (memcmp(&ref, &raw, sizeof(ref)) != 0) {
                    n_bad++;
                    fprintf(stderr, "p36: fh_topk check MISMATCH #%llu (of %llu): ref %d/%g new %d/%g\n",
                            (unsigned long long)n_bad, (unsigned long long)n_checked,
                            ref.ids[0], (double)ref.vals[0], raw.ids[0], (double)raw.vals[0]);
                } else if ((n_checked & 255u) == 0u) {
                    fprintf(stderr, "p36: fh_topk check ok %llu bad %llu\n",
                            (unsigned long long)n_checked, (unsigned long long)n_bad);
                }
            }
        }
    }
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

int p36_gpu_bcq_moe_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                           const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                           const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                           uint32_t layer, uint32_t top_k, uint32_t M) {
 return p36_gpu_bcq_moe_tensor_fit(out,x,topk_ids,topk_wts,shared_out,shared_scalar,layer,top_k,M,NULL);
}
