#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../p36.h"
#include "../p36_gpu.h"
#include "../p36_cli_args.h"

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static void fill_rand_bytes(uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(xorshift32() & 0xFFu);
}

static void fill_rand_f32(float *p, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) {
        float v = ((float)(xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        p[i] = v;
    }
}

/* Fill Q4_K blocks (144 B each: fp16 d, fp16 dmin, 12B scales, 128B qs) with valid non-NaN fp16 scales */
static void fill_rand_q4k(uint8_t *p, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = p + b * 144u;
        fill_rand_bytes(blk + 4, 140u);
        uint16_t d = (uint16_t)(0x3800u | (xorshift32() & 0x03FFu));     /* ~0.5..1.0 */
        uint16_t dm = (uint16_t)(0x3400u | (xorshift32() & 0x03FFu));    /* ~0.25..0.5 */
        memcpy(blk + 0, &d, 2);
        memcpy(blk + 2, &dm, 2);
    }
}

/* Fill IQ4_NL blocks (18 B each: fp16 d, 16B qs) */
static void fill_rand_iq4nl(uint8_t *p, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = p + b * 18u;
        fill_rand_bytes(blk + 2, 16u);
        uint16_t d = (uint16_t)(0x3800u | (xorshift32() & 0x03FFu));
        memcpy(blk, &d, 2);
    }
}

/* Fill Q8_0 blocks (34 B each: fp16 d, 32B qs) */
static void fill_rand_q8_0(uint8_t *p, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = p + b * 34u;
        fill_rand_bytes(blk + 2, 32u);
        uint16_t d = (uint16_t)(0x3800u | (xorshift32() & 0x03FFu));
        memcpy(blk, &d, 2);
    }
}

/* Fill Q8_K blocks (296 B = 74 uint32_t each: float d, 256B qs, 16x int16 bsums) */
static void fill_rand_q8k(uint8_t *p, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        uint8_t *blk = p + b * 296u;
        fill_rand_bytes(blk + 4, 292u);
        float d = ((float)(xorshift32() & 0xFFu) + 1.0f) * 0.01f;
        memcpy(blk, &d, 4);
    }
}

static int check_ulp1(const char *name, uint32_t n_tok, const float *got, const float *ref, uint32_t dim, uint32_t stride) {
    uint32_t max_ulp = 0;
    float max_abs = 0.0f;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < dim; i++) {
            float fg = got[(size_t)t * stride + i];
            float fr = ref[(size_t)t * stride + i];
            uint32_t a, b;
            memcpy(&a, &fg, 4);
            memcpy(&b, &fr, 4);
            uint32_t ulp = (a > b) ? (a - b) : (b - a);
            if (ulp > max_ulp) max_ulp = ulp;
            float ad = fabsf(fg - fr);
            if (ad > max_abs) max_abs = ad;
            if (!isfinite(fg) || !isfinite(fr) || ad > 1e-5f) {
                fprintf(stderr, "FAIL %s (n_tok=%u) at t=%u i=%u: got=%g (0x%08x) ref=%g (0x%08x) ulp=%u\n",
                        name, n_tok, t, i, fg, a, fr, b, ulp);
                return 0;
            }
        }
    }
    printf("PASS %s (n_tok=%u): %u x %u floats (max_ulp=%u, max_abs=%.3e)\n", name, n_tok, n_tok, dim, max_ulp, max_abs);
    return 1;
}

static int check_bitwise(const char *name, uint32_t n_tok, const float *got, const float *ref, uint32_t dim, uint32_t stride) {
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < dim; i++) {
            float fg = got[(size_t)t * stride + i];
            float fr = ref[(size_t)t * stride + i];
            uint32_t a, b;
            memcpy(&a, &fg, 4);
            memcpy(&b, &fr, 4);
            if (!isfinite(fg) || !isfinite(fr) || a != b) {
                fprintf(stderr, "FAIL %s (n_tok=%u) at t=%u i=%u: got=%g (0x%08x) ref=%g (0x%08x)\n",
                        name, n_tok, t, i, fg, a, fr, b);
                return 0;
            }
        }
    }
    printf("PASS %s (n_tok=%u): %u x %u floats bitwise equal\n", name, n_tok, n_tok, dim);
    return 1;
}

static int test_k1_moe(void) {
    const uint32_t in_dim = 512, mid_dim = 256, out_dim = 256, n_expert = 8, n_used = 4;
    const uint64_t gu_row_bytes = (in_dim / 256u) * 144u;
    const uint64_t gu_bytes = (uint64_t)n_expert * 2u * mid_dim * gu_row_bytes;
    const uint64_t dn_row_bytes = (mid_dim / 32u) * 18u;
    const uint64_t dn_bytes = (uint64_t)n_expert * out_dim * dn_row_bytes;
    const uint64_t cw_bytes = (uint64_t)out_dim * 4u * sizeof(float);
    const uint64_t model_bytes = ((gu_bytes + dn_bytes + cw_bytes) + 4095u) & ~4095ull;

    uint8_t *model = calloc(1, model_bytes);
    fill_rand_q4k(model, gu_bytes / 144u);
    fill_rand_iq4nl(model + gu_bytes, dn_bytes / 18u);
    fill_rand_f32((float *)(model + gu_bytes + dn_bytes), out_dim * 4u, 0.25f);

    for (uint32_t n_tok = 2; n_tok <= 4; n_tok++) {
        float *x_h = malloc((size_t)n_tok * in_dim * sizeof(float));
        float *res_h = malloc((size_t)n_tok * out_dim * sizeof(float));
        uint32_t *sel_h = malloc((size_t)n_tok * n_used * sizeof(uint32_t));
        float *w_h = malloc((size_t)n_tok * n_used * sizeof(float));
        float *cs_init = malloc((size_t)n_tok * 3u * out_dim * sizeof(float));
        float *out_ref = calloc((size_t)n_tok * out_dim, sizeof(float));
        float *out_got = calloc((size_t)n_tok * out_dim, sizeof(float));

        fill_rand_f32(x_h, (size_t)n_tok * in_dim, 0.5f);
        fill_rand_f32(res_h, (size_t)n_tok * out_dim, 0.5f);
        fill_rand_f32(w_h, (size_t)n_tok * n_used, 0.5f);
        fill_rand_f32(cs_init, (size_t)n_tok * 3u * out_dim, 0.5f);
        for (uint32_t i = 0; i < n_tok * n_used; i++) sel_h[i] = xorshift32() % n_expert;

        p36_gpu_tensor *mid_s = p36_gpu_tensor_alloc((uint64_t)n_tok * n_used * mid_dim * sizeof(float));
        p36_gpu_tensor *dn_s  = p36_gpu_tensor_alloc((uint64_t)n_tok * n_used * out_dim * sizeof(float));
        p36_gpu_tensor *x_b   = p36_gpu_tensor_alloc((uint64_t)n_tok * in_dim * sizeof(float));
        p36_gpu_tensor *res_b = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
        p36_gpu_tensor *sel_b = p36_gpu_tensor_alloc((uint64_t)n_tok * n_used * sizeof(uint32_t));
        p36_gpu_tensor *w_b   = p36_gpu_tensor_alloc((uint64_t)n_tok * n_used * sizeof(float));
        p36_gpu_tensor *out_b = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
        p36_gpu_tensor *cs_ref[4], *cs_got[4];
        for (uint32_t t = 0; t < n_tok; t++) {
            cs_ref[t] = p36_gpu_tensor_alloc((uint64_t)3u * out_dim * sizeof(float));
            cs_got[t] = p36_gpu_tensor_alloc((uint64_t)3u * out_dim * sizeof(float));
            p36_gpu_tensor_write(cs_ref[t], 0, cs_init + (size_t)t * 3u * out_dim, 3u * out_dim * sizeof(float));
            p36_gpu_tensor_write(cs_got[t], 0, cs_init + (size_t)t * 3u * out_dim, 3u * out_dim * sizeof(float));
        }

        /* Reference: n_tok separate n_tok=1 calls */
        p36_gpu_tensor *x_1   = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
        p36_gpu_tensor *res_1 = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
        p36_gpu_tensor *sel_1 = p36_gpu_tensor_alloc((uint64_t)n_used * sizeof(uint32_t));
        p36_gpu_tensor *w_1   = p36_gpu_tensor_alloc((uint64_t)n_used * sizeof(float));
        p36_gpu_tensor *out_1 = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_gpu_tensor_write(x_1, 0, x_h + (size_t)t * in_dim, in_dim * sizeof(float));
            p36_gpu_tensor_write(res_1, 0, res_h + (size_t)t * out_dim, out_dim * sizeof(float));
            p36_gpu_tensor_write(sel_1, 0, sel_h + (size_t)t * n_used, n_used * sizeof(uint32_t));
            p36_gpu_tensor_write(w_1, 0, w_h + (size_t)t * n_used, n_used * sizeof(float));
            if (!p36_gpu_inkling2_moe_ffn_tensor(
                    out_1, mid_s, dn_s, model, model_bytes,
                    0, 12u, gu_bytes, 0, false,
                    gu_bytes, 20u, dn_bytes, 0, false,
                    gu_bytes + dn_bytes, cs_ref[t], res_1, 0.5f,
                    x_1, sel_1, w_1, 1u, in_dim, mid_dim, out_dim, n_expert, n_used, 1.0f, 0.5f)) {
                fprintf(stderr, "K1 ref failed\n"); return 0;
            }
            p36_gpu_tensor_read(out_1, 0, out_ref + (size_t)t * out_dim, out_dim * sizeof(float));
        }

        /* Batch call */
        p36_gpu_tensor_write(x_b, 0, x_h, (size_t)n_tok * in_dim * sizeof(float));
        p36_gpu_tensor_write(res_b, 0, res_h, (size_t)n_tok * out_dim * sizeof(float));
        p36_gpu_tensor_write(sel_b, 0, sel_h, (size_t)n_tok * n_used * sizeof(uint32_t));
        p36_gpu_tensor_write(w_b, 0, w_h, (size_t)n_tok * n_used * sizeof(float));
        if (!p36_gpu_inkling2_moe_ffn_decode_batch_tensor(
                out_b, mid_s, dn_s, model, model_bytes,
                0, 12u, gu_bytes, 0, false,
                gu_bytes, 20u, dn_bytes, 0, false,
                gu_bytes + dn_bytes, cs_got, res_b, 0.5f,
                x_b, sel_b, w_b, n_tok, in_dim, mid_dim, out_dim, n_expert, n_used, 1.0f, 0.5f)) {
            fprintf(stderr, "K1 batch failed\n"); return 0;
        }
        p36_gpu_tensor_read(out_b, 0, out_got, (size_t)n_tok * out_dim * sizeof(float));
        if (!check_bitwise("K1_moe_ffn", n_tok, out_got, out_ref, out_dim, out_dim)) return 0;

        for (uint32_t t = 0; t < n_tok; t++) { p36_gpu_tensor_free(cs_ref[t]); p36_gpu_tensor_free(cs_got[t]); }
        p36_gpu_tensor_free(mid_s); p36_gpu_tensor_free(dn_s);
        p36_gpu_tensor_free(x_b); p36_gpu_tensor_free(res_b); p36_gpu_tensor_free(sel_b); p36_gpu_tensor_free(w_b); p36_gpu_tensor_free(out_b);
        p36_gpu_tensor_free(x_1); p36_gpu_tensor_free(res_1); p36_gpu_tensor_free(sel_1); p36_gpu_tensor_free(w_1); p36_gpu_tensor_free(out_1);
        free(x_h); free(res_h); free(sel_h); free(w_h); free(cs_init); free(out_ref); free(out_got);
    }
    free(model);
    return 1;
}

static int test_k2_dense(void) {
    /* K2a: wo_q4k_decode */
    const uint32_t in_dim = 512, out_dim = 256;
    const uint64_t w_bytes = (uint64_t)out_dim * (in_dim / 256u) * 144u;
    uint8_t *model = calloc(1, (w_bytes + 4095u) & ~4095ull);
    fill_rand_q4k(model, w_bytes / 144u);

    for (uint32_t n_tok = 2; n_tok <= 4; n_tok++) {
        float *x_h = malloc((size_t)n_tok * in_dim * sizeof(float));
        float *y_ref = calloc((size_t)n_tok * out_dim, sizeof(float));
        float *y_got = calloc((size_t)n_tok * out_dim, sizeof(float));
        fill_rand_f32(x_h, (size_t)n_tok * in_dim, 0.5f);

        p36_gpu_tensor *x_1 = p36_gpu_tensor_alloc(in_dim * sizeof(float));
        p36_gpu_tensor *y_1 = p36_gpu_tensor_alloc(out_dim * sizeof(float));
        p36_gpu_tensor *x_b = p36_gpu_tensor_alloc((uint64_t)n_tok * in_dim * sizeof(float));
        p36_gpu_tensor *y_b = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_gpu_tensor_write(x_1, 0, x_h + (size_t)t * in_dim, in_dim * sizeof(float));
            if (!p36_gpu_inkling2_wo_q4k_decode_tensor(y_1, model, w_bytes, 0, x_1, in_dim, out_dim)) return 0;
            p36_gpu_tensor_read(y_1, 0, y_ref + (size_t)t * out_dim, out_dim * sizeof(float));
        }
        p36_gpu_tensor_write(x_b, 0, x_h, (size_t)n_tok * in_dim * sizeof(float));
        if (!p36_gpu_inkling2_wo_q4k_decode_batch_tensor(y_b, model, w_bytes, 0, x_b, n_tok, in_dim, out_dim, in_dim, out_dim)) return 0;
        p36_gpu_tensor_read(y_b, 0, y_got, (size_t)n_tok * out_dim * sizeof(float));
        if (!check_bitwise("K2_wo_q4k", n_tok, y_got, y_ref, out_dim, out_dim)) return 0;
        p36_gpu_tensor_free(x_1); p36_gpu_tensor_free(y_1); p36_gpu_tensor_free(x_b); p36_gpu_tensor_free(y_b);
        free(x_h); free(y_ref); free(y_got);
    }
    free(model);

    /* K2b: qkv_rel_q4k_decode */
    const uint32_t qkv_in = 512, oq = 64, ok = 32, ov = 32, or_ = 32;
    const uint64_t rb = (qkv_in / 256u) * 144u;
    const uint64_t qb = oq * rb, kb = ok * rb, vb = ov * rb, rrb = or_ * rb;
    const uint64_t tot_qkv = ((qb + kb + vb + rrb) + 4095u) & ~4095ull;
    uint8_t *m_qkv = calloc(1, tot_qkv);
    fill_rand_q4k(m_qkv, (qb + kb + vb + rrb) / 144u);
    const uint32_t q8_words = (qkv_in / 256u) * 74u;
    for (uint32_t n_tok = 2; n_tok <= 4; n_tok++) {
        uint8_t *q8_0h = malloc((size_t)n_tok * q8_words * 4u);
        uint8_t *q8_1h = malloc((size_t)n_tok * q8_words * 4u);
        uint8_t *q8_2h = malloc((size_t)n_tok * q8_words * 4u);
        fill_rand_q8k(q8_0h, n_tok * (qkv_in / 256u));
        fill_rand_q8k(q8_1h, n_tok * (qkv_in / 256u));
        fill_rand_q8k(q8_2h, n_tok * (qkv_in / 256u));
        float *yq_ref = calloc(n_tok * oq, 4), *yq_got = calloc(n_tok * oq, 4);
        float *yk_ref = calloc(n_tok * ok, 4), *yk_got = calloc(n_tok * ok, 4);
        float *yv_ref = calloc(n_tok * ov, 4), *yv_got = calloc(n_tok * ov, 4);
        float *yr_ref = calloc(n_tok * or_, 4), *yr_got = calloc(n_tok * or_, 4);
        p36_gpu_tensor *q80_1 = p36_gpu_tensor_alloc(q8_words * 4u), *q81_1 = p36_gpu_tensor_alloc(q8_words * 4u), *q82_1 = p36_gpu_tensor_alloc(q8_words * 4u);
        p36_gpu_tensor *yq1 = p36_gpu_tensor_alloc(oq * 4u), *yk1 = p36_gpu_tensor_alloc(ok * 4u), *yv1 = p36_gpu_tensor_alloc(ov * 4u), *yr1 = p36_gpu_tensor_alloc(or_ * 4u);
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_gpu_tensor_write(q80_1, 0, q8_0h + (size_t)t * q8_words * 4u, q8_words * 4u);
            p36_gpu_tensor_write(q81_1, 0, q8_1h + (size_t)t * q8_words * 4u, q8_words * 4u);
            p36_gpu_tensor_write(q82_1, 0, q8_2h + (size_t)t * q8_words * 4u, q8_words * 4u);
            if (!p36_gpu_inkling2_qkv_rel_q4k_decode_tensor(yq1, yk1, yv1, yr1, m_qkv, tot_qkv, 0, qb, qb + kb, qb + kb + vb, q80_1, q81_1, q82_1, qkv_in, oq, ok, ov, or_)) return 0;
            p36_gpu_tensor_read(yq1, 0, yq_ref + t * oq, oq * 4u);
            p36_gpu_tensor_read(yk1, 0, yk_ref + t * ok, ok * 4u);
            p36_gpu_tensor_read(yv1, 0, yv_ref + t * ov, ov * 4u);
            p36_gpu_tensor_read(yr1, 0, yr_ref + t * or_, or_ * 4u);
        }
        p36_gpu_tensor *q80_b = p36_gpu_tensor_alloc((uint64_t)n_tok * q8_words * 4u);
        p36_gpu_tensor *q81_b = p36_gpu_tensor_alloc((uint64_t)n_tok * q8_words * 4u);
        p36_gpu_tensor *q82_b = p36_gpu_tensor_alloc((uint64_t)n_tok * q8_words * 4u);
        p36_gpu_tensor *yqb = p36_gpu_tensor_alloc(n_tok * oq * 4u), *ykb = p36_gpu_tensor_alloc(n_tok * ok * 4u);
        p36_gpu_tensor *yvb = p36_gpu_tensor_alloc(n_tok * ov * 4u), *yrb = p36_gpu_tensor_alloc(n_tok * or_ * 4u);
        p36_gpu_tensor_write(q80_b, 0, q8_0h, (uint64_t)n_tok * q8_words * 4u);
        p36_gpu_tensor_write(q81_b, 0, q8_1h, (uint64_t)n_tok * q8_words * 4u);
        p36_gpu_tensor_write(q82_b, 0, q8_2h, (uint64_t)n_tok * q8_words * 4u);
        if (!p36_gpu_inkling2_qkv_rel_q4k_decode_batch_tensor(yqb, ykb, yvb, yrb, m_qkv, tot_qkv, 0, qb, qb + kb, qb + kb + vb, q80_b, q81_b, q82_b, n_tok, qkv_in, oq, ok, ov, or_, q8_words, oq, ok, ov, or_)) return 0;
        p36_gpu_tensor_read(yqb, 0, yq_got, n_tok * oq * 4u);
        p36_gpu_tensor_read(ykb, 0, yk_got, n_tok * ok * 4u);
        p36_gpu_tensor_read(yvb, 0, yv_got, n_tok * ov * 4u);
        p36_gpu_tensor_read(yrb, 0, yr_got, n_tok * or_ * 4u);
        if (!check_bitwise("K2_qkv_yq", n_tok, yq_got, yq_ref, oq, oq) ||
            !check_bitwise("K2_qkv_yk", n_tok, yk_got, yk_ref, ok, ok) ||
            !check_bitwise("K2_qkv_yv", n_tok, yv_got, yv_ref, ov, ov) ||
            !check_bitwise("K2_qkv_yr", n_tok, yr_got, yr_ref, or_, or_)) return 0;
        p36_gpu_tensor_free(q80_1); p36_gpu_tensor_free(q81_1); p36_gpu_tensor_free(q82_1);
        p36_gpu_tensor_free(yq1); p36_gpu_tensor_free(yk1); p36_gpu_tensor_free(yv1); p36_gpu_tensor_free(yr1);
        p36_gpu_tensor_free(q80_b); p36_gpu_tensor_free(q81_b); p36_gpu_tensor_free(q82_b);
        p36_gpu_tensor_free(yqb); p36_gpu_tensor_free(ykb); p36_gpu_tensor_free(yvb); p36_gpu_tensor_free(yrb);
        free(q8_0h); free(q8_1h); free(q8_2h);
        free(yq_ref); free(yq_got); free(yk_ref); free(yk_got); free(yv_ref); free(yv_got); free(yr_ref); free(yr_got);
    }
    free(m_qkv);

    /* K2c: matmul_q8_0_f32b_pair */
    const uint32_t p_in = 256, p_oa = 128, p_ob = 96;
    const uint64_t pb = (p_in / 32u) * 34u;
    const uint64_t wa_bytes = p_oa * pb, wb_bytes = p_ob * pb;
    const uint64_t tot_p = ((wa_bytes + wb_bytes) + 4095u) & ~4095ull;
    uint8_t *m_p = calloc(1, tot_p);
    fill_rand_q8_0(m_p, (wa_bytes + wb_bytes) / 34u);
    for (uint32_t n_tok = 2; n_tok <= 4; n_tok++) {
        float *xh = malloc(n_tok * p_in * 4u);
        float *yar = calloc(n_tok * p_oa, 4), *yag = calloc(n_tok * p_oa, 4);
        float *ybr = calloc(n_tok * p_ob, 4), *ybg = calloc(n_tok * p_ob, 4);
        fill_rand_f32(xh, n_tok * p_in, 0.5f);
        p36_gpu_tensor *x1 = p36_gpu_tensor_alloc(p_in * 4u), *ya1 = p36_gpu_tensor_alloc(p_oa * 4u), *yb1 = p36_gpu_tensor_alloc(p_ob * 4u);
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_gpu_tensor_write(x1, 0, xh + t * p_in, p_in * 4u);
            if (!p36_gpu_matmul_q8_0_pair_scaled_tensor(ya1, yb1, m_p, tot_p, 0, wa_bytes, p_in, p_oa, p_ob, x1, 0.5f, 0.25f)) return 0;
            p36_gpu_tensor_read(ya1, 0, yar + t * p_oa, p_oa * 4u);
            p36_gpu_tensor_read(yb1, 0, ybr + t * p_ob, p_ob * 4u);
        }
        p36_gpu_tensor *xb = p36_gpu_tensor_alloc(n_tok * p_in * 4u), *yab = p36_gpu_tensor_alloc(n_tok * p_oa * 4u), *ybb = p36_gpu_tensor_alloc(n_tok * p_ob * 4u);
        p36_gpu_tensor_write(xb, 0, xh, n_tok * p_in * 4u);
        if (!p36_gpu_matmul_q8_0_f32b_pair_batch(yab, ybb, m_p, tot_p, 0, wa_bytes, xb, n_tok, p_in, p_oa, p_ob, 0.5f, 0.25f, p_in, p_oa, p_ob)) return 0;
        p36_gpu_tensor_read(yab, 0, yag, n_tok * p_oa * 4u);
        p36_gpu_tensor_read(ybb, 0, ybg, n_tok * p_ob * 4u);
        if (!check_bitwise("K2_q8_pair_a", n_tok, yag, yar, p_oa, p_oa) ||
            !check_bitwise("K2_q8_pair_b", n_tok, ybg, ybr, p_ob, p_ob)) return 0;
        p36_gpu_tensor_free(x1); p36_gpu_tensor_free(ya1); p36_gpu_tensor_free(yb1);
        p36_gpu_tensor_free(xb); p36_gpu_tensor_free(yab); p36_gpu_tensor_free(ybb);
        free(xh); free(yar); free(yag); free(ybr); free(ybg);
    }
    free(m_p);
    return 1;
}

static int test_k3_ctrl(void) {
    const uint32_t n_embd = 2304, rank = 64;
    const uint64_t pd_bytes = (uint64_t)2u * n_embd * rank * sizeof(float);
    const uint64_t fg_bytes = (uint64_t)n_embd * rank * sizeof(float);
    const uint64_t tot = ((3u * pd_bytes + 6u * fg_bytes) + 4095u) & ~4095ull;
    uint8_t *m = calloc(1, tot);
    fill_rand_f32((float *)m, (3u * pd_bytes + 6u * fg_bytes) / 4u, 0.25f);

    for (uint32_t n_tok = 2; n_tok <= 4; n_tok++) {
        /* 3-way prep_down + 3-way gate */
        const uint32_t ways = 3u;
        float *cur_h = malloc((size_t)n_tok * ways * n_embd * 4u);
        float *msg_h = malloc((size_t)n_tok * ways * n_embd * 4u);
        float *h_ref = calloc(n_tok * ways * rank, 4), *h_got = calloc(n_tok * ways * rank, 4);
        float *o_ref = calloc(n_tok * ways * n_embd, 4), *o_got = calloc(n_tok * ways * n_embd, 4);
        fill_rand_f32(cur_h, n_tok * ways * n_embd, 0.5f);
        fill_rand_f32(msg_h, n_tok * ways * n_embd, 0.5f);

        p36_gpu_tensor *c1 = p36_gpu_tensor_alloc(ways * n_embd * 4u), *m1 = p36_gpu_tensor_alloc(ways * n_embd * 4u);
        p36_gpu_tensor *h1 = p36_gpu_tensor_alloc(ways * rank * 4u), *o1 = p36_gpu_tensor_alloc(ways * n_embd * 4u);
        uint64_t pd0 = 0, pd1 = pd_bytes, pd2 = 2u * pd_bytes;
        p36_gpu_inkling2_f16_weight_warm(m, tot, pd0, pd_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, pd1, pd_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, pd2, pd_bytes); p36_gpu_synchronize();
        uint64_t f0 = 3u * pd_bytes, g0 = f0 + fg_bytes, f1 = g0 + fg_bytes, g1 = f1 + fg_bytes, f2 = g1 + fg_bytes, g2 = f2 + fg_bytes;
        p36_gpu_inkling2_f16_weight_warm(m, tot, f0, fg_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, g0, fg_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, f1, fg_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, g1, fg_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, f2, fg_bytes); p36_gpu_inkling2_f16_weight_warm(m, tot, g2, fg_bytes); p36_gpu_synchronize();
        for (uint32_t t = 0; t < n_tok; t++) {
            p36_gpu_tensor_write(c1, 0, cur_h + (size_t)t * ways * n_embd, ways * n_embd * 4u);
            p36_gpu_tensor_write(m1, 0, msg_h + (size_t)t * ways * n_embd, ways * n_embd * 4u);
            if (!p36_gpu_inkling2_control_prep_down3_tensor(h1, m, tot, pd0, pd1, pd2, c1, m1, n_embd, rank, n_embd, n_embd, rank)) return 0;
            if (!p36_gpu_inkling2_control_gate3_tensor(o1, m, tot, f0, g0, f1, g1, f2, g2, h1, c1, m1, n_embd, rank, n_embd, n_embd, rank, n_embd)) return 0;
            p36_gpu_tensor_read(h1, 0, h_ref + t * ways * rank, ways * rank * 4u);
            p36_gpu_tensor_read(o1, 0, o_ref + t * ways * n_embd, ways * n_embd * 4u);
        }
        p36_gpu_tensor *cb = p36_gpu_tensor_alloc((uint64_t)n_tok * ways * n_embd * 4u);
        p36_gpu_tensor *mb = p36_gpu_tensor_alloc((uint64_t)n_tok * ways * n_embd * 4u);
        p36_gpu_tensor *hb = p36_gpu_tensor_alloc((uint64_t)n_tok * ways * rank * 4u);
        p36_gpu_tensor *ob = p36_gpu_tensor_alloc((uint64_t)n_tok * ways * n_embd * 4u);
        p36_gpu_tensor_write(cb, 0, cur_h, (uint64_t)n_tok * ways * n_embd * 4u);
        p36_gpu_tensor_write(mb, 0, msg_h, (uint64_t)n_tok * ways * n_embd * 4u);
        if (!p36_gpu_inkling2_control_prep_down3_batch_tensor(hb, m, tot, pd0, pd1, pd2, cb, mb, n_tok, n_embd, rank, n_embd, n_embd, rank, ways * n_embd, ways * n_embd, ways * rank)) return 0;
        if (!p36_gpu_inkling2_control_gate3_decode_batch_tensor(ob, m, tot, f0, g0, f1, g1, f2, g2, hb, cb, mb, n_tok, n_embd, rank, n_embd, n_embd, rank, n_embd, ways * n_embd, ways * n_embd, ways * rank, ways * n_embd)) return 0;
        p36_gpu_tensor_read(hb, 0, h_got, n_tok * ways * rank * 4u);
        p36_gpu_tensor_read(ob, 0, o_got, n_tok * ways * n_embd * 4u);
        int ok_pd = check_bitwise("K3_ctrl_pd3", n_tok, h_got, h_ref, ways * rank, ways * rank); if (!ok_pd) { for (int k=0;k<192;k++) if (memcmp(&h_got[k], &h_ref[k], 4)) printf("  diff k=%d got=%g ref=%g\n", k, h_got[k], h_ref[k]); } if (!ok_pd ||
            !check_ulp1("K3_ctrl_gate3", n_tok, o_got, o_ref, ways * n_embd, ways * n_embd)) return 0;
        p36_gpu_tensor_free(c1); p36_gpu_tensor_free(m1); p36_gpu_tensor_free(h1); p36_gpu_tensor_free(o1);
        p36_gpu_tensor_free(cb); p36_gpu_tensor_free(mb); p36_gpu_tensor_free(hb); p36_gpu_tensor_free(ob);
        free(cur_h); free(msg_h); free(h_ref); free(h_got); free(o_ref); free(o_got);
    }
    free(m);
    return 1;
}


static int test_k3d_clip_qr_batch(void) {
    const uint32_t n_heads = 24u;
    const uint32_t q_dim = n_heads * 128u;
    const uint32_t r_dim = n_heads * 16u;
    const uint64_t qs_bytes = (uint64_t)q_dim * 4u;
    const uint64_t rs_bytes = (uint64_t)r_dim * 4u;
    const uint64_t tot = qs_bytes + rs_bytes;
    uint8_t *m = malloc(tot);
    fill_rand_f32((float *)m, q_dim + r_dim, 0.5f);
    for (uint32_t i = 0; i < q_dim + r_dim; i++) ((float *)m)[i] = fabsf(((float *)m)[i]) + 0.1f;

    const uint32_t pos_arr[4] = { 17u, 129u, 513u, 2049u };
    for (uint32_t use_tau = 0u; use_tau <= 1u; use_tau++) {
        for (uint32_t n_tok = 2u; n_tok <= 4u; n_tok++) {
            float *q_h = malloc((size_t)n_tok * q_dim * 4u);
            float *r_h = malloc((size_t)n_tok * r_dim * 4u);
            float *q_ref = calloc(n_tok * q_dim, 4u), *q_got = calloc(n_tok * q_dim, 4u);
            float *r_ref = calloc(n_tok * r_dim, 4u), *r_got = calloc(n_tok * r_dim, 4u);
            fill_rand_f32(q_h, n_tok * q_dim, 1.5f);
            fill_rand_f32(r_h, n_tok * r_dim, 1.5f);

            p36_gpu_tensor *q1 = p36_gpu_tensor_alloc(q_dim * 4u);
            p36_gpu_tensor *r1 = p36_gpu_tensor_alloc(r_dim * 4u);
            for (uint32_t t = 0; t < n_tok; t++) {
                p36_gpu_tensor_write(q1, 0, q_h + (size_t)t * q_dim, q_dim * 4u);
                p36_gpu_tensor_write(r1, 0, r_h + (size_t)t * r_dim, r_dim * 4u);
                if (!p36_gpu_inkling2_clip_qr_tensor(q1, r1, m, tot, 0, qs_bytes, qs_bytes, rs_bytes,
                                                     n_heads, 1u, pos_arr[t], use_tau, 8.0f, 8.0f, 1.0f, 0.2f)) return 0;
                p36_gpu_tensor_read(q1, 0, q_ref + (size_t)t * q_dim, q_dim * 4u);
                p36_gpu_tensor_read(r1, 0, r_ref + (size_t)t * r_dim, r_dim * 4u);
            }

            p36_gpu_tensor *qb = p36_gpu_tensor_alloc((uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor *rb = p36_gpu_tensor_alloc((uint64_t)n_tok * r_dim * 4u);
            p36_gpu_tensor_write(qb, 0, q_h, (uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor_write(rb, 0, r_h, (uint64_t)n_tok * r_dim * 4u);
            if (!p36_gpu_inkling2_clip_qr_batch_tensor(qb, rb, m, tot, 0, qs_bytes, qs_bytes, rs_bytes,
                                                       n_heads, n_tok, pos_arr, use_tau, 8.0f, 8.0f, 1.0f, 0.2f)) return 0;
            p36_gpu_tensor_read(qb, 0, q_got, (uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor_read(rb, 0, r_got, (uint64_t)n_tok * r_dim * 4u);
            const char *tag_q = use_tau ? "K3d_clip_q_tau" : "K3d_clip_q";
            const char *tag_r = use_tau ? "K3d_clip_r_tau" : "K3d_clip_r";
            if (!check_bitwise(tag_q, n_tok, q_got, q_ref, q_dim, q_dim) ||
                !check_bitwise(tag_r, n_tok, r_got, r_ref, r_dim, r_dim)) return 0;

            p36_gpu_tensor_free(q1); p36_gpu_tensor_free(r1);
            p36_gpu_tensor_free(qb); p36_gpu_tensor_free(rb);
            free(q_h); free(r_h); free(q_ref); free(q_got); free(r_ref); free(r_got);
        }
    }
    free(m);
    return 1;
}

static int test_k3e_attn_batch(void) {
    const uint32_t n_head = 24u, n_head_kv = 8u, head_dim = 128u, rel_extent = 128u;
    const uint32_t q_dim = n_head * head_dim;
    const uint32_t r_dim = n_head * 16u;
    const char *f16_env = getenv("P36_INK_KV_F16");
    const char *q8_env = getenv("P36_INK_KV_Q8");
    const char *q4_env = getenv("P36_INK_KV_Q4");
    const int kv_f16 = (f16_env && f16_env[0] == '1');
    const int kv_q8 = !kv_f16 && ((q8_env && q8_env[0] == '1') || (q4_env && q4_env[0] == '0'));
    const uint32_t kv_words_per_head = kv_f16 ? 64u : (kv_q8 ? 34u : 20u);
    const uint64_t rb_bytes = (uint64_t)n_head * rel_extent * rel_extent * 4u;
    uint8_t *m = malloc(rb_bytes);
    fill_rand_f32((float *)m, (uint32_t)(rb_bytes / 4u), 0.1f);
    const float scale = 1.0f / sqrtf((float)head_dim);

    const uint32_t pos_arr[4] = { 32u, 300u, 700u, 1200u };
    const uint32_t kv_cap_arr[4] = { 512u, 512u, 1024u, 2048u };

    for (uint32_t is_swa = 0u; is_swa <= 1u; is_swa++) {
        for (uint32_t n_tok = 2u; n_tok <= 4u; n_tok++) {
            float *q_h = malloc((size_t)n_tok * q_dim * 4u);
            float *r_h = malloc((size_t)n_tok * r_dim * 4u);
            float *g_h = malloc((size_t)n_tok * q_dim * 4u);
            float *s_h = malloc((size_t)n_tok * n_head * 4u);
            float *o_ref = calloc(n_tok * q_dim, 4u), *o_got = calloc(n_tok * q_dim, 4u);
            fill_rand_f32(q_h, n_tok * q_dim, 0.5f);
            fill_rand_f32(r_h, n_tok * r_dim, 0.5f);
            fill_rand_f32(g_h, n_tok * q_dim, 0.5f);
            fill_rand_f32(s_h, n_tok * n_head, 0.25f);

            p36_gpu_tensor *sinks = p36_gpu_tensor_alloc((uint64_t)n_tok * n_head * 4u);
            p36_gpu_tensor *s1 = p36_gpu_tensor_alloc(n_head * 4u);
            p36_gpu_tensor_write(sinks, 0, s_h, (uint64_t)n_tok * n_head * 4u);
            p36_gpu_tensor *ck[4] = {NULL, NULL, NULL, NULL};
            p36_gpu_tensor *cv[4] = {NULL, NULL, NULL, NULL};
            for (uint32_t t = 0; t < n_tok; t++) {
                uint64_t kv_words = (uint64_t)kv_cap_arr[t] * n_head_kv * kv_words_per_head;
                uint32_t *buf_k = malloc(kv_words * 4u);
                uint32_t *buf_v = malloc(kv_words * 4u);
                for (uint64_t slot = 0; slot < kv_cap_arr[t]; slot++) {
                    for (uint32_t h = 0; h < n_head_kv; h++) {
                        uint64_t slot_idx = is_swa
                            ? (slot * n_head_kv + h)
                            : (((slot >> 5u) * n_head_kv + h) * 32u + (slot & 31u));
                        uint64_t base = slot_idx * kv_words_per_head;
                        if (kv_f16) {
                            for (uint32_t w = 0; w < 64u; w++) {
                                uint32_t v = (uint32_t)((slot * 131u + h * 17u + w * 7u + t * 29u) & 0x03ffu);
                                uint32_t lo = ((w & 1u) ? 0xb000u : 0x3000u) | v;
                                uint32_t hi = ((w & 2u) ? 0x3000u : 0xb000u) | ((v * 5u) & 0x03ffu);
                                buf_k[base + w] = lo | (hi << 16u);
                                buf_v[base + w] = hi | (lo << 16u);
                            }
                        } else if (kv_q8) {
                            for (uint32_t w = 0; w < 32u; w++) {
                                uint32_t v = (uint32_t)((slot * 131u + h * 17u + w * 7u + t * 29u) & 0xffu);
                                buf_k[base + w] = (v * 0x01010101u) ^ 0x13572468u;
                                buf_v[base + w] = (v * 0x01010101u) ^ 0x24681357u;
                            }
                            buf_k[base + 32u] = 0x28002800u;
                            buf_k[base + 33u] = 0x28002800u;
                            buf_v[base + 32u] = 0x28002800u;
                            buf_v[base + 33u] = 0x28002800u;
                        } else {
                            /* Affine Q4_1: 16 words of 4-bit nibbles + 4 packed (d, m) f16 pairs */
                            for (uint32_t w = 0; w < 16u; w++) {
                                uint32_t v = (uint32_t)((slot * 131u + h * 17u + w * 7u + t * 29u) & 0xffu);
                                buf_k[base + w] = (v * 0x01010101u) ^ 0x13572468u;
                                buf_v[base + w] = (v * 0x01010101u) ^ 0x24681357u;
                            }
                            for (uint32_t w = 16u; w < 20u; w++) {
                                buf_k[base + w] = 0xb0002800u;
                                buf_v[base + w] = 0xb0002800u;
                            }
                        }
                    }
                }
                ck[t] = p36_gpu_tensor_alloc(kv_words * 4u);
                cv[t] = p36_gpu_tensor_alloc(kv_words * 4u);
                p36_gpu_tensor_write(ck[t], 0, buf_k, kv_words * 4u);
                p36_gpu_tensor_write(cv[t], 0, buf_v, kv_words * 4u);
                free(buf_k); free(buf_v);
            }

            p36_gpu_tensor *q1 = p36_gpu_tensor_alloc(q_dim * 4u);
            p36_gpu_tensor *r1 = p36_gpu_tensor_alloc(r_dim * 4u);
            p36_gpu_tensor *g1 = p36_gpu_tensor_alloc(q_dim * 4u);
            p36_gpu_tensor *o1 = p36_gpu_tensor_alloc(q_dim * 4u);
            for (uint32_t t = 0; t < n_tok; t++) {
                p36_gpu_tensor_write(q1, 0, q_h + (size_t)t * q_dim, q_dim * 4u);
                p36_gpu_tensor_write(r1, 0, r_h + (size_t)t * r_dim, r_dim * 4u);
                p36_gpu_tensor_write(g1, 0, g_h + (size_t)t * q_dim, q_dim * 4u);
                p36_gpu_tensor_write(s1, 0, s_h + (size_t)t * n_head, n_head * 4u);
                if (!p36_gpu_inkling2_attn_tensor(o1, q1, r1, m, rb_bytes, 0, rb_bytes, s1, g1,
                                                  ck[t], cv[t], NULL, NULL,
                                                  n_head, n_head_kv, 1u, pos_arr[t], kv_cap_arr[t],
                                                  is_swa, rel_extent, scale)) return 0;
                p36_gpu_tensor_read(o1, 0, o_ref + (size_t)t * q_dim, q_dim * 4u);
            }

            p36_gpu_tensor *qb = p36_gpu_tensor_alloc((uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor *rb = p36_gpu_tensor_alloc((uint64_t)n_tok * r_dim * 4u);
            p36_gpu_tensor *gb = p36_gpu_tensor_alloc((uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor *ob = p36_gpu_tensor_alloc((uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor_write(qb, 0, q_h, (uint64_t)n_tok * q_dim * 4u);
            p36_gpu_tensor_write(rb, 0, r_h, (uint64_t)n_tok * r_dim * 4u);
            p36_gpu_tensor_write(gb, 0, g_h, (uint64_t)n_tok * q_dim * 4u);
            uint32_t active_mask = (1u << n_tok) - 1u;
            if (!p36_gpu_inkling2_attn_decode_batch_tensor(ob, qb, rb, m, rb_bytes, 0, rb_bytes, sinks, gb,
                                                           (const p36_gpu_tensor *const *)ck, (const p36_gpu_tensor *const *)cv, n_head, n_head_kv, n_tok,
                                                           pos_arr, kv_cap_arr, active_mask,
                                                           is_swa, rel_extent, scale)) return 0;
            p36_gpu_tensor_read(ob, 0, o_got, (uint64_t)n_tok * q_dim * 4u);

            const char *tag = is_swa ? "K3e_attn_swa" : "K3e_attn_full";
            if (!check_ulp1(tag, n_tok, o_got, o_ref, q_dim, q_dim)) return 0;

            p36_gpu_tensor_free(sinks); p36_gpu_tensor_free(s1);
            p36_gpu_tensor_free(q1); p36_gpu_tensor_free(r1); p36_gpu_tensor_free(g1); p36_gpu_tensor_free(o1);
            p36_gpu_tensor_free(qb); p36_gpu_tensor_free(rb); p36_gpu_tensor_free(gb); p36_gpu_tensor_free(ob);
            for (uint32_t t = 0; t < n_tok; t++) { p36_gpu_tensor_free(ck[t]); p36_gpu_tensor_free(cv[t]); }
            free(q_h); free(r_h); free(g_h); free(s_h); free(o_ref); free(o_got);
        }
    }
    free(m);
    return 1;
}

int main(int argc, char **argv) {
    int cli_rc = p36_cli_require_no_arguments(argc, argv, "test_inkling2_batch_kernels");
    if (cli_rc) return cli_rc;
    if (!p36_gpu_init()) {
        fprintf(stderr, "p36_gpu_init failed\n");
        return 1;
    }
    if (!test_k1_moe()) return 1;
    if (!test_k2_dense()) return 1;
    if (!test_k3_ctrl()) return 1;
    if (!test_k3d_clip_qr_batch()) return 1;
    if (!test_k3e_attn_batch()) return 1;
    printf("ALL K1/K2/K3/K3D/K3E BATCH KERNEL TESTS PASSED\n");
    return 0;
}
