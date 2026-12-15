#include "../p36.h"
#include "../p36_cli_args.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    int id;
    float logit;
    float prob;
} candidate;

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: " __VA_ARGS__); \
        fputc('\n', stderr); \
        failures++; \
    } \
} while (0)

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static float rng_f32(uint64_t *state) {
    const uint64_t x = rng_next(state);
    return (float)((x >> 40) & 0xffffffu) / 16777216.0f;
}

static int argmax(const float *logits, uint32_t n) {
    int best = 0;
    float best_v = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (int)i;
        }
    }
    return best;
}

static int candidate_cmp(const void *a, const void *b) {
    const candidate *ca = a;
    const candidate *cb = b;
    return (cb->logit > ca->logit) - (cb->logit < ca->logit);
}

/* P36's sampler before the min-p fast path. */
static int reference_sample(const float *logits, uint32_t n_vocab,
                            float temperature, int top_k,
                            float top_p, float min_p, uint64_t *rng) {
    if (temperature <= 0.0f) return argmax(logits, n_vocab);
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;

    if (top_k > 0) {
        if (top_k > 1024) top_k = 1024;
        if ((uint32_t)top_k > n_vocab) top_k = (int)n_vocab;
        int ids[1024];
        float vals[1024];
        int n = 0;
        for (uint32_t i = 0; i < n_vocab; i++) {
            const float v = logits[i];
            if (!isfinite(v)) continue;
            if (n == top_k && v <= vals[n - 1]) continue;
            int j = n < top_k ? n++ : n - 1;
            while (j > 0 && vals[j - 1] < v) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
                j--;
            }
            vals[j] = v;
            ids[j] = (int)i;
        }
        if (n == 0) return argmax(logits, n_vocab);

        float probs[1024];
        const float max_logit = vals[0];
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            probs[i] = expf((vals[i] - max_logit) / temperature);
            sum += probs[i];
        }
        if (sum <= 0.0f || !isfinite(sum)) return ids[0];
        const float min_prob = (probs[0] / sum) * min_p;
        float filtered_sum = 0.0f;
        int filtered = 0;
        for (int i = 0; i < n; i++) {
            const float p = probs[i] / sum;
            if (i > 0 && p < min_prob) break;
            filtered_sum += probs[i];
            filtered++;
            if (filtered_sum / sum >= top_p) break;
        }
        float r = rng_f32(rng) * filtered_sum;
        for (int i = 0; i < filtered; i++) {
            r -= probs[i];
            if (r <= 0.0f) return ids[i];
        }
        return ids[filtered - 1];
    }

    float max_logit = -INFINITY;
    int best = 0;
    uint32_t finite = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        finite++;
        if (v > max_logit) {
            max_logit = v;
            best = (int)i;
        }
    }
    if (finite == 0) return argmax(logits, n_vocab);

    if (top_p >= 1.0f) {
        float sum = 0.0f;
        const float min_rel = min_p > 0.0f ? min_p : 0.0f;
        for (uint32_t i = 0; i < n_vocab; i++) {
            const float v = logits[i];
            if (!isfinite(v)) continue;
            const float p = expf((v - max_logit) / temperature);
            if (p < min_rel) continue;
            sum += p;
        }
        if (sum <= 0.0f || !isfinite(sum)) return best;
        float r = rng_f32(rng) * sum;
        for (uint32_t i = 0; i < n_vocab; i++) {
            const float v = logits[i];
            if (!isfinite(v)) continue;
            const float p = expf((v - max_logit) / temperature);
            if (p < min_rel) continue;
            r -= p;
            if (r <= 0.0f) return (int)i;
        }
        return best;
    }

    candidate *cand = malloc((size_t)finite * sizeof(*cand));
    CHECK(cand != NULL, "reference candidate allocation");
    if (!cand) return best;
    uint32_t n = 0;
    float sum = 0.0f;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        const float p = expf((v - max_logit) / temperature);
        cand[n++] = (candidate){(int)i, v, p};
        sum += p;
    }
    if (sum <= 0.0f || !isfinite(sum)) {
        free(cand);
        return best;
    }
    qsort(cand, n, sizeof(*cand), candidate_cmp);
    const float min_prob = (cand[0].prob / sum) *
                           (min_p > 0.0f ? min_p : 0.0f);
    float filtered_sum = 0.0f;
    uint32_t filtered = 0;
    for (uint32_t i = 0; i < n; i++) {
        const float p = cand[i].prob / sum;
        if (i > 0 && p < min_prob) break;
        filtered_sum += cand[i].prob;
        filtered++;
        if (filtered_sum / sum >= top_p) break;
    }
    float r = rng_f32(rng) * filtered_sum;
    for (uint32_t i = 0; i < filtered; i++) {
        r -= cand[i].prob;
        if (r <= 0.0f) {
            const int id = cand[i].id;
            free(cand);
            return id;
        }
    }
    const int id = cand[filtered - 1].id;
    free(cand);
    return id;
}

static uint64_t data_rng_next(uint64_t *state) {
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static void fill_logits(float *logits, uint32_t n, uint64_t seed) {
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t x = data_rng_next(&seed);
        const int32_t q = (int32_t)(x >> 32) % 250000;
        logits[i] = (float)q / 10000.0f + (float)i * 1.0e-7f;
    }
    if (n > 17) logits[17] = -INFINITY;
    if (n > 113) logits[113] = NAN;
}

static void compare_case(const float *logits, float *scratch, uint32_t n,
                         float temperature, int top_k,
                         float top_p, float min_p, const char *label) {
    for (uint64_t seed = 0; seed < 256; seed++) {
        uint64_t ref_rng = seed;
        uint64_t opt_rng = seed;
        const int ref = reference_sample(logits, n, temperature, top_k,
                                         top_p, min_p, &ref_rng);
        const int opt = p36_test_sample_logits(logits, n, temperature, top_k,
                                               top_p, min_p, &opt_rng, scratch);
        CHECK(ref == opt,
              "%s seed=%llu token reference=%d optimized=%d",
              label, (unsigned long long)seed, ref, opt);
        CHECK(ref_rng == opt_rng,
              "%s seed=%llu RNG reference=%llu optimized=%llu",
              label, (unsigned long long)seed,
              (unsigned long long)ref_rng, (unsigned long long)opt_rng);
    }
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static void benchmark(const float *logits, float *scratch, uint32_t n,
                      float top_p, const char *label) {
    const int iterations = 100;
    uint64_t ref_rng = 1234;
    uint64_t opt_rng = 1234;
    uint64_t checksum = 0;

    double start = now_sec();
    for (int i = 0; i < iterations; i++) {
        checksum += (uint64_t)reference_sample(logits, n, 1.0f, 0,
                                               top_p, 0.05f, &ref_rng);
    }
    const double reference_ms = (now_sec() - start) * 1000.0;

    start = now_sec();
    for (int i = 0; i < iterations; i++) {
        checksum += (uint64_t)p36_test_sample_logits(
            logits, n, 1.0f, 0, top_p, 0.05f, &opt_rng, scratch);
    }
    const double optimized_ms = (now_sec() - start) * 1000.0;

    CHECK(ref_rng == opt_rng, "%s RNG state mismatch", label);
    printf("%s: reference %.3f ms, optimized %.3f ms, %.2fx, checksum=%llu\n",
           label, reference_ms, optimized_ms,
           optimized_ms > 0.0 ? reference_ms / optimized_ms : 0.0,
           (unsigned long long)checksum);
}

int main(int argc, char **argv) {
    int cli_rc = p36_cli_require_no_arguments(argc, argv, "test_sampling");
    if (cli_rc) return cli_rc;
    CHECK(p36_test_kv_next_cap(32768, 32769, 100000) == 40960,
          "KV growth after 32k should reserve 40k");
    CHECK(p36_test_kv_next_cap(40960, 40961, 100000) == 51200,
          "KV growth after 40k should reserve 50k");
    CHECK(p36_test_kv_next_cap(51200, 70000, 100000) == 80000,
          "KV growth should cover large jumps without doubling");
    CHECK(p36_test_kv_next_cap(80000, 90000, 100000) == 100000,
          "KV growth should clamp to the context limit");
    CHECK(p36_test_kv_next_cap(32768, 32769, 40001) == 40001,
          "KV growth should clamp to a nearby context limit");
    CHECK(p36_test_kv_next_cap(32768, 40002, 40001) == 0,
          "KV growth should reject requests beyond the context limit");

    const uint32_t semantic_n = 4096;
    float *logits = malloc((size_t)semantic_n * sizeof(*logits));
    float *scratch = malloc((size_t)semantic_n * sizeof(*scratch));
    CHECK(logits && scratch, "semantic scratch allocation");
    if (!logits || !scratch) return 1;
    fill_logits(logits, semantic_n, 0x123456789abcdef0ULL);

    compare_case(logits, scratch, semantic_n, 1.0f, 0, 1.0f, 0.05f,
                 "default-min-p");
    compare_case(logits, scratch, semantic_n, 0.7f, 0, 1.0f, 0.0f,
                 "full-softmax");
    compare_case(logits, scratch, semantic_n, 1.3f, 0, 0.9f, 0.05f,
                 "top-p-min-p");
    compare_case(logits, scratch, semantic_n, 0.9f, 0, 0.95f, 0.0f,
                 "top-p");
    compare_case(logits, scratch, semantic_n, 0.8f, 64, 0.9f, 0.05f,
                 "top-k");
    compare_case(logits, scratch, semantic_n, 0.0f, 0, 1.0f, 0.05f,
                 "greedy");

    const float cutoff = logf(0.05f);
    const float boundary_logits[] = {
        0.0f,
        cutoff,
        nextafterf(cutoff, -INFINITY),
        nextafterf(cutoff, INFINITY),
        -1.0f,
        -5.0f,
        -INFINITY,
        NAN,
    };
    float boundary_scratch[
        sizeof(boundary_logits) / sizeof(boundary_logits[0])];
    compare_case(boundary_logits, boundary_scratch,
                 (uint32_t)(sizeof(boundary_logits) /
                            sizeof(boundary_logits[0])),
                 1.0f, 0, 1.0f, 0.05f, "min-p-boundary");

    uint64_t null_ref_rng = 42;
    uint64_t null_opt_rng = 42;
    const int null_ref = reference_sample(
        boundary_logits,
        (uint32_t)(sizeof(boundary_logits) / sizeof(boundary_logits[0])),
        1.0f, 0, 1.0f, 0.05f, &null_ref_rng);
    const int null_opt = p36_test_sample_logits(
        boundary_logits,
        (uint32_t)(sizeof(boundary_logits) / sizeof(boundary_logits[0])),
        1.0f, 0, 1.0f, 0.05f, &null_opt_rng, NULL);
    CHECK(null_ref == null_opt && null_ref_rng == null_opt_rng,
          "null probability scratch fallback mismatch");

    const float nonfinite_logits[] = {-INFINITY, NAN, INFINITY, NAN};
    float nonfinite_scratch[
        sizeof(nonfinite_logits) / sizeof(nonfinite_logits[0])];
    compare_case(nonfinite_logits, nonfinite_scratch,
                 (uint32_t)(sizeof(nonfinite_logits) /
                            sizeof(nonfinite_logits[0])),
                 1.0f, 0, 1.0f, 0.05f, "all-nonfinite");

    float penalty_logits[] = {0.0f, -0.5f, -2.0f};
    float penalty_scratch[3];
    uint64_t penalty_rng = 1;
    const int seen_once[] = {0};
    int token = p36_test_sample_logits_penalized(
        penalty_logits, 3, 0.0f, 0, 1.0f, 0.0f,
        seen_once, 1, 1.0f, 0.0f, 1.0f, NULL, &penalty_rng, penalty_scratch);
    CHECK(token == 1, "presence penalty expected token 1, got %d", token);
    CHECK(fabsf(penalty_logits[0]) < 1.0e-6f && penalty_logits[1] == -0.5f,
          "presence penalty did not restore logits");

    const int seen_twice[] = {0, 0};
    token = p36_test_sample_logits_penalized(
        penalty_logits, 3, 0.0f, 0, 1.0f, 0.0f,
        seen_twice, 2, 0.0f, 0.3f, 1.0f, NULL, &penalty_rng, penalty_scratch);
    CHECK(token == 1, "frequency penalty expected token 1, got %d", token);
    CHECK(fabsf(penalty_logits[0]) < 1.0e-6f && penalty_logits[1] == -0.5f,
          "frequency penalty did not restore logits");

    /* rp=2.0 halves the seen positive logit 1.0 -> 0.5, so unseen 0.9 wins. */
    float repeat_logits[] = {1.0f, 0.9f, -2.0f};
    float repeat_scratch[3];
    uint64_t repeat_rng = 1;
    const int seen_repeat[] = {0};
    token = p36_test_sample_logits_penalized(
        repeat_logits, 3, 0.0f, 0, 1.0f, 0.0f,
        seen_repeat, 1, 0.0f, 0.0f, 2.0f, NULL, &repeat_rng, repeat_scratch);
    CHECK(token == 1, "repeat penalty expected token 1, got %d", token);
    CHECK(repeat_logits[0] == 1.0f && repeat_logits[1] == 0.9f &&
          repeat_logits[2] == -2.0f, "repeat penalty did not restore logits");
    const int unpenalized = p36_test_sample_logits_penalized(
        repeat_logits, 3, 0.0f, 0, 1.0f, 0.0f,
        seen_repeat, 1, 0.0f, 0.0f, 1.0f, NULL, &repeat_rng, repeat_scratch);
    CHECK(unpenalized == 0, "repeat_penalty 1.0 expected token 0, got %d",
          unpenalized);

    /* logit_bias: -100 bans the argmax id (greedy and sampled, top_k and
     * full-vocab), logits are restored, and an empty bias is the plain path. */
    float bias_logits[] = {5.0f, 4.0f, 0.0f};
    float bias_scratch[3];
    uint64_t bias_rng = 7;
    const int ban_ids[] = {0};
    const float ban_vals[] = {-100.0f, -100.0f};
    const p36_logit_bias ban = {ban_ids, ban_vals, 1};
    for (int i = 0; i < 200; i++) {
        const float temp = i & 1 ? 1.0f : 0.0f;
        const int topk = i & 2 ? 0 : 40;
        token = p36_test_sample_logits_penalized(
            bias_logits, 3, temp, topk, 1.0f, 0.0f, NULL, 0, 0.0f, 0.0f, 1.0f,
            &ban, &bias_rng, bias_scratch);
        CHECK(token == 1 || token == 2, "logit_bias sampled banned id %d", token);
    }
    CHECK(bias_logits[0] == 5.0f && bias_logits[1] == 4.0f && bias_logits[2] == 0.0f,
          "logit_bias did not restore logits");
    const p36_logit_bias none = {NULL, NULL, 0};
    CHECK(p36_test_sample_logits_penalized(
              bias_logits, 3, 0.0f, 0, 1.0f, 0.0f, NULL, 0, 0.0f, 0.0f, 1.0f,
              &none, &bias_rng, bias_scratch) == 0, "empty bias changed argmax");
    /* Bias composes with penalties on an overlapping id: ids 0,1 banned, 1 also penalized -> id 2. */
    const int seen1[] = {1};
    const int ban01[] = {0, 1};
    const p36_logit_bias ban2 = {ban01, ban_vals, 2};
    CHECK(p36_test_sample_logits_penalized(
              bias_logits, 3, 0.0f, 0, 1.0f, 0.0f, seen1, 1, 0.0f, 0.0f, 2.0f,
              &ban2, &bias_rng, bias_scratch) == 2, "bias+penalty expected 2");
    CHECK(bias_logits[0] == 5.0f && bias_logits[1] == 4.0f,
          "bias+penalty did not restore logits");

    /* Speculative rejection sampling is lossless: draft d ~ q, emit d if
     * accepted else the residual bonus, and the emitted token must follow the
     * target p (penalties + bias + top_k applied) whatever q is -- including a
     * q that puts mass outside p's top_k support. */
    {
        const float spec_logits[5] = {2.0f, 1.0f, 0.5f, 0.0f, -1.0f};
        const int spec_hist[] = {1};
        const int spec_bias_ids[] = {0};
        const float spec_bias_vals[] = {-1.0f};
        const p36_logit_bias spec_bias = {spec_bias_ids, spec_bias_vals, 1};
        const int q_ids[5] = {0, 1, 2, 3, 4};
        const float q_probs[5] = {0.1f, 0.6f, 0.1f, 0.1f, 0.1f};
        /* Penalized logits: {1.0, 0.5, 0.5, 0.0, -1.0} (presence 0.5 on id 1, bias -1 on id 0). */
        const float pen[5] = {1.0f, 0.5f, 0.5f, 0.0f, -1.0f};
        for (int top_k = 0; top_k <= 3; top_k += 3) {
            const int n_supp = top_k ? top_k : 5;
            double want[5] = {0}, z = 0.0;
            for (int i = 0; i < n_supp; i++) z += exp(pen[i]);
            for (int i = 0; i < n_supp; i++) want[i] = exp(pen[i]) / z;
            int count[5] = {0};
            uint64_t rng = 99, draw = 12345;
            const int trials = 200000;
            for (int t = 0; t < trials; t++) {
                float u = (float)((rng_next(&draw) >> 40) * (1.0 / 16777216.0));
                int d = 4;
                for (int i = 0; i < 5; i++) { u -= q_probs[i]; if (u <= 0.0f) { d = i; break; } }
                int out = -1;
                p36_test_spec_reject_step(spec_logits, 5, q_ids, q_probs, 5, d,
                                          1.0f, top_k, 1.0f, 0.0f, spec_hist, 1,
                                          0.5f, 0.0f, 1.0f, &spec_bias, &rng, &out);
                if (out >= 0 && out < 5) count[out]++;
            }
            for (int i = 0; i < 5; i++) {
                const double got = (double)count[i] / trials;
                CHECK(fabs(got - want[i]) < 0.006,
                      "spec reject top_k=%d id %d: got %.4f want %.4f", top_k, i, got, want[i]);
            }
        }
    }

    free(logits);
    free(scratch);

    const uint32_t perf_n = 248320;
    logits = malloc((size_t)perf_n * sizeof(*logits));
    scratch = malloc((size_t)perf_n * sizeof(*scratch));
    CHECK(logits && scratch, "performance scratch allocation");
    if (!logits || !scratch) return 1;
    fill_logits(logits, perf_n, 0xfeedfacecafebeefULL);
    benchmark(logits, scratch, perf_n, 1.0f, "sampling default min-p");
    benchmark(logits, scratch, perf_n, 0.9f, "sampling top-p + min-p");

    free(logits);
    free(scratch);
    if (failures) {
        fprintf(stderr, "%d sampling test(s) failed\n", failures);
        return 1;
    }
    puts("sampling tests: OK");
    return 0;
}
