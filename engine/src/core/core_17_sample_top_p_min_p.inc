static int p36_sample_top_p_min_p(const float *logits, uint32_t n_vocab,
                                  float temperature, int top_k,
                                  float top_p, float min_p,
                                  uint64_t *rng, float *prob_scratch) {
    if (temperature <= 0.0f) return sample_argmax(logits, n_vocab);
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    if (top_k <= 0) {
        const bool owned_scratch = prob_scratch == NULL;
        if (owned_scratch) {
            prob_scratch = xmalloc((size_t)n_vocab * sizeof(prob_scratch[0]));
        }
        const int token = p36_sample_full_vocab(logits, n_vocab, temperature,
                                                top_p, min_p, rng, prob_scratch);
        if (owned_scratch) free(prob_scratch);
        return token;
    }
    if (top_k > 1024) top_k = 1024;
    if ((uint32_t)top_k > n_vocab) top_k = (int)n_vocab;

    {
        int ids[1024];
        float vals[1024];
        int n = 0;
        for (uint32_t i = 0; i < n_vocab; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            if (n == top_k && v <= vals[n - 1]) continue;
            {
                int j = n < top_k ? n++ : n - 1;
                while (j > 0 && vals[j - 1] < v) {
                    vals[j] = vals[j - 1];
                    ids[j] = ids[j - 1];
                    j--;
                }
                vals[j] = v;
                ids[j] = (int)i;
            }
        }
        if (n == 0) return sample_argmax(logits, n_vocab);
        return p36_sample_from_sorted_topk(ids, vals, n, temperature, top_p, min_p, rng);
    }
}

static int p36_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                       float temperature, int top_k,
                                       float top_p, float min_p,
                                       const int *tokens, int n_tokens,
                                       float presence_penalty,
                                       float frequency_penalty,
                                       float repeat_penalty,
                                       const p36_logit_bias *bias,
                                       uint64_t *rng, float *scratch) {
    const int n_bias = bias ? bias->n : 0;
    if (!tokens || (presence_penalty == 0.0f && frequency_penalty == 0.0f &&
                    repeat_penalty == 1.0f)) n_tokens = 0;
    if (n_tokens <= 0 && n_bias <= 0) {
        return p36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                      top_p, min_p, rng, scratch);
    }

    /* Distinct seen ids plus their original logits, so the logits can be
     * restored exactly after sampling (no float add-back drift). Bias ids are
     * appended after the penalty ids and restored first (reverse order). */
    struct { int id; float logit; } *saved =
        malloc((size_t)(n_tokens + n_bias) * sizeof(*saved));
    if (!saved) {
        return p36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                      top_p, min_p, rng, scratch);
    }
    int n_saved = 0;
    memset(scratch, 0, (size_t)n_vocab * sizeof(scratch[0]));
    for (int i = 0; i < n_tokens; i++) {
        int token = tokens[i];
        if (token < 0 || (uint32_t)token >= n_vocab) continue;
        if (scratch[token] != 0.0f) continue;
        scratch[token] = 1.0f;
        saved[n_saved].id = token;
        saved[n_saved].logit = logits[token];
        n_saved++;
    }
    /* llama.cpp-style multiplicative penalty: positive logits shrink, negative grow. */
    for (int k = 0; k < n_saved; k++) {
        float *l = &logits[saved[k].id];
        if (repeat_penalty != 1.0f) *l = *l > 0.0f ? *l / repeat_penalty : *l * repeat_penalty;
    }
    /* Scratch counts occurrences for frequency/presence; first hit applies presence. */
    memset(scratch, 0, (size_t)n_vocab * sizeof(scratch[0]));
    for (int i = 0; i < n_tokens; i++) {
        int token = tokens[i];
        if (token < 0 || (uint32_t)token >= n_vocab) continue;
        if (scratch[token] == 0.0f) logits[token] -= presence_penalty;
        scratch[token] += 1.0f;
        logits[token] -= frequency_penalty;
    }
    /* OpenAI logit_bias: added to the (penalized) logits before top-k/min-p. */
    for (int i = 0; i < n_bias; i++) {
        const int id = bias->ids[i];
        if (id < 0 || (uint32_t)id >= n_vocab) continue;
        saved[n_saved].id = id;
        saved[n_saved].logit = logits[id];
        n_saved++;
        logits[id] += bias->vals[i];
    }
    int sampled = p36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                         top_p, min_p, rng, scratch);
    for (int k = n_saved - 1; k >= 0; k--) logits[saved[k].id] = saved[k].logit;
    free(saved);
    return sampled;
}

#if !defined(P36_NO_GPU) || defined(P36_TEST_HOOKS)
typedef struct {
    int   *ids;
    float *probs;
    int    n;
    int    cap;
    int    top1_id;
} p36_spec_dist;

static void p36_spec_dist_free(p36_spec_dist *d) {
    if (!d) return;
    free(d->ids);
    free(d->probs);
    memset(d, 0, sizeof(*d));
}

static bool p36_spec_dist_ensure(p36_spec_dist *d, int need) {
    if (need <= d->cap) return true;
    int cap = d->cap ? d->cap * 2 : 64;
    while (cap < need) cap *= 2;
    int *ni = realloc(d->ids, (size_t)cap * sizeof(*ni));
    if (!ni) return false;
    d->ids = ni;
    float *np = realloc(d->probs, (size_t)cap * sizeof(*np));
    if (!np) return false;
    d->probs = np;
    d->cap = cap;
    return true;
}

static bool p36_spec_dist_set_onehot(p36_spec_dist *d, int token) {
    if (!d || token < 0 || !p36_spec_dist_ensure(d, 1)) return false;
    d->ids[0] = token;
    d->probs[0] = 1.0f;
    d->n = 1;
    d->top1_id = token;
    return true;
}

static int p36_spec_cand_cmp_desc(const void *a, const void *b) {
    const p36_sample_candidate *ca = (const p36_sample_candidate *)a;
    const p36_sample_candidate *cb = (const p36_sample_candidate *)b;
    if (cb->logit > ca->logit) return 1;
    if (cb->logit < ca->logit) return -1;
    return (ca->id > cb->id) - (ca->id < cb->id);
}

static int p36_spec_cand_cmp_id(const void *a, const void *b) {
    const p36_sample_candidate *ca = (const p36_sample_candidate *)a;
    const p36_sample_candidate *cb = (const p36_sample_candidate *)b;
    return (ca->id > cb->id) - (ca->id < cb->id);
}

static void p36_spec_dist_sort_by_id(p36_spec_dist *d) {
    if (!d || d->n <= 1) return;
    /* Insertion sort: n is typically 1..64; if larger, fall back to qsort. */
    if (d->n <= 64) {
        for (int i = 1; i < d->n; i++) {
            int id = d->ids[i];
            float p = d->probs[i];
            int j = i;
            while (j > 0 && d->ids[j - 1] > id) {
                d->ids[j] = d->ids[j - 1];
                d->probs[j] = d->probs[j - 1];
                j--;
            }
            d->ids[j] = id;
            d->probs[j] = p;
        }
        return;
    }
    p36_sample_candidate *tmp = xmalloc((size_t)d->n * sizeof(*tmp));
    for (int i = 0; i < d->n; i++) {
        tmp[i].id = d->ids[i];
        tmp[i].logit = 0.0f;
        tmp[i].prob = d->probs[i];
    }
    qsort(tmp, (size_t)d->n, sizeof(*tmp), p36_spec_cand_cmp_id);
    for (int i = 0; i < d->n; i++) {
        d->ids[i] = tmp[i].id;
        d->probs[i] = tmp[i].prob;
    }
    free(tmp);
}

/* Lookup prob in a distribution whose ids[] are sorted ascending. */
static float p36_spec_dist_lookup_sorted(const p36_spec_dist *d, int token) {
    if (!d || d->n <= 0) return 0.0f;
    if (d->n <= 8) {
        for (int i = 0; i < d->n; i++) {
            if (d->ids[i] == token) return d->probs[i];
        }
        return 0.0f;
    }
    int lo = 0, hi = d->n - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (d->ids[mid] == token) return d->probs[mid];
        if (d->ids[mid] < token) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0.0f;
}

static float p36_spec_dist_lookup_any(const p36_spec_dist *d, int token) {
    if (!d || d->n <= 0) return 0.0f;
    for (int i = 0; i < d->n; i++) {
        if (d->ids[i] == token) return d->probs[i];
    }
    return 0.0f;
}

static int p36_spec_dist_sample(const p36_spec_dist *d, uint64_t *rng) {
    if (!d || d->n <= 0) return d ? d->top1_id : -1;
    if (d->n == 1) return d->ids[0];
    double sum = 0.0;
    for (int i = 0; i < d->n; i++) sum += (double)d->probs[i];
    if (!(sum > 0.0) || !isfinite(sum)) return d->top1_id;
    double r = (double)p36_sample_rng_f32(rng) * sum;
    for (int i = 0; i < d->n; i++) {
        r -= (double)d->probs[i];
        if (r <= 0.0) return d->ids[i];
    }
    return d->ids[d->n - 1];
}

/* Exact retreated logf(min_p) cutoff matching p36_sample_full_vocab. */
static bool p36_spec_retreat_minp_cutoff(float min_p, float *out_cutoff) {
    if (!(min_p > 0.0f) || !(min_p <= 1.0f) || !isfinite(min_p)) return false;
    float cutoff = logf(min_p);
    for (int i = 0; i < 8 && isfinite(cutoff); i++) {
        cutoff = nextafterf(cutoff, -FLT_MAX);
        if (expf(cutoff) < min_p) {
            if (out_cutoff) *out_cutoff = cutoff;
            return true;
        }
    }
    return false;
}

/* Build normalized filtered distribution from candidates already sorted
 * descending by logit (tie-break ascending id).  Matches
 * p36_sample_from_sorted_topk exactly. */
static bool p36_spec_dist_from_sorted_cands(p36_spec_dist *out,
                                            const int *ids, const float *vals,
                                            int n, float temperature,
                                            int top_k, float top_p, float min_p) {
    if (!out || !ids || !vals || n <= 0) return false;
    if (temperature <= 0.0f) return p36_spec_dist_set_onehot(out, ids[0]);
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    if (top_k > 0 && top_k < n) n = top_k;
    if (!p36_spec_dist_ensure(out, n)) return false;

    const float max_logit = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        out->probs[i] = expf((vals[i] - max_logit) / temperature);
        sum += out->probs[i];
    }
    if (sum <= 0.0f || !isfinite(sum)) return p36_spec_dist_set_onehot(out, ids[0]);

    const float min_prob = (out->probs[0] / sum) * min_p;
    float filtered_sum = 0.0f;
    int filtered = 0;
    for (int i = 0; i < n; i++) {
        float p = out->probs[i] / sum;
        if (i > 0 && p < min_prob) break;
        filtered_sum += out->probs[i];
        filtered++;
        if (filtered_sum / sum >= top_p) break;
    }
    if (filtered <= 0 || filtered_sum <= 0.0f || !isfinite(filtered_sum))
        return p36_spec_dist_set_onehot(out, ids[0]);

    for (int i = 0; i < filtered; i++) {
        out->ids[i] = ids[i];
        out->probs[i] = out->probs[i] / filtered_sum;
    }
    out->n = filtered;
    out->top1_id = ids[0];
    return true;
}

/* Exact target distribution from full host logits (with optional penalties and
 * logit_bias), leaving `logits` bit-for-bit restored on return. */
static bool p36_spec_dist_from_full_logits(p36_spec_dist *out,
                                           float *logits, uint32_t n_vocab,
                                           float temperature, int top_k,
                                           float top_p, float min_p,
                                           const int *tokens, int n_tokens,
                                           float presence_penalty,
                                           float frequency_penalty,
                                           float repeat_penalty,
                                           const p36_logit_bias *bias,
                                           float *scratch) {
    if (!out || !logits || n_vocab == 0u) return false;
    const int n_bias = bias ? bias->n : 0;
    if (!tokens || (presence_penalty == 0.0f && frequency_penalty == 0.0f &&
                    repeat_penalty == 1.0f)) n_tokens = 0;

    struct { int id; float logit; } *saved = NULL;
    int n_saved = 0;
    bool owned_scratch = (scratch == NULL);
    if (owned_scratch) scratch = xmalloc((size_t)n_vocab * sizeof(*scratch));

    if (n_tokens > 0 || n_bias > 0) {
        saved = xmalloc((size_t)(n_tokens + n_bias) * sizeof(*saved));
        memset(scratch, 0, (size_t)n_vocab * sizeof(*scratch));
        for (int i = 0; i < n_tokens; i++) {
            int token = tokens[i];
            if (token < 0 || (uint32_t)token >= n_vocab) continue;
            if (scratch[token] != 0.0f) continue;
            scratch[token] = 1.0f;
            saved[n_saved].id = token;
            saved[n_saved].logit = logits[token];
            n_saved++;
        }
        for (int k = 0; k < n_saved; k++) {
            float *l = &logits[saved[k].id];
            if (repeat_penalty != 1.0f) *l = *l > 0.0f ? *l / repeat_penalty : *l * repeat_penalty;
        }
        memset(scratch, 0, (size_t)n_vocab * sizeof(*scratch));
        for (int i = 0; i < n_tokens; i++) {
            int token = tokens[i];
            if (token < 0 || (uint32_t)token >= n_vocab) continue;
            if (scratch[token] == 0.0f) logits[token] -= presence_penalty;
            scratch[token] += 1.0f;
            logits[token] -= frequency_penalty;
        }
        for (int i = 0; i < n_bias; i++) {
            const int id = bias->ids[i];
            if (id < 0 || (uint32_t)id >= n_vocab) continue;
            saved[n_saved].id = id;
            saved[n_saved].logit = logits[id];
            n_saved++;
            logits[id] += bias->vals[i];
        }
    }

    bool ok = false;
    if (temperature <= 0.0f) {
        ok = p36_spec_dist_set_onehot(out, sample_argmax(logits, n_vocab));
    } else {
        if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
        if (min_p < 0.0f) min_p = 0.0f;
        if (top_k > 0) {
            if (top_k > 1024) top_k = 1024;
            if ((uint32_t)top_k > n_vocab) top_k = (int)n_vocab;
            int ids[1024];
            float vals[1024];
            int n = 0;
            for (uint32_t i = 0; i < n_vocab; i++) {
                float v = logits[i];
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
            if (n == 0) ok = p36_spec_dist_set_onehot(out, sample_argmax(logits, n_vocab));
            else ok = p36_spec_dist_from_sorted_cands(out, ids, vals, n, temperature,
                                                      top_k, top_p, min_p);
        } else {
            float max_logit = P36_NEG_INF;
            int best = 0;
            uint32_t finite = 0;
            for (uint32_t i = 0; i < n_vocab; i++) {
                const float v = logits[i];
                if (!isfinite(v)) continue;
                finite++;
                if (v > max_logit) { max_logit = v; best = (int)i; }
            }
            if (finite == 0) {
                ok = p36_spec_dist_set_onehot(out, sample_argmax(logits, n_vocab));
            } else if (top_p >= 1.0f) {
                if (min_p > 1.0f) {
                    ok = p36_spec_dist_set_onehot(out, best);
                } else {
                    float reject_scaled = P36_NEG_INF;
                    bool have_reject = p36_spec_retreat_minp_cutoff(min_p, &reject_scaled);
                    float sum = 0.0f;
                    int count = 0;
                    for (uint32_t i = 0; i < n_vocab; i++) {
                        const float v = logits[i];
                        scratch[i] = -1.0f;
                        if (!isfinite(v)) continue;
                        const float scaled = (v - max_logit) / temperature;
                        if (have_reject && scaled <= reject_scaled) continue;
                        const float p = expf(scaled);
                        if (p < min_p) continue;
                        scratch[i] = p;
                        sum += p;
                        count++;
                    }
                    if (count == 0 || sum <= 0.0f || !isfinite(sum)) {
                        ok = p36_spec_dist_set_onehot(out, best);
                    } else if (p36_spec_dist_ensure(out, count)) {
                        int k = 0;
                        for (uint32_t i = 0; i < n_vocab; i++) {
                            if (scratch[i] < 0.0f) continue;
                            out->ids[k] = (int)i;
                            out->probs[k] = scratch[i] / sum;
                            k++;
                        }
                        out->n = k;
                        out->top1_id = best;
                        ok = true;
                    }
                }
            } else {
                uint32_t n = 0;
                float sum = 0.0f;
                p36_sample_candidate *cand = NULL;
                if (min_p > 0.0f && min_p <= 1.0f) {
                    for (uint32_t i = 0; i < n_vocab; i++) {
                        const float v = logits[i];
                        scratch[i] = -1.0f;
                        if (!isfinite(v)) continue;
                        const float p = expf((v - max_logit) / temperature);
                        scratch[i] = p;
                        sum += p;
                    }
                    if (sum > 0.0f && isfinite(sum)) {
                        const float min_prob = (1.0f / sum) * min_p;
                        for (uint32_t i = 0; i < n_vocab; i++) {
                            if (scratch[i] >= 0.0f && scratch[i] / sum >= min_prob) n++;
                        }
                        if (n > 0) {
                            cand = xmalloc((size_t)n * sizeof(*cand));
                            uint32_t k = 0;
                            for (uint32_t i = 0; i < n_vocab; i++) {
                                if (scratch[i] < 0.0f || scratch[i] / sum < min_prob) continue;
                                cand[k++] = (p36_sample_candidate){ (int)i, logits[i], scratch[i] };
                            }
                        }
                    }
                } else {
                    cand = xmalloc((size_t)finite * sizeof(*cand));
                    for (uint32_t i = 0; i < n_vocab; i++) {
                        const float v = logits[i];
                        if (!isfinite(v)) continue;
                        const float p = expf((v - max_logit) / temperature);
                        cand[n++] = (p36_sample_candidate){ (int)i, v, p };
                        sum += p;
                    }
                }
                if (!cand || n == 0 || sum <= 0.0f || !isfinite(sum)) {
                    free(cand);
                    ok = p36_spec_dist_set_onehot(out, best);
                } else {
                    qsort(cand, (size_t)n, sizeof(*cand), p36_spec_cand_cmp_desc);
                    const float min_prob = (cand[0].prob / sum) * min_p;
                    float filtered_sum = 0.0f;
                    uint32_t filtered = 0;
                    for (uint32_t i = 0; i < n; i++) {
                        const float p = cand[i].prob / sum;
                        if (i > 0 && p < min_prob) break;
                        filtered_sum += cand[i].prob;
                        filtered++;
                        if (filtered_sum / sum >= top_p) break;
                    }
                    if (filtered == 0 || filtered_sum <= 0.0f || !isfinite(filtered_sum)) {
                        ok = p36_spec_dist_set_onehot(out, best);
                    } else if (p36_spec_dist_ensure(out, (int)filtered)) {
                        for (uint32_t i = 0; i < filtered; i++) {
                            out->ids[i] = cand[i].id;
                            out->probs[i] = cand[i].prob / filtered_sum;
                        }
                        out->n = (int)filtered;
                        out->top1_id = best;
                        ok = true;
                    }
                    free(cand);
                }
            }
        }
    }

    for (int k = n_saved - 1; k >= 0; k--) logits[saved[k].id] = saved[k].logit;
    free(saved);
    if (owned_scratch) free(scratch);
    return ok;
}

#ifndef P36_NO_GPU
/* Decode one row of vulkan/spec_logits_pack.comp into an exact p36_spec_dist.
 * Returns false whenever the packed candidate list cannot prove exactness
 * (overflow, incomplete nucleus/top-k), telling the caller to fall back to
 * full-row host readback for that row. */
static bool p36_spec_dist_from_packed(p36_spec_dist *out,
                                      const uint32_t *pack_u,
                                      uint32_t row, uint32_t rows, uint32_t cap,
                                      uint32_t n_vocab,
                                      float temperature, int top_k,
                                      float top_p, float min_p,
                                      float cut_scaled, bool need_full_sum) {
    if (!out || !pack_u || row >= rows || !(temperature > 0.0f)) return false;
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    if (top_k > 1024) top_k = 1024;
    if (top_k > 0 && (uint32_t)top_k > n_vocab) top_k = (int)n_vocab;

    float max_v = 0.0f, full_sum = 0.0f;
    memcpy(&max_v, &pack_u[4u * row + 0u], sizeof(max_v));
    memcpy(&full_sum, &pack_u[4u * row + 1u], sizeof(full_sum));
    const uint32_t raw_count = pack_u[4u * row + 2u];
    const int best_id = (int)pack_u[4u * row + 3u];
    if (best_id < 0 || !isfinite(max_v)) return false;

    if (top_k <= 0 && top_p >= 1.0f && min_p > 1.0f) {
        return p36_spec_dist_set_onehot(out, best_id);
    }
    if (raw_count == 0u || raw_count > cap) return false;

    const uint32_t n = raw_count;
    const uint32_t ids_base = 4u * rows + row * cap;
    const uint32_t vals_base = 4u * rows + rows * cap + row * cap;
    p36_sample_candidate cands[P36_GPU_SPEC_PACK_CAP];
    if (n > P36_GPU_SPEC_PACK_CAP) return false;
    for (uint32_t i = 0; i < n; i++) {
        float v = 0.0f;
        memcpy(&v, &pack_u[vals_base + i], sizeof(v));
        cands[i].id = (int)pack_u[ids_base + i];
        cands[i].logit = v;
        cands[i].prob = 0.0f;
    }

    if (top_k <= 0 && top_p >= 1.0f) {
        /* Exact min-p mode: cut_scaled must be <= retreated logf(min_p). */
        float reject_scaled = P36_NEG_INF;
        if (!p36_spec_retreat_minp_cutoff(min_p, &reject_scaled) ||
            cut_scaled > reject_scaled) return false;
        qsort(cands, (size_t)n, sizeof(*cands), p36_spec_cand_cmp_id);
        float sum = 0.0f;
        uint32_t kept = 0;
        for (uint32_t i = 0; i < n; i++) {
            float p = expf((cands[i].logit - max_v) / temperature);
            if (p < min_p) continue;
            cands[kept].id = cands[i].id;
            cands[kept].logit = cands[i].logit;
            cands[kept].prob = p;
            sum += p;
            kept++;
        }
        if (kept == 0u || sum <= 0.0f || !isfinite(sum))
            return p36_spec_dist_set_onehot(out, best_id);
        if (!p36_spec_dist_ensure(out, (int)kept)) return false;
        for (uint32_t i = 0; i < kept; i++) {
            out->ids[i] = cands[i].id;
            out->probs[i] = cands[i].prob / sum;
        }
        out->n = (int)kept;
        out->top1_id = best_id;
        return true;
    }

    qsort(cands, (size_t)n, sizeof(*cands), p36_spec_cand_cmp_desc);

    if (top_k > 0) {
        int ids[P36_GPU_SPEC_PACK_CAP];
        float vals[P36_GPU_SPEC_PACK_CAP];
        for (uint32_t i = 0; i < n; i++) {
            ids[i] = cands[i].id;
            vals[i] = cands[i].logit;
        }
        if ((int)n >= top_k) {
            return p36_spec_dist_from_sorted_cands(out, ids, vals, (int)n,
                                                   temperature, top_k, top_p, min_p);
        }
        /* Fewer than top_k candidates passed cut_scaled (peaked row). */
        const float cut_prob = expf(cut_scaled);
        if (top_p >= 1.0f && min_p > 0.0f && cut_prob < min_p) {
            return p36_spec_dist_from_sorted_cands(out, ids, vals, (int)n,
                                                   temperature, (int)n, top_p, min_p);
        }
        if (top_p < 1.0f) {
            float probs[P36_GPU_SPEC_PACK_CAP];
            float s_cand = 0.0f;
            for (uint32_t i = 0; i < n; i++) {
                probs[i] = expf((vals[i] - vals[0]) / temperature);
                s_cand += probs[i];
            }
            if (!(s_cand > 0.0f) || !isfinite(s_cand)) return false;
            const float s_hi = s_cand + (float)(top_k - (int)n) * cut_prob;
            const float min_prob_lo = (probs[0] / s_cand) * min_p;
            const float min_prob_hi = (probs[0] / s_hi) * min_p;
            uint32_t f_lo = 0, f_hi = 0;
            float fs_lo = 0.0f, fs_hi = 0.0f;
            bool stopped_hi = false;
            for (uint32_t i = 0; i < n; i++) {
                if (i > 0 && probs[i] / s_cand < min_prob_lo) break;
                fs_lo += probs[i];
                f_lo++;
                if (fs_lo / s_cand >= top_p) break;
            }
            for (uint32_t i = 0; i < n; i++) {
                if (i > 0 && probs[i] / s_hi < min_prob_hi) { stopped_hi = true; break; }
                fs_hi += probs[i];
                f_hi++;
                if (fs_hi / s_hi >= top_p) { stopped_hi = true; break; }
            }
            if (!stopped_hi && min_p > 0.0f && cut_prob < min_p) stopped_hi = true;
            if (f_lo > 0u && f_lo == f_hi && stopped_hi) {
                if (!p36_spec_dist_ensure(out, (int)f_lo)) return false;
                for (uint32_t i = 0; i < f_lo; i++) {
                    out->ids[i] = ids[i];
                    out->probs[i] = probs[i] / fs_lo;
                }
                out->n = (int)f_lo;
                out->top1_id = ids[0];
                return true;
            }
        }
        return false;
    }

    /* top_k <= 0 && top_p < 1.0f */
    if (!need_full_sum || !(full_sum > 0.0f) || !isfinite(full_sum)) return false;
    float cand_sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        cands[i].prob = expf((cands[i].logit - max_v) / temperature);
        cand_sum += cands[i].prob;
    }
    const float sum = full_sum > cand_sum ? full_sum : cand_sum;
    const float min_prob = (cands[0].prob / sum) * min_p;
    float filtered_sum = 0.0f;
    uint32_t filtered = 0;
    bool hit_stop = false;
    for (uint32_t i = 0; i < n; i++) {
        const float p = cands[i].prob / sum;
        if (i > 0 && p < min_prob) { hit_stop = true; break; }
        filtered_sum += cands[i].prob;
        filtered++;
        if (filtered_sum / sum >= top_p) { hit_stop = true; break; }
    }
    if (!hit_stop) {
        if (min_p > 0.0f && expf(cut_scaled) < min_p) hit_stop = true;
        else return false;
    }
    if (filtered == 0u || filtered_sum <= 0.0f || !isfinite(filtered_sum))
        return p36_spec_dist_set_onehot(out, best_id);
    if (!p36_spec_dist_ensure(out, (int)filtered)) return false;
    for (uint32_t i = 0; i < filtered; i++) {
        out->ids[i] = cands[i].id;
        out->probs[i] = cands[i].prob / filtered_sum;
    }
    out->n = (int)filtered;
    out->top1_id = best_id;
    return true;
}
#endif

/* Exact lossless speculative rejection sampling (Leviathan et al. / Chen et al.):
 *   Accept draft_token with probability min(1, p(d) / q(d)).
 *   On rejection, draw *out_bonus from norm(max(0, p(x) - q(x))).
 * `q` must have its ids[] sorted ascending (see p36_spec_dist_sort_by_id). */
static bool p36_spec_reject_and_resample(const p36_spec_dist *p,
                                         const p36_spec_dist *q,
                                         int draft_token,
                                         uint64_t *rng,
                                         int *out_bonus) {
    const float q_d = p36_spec_dist_lookup_sorted(q, draft_token);
    const float p_d = p36_spec_dist_lookup_any(p, draft_token);
    const float u = p36_sample_rng_f32(rng);
    if (q_d > 0.0f && p_d > 0.0f &&
        (p_d >= q_d || (double)u * (double)q_d < (double)p_d)) {
        return true;
    }
    if (out_bonus) {
        double res_sum = 0.0;
        int last_pos = -1;
        for (int k = 0; k < p->n; k++) {
            float q_val = p36_spec_dist_lookup_sorted(q, p->ids[k]);
            float diff = p->probs[k] - q_val;
            if (diff > 0.0f) {
                res_sum += (double)diff;
                last_pos = k;
            }
        }
        if (res_sum > 0.0 && isfinite(res_sum) && last_pos >= 0) {
            double r = (double)p36_sample_rng_f32(rng) * res_sum;
            int chosen = p->ids[last_pos];
            for (int k = 0; k < p->n; k++) {
                float q_val = p36_spec_dist_lookup_sorted(q, p->ids[k]);
                float diff = p->probs[k] - q_val;
                if (diff <= 0.0f) continue;
                r -= (double)diff;
                if (r <= 0.0) { chosen = p->ids[k]; break; }
            }
            *out_bonus = chosen;
        } else {
            *out_bonus = p36_spec_dist_sample(p, rng);
        }
    }
    return false;
}
#endif /* !P36_NO_GPU || P36_TEST_HOOKS */

#ifdef P36_TEST_HOOKS
int p36_test_sample_logits(const float *logits, uint32_t n_vocab,
                           float temperature, int top_k,
                           float top_p, float min_p, uint64_t *rng,
                           float *prob_scratch) {
    if (!logits || !rng || n_vocab == 0) return -1;
    return p36_sample_top_p_min_p(logits, n_vocab, temperature, top_k,
                                  top_p, min_p, rng, prob_scratch);
}

int p36_test_sample_logits_penalized(float *logits, uint32_t n_vocab,
                                     float temperature, int top_k,
                                     float top_p, float min_p,
                                     const int *tokens, int n_tokens,
                                     float presence_penalty,
                                     float frequency_penalty,
                                     float repeat_penalty,
                                     const p36_logit_bias *bias,
                                     uint64_t *rng, float *prob_scratch) {
    if (!logits || !rng || !prob_scratch || n_vocab == 0) return -1;
    return p36_sample_logits_penalized(
        logits, n_vocab, temperature, top_k, top_p, min_p,
        tokens, n_tokens, presence_penalty, frequency_penalty,
        repeat_penalty, bias, rng, prob_scratch);
}

int p36_test_spec_reject_step(const float *target_logits, uint32_t n_vocab,
                              const int *draft_ids, const float *draft_probs, int n_draft,
                              int draft_token,
                              float temperature, int top_k, float top_p, float min_p,
                              const int *history, int n_history,
                              float presence_penalty, float frequency_penalty,
                              float repeat_penalty, const p36_logit_bias *bias,
                              uint64_t *rng, int *out_bonus) {
    if (!target_logits || !rng || n_vocab == 0u) return -1;
    float *copy = xmalloc((size_t)n_vocab * sizeof(*copy));
    memcpy(copy, target_logits, (size_t)n_vocab * sizeof(*copy));
    p36_spec_dist p = {0}, q = {0};
    bool ok = p36_spec_dist_from_full_logits(
        &p, copy, n_vocab, temperature, top_k, top_p, min_p,
        history, n_history, presence_penalty, frequency_penalty,
        repeat_penalty, bias, NULL);
    free(copy);
    if (!ok) {
        p36_spec_dist_free(&p);
        return -1;
    }
    if (draft_ids && draft_probs && n_draft > 0) {
        if (!p36_spec_dist_ensure(&q, n_draft)) {
            p36_spec_dist_free(&p);
            return -1;
        }
        for (int i = 0; i < n_draft; i++) {
            q.ids[i] = draft_ids[i];
            q.probs[i] = draft_probs[i];
        }
        q.n = n_draft;
        q.top1_id = draft_ids[0];
        p36_spec_dist_sort_by_id(&q);
    } else {
        p36_spec_dist_set_onehot(&q, draft_token);
    }
    int bonus = p.top1_id;
    bool accepted = p36_spec_reject_and_resample(&p, &q, draft_token, rng, &bonus);
    if (out_bonus) *out_bonus = accepted ? draft_token : bonus;
    p36_spec_dist_free(&p);
    p36_spec_dist_free(&q);
    return accepted ? 1 : 0;
}

uint32_t p36_test_kv_next_cap(uint32_t cap, uint32_t need, uint32_t limit) {
    return p36_kv_next_cap(cap, need, limit);
}
#endif

static bool p36_load_directional_steering(p36_engine *e) {
    uint64_t count;
    uint64_t bytes;
    struct stat st;
    FILE *fp;
    if (!e || (e->directional_steering_attn_scale == 0.0f &&
               e->directional_steering_ffn_scale == 0.0f)) {
        return true;
    }
    if (!e->directional_steering_file || !e->directional_steering_file[0]) {
        fprintf(stderr, "p36: directional steering needs --dir-steering-file\n");
        return false;
    }
    count = (uint64_t)P36_N_LAYER * P36_N_EMBD;
    bytes = count * sizeof(float);
    fp = fopen(e->directional_steering_file, "rb");
    if (!fp) {
        fprintf(stderr, "p36: failed to open directional steering file %s: %s\n",
                e->directional_steering_file, strerror(errno));
        return false;
    }
    if (fstat(fileno(fp), &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size != bytes) {
        fprintf(stderr,
                "p36: directional steering file must contain exactly %u x %u f32 values (%" PRIu64 " bytes)\n",
                P36_N_LAYER, P36_N_EMBD, bytes);
        fclose(fp);
        return false;
    }
    e->directional_steering_dirs = xmalloc((size_t)bytes);
    if (fread(e->directional_steering_dirs, sizeof(float), (size_t)count, fp) != count ||
        fclose(fp) != 0) {
        fprintf(stderr, "p36: failed to read directional steering vectors from %s\n",
                e->directional_steering_file);
        free(e->directional_steering_dirs);
        e->directional_steering_dirs = NULL;
        return false;
    }
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(e->backend)) {
        e->directional_steering_gpu = p36_gpu_tensor_alloc(bytes);
        if (!e->directional_steering_gpu ||
            !p36_gpu_tensor_write(e->directional_steering_gpu, 0,
                                  e->directional_steering_dirs, bytes)) {
            fprintf(stderr, "p36: failed to upload directional steering vectors\n");
            return false;
        }
        free(e->directional_steering_dirs);
        e->directional_steering_dirs = NULL;
    }
#endif
    fprintf(stderr, "p36: directional steering enabled: %s attn=%g ffn=%g\n",
            e->directional_steering_file,
            (double)e->directional_steering_attn_scale,
            (double)e->directional_steering_ffn_scale);
    return true;
}

#ifndef P36_NO_GPU
static bool hr_transient_projector(const p36_engine *e) {
    const char *env = getenv("HR_VISION_TIER");
    return env && !strcmp(env, "1") && e->variant == P36_VARIANT_QWEN4EXP;
}

static uint64_t hr_projector_bytes(const p36_engine *e) {
    /* Non-F16 matrices are expanded to F16 in the stream buffer. */
    uint64_t vision_stream_bytes = e->vision_model.max_tensor_bytes;
    for (uint64_t i = 0; i < e->vision_model.n_tensors; i++) {
        const p36_tensor *vt = &e->vision_model.tensors[i];
        if (vt->ndim < 2) continue;
        uint64_t f16_bytes = vt->elements * sizeof(uint16_t);
        if (f16_bytes > vision_stream_bytes) vision_stream_bytes = f16_bytes;
    }
    return vision_stream_bytes;
}
#endif

/* Map and validate the --vision sidecar (GGUF and BCQ language models). */
static bool p36_engine_open_vision(p36_engine *e, const p36_engine_options *opt) {
    model_open(&e->vision_model, opt->vision_path, false);
    p36_str arch = {0}, projector = {0};
    bool has_arch = model_get_string(&e->vision_model, "general.architecture", &arch);
    bool has_proj = model_get_string(&e->vision_model, "clip.projector_type", &projector) ||
                    model_get_string(&e->vision_model, "clip.vision.projector_type", &projector);
    p36_tensor *projection = model_find_tensor(&e->vision_model, "mm.2.weight");
    bool sidecar_ok = false;
    if (has_arch && has_proj && p36_streq(arch, "clip") && projection &&
        (projection->type == P36_TENSOR_F16 || projection->type == P36_TENSOR_F32 ||
         projection->type == P36_TENSOR_Q8_0) &&
        projection->dim[1] == P36_N_EMBD) {
        if (e->variant == P36_VARIANT_INKLING2_LOOP && p36_streq(projector, "inkling2v")) {
            uint32_t patch_size = 20u, merge = 2u, v_embd = 1024u, v_ff = 4096u;
            uint32_t v_layer = 23u, v_head = 16u;
            float v_eps = 1.0e-5f;
            model_get_u32(&e->vision_model, "clip.vision.patch_size", &patch_size);
            model_get_u32(&e->vision_model, "clip.vision.spatial_merge_size", &merge);
            model_get_u32(&e->vision_model, "clip.vision.embedding_length", &v_embd);
            model_get_u32(&e->vision_model, "clip.vision.feed_forward_length", &v_ff);
            model_get_u32(&e->vision_model, "clip.vision.block_count", &v_layer);
            model_get_u32(&e->vision_model, "clip.vision.attention.head_count", &v_head);
            model_get_f32_compat(&e->vision_model, "clip.vision.attention.layer_norm_epsilon", &v_eps);
            if (patch_size > 0 && merge > 0 && v_embd > 0 && v_head > 0 &&
                (v_embd % v_head) == 0 && (v_embd / v_head) <= 128u &&
                v_layer > 0 && v_ff > 0 &&
                projection->dim[0] == v_embd * merge * merge) {
                e->vision_kind = 2u; /* inkling2v */
                e->vision_patch_size = patch_size;
                e->vision_spatial_merge = merge;
                e->vision_n_embd = v_embd;
                e->vision_n_ff = v_ff;
                e->vision_n_layer = v_layer;
                e->vision_n_head = v_head;
                e->vision_ln_eps = v_eps;
                sidecar_ok = true;
            }
        } else if (e->variant != P36_VARIANT_INKLING2_LOOP &&
                   p36_streq(projector, "qwen3vl_merger") &&
                   projection->dim[0] == 4608u) {
            e->vision_kind = 1u; /* qwen3vl */
            sidecar_ok = true;
        }
    }
    if (!sidecar_ok) {
        fprintf(stderr, "p36: vision sidecar does not match the language model\n");
        return false;
    }
#ifdef MADV_RANDOM
    madvise((void *)e->vision_model.map, (size_t)e->vision_model.size, MADV_RANDOM);
#endif
#ifdef MADV_DONTNEED
    if (e->vision_kind != 2u) {
        madvise((void *)e->vision_model.map, (size_t)e->vision_model.size, MADV_DONTNEED);
    }
#endif
#if !defined(P36_NO_GPU)
    if (!hr_transient_projector(e) && e->backend == P36_BACKEND_VULKAN &&
        !p36_gpu_vision_stream_init(hr_projector_bytes(e))) {
        fprintf(stderr, "p36: unable to allocate streamed vision weight buffer\n");
        return false;
    }
#endif
    e->vision_ready = true;
    fprintf(stderr, "p36: vision sidecar mapped from disk: %s\n", opt->vision_path);
    return true;
}

int p36_engine_open(p36_engine **out, const p36_engine_options *opt) {
    p36_engine *e;
    if (!out || !opt || !opt->model_path || !opt->model_path[0]) return 1;
    /* Package 03 reserve. Remove both ways of opening the companion pack
     * before BCQ plans its arena. Never mutate the caller's router options. */
    const char *hr_no_mtp = getenv("HR_RESERVE_NO_MTP");
    p36_engine_options target;
    if (hr_no_mtp) {
        const char *fit = getenv("P36_BCQ_FIT");
        const char *compact = getenv("HR_COMPACT_KV");
        const char *fixed = getenv("P36_BCQ_FIXED_KV");
        const char *tier = getenv("HR_KVTIER");
        const char *blocks = getenv("HR_BCQ_BLOCK_MIB");
        const char *banks = getenv("HR_BCQ_BANKS");
        if (strcmp(hr_no_mtp, "1") || opt->backend != P36_BACKEND_VULKAN ||
            !p36_bcq_is_dir(opt->model_path) || opt->session_count > 1 ||
            opt->quality || opt->ssd_streaming ||
            opt->cache_type_k != P36_KV_CACHE_Q8_0 || opt->cache_type_v != P36_KV_CACHE_Q4_0 ||
            !fit || strcmp(fit, "1") || !compact || strcmp(compact, "1") ||
            !fixed || strcmp(fixed, "0") || !tier || strcmp(tier, "3072,1024,64,128,1") ||
            !blocks || strcmp(blocks, "512") || (banks && strcmp(banks, "0")) ||
            getenv("HR_KVTIER_NO_MTP")) {
            fprintf(stderr, "HR_RESERVE_NO_MTP rejected configuration\n");
            return 1;
        }
        target = *opt;
        target.mtp_path = NULL;
        target.mtp_draft_tokens = 1;
        target.lookup_k = 0;
        opt = &target;
    }
#ifdef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) return 1;
#else
    if (p36_backend_uses_graph(opt->backend) && !p36_gpu_init()) return 1;
#endif
    e = xcalloc(1, sizeof(*e));
    e->model.fd = -1;
    e->mtp_model.fd = -1;
    e->vision_model.fd = -1;
    e->backend = opt->backend;
    e->n_threads = p36_resolve_thread_count(opt->n_threads);
    e->cpu_prefill_cap = opt->prefill_chunk ? opt->prefill_chunk : p36_default_cpu_prefill_cap();
    e->prefill_cap_override = opt->prefill_chunk;
    e->context_size = opt->context_size > 0 ? opt->context_size : 4096;
    e->planned_sessions = opt->session_count > 0 ? (uint32_t)opt->session_count : 1;
    e->cache_type_k = opt->cache_type_k;
    e->cache_type_v = opt->cache_type_v;
    e->power_percent = opt->power_percent > 0 ? opt->power_percent : 100;
    e->quality = opt->quality;
    {
        const char *mmq_contract = getenv("P36_CPU_MMQ_CONTRACT");
        e->cpu_mmq_contract = mmq_contract && mmq_contract[0] && mmq_contract[0] != '0';
    }
    e->ssd_streaming = opt->ssd_streaming;
    e->ssd_streaming_cold = opt->ssd_streaming_cold;
    e->ssd_streaming_full_layers_set = opt->ssd_streaming_full_layers_set;
    e->ssd_streaming_cache_experts = opt->ssd_streaming_cache_experts;
    e->ssd_streaming_full_layers = opt->ssd_streaming_full_layers;
    e->ssd_streaming_cache_bytes = opt->ssd_streaming_cache_bytes;
    e->ssd_streaming_preload_experts = opt->ssd_streaming_preload_experts;
    e->mtp_draft_tokens = opt->mtp_draft_tokens > 0 ? opt->mtp_draft_tokens : 1;
    if (e->mtp_draft_tokens > P36_MTP_MAX_DRAFT) e->mtp_draft_tokens = P36_MTP_MAX_DRAFT;
    e->mtp_margin = opt->mtp_margin >= 0.0f ? opt->mtp_margin : 0.0f;
    e->lookup_order = opt->lookup_order > 0 ? opt->lookup_order : 3;
    e->lookup_k = opt->lookup_k > 0 ? opt->lookup_k : 0;
    {
        /* HR_LOOKUP_K=N overrides --lookup-k (a launcher may pass a fixed --lookup-k 0;
         * the profile env can turn prompt-lookup rows on). HR_LOOKUP_SWITCH=F: rows only while F exists. */
        const char *lk = hr_no_mtp ? NULL : getenv("HR_LOOKUP_K");
        if (lk && lk[0]) e->lookup_k = atoi(lk) > 0 ? atoi(lk) : 0;
    }
    if (e->lookup_k > P36_MTP_MAX_DRAFT) e->lookup_k = P36_MTP_MAX_DRAFT;
    if (opt->directional_steering_file && opt->directional_steering_file[0]) {
        e->directional_steering_file = p36_strdup(opt->directional_steering_file);
    }
    e->directional_steering_attn_scale = opt->directional_steering_attn;
    e->directional_steering_ffn_scale = opt->directional_steering_ffn;
    if (opt->simulate_used_memory_bytes != 0 &&
        !p36_ssd_memory_lock_acquire(&e->simulated_memory,
                                     opt->simulate_used_memory_bytes)) {
        p36_engine_close(e);
        return 1;
    }
    if (p36_bcq_is_dir(opt->model_path)) {
        if (opt->directional_steering_file && opt->directional_steering_file[0]) {
            fprintf(stderr, "p36: --directional-steering is not supported for BCQ models\n");
            p36_engine_close(e);
            return 1;
        }
        const char *tmpl_opt = opt->chat_template;
        if (!tmpl_opt || !tmpl_opt[0]) tmpl_opt = getenv("P36_CHAT_TEMPLATE");
        if (tmpl_opt && tmpl_opt[0] &&
            strcasecmp(tmpl_opt, "off") != 0 &&
            strcasecmp(tmpl_opt, "none") != 0 &&
            strcasecmp(tmpl_opt, "false") != 0 &&
            strcasecmp(tmpl_opt, "0") != 0 &&
            strcasecmp(tmpl_opt, "default") != 0) {
            size_t tlen = 0;
            char *buf = bcq_read_file(tmpl_opt, &tlen);
            if (!buf || tlen == 0) {
                free(buf);
                fprintf(stderr, "p36: failed to open chat template %s\n", tmpl_opt);
                p36_engine_close(e);
                return 1;
            }
            char err[256] = {0};
            if (!p36_jinja_validate(buf, err, sizeof(err))) {
                free(buf);
                fprintf(stderr, "p36: invalid chat template in %s: %s\n",
                        tmpl_opt, err[0] ? err : "validation failed");
                p36_engine_close(e);
                return 1;
            }
            e->chat_template = buf;
        }
        if (!p36_bcq_engine_load(e, opt) ||
            (opt->vision_path && opt->vision_path[0] && !p36_engine_open_vision(e, opt))) {
            p36_engine_close(e);
            return 1;
        }
        *out = e;
        return 0;
    }
    model_open(&e->model, opt->model_path, p36_backend_uses_graph(opt->backend));
    {
        p36_str name = {0};
        if (model_get_string(&e->model, "general.name", &name)) {
            e->kat_coder = p36_str_contains(name, "KAT Coder") ||
                           p36_str_contains(name, "KAT-Coder");
        }
        float v = 0.0f;
        if (model_get_f32_compat(&e->model, "general.sampling.temp", &v) &&
            isfinite(v) && v >= 0.0f && v <= 100.0f) {
            e->sampling_temp = v;
            e->sampling_temp_set = true;
        }
        if (model_get_f32_compat(&e->model, "general.sampling.top_k", &v) &&
            isfinite(v) && v >= 0.0f && v <= 1000000.0f) {
            e->sampling_top_k = (int)v;
            e->sampling_top_k_set = true;
        }
        if (model_get_f32_compat(&e->model, "general.sampling.top_p", &v) &&
            isfinite(v) && v >= 0.0f && v <= 1.0f) {
            e->sampling_top_p = v;
            e->sampling_top_p_set = true;
        }
        if (model_get_f32_compat(&e->model, "general.sampling.min_p", &v) &&
            isfinite(v) && v >= 0.0f && v <= 1.0f) {
            e->sampling_min_p = v;
            e->sampling_min_p_set = true;
        }
    }
    {
        const char *tmpl_opt = opt->chat_template;
        if (!tmpl_opt || !tmpl_opt[0]) tmpl_opt = getenv("P36_CHAT_TEMPLATE");
        if (tmpl_opt && tmpl_opt[0] &&
            strcasecmp(tmpl_opt, "off") != 0 &&
            strcasecmp(tmpl_opt, "none") != 0 &&
            strcasecmp(tmpl_opt, "false") != 0 &&
            strcasecmp(tmpl_opt, "0") != 0 &&
            strcasecmp(tmpl_opt, "default") != 0) {
            FILE *fp = fopen(tmpl_opt, "rb");
            if (!fp) {
                fprintf(stderr, "p36: failed to open chat template %s: %s\n",
                        tmpl_opt, strerror(errno));
                p36_engine_close(e);
                return 1;
            }
            if (fseek(fp, 0, SEEK_END) != 0) {
                fclose(fp);
                fprintf(stderr, "p36: failed to seek chat template %s\n", tmpl_opt);
                p36_engine_close(e);
                return 1;
            }
            long fsize = ftell(fp);
            if (fsize <= 0 || fsize > 1024 * 1024 || fseek(fp, 0, SEEK_SET) != 0) {
                fclose(fp);
                fprintf(stderr, "p36: invalid chat template size in %s\n", tmpl_opt);
                p36_engine_close(e);
                return 1;
            }
            char *buf = xmalloc((size_t)fsize + 1);
            size_t nread = fread(buf, 1, (size_t)fsize, fp);
            fclose(fp);
            buf[nread] = '\0';
            char err[256] = {0};
            if (!p36_jinja_validate(buf, err, sizeof(err))) {
                free(buf);
                fprintf(stderr, "p36: invalid chat template in %s: %s\n",
                        tmpl_opt, err[0] ? err : "validation failed");
                p36_engine_close(e);
                return 1;
            }
            e->chat_template = buf;
        }
    }
    config_validate_model(&e->model);
    hadamard_parse(&e->model);
    e->variant = g_p36_shape.variant;
    if (!p36_load_directional_steering(e)) {
        p36_engine_close(e);
        return 1;
    }
    if (opt->vision_path && opt->vision_path[0] && !p36_engine_open_vision(e, opt)) {
        p36_engine_close(e);
        return 1;
    }
    if (P36_MODEL_DENSE && e->ssd_streaming) {
        fprintf(stderr, "p36: Qwen3.6 27B dense does not use expert SSD streaming\n");
        p36_engine_close(e);
        return 1;
    }
    vocab_load(&e->vocab, &e->model);
    weights_bind(&e->weights, &e->model);
    if (e->variant == P36_VARIANT_QWEN4EXP && !p36_qwen4_open_ple(&e->model, opt->model_path)) {
        p36_engine_close(e);
        return 1;
    }
    if (P36_MODEL_DENSE && getenv("P36_DUMP_DENSE_TYPES")) {
        uint64_t iq4_xs_tensors = 0;
        uint64_t iq4_xs_bytes = 0;
        uint64_t iq4_xs_blocks = 0;
        for (uint32_t il = 0; il < P36_N_LAYER; ++il) {
            const p36_layer_weights *l = &e->weights.layer[il];
            if (l->kind == P36_LAYER_FULL_ATTN) {
                fprintf(stderr,
                        "p36: dense layer %u kind=attention q=%s k=%s v=%s o=%s ffn_gate=%s ffn_up=%s ffn_down=%s\n",
                        il, tensor_type_name(l->attn_q->type),
                        tensor_type_name(l->attn_k->type),
                        tensor_type_name(l->attn_v->type),
                        tensor_type_name(l->attn_output->type),
                        tensor_type_name(l->ffn_gate_shexp->type),
                        tensor_type_name(l->ffn_up_shexp->type),
                        tensor_type_name(l->ffn_down_shexp->type));
            } else {
                fprintf(stderr,
                        "p36: dense layer %u kind=recurrent qkv=%s z=%s beta=%s alpha=%s o=%s ffn_gate=%s ffn_up=%s ffn_down=%s\n",
                        il, tensor_type_name(l->attn_qkv->type),
                        tensor_type_name(l->attn_gate->type),
                        tensor_type_name(l->ssm_beta->type),
                        tensor_type_name(l->ssm_alpha->type),
                        tensor_type_name(l->ssm_out->type),
                        tensor_type_name(l->ffn_gate_shexp->type),
                        tensor_type_name(l->ffn_up_shexp->type),
                        tensor_type_name(l->ffn_down_shexp->type));
            }
        }
        for (uint64_t it = 0; it < e->model.n_tensors; ++it) {
            const p36_tensor *t = &e->model.tensors[it];
            if (t->type != P36_TENSOR_IQ4_XS) continue;
            iq4_xs_tensors++;
            iq4_xs_bytes += t->bytes;
            iq4_xs_blocks += t->elements / P36_QK_K;
        }
        fprintf(stderr,
                "p36: dense IQ4_XS tensors=%" PRIu64 " bytes=%" PRIu64
                " blocks=%" PRIu64 " exact-scale-expanded-bytes=%" PRIu64
                " delta=%" PRIu64 "\n",
                iq4_xs_tensors, iq4_xs_bytes, iq4_xs_blocks,
                iq4_xs_bytes + iq4_xs_blocks * 2u,
                iq4_xs_blocks * 2u);
    }
    if (e->ssd_streaming && !p36_backend_supports_ssd_streaming(e->backend)) {
        fprintf(stderr,
                "p36: --ssd-streaming requires a Vulkan GPU graph backend\n");
        p36_engine_close(e);
        return 1;
    }
    if (e->variant == P36_VARIANT_INKLING2_LOOP) {
        if (!p36_inkling2_init_engine(e)) {
            p36_engine_close(e);
            return 1;
        }
    } else {
        e->routed_quant_bits = p36_quant_bits_from_type(
            P36_MODEL_DENSE ? e->weights.layer[0].ffn_gate_shexp->type :
                              e->weights.layer[0].ffn_gate_exps->type);
        e->expert_weights_scale = 1.0f;
        if (!model_get_f32_compat(&e->model, "qwen35moe.expert_weights_scale", &e->expert_weights_scale))
            model_get_f32_compat(&e->model, "clover_moe.expert_weights_scale", &e->expert_weights_scale);
    }
    e->mtp_expert_weights_scale = e->expert_weights_scale;
    if (e->variant == P36_VARIANT_CLOVER_35B_A3B) {
        uint32_t bs = 32;
        model_get_u32(&e->model, "clover_moe.block_size", &bs);
        e->clover_block_size = bs ? bs : 32;
        e->clover_mask_token_id = 151669;
        e->clover_coreset_enabled = true;
        e->clover_coreset_top_p = 0.9f;
        model_get_f32_compat(&e->model, "clover_moe.moe_block_coreset_top_p", &e->clover_coreset_top_p);
    }
    if (opt->mtp_path && opt->mtp_path[0]) {
        if (P36_MODEL_DENSE) {
            fprintf(stderr, "p36: Qwen3.6 27B dense does not support a MoE MTP model\n");
            p36_engine_close(e);
            return 1;
        }
        if (!p36_backend_uses_graph(opt->backend)) {
            fprintf(stderr, "p36: --mtp requires a GPU graph backend\n");
            p36_engine_close(e);
            return 1;
        }
#ifdef P36_NO_GPU
        fprintf(stderr, "p36: --mtp is not available in CPU-only builds\n");
        p36_engine_close(e);
        return 1;
#else
        model_open(&e->mtp_model, opt->mtp_path, true);
        mtp_weights_bind(&e->mtp_weights, &e->mtp_model, &e->model);
        model_get_f32_compat(&e->mtp_model, "qwen35moe.expert_weights_scale", &e->mtp_expert_weights_scale);
        e->mtp_ready = true;
        fprintf(stderr, "p36: MTP support model loaded: %s (draft=%d)\n",
                opt->mtp_path,
                e->mtp_draft_tokens);
#endif
    } else if (P36_MODEL_DENSE && e->mtp_draft_tokens > 1 &&
               p36_backend_uses_graph(opt->backend) &&
               tensor_by_namef(&e->model, "blk.%u.nextn.eh_proj.weight", P36_N_LAYER) &&
               tensor_by_namef(&e->model, "blk.%u.nextn.eh_proj.weight", P36_N_LAYER)->bytes != 0) {
#ifndef P36_NO_GPU
        e->mtp_model = e->model;
        e->mtp_model.owned = false;
        mtp_weights_bind_dense(&e->mtp_weights, &e->model);
        e->mtp_ready = true;
        fprintf(stderr, "p36: in-file MTP head bound (blk.%u nextn), draft=%d\n",
                P36_N_LAYER,
                e->mtp_draft_tokens);
#endif
    }
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_set_quality(opt->quality);
        p36_gpu_set_dense_model(P36_MODEL_DENSE);
        p36_gpu_set_recurrent_gate_sigmoid(e->variant == P36_VARIANT_QWEN4EXP);
        p36_gpu_set_recurrent_group_interleaved(0);
        p36_gpu_set_ssd_streaming(e->ssd_streaming);
        if (!p36_engine_configure_streaming_auto_cache(e)) {
            p36_engine_close(e);
            return 1;
        }
        if (e->ssd_streaming_full_layers > P36_N_LAYER) {
            fprintf(stderr, "p36: --ssd-streaming-full-layers must be between 0 and %u\n",
                    P36_N_LAYER);
            p36_engine_close(e);
            return 1;
        }
        if (e->ssd_streaming && e->ssd_streaming_full_layers != 0) {
            uint32_t reserve = 0;
            uint64_t resident_bytes = 0;
            if (!p36_streaming_full_layer_budget(&e->weights,
                                                  e->ssd_streaming_full_layers,
                                                  &reserve,
                                                  &resident_bytes)) {
                fprintf(stderr, "p36: SSD streaming full-layer byte accounting failed\n");
                p36_engine_close(e);
                return 1;
            }
            if ((uint64_t)reserve + P36_N_EXPERT > e->ssd_streaming_cache_experts) {
                uint32_t old = e->ssd_streaming_full_layers;
                e->ssd_streaming_full_layers = e->ssd_streaming_cache_experts > P36_N_EXPERT ?
                    (e->ssd_streaming_cache_experts - P36_N_EXPERT) / P36_N_EXPERT : 0;
                if (!p36_streaming_full_layer_budget(&e->weights, e->ssd_streaming_full_layers,
                                                      &reserve, &resident_bytes)) {
                    p36_engine_close(e);
                    return 1;
                }
                fprintf(stderr, "p36: SSD full layers reduced %u -> %u for runtime headroom\n",
                        old, e->ssd_streaming_full_layers);
            }
            e->ssd_streaming_cache_experts -= (uint32_t)reserve;
            fprintf(stderr,
                    "p36: SSD streaming keeps %u full routed layers resident "
                    "(%.2f GiB); dynamic cache %u experts\n",
                    e->ssd_streaming_full_layers,
                    (double)resident_bytes / 1073741824.0,
                    e->ssd_streaming_cache_experts);
        } else if (e->ssd_streaming && e->ssd_streaming_full_layers_set) {
            fprintf(stderr, "p36: SSD streaming full resident layers disabled\n");
        }
        p36_gpu_set_streaming_full_layers(e->ssd_streaming ?
                                          e->ssd_streaming_full_layers : 0);
        p36_gpu_set_streaming_expert_cache_budget(e->ssd_streaming_cache_experts);
        if (e->ssd_streaming) {
            uint64_t slab_gate_bytes = 0, slab_up_bytes = 0;
            uint64_t slab_down_bytes = 0, slab_expert_bytes = 0;
            if (p36_streaming_routed_expert_layout(
                    &e->weights, &slab_gate_bytes, &slab_up_bytes,
                    &slab_down_bytes, &slab_expert_bytes)) {
                p36_gpu_set_streaming_expert_cache_layout(
                    slab_gate_bytes, slab_up_bytes, slab_down_bytes);
                uint32_t routed = 0;
                for (uint32_t il = 0; il < P36_N_LAYER; il++) {
                    const p36_layer_weights *l = &e->weights.layer[il];
                    if (!l->ffn_gate_exps || !l->ffn_up_exps || !l->ffn_down_exps) continue;
                    routed++;
                }
                uint32_t cache_floor = 2u * routed * P36_N_EXPERT_USED;
                if (e->ssd_streaming_cache_experts < cache_floor) {
                    fprintf(stderr,
                            "p36: WARNING: SSD streaming cache has %u experts; %u are recommended to retain two decode routes per cacheable layer\n",
                            e->ssd_streaming_cache_experts, cache_floor);
                }
            }
        }
        if (!p36_vulkan_set_model_spans(e) ||
            !p36_gpu_set_model_fd(e->model.fd)) {
            p36_engine_close(e);
            return 1;
        }
        p36_vulkan_prewarm_weights(e);
        if (!p36_gpu_finish_model_cache()) {
            p36_engine_close(e);
            return 1;
        }
        if (!p36_engine_seed_streaming_expert_cache(e)) {
            p36_engine_close(e);
            return 1;
        }
    }
#endif
    *out = e;
    return 0;
}

void p36_engine_close(p36_engine *e) {
    if (!e) return;
#ifndef P36_NO_GPU
    p36_gpu_tensor_free(e->vision_gpu_buf);
    free(e->vision_gpu_offsets);
    p36_gpu_tensor_free(e->directional_steering_gpu);
    p36_gpu_tensor_free(e->session_batch_logits);
    p36_inkling2_batch_free(e);
    if (p36_backend_uses_graph(e->backend)) p36_gpu_cleanup();
#endif
    free(e->directional_steering_dirs);
    vocab_free(&e->vocab);
    model_close(&e->vision_model);
    model_close(&e->mtp_model);
    model_close(&e->model);
    model_close(&g_p36_qwen4.ple_model);
    free(e->directional_steering_file);
    free(e->chat_template);
    free(e->ink_hparams);
    free(e->ink_weights);
    p36_ssd_memory_lock_release(&e->simulated_memory);
    free(e);
}

void p36_engine_summary(p36_engine *e) {
    if (!e) return;
    model_summary(&e->model);
}

bool p36_engine_has_vision(p36_engine *e) {
    return e && e->vision_ready;
}

void p36_vision_embedding_free(p36_vision_embedding *embedding) {
    if (!embedding) return;
    free(embedding->data);
    memset(embedding, 0, sizeof(*embedding));
}

/* With a single row or column the RoPE shift would be zero. Subsequent
 * Qwen4 text would use sparse keys that image rows never populated. */
static bool p36_vision_grid_supported(const p36_engine *e, const p36_vision_embedding *image,
                                      char *err, size_t errlen) {
    if (e->variant == P36_VARIANT_QWEN4EXP &&
        (image->grid_width == 1 || image->grid_height == 1)) {
        if (err && errlen) snprintf(err, errlen, "Qwen4 requires at least a 2x2 image token grid");
        return false;
    }
    return true;
}

static int p36_engine_vision_encode(p36_engine *e, p36_image *image,
                                    p36_vision_embedding *out,
                                    char *err, size_t errlen) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!e || !e->vision_ready) {
        if (err && errlen) snprintf(err, errlen, "vision is not enabled; pass --vision FILE");
        return 0;
    }
    if (!p36_engine_uses_vulkan_runtime(e)) {
        if (err && errlen) snprintf(err, errlen, "vision requires the Vulkan backend");
        return 0;
    }
#ifndef P36_NO_GPU
    /* The server serializes sidecar encodes. Cache hits bypass this path. */
    const bool transient = hr_transient_projector(e);
    if (transient) {
        uint64_t vision_stream_bytes = hr_projector_bytes(e);
        p36_gpu_trim_scratch();
        if (!p36_gpu_vision_stream_init(vision_stream_bytes)) {
            if (err && errlen) snprintf(err, errlen, "cannot allocate vision stream buffer");
            return 0;
        }
        fprintf(stderr, "HR_VISION_TIER transient stream bytes=%llu\n",
                (unsigned long long)vision_stream_bytes);
    }
#endif
    int encoded = p36_vision_encode_image(e, image, out, err, errlen);
#ifndef P36_NO_GPU
    if (transient) {
        p36_gpu_vision_stream_init(0);
        p36_gpu_trim_scratch();
    }
#endif
    if (!encoded) return 0;
    if (!p36_vision_grid_supported(e, out, err, errlen)) {
        p36_vision_embedding_free(out);
        return 0;
    }
    return 1;
}

int p36_engine_vision_encode_file(p36_engine *e, const char *path,
                                  p36_vision_embedding *out,
                                  char *err, size_t errlen) {
    p36_image image = {0};
    if (!p36_image_decode_file(&image, path, err, errlen)) return 0;
    int ok = p36_engine_vision_encode(e, &image, out, err, errlen);
    p36_image_free(&image);
    return ok;
}

int p36_engine_vision_encode_memory(p36_engine *e,
                                    const uint8_t *data, size_t len,
                                    p36_vision_embedding *out,
                                    char *err, size_t errlen) {
    p36_image image = {0};
    if (!p36_image_decode_memory(&image, data, len, err, errlen)) return 0;
    int ok = p36_engine_vision_encode(e, &image, out, err, errlen);
    p36_image_free(&image);
    return ok;
}

int p36_prompt_append_vision(p36_engine *e, p36_tokens *prompt,
                             p36_vision_span *span,
                             p36_vision_embedding *embedding,
                             char *err, size_t errlen) {
    if (!e || !prompt || !span || !embedding || !embedding->data ||
        !embedding->token_count || e->vocab.vision_start_id < 0 ||
        e->vocab.vision_end_id < 0 || e->vocab.image_pad_id < 0) {
        if (err && errlen) snprintf(err, errlen, "invalid vision prompt");
        return 0;
    }
    p36_tokens_push(prompt, e->vocab.vision_start_id);
    span->token_start = (uint32_t)prompt->len;
    for (uint32_t i = 0; i < embedding->token_count; i++)
        p36_tokens_push(prompt, e->vocab.image_pad_id);
    p36_tokens_push(prompt, e->vocab.vision_end_id);
    span->embedding = *embedding;
    memset(embedding, 0, sizeof(*embedding));
    return 1;
}

int p36_engine_embd_dim(p36_engine *e) {
    return e ? (int)P36_N_EMBD : 0;
}

int p36_engine_vocab_size(p36_engine *e) {
    return e ? e->vocab.n_vocab : 0;
}

int p36_engine_power(p36_engine *e) {
    return e && e->power_percent > 0 ? e->power_percent : 100;
}

int p36_engine_set_power(p36_engine *e, int power_percent) {
    if (!e || power_percent < 1 || power_percent > 100) return 1;
    e->power_percent = power_percent;
    return 0;
}

const char *p36_engine_model_name(p36_engine *e) {
    if (e && e->model.is_bcq && e->model.bcq_model_name) return e->model.bcq_model_name;
    if (e && e->kat_coder) return "kat-coder-v2.5-dev";
    if (e && e->variant == P36_VARIANT_27B) return "qwen3.6-27b";
    if (e && e->variant == P36_VARIANT_CLOVER_35B_A3B) return "clover-35b-a3b";
    if (e && e->variant == P36_VARIANT_INKLING2_LOOP) return "inkling-2-mini";
    if (e && e->variant == P36_VARIANT_QWEN4EXP) return "qwen4-35b-a3b";
    return "qwen3.6-35b-a3b";
}

int p36_engine_model_id(p36_engine *e) {
    if (e && e->kat_coder) return 2;
    if (e && e->variant == P36_VARIANT_CLOVER_35B_A3B) return 4;
    if (e && e->variant == P36_VARIANT_INKLING2_LOOP) return 5;
    return e && e->variant == P36_VARIANT_27B ? 3 : 1;
}

uint32_t p36_engine_prefill_chunk(p36_engine *e) {
    if (!e) return 0;
#ifndef P36_NO_GPU
    if (p36_engine_uses_vulkan_runtime(e)) return p36_engine_gpu_prefill_cap(e);
#endif
    return e->cpu_prefill_cap;
}

bool p36_engine_is_qwen38(p36_engine *e) {
    return e && e->variant == P36_VARIANT_27B;
}

bool p36_engine_is_kat_coder(p36_engine *e) {
    return e && e->kat_coder;
}

bool p36_engine_is_inkling2(p36_engine *e) {
    return e && e->variant == P36_VARIANT_INKLING2_LOOP;
}

const char *p36_engine_chat_template(p36_engine *e) {
    return e ? e->chat_template : NULL;
}

void p36_engine_sampling_defaults(p36_engine *e, float *temperature,
                                  int *top_k, float *top_p, float *min_p) {
    if (!temperature || !top_k || !top_p || !min_p) return;
    *temperature = P36_DEFAULT_TEMPERATURE;
    *top_k = 0;
    *top_p = P36_DEFAULT_TOP_P;
    *min_p = P36_DEFAULT_MIN_P;
    if (!e) return;
    if (e->variant == P36_VARIANT_CLOVER_35B_A3B) {
        *temperature = 0.0f;
        *top_k = 1;
        *top_p = 1.0f;
        *min_p = 0.0f;
    } else if (e->kat_coder) {
        *temperature = 0.7f;
        *top_k = 20;
        *top_p = 0.8f;
        *min_p = 0.05f;
    }
    if (e->sampling_temp_set) *temperature = e->sampling_temp;
    if (e->sampling_top_k_set) *top_k = e->sampling_top_k;
    if (e->sampling_top_p_set) *top_p = e->sampling_top_p;
    if (e->sampling_min_p_set) *min_p = e->sampling_min_p;
}

int p36_inspect_model(const char *model_path) {
    p36_engine *e = NULL;
    p36_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = P36_BACKEND_CPU;
    if (p36_engine_open(&e, &opt) != 0) return 1;
    p36_engine_summary(e);
    p36_engine_close(e);
    return 0;
}

void p36_engine_dump_tokens(p36_engine *e, const p36_tokens *tokens) {
    if (!e || !tokens) return;
    dump_tokens_fp(stdout, &e->vocab, tokens);
}

int p36_dump_text_tokenization(const char *model_path, const char *text, FILE *fp) {
    p36_engine *e = NULL;
    p36_engine_options opt;
    p36_tokens tokens = {0};
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model_path;
    opt.backend = P36_BACKEND_CPU;
    if (!fp) fp = stdout;
    if (p36_engine_open(&e, &opt) != 0) return 1;
    p36_tokenize_text(e, text ? text : "", &tokens);
    dump_tokens_fp(fp, &e->vocab, &tokens);
    p36_tokens_free(&tokens);
    p36_engine_close(e);
    return 0;
}

static int p36_unsupported_runtime(char *err, size_t errlen) {
    if (err && errlen) snprintf(err, errlen, "Qwen inference/session path is not wired on the new baseline yet");
    return 1;
}

int p36_engine_generate_argmax(p36_engine *e, const p36_tokens *prompt,
                               int n_predict, int ctx_size,
                               p36_token_emit_fn emit,
                               p36_generation_done_fn done,
                               void *emit_ud,
                               p36_session_progress_fn progress,
                               void *progress_ud) {
    p36_session *s = NULL;
    char err[160] = {0};
    int eos;
    int generated = 0;
    double t_prefill0;
    double t_prefill1;
    double t_decode0;
    double t_decode1;
    int rc = 1;
    if (!e || !prompt || n_predict < 0 || ctx_size <= 0) return 1;
    if (p36_session_create(&s, e, ctx_size) != 0 || !s) return 1;
    p36_session_set_progress(s, progress, progress_ud);
    t_prefill0 = p36_now_sec();
    if (p36_session_sync(s, prompt, err, sizeof(err)) != 0) goto done;
    t_prefill1 = p36_now_sec();
    eos = p36_token_eos(e);
#ifndef P36_NO_GPU
    const bool prof_decode = getenv("P36_VK_PROF_DECODE") != NULL;
    if (prof_decode) p36_gpu_prof_reset();
#endif
    t_decode0 = p36_now_sec();
    int room = p36_session_ctx(s) - p36_session_pos(s);
    int max_tokens = room <= 1 ? 0 : n_predict;
    if (max_tokens > room - 1) max_tokens = room - 1;
    for (int i = 0; i < max_tokens; i++) {
        int token = p36_session_argmax(s);
        if (token < 0) goto done;
        token = p36_session_eos_to_think_close(s, token);
        if (token == eos) break;
        if (emit) emit(emit_ud, token);
        if (p36_session_eval(s, token, err, sizeof(err)) != 0) goto done;
        generated++;
    }
    t_decode1 = p36_now_sec();
#ifndef P36_NO_GPU
    if (prof_decode) p36_gpu_prof_report("decode");
#endif
    if (done) done(emit_ud);
    p36_log(stderr,
            P36_LOG_TIMING,
            "p36: prefill: %.2f t/s, generation: %.2f t/s\n",
            t_prefill1 > t_prefill0 ? (double)prompt->len / (t_prefill1 - t_prefill0) : 0.0,
            t_decode1 > t_decode0 ? (double)generated / (t_decode1 - t_decode0) : 0.0);
    rc = 0;
done:
    if (rc != 0 && err[0]) fprintf(stderr, "p36: %s\n", err);
    p36_session_free(s);
    return rc;
}

int p36_engine_head_test(p36_engine *e, const p36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int p36_engine_first_token_test(p36_engine *e, const p36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int p36_engine_vulkan_graph_test(p36_engine *e, const p36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int p36_engine_vulkan_graph_full_test(p36_engine *e, const p36_tokens *prompt) {
    (void)e;
    (void)prompt;
    return 1;
}

int p36_engine_vulkan_graph_prompt_test(p36_engine *e, const p36_tokens *prompt, int ctx_size) {
    (void)e;
    (void)prompt;
    (void)ctx_size;
    return 1;
}

int p36_engine_debug_tensor_row(p36_engine *e, const char *tensor_name, uint64_t row, float *dst, uint32_t n) {
    p36_tensor *t;
    if (!e || !tensor_name || !dst) return 1;
    t = model_find_tensor(&e->model, tensor_name);
    if (!t) return 1;
    return p36_tensor_row_to_float(&e->model, t, row, dst, n) ? 0 : 1;
}

int p36_engine_debug_first_tensor_of_type(p36_engine *e, uint32_t type, char *name, size_t name_cap, uint32_t *n) {
    if (!e || !name || name_cap == 0) return 1;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        p36_tensor *t = &e->model.tensors[i];
        if (t->type != type || t->ndim == 0 || t->dim[0] == 0) continue;
        if (t->name.len + 1 > name_cap) return 1;
        memcpy(name, t->name.ptr, t->name.len);
        name[t->name.len] = '\0';
        if (n) *n = (uint32_t)t->dim[0];
        return 0;
    }
    return 1;
}

int p36_engine_debug_tensor_of_type_at(p36_engine *e, uint32_t type, uint32_t ordinal,
                                       char *name, size_t name_cap,
                                       uint32_t *in_dim, uint32_t *out_dim) {
    uint32_t seen = 0;
    if (!e || !name || name_cap == 0) return 1;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        p36_tensor *t = &e->model.tensors[i];
        if (t->type != type || t->ndim == 0 || t->dim[0] == 0) continue;
        if (seen++ != ordinal) continue;
        if (t->name.len + 1 > name_cap) return 1;
        memcpy(name, t->name.ptr, t->name.len);
        name[t->name.len] = '\0';
        if (in_dim) *in_dim = (uint32_t)t->dim[0];
        if (out_dim) *out_dim = t->ndim > 1 ? (uint32_t)t->dim[1] : 1u;
        return 0;
    }
    return 1;
}

uint32_t p36_engine_debug_count_tensors_of_type(p36_engine *e, uint32_t type) {
    uint32_t n = 0;
    if (!e) return 0;
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        p36_tensor *t = &e->model.tensors[i];
        if (t->type != type || t->ndim == 0 || t->dim[0] == 0) continue;
        n++;
    }
    return n;
}

int p36_engine_debug_tensor_row_packed(p36_engine *e, const char *tensor_name, uint64_t row,
                                       void *dst, uint64_t dst_cap,
                                       uint64_t *row_bytes, uint32_t *type, uint32_t *n) {
    p36_tensor *t;
    uint64_t got_row_bytes;
    uint64_t row_count;
    const uint8_t *src;
    if (!e || !tensor_name) return 1;
    t = model_find_tensor(&e->model, tensor_name);
    if (!t || t->ndim == 0) return 1;
    row_count = t->elements / t->dim[0];
    if (row >= row_count || !tensor_nbytes(t->type, t->dim[0], &got_row_bytes)) return 1;
    if (row_bytes) *row_bytes = got_row_bytes;
    if (type) *type = t->type;
    if (n) *n = (uint32_t)t->dim[0];
    if (!dst) return 0;
    if (dst_cap < got_row_bytes) return 1;
    src = e->model.map + t->abs_offset + row * got_row_bytes;
    memcpy(dst, src, (size_t)got_row_bytes);
    return 0;
}

int p36_session_create(p36_session **out, p36_engine *e, int ctx_size) {
    p36_session *s;
    if (!out || !e || ctx_size <= 0 || ctx_size > P36_CONTEXT_ALLOC_MAX) return 1;
    uint64_t reserved = 0;
#ifndef P36_NO_GPU
    if (!p36_streaming_reserve_session(e, ctx_size, &reserved)) {
        fprintf(stderr, "p36: requested context leaves insufficient SSD streaming memory\n");
        return 1;
    }
#endif
    s = xcalloc(1, sizeof(*s));
    s->reserved_context_bytes = reserved;
    s->engine = e;
    s->ctx_size = ctx_size;
    s->logits = xmalloc((size_t)P36_N_VOCAB * sizeof(*s->logits));
    s->sample_probs = xmalloc((size_t)P36_N_VOCAB * sizeof(*s->sample_probs));
    memset(s->logits, 0, (size_t)P36_N_VOCAB * sizeof(*s->logits));
    s->logits_host_valid = true;
    s->gpu_top2_valid = false;
    if (p36_engine_uses_vulkan_runtime(e)) {
#ifdef P36_NO_GPU
        s->runtime = NULL;
#else
        s->runtime = p36_vulkan_runtime_create(ctx_size,
                                               p36_engine_gpu_prefill_cap(e),
                                               e->mtp_ready,
                                               e->lookup_k > 1 || e->variant == P36_VARIANT_CLOVER_35B_A3B,
                                               e->quality,
                                               e->ssd_streaming,
                                               e->cache_type_k,
                                               e->cache_type_v);
        if (s->runtime) {
            ((p36_vulkan_runtime *)s->runtime)->clover_block_size =
                e->clover_block_size ? e->clover_block_size : 32u;
            if (e->variant == P36_VARIANT_INKLING2_LOOP) p36_inkling2_warm_f16_weights(e);
        }
#endif
    } else {
        s->runtime = p36_cpu_runtime_create(ctx_size,
                                            e->cpu_prefill_cap,
                                            e->cache_type_k,
                                            e->cache_type_v);
    }
    if (!s->runtime) {
        free(s->logits);
        free(s->sample_probs);
        free(s->mtp_logits);
        free(s->vision_spans);
        free(s);
        return 1;
    }
    if (e->mtp_ready) {
        s->mtp_logits = xmalloc((size_t)P36_N_VOCAB * sizeof(*s->mtp_logits));
        memset(s->mtp_logits, 0, (size_t)P36_N_VOCAB * sizeof(*s->mtp_logits));
        s->mtp_draft_token = -1;
    }
    p36_session_reset_runtime(s);
    e->session_bytes += reserved;
    e->live_sessions++;
    *out = s;
    return 0;
}

