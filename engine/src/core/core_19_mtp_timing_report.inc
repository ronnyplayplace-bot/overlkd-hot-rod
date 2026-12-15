#ifndef P36_NO_GPU
static void p36_mtp_timing_report(uint32_t pos, const char *exit_reason,
                                  int verify_n, int commit_n, int n_draft,
                                  double c0, double c_fwd, double c_draft,
                                  double c_snap, double c_verify, double c_commit,
                                  uint64_t r0, uint64_t f0) {
    fprintf(stderr,
            "p36: mtp cycle pos=%u %-12s verify_n=%d commit_n=%d drafts=%d "
            "fwd=%.2f draft=%.2f snap=%.2f verify=%.2f commit=%.2f total=%.2f ms "
            "read_kb=%.0f drains=%" PRIu64 "\n",
            pos, exit_reason ? exit_reason : "-", verify_n, commit_n, n_draft,
            (c_fwd - c0) * 1000.0, (c_draft - c_fwd) * 1000.0,
            (c_snap - c_draft) * 1000.0, (c_verify - c_snap) * 1000.0,
            (c_commit - c_verify) * 1000.0, (c_commit - c0) * 1000.0,
            (double)(p36_gpu_read_bytes() - r0) / 1024.0,
            p36_gpu_read_flushes() - f0);
}

/* Shared speculative commit: verify[] has just been forwarded as one batch
 * from start_pos, with row_tops[i] the argmax predicted after verify[i].
 * Accepts the longest prefix the target agrees with, leaves the KV frontier
 * and s->logits consistent with that prefix, and pushes it into the
 * checkpoint.  Both draft sources (MTP head, prompt lookup) end here so the
 * accept/rollback numerics exist once.  Returns 1 + commit_n, or -1. */
static int p36_spec_commit_tokens(p36_session *s, const int *verify, int verify_n,
                                  uint32_t start_pos, const int *row_tops,
                                  int eos_token, int *accepted,
                                  char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int commit_n = 1;
    if (!rt) return -1;

    for (int i = 1; i < verify_n; i++) {
        if (row_tops[i - 1] != verify[i]) break;
        commit_n++;
    }
    for (int i = 0; i < commit_n; i++) {
        if (verify[i] == eos_token) {
            commit_n = i + 1;
            break;
        }
    }

    if (commit_n == verify_n) {
        /* Full accept: the verify pass already ran every committed token's
         * forward and left the last row's logits in s->logits; adopting its
         * KV/recurrent frontier makes the replay free. */
        if (!p36_vulkan_update_last_h(rt, (uint32_t)verify_n - 1u)) {
            if (err && errlen)
                snprintf(err, errlen, "spec frontier adopt failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    } else if (!p36_vulkan_spec_commit_partial(s, (uint32_t)commit_n)) {
        if (!p36_vulkan_spec_frontier_restore(rt)) {
            if (err && errlen)
                snprintf(err, errlen, "spec rollback failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
        /* Replay the accepted prefix as one batch; refreshes s->logits
         * and last_h from the last accepted row. */
        bool replay;
        p36_gpu_set_micro_batch(true);
        replay = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n, start_pos, true);
        p36_gpu_set_micro_batch(false);
        if (!replay) {
            if (err && errlen)
                snprintf(err, errlen, "spec accepted-prefix replay failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    }

    for (int i = 0; i < commit_n; i++) {
        accepted[1 + i] = verify[i];
        p36_tokens_push(&s->checkpoint, verify[i]);
    }
    s->checkpoint_valid = true;
    p36_mtp_stats_add(verify_n, commit_n, commit_n == verify_n);
    return 1 + commit_n;
}

/* Commit an already-verified prefix of length `commit_n` (1 <= commit_n <= verify_n)
 * for the one-forward cycle: verify[0] is the pending token, so the accepted count
 * is also the number of tokens handed back.  Handles full accept (frontier adopt),
 * partial accept (fast GDN/QSA partial replay or full rollback+replay), checkpoint
 * update, speculative telemetry, and Qwen4/lookup MTP KV refresh. */
static int p36_spec_commit_pending_n(p36_session *s, const int *verify, int verify_n,
                                     int commit_n, uint32_t start_pos,
                                     int *accepted, int head_covered, int n_lookup,
                                     char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || commit_n < 1 || commit_n > verify_n) return -1;
    if (commit_n == verify_n) {
        /* Every row was committed: the verify pass already ran each token's
         * forward, so adopting its frontier and logits is free. */
        if (!p36_vulkan_update_last_h(rt, (uint32_t)verify_n - 1u)) {
            if (err && errlen)
                snprintf(err, errlen, "spec frontier adopt failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    } else if (!p36_vulkan_spec_commit_partial(s, (uint32_t)commit_n)) {
        if (!p36_vulkan_spec_frontier_restore(rt)) {
            if (err && errlen)
                snprintf(err, errlen, "spec rollback failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
        bool replay;
        p36_gpu_set_micro_batch(true);
        replay = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n, start_pos, true);
        p36_gpu_set_micro_batch(false);
        if (!replay) {
            if (err && errlen)
                snprintf(err, errlen, "spec accepted-prefix replay failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    }
    for (int i = 0; i < commit_n; i++) {
        accepted[i] = verify[i];
        p36_tokens_push(&s->checkpoint, verify[i]);
    }
    s->checkpoint_valid = true;
    p36_mtp_stats_add(verify_n, commit_n, commit_n == verify_n);
    if (g_p36_qwen4.mtp_bcq_ready && rt->mtp_enabled) {
        if (rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
            (void)p36_gpu_tensor_copy(rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                      rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                      4u * 128u * sizeof(float));
        }
        /* Refresh MTP KV slots [start_pos+1 .. start_pos+commit_n-1] using target's exact
         * 4-stream HC residuals rt->q4_x[0 .. commit_n-2] (1 batched MTP slice, ~0.35 ms,
         * 0 lm_head) so MTP KV & QSA never drift from target hidden states. */
        const char *ref_env = getenv("P36_MTP_REFRESH");
        if (commit_n > 1 && (!ref_env || ref_env[0] != '0')) {
            p36_gpu_tensor *h_slice = p36_gpu_tensor_view(
                rt->q4_x, 0, (uint64_t)(commit_n - 1) * P36_Q4_HC * P36_N_EMBD * sizeof(float));
            bool ok = h_slice && p36_qwen4_mtp_forward_slice(
                s, verify + 1, h_slice, start_pos + 1u, (uint32_t)(commit_n - 1), false, true, NULL, 0u);
            p36_gpu_tensor_free(h_slice);
            (void)ok;
        }
    } else if (n_lookup > 0 && commit_n > head_covered) {
        /* Lookup rows were committed without a head forward; fill the head's
         * KV for them (no output projection needed) so the next cycle's drafts
         * attend over the whole accepted prefix. */
        for (int i = head_covered; i < commit_n; i++) {
            p36_gpu_tensor *row_h = p36_vulkan_row(rt->next_hidden,
                                                   (uint32_t)(i - 1), P36_N_EMBD);
            bool ok = row_h && p36_mtp_forward_vulkan(s, verify[i],
                                                      start_pos + (uint32_t)i,
                                                      row_h, false);
            p36_gpu_tensor_free(row_h);
            if (!ok) break;
        }
    }
    return commit_n;
}

/* Commit for the one-forward cycle (greedy): verify[0] is the pending token,
 * and row_tops[i] is the target's argmax after verify[i]. */
static int p36_spec_commit_pending(p36_session *s, const int *verify, int verify_n,
                                   uint32_t start_pos, const int *row_tops,
                                   int eos_token, int *accepted,
                                   int head_covered, int n_lookup,
                                   char *err, size_t errlen) {
    int commit_n = 1;
    for (int i = 1; i < verify_n; i++) {
        if (row_tops[i - 1] != verify[i]) break;
        commit_n++;
    }
    for (int i = 0; i < commit_n; i++) {
        if (verify[i] == eos_token) {
            commit_n = i + 1;
            break;
        }
    }
    return p36_spec_commit_pending_n(s, verify, verify_n, commit_n, start_pos,
                                     accepted, head_covered, n_lookup, err, errlen);
}

typedef struct {
    p36_gpu_penalty_entry *entries;
    uint32_t n;
    uint32_t cap;
    bool active;
    bool pen_active;
    float repeat_penalty;
    float presence_penalty;
    float frequency_penalty;
} p36_spec_pen_table;

static bool p36_spec_pen_reserve(p36_spec_pen_table *pt, uint32_t need) {
    if (need <= pt->cap) return true;
    uint32_t cap = pt->cap ? pt->cap * 2u : 64u;
    while (cap < need) cap *= 2u;
    p36_gpu_penalty_entry *ne = realloc(pt->entries, (size_t)cap * sizeof(*ne));
    if (!ne) return false;
    pt->entries = ne;
    pt->cap = cap;
    return true;
}

static int32_t p36_spec_pen_get_or_add(p36_session *s, p36_spec_pen_table *pt, uint32_t id) {
    if (id >= P36_N_VOCAB) return -1;
    int32_t idx = s->spec_pen_map[id];
    if (idx >= 0) return idx;
    if (!p36_spec_pen_reserve(pt, pt->n + 1u)) return -1;
    idx = (int32_t)pt->n++;
    pt->entries[idx].id = id;
    pt->entries[idx].base_count = 0u;
    pt->entries[idx].bias_val = 0.0f;
    pt->entries[idx].verify_mask = 0u;
    s->spec_pen_map[id] = idx;
    return idx;
}

static bool p36_spec_pen_init(p36_session *s, const p36_spec_params *sp,
                              p36_spec_pen_table *pt) {
    memset(pt, 0, sizeof(*pt));
    if (!sp) return true;
    pt->repeat_penalty = sp->repeat_penalty > 0.0f ? sp->repeat_penalty : 1.0f;
    pt->presence_penalty = sp->presence_penalty;
    pt->frequency_penalty = sp->frequency_penalty;
    pt->pen_active = (pt->presence_penalty != 0.0f ||
                      pt->frequency_penalty != 0.0f ||
                      pt->repeat_penalty != 1.0f);
    const int n_bias = (sp->bias && sp->bias->n > 0) ? sp->bias->n : 0;
    if (!pt->pen_active && n_bias <= 0) return true;
    pt->active = true;

    if (!s->spec_pen_map) {
        s->spec_pen_map = malloc((size_t)P36_N_VOCAB * sizeof(*s->spec_pen_map));
        if (!s->spec_pen_map) return false;
        memset(s->spec_pen_map, 0xff, (size_t)P36_N_VOCAB * sizeof(*s->spec_pen_map));
    }
    const uint32_t est = (uint32_t)(pt->pen_active && sp->n_history > 0 ? sp->n_history : 0) +
                         (uint32_t)n_bias + (uint32_t)P36_MTP_MAX_DRAFT;
    if (est > 0u && !p36_spec_pen_reserve(pt, est < 64u ? 64u : est)) return false;

    if (pt->pen_active && sp->history && sp->n_history > 0) {
        for (int i = 0; i < sp->n_history; i++) {
            int tok = sp->history[i];
            if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
            int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
            if (idx < 0) return false;
            pt->entries[idx].base_count++;
        }
    }
    for (int i = 0; i < n_bias; i++) {
        int id = sp->bias->ids[i];
        if (id < 0 || (uint32_t)id >= P36_N_VOCAB) continue;
        int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)id);
        if (idx < 0) return false;
        pt->entries[idx].bias_val += sp->bias->vals[i];
    }
    return true;
}

static bool p36_spec_pen_finalize_verify(p36_session *s, p36_spec_pen_table *pt,
                                         const int *verify, int verify_n) {
    if (!pt->active || !pt->pen_active) return true;
    for (int j = 0; j < verify_n; j++) {
        int tok = verify[j];
        if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
        int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
        if (idx < 0) return false;
        pt->entries[idx].verify_mask |= (1u << (uint32_t)j);
    }
    return true;
}

static void p36_spec_pen_cleanup(p36_session *s, p36_spec_pen_table *pt) {
    if (s && s->spec_pen_map && pt->entries) {
        for (uint32_t i = 0; i < pt->n; i++) {
            s->spec_pen_map[pt->entries[i].id] = -1;
        }
    }
    free(pt->entries);
    memset(pt, 0, sizeof(*pt));
}

static void p36_spec_pack_choose_params(float temperature, int top_k,
                                        float top_p, float min_p,
                                        bool *out_use_pack,
                                        float *out_cut_scaled,
                                        bool *out_need_full_sum) {
    (void)temperature;
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    float reject_minp = P36_NEG_INF;
    bool have_minp = p36_spec_retreat_minp_cutoff(min_p, &reject_minp);

    if (top_k <= 0 && top_p >= 1.0f) {
        if (min_p > 1.0f) {
            *out_use_pack = true;
            *out_cut_scaled = -1.0f;
            *out_need_full_sum = false;
            return;
        }
        if (have_minp) {
            *out_use_pack = true;
            *out_cut_scaled = reject_minp;
            *out_need_full_sum = false;
            return;
        }
        /* Pure temperature sampling over all V tokens (min_p == 0, top_p == 1, top_k == 0):
         * every token has positive probability, so fall back to host row read. */
        *out_use_pack = false;
        *out_cut_scaled = P36_NEG_INF;
        *out_need_full_sum = false;
        return;
    }

    if (top_k <= 0 && top_p < 1.0f) {
        *out_use_pack = true;
        *out_cut_scaled = have_minp ? reject_minp : -9.21034f; /* log(1e-4) */
        *out_need_full_sum = true;
        return;
    }

    /* top_k > 0 */
    *out_use_pack = true;
    *out_need_full_sum = false;
    if (top_p >= 1.0f && have_minp) {
        *out_cut_scaled = reject_minp;
    } else {
        *out_cut_scaled = -11.5129f; /* log(1e-5) */
    }
}

static void p36_session_set_spec_bonus(p36_session *s, int token,
                                       const p36_spec_params *sp,
                                       const int *verify, int commit_n) {
    if (!s || token < 0 || !sp) return;
    const int n_hist = (sp->history && sp->n_history > 0) ? sp->n_history : 0;
    const int n_bias = (sp->bias && sp->bias->n > 0) ? sp->bias->n : 0;
    s->spec_bonus_token = token;
    s->spec_bonus_temp = sp->temperature;
    s->spec_bonus_top_k = sp->top_k;
    s->spec_bonus_top_p = sp->top_p;
    s->spec_bonus_min_p = sp->min_p;
    s->spec_bonus_presence = sp->presence_penalty;
    s->spec_bonus_frequency = sp->frequency_penalty;
    s->spec_bonus_repeat = sp->repeat_penalty > 0.0f ? sp->repeat_penalty : 1.0f;
    s->spec_bonus_n_history = n_hist + commit_n;
    s->spec_bonus_last_hist = commit_n > 0 ? verify[commit_n - 1] :
        (n_hist > 0 ? sp->history[n_hist - 1] : -1);
    s->spec_bonus_n_bias = n_bias;
    s->spec_bonus_bias_ids = n_bias > 0 ? sp->bias->ids : NULL;
    s->spec_bonus_bias_vals = n_bias > 0 ? sp->bias->vals : NULL;
    s->spec_bonus_valid = true;
}

/* Pick a draft token (and its sparse distribution `out_dist` when stochastic)
 * from the MTP head output, applying penalties (history + verify[0..verify_n-1])
 * and logit_bias when active. */
static int p36_mtp_pick_spec(p36_session *s,
                             const p36_spec_params *sp,
                             p36_spec_pen_table *pt,
                             const int *verify, int verify_n,
                             bool stochastic,
                             float *margin,
                             p36_spec_dist *out_dist) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt) return -1;

    /* Fast path: FlashHead returned top-32 draft candidates. */
    if (rt->q4_mtp_fh_topk_valid) {
        rt->q4_mtp_fh_topk_valid = false;
        int n = rt->q4_mtp_fh_topk_n;
        if (n <= 0) return -1;
        if (n > (int)P36_GPU_FH_TOPK) n = (int)P36_GPU_FH_TOPK;

        p36_sample_candidate cands[P36_GPU_FH_TOPK];
        for (int i = 0; i < n; i++) {
            int id = rt->q4_mtp_fh_topk_ids[i];
            float l = rt->q4_mtp_fh_topk_vals[i];
            if (pt && pt->active && id >= 0 && (uint32_t)id < P36_N_VOCAB) {
                int32_t idx = s->spec_pen_map[id];
                uint32_t cnt = (idx >= 0 && pt->pen_active) ? pt->entries[idx].base_count : 0u;
                if (pt->pen_active) {
                    for (int j = 0; j < verify_n; j++) {
                        if (verify[j] == id) cnt++;
                    }
                    if (cnt > 0u) {
                        if (pt->repeat_penalty != 1.0f) {
                            l = l > 0.0f ? (l / pt->repeat_penalty) : (l * pt->repeat_penalty);
                        }
                        l -= pt->presence_penalty;
                        if (pt->frequency_penalty != 0.0f) {
                            l -= (float)cnt * pt->frequency_penalty;
                        }
                    }
                }
                if (idx >= 0) l += pt->entries[idx].bias_val;
            }
            cands[i].id = id;
            cands[i].logit = l;
            cands[i].prob = 0.0f;
        }
        if (pt && pt->active) {
            qsort(cands, (size_t)n, sizeof(*cands), p36_spec_cand_cmp_desc);
        }
        if (margin) {
            *margin = (n >= 2) ? (cands[0].logit - cands[1].logit) : 0.0f;
        }
        if (!stochastic) return cands[0].id;

        int ids[P36_GPU_FH_TOPK];
        float vals[P36_GPU_FH_TOPK];
        for (int i = 0; i < n; i++) { ids[i] = cands[i].id; vals[i] = cands[i].logit; }
        if (!p36_spec_dist_from_sorted_cands(out_dist, ids, vals, n,
                                             sp->temperature, sp->top_k,
                                             sp->top_p, sp->min_p)) {
            return -1;
        }
        int tok = p36_spec_dist_sample(out_dist, sp->rng);
        p36_spec_dist_sort_by_id(out_dist);
        return tok;
    }

    if (!rt->mtp_logits) return -1;

    /* Full lm_head MTP path (GGUF MTP or P36_FH_DISABLE=1): apply penalties/bias
     * in place to rt->mtp_logits (scratch buffer overwritten each draft step). */
    bool gpu_pen_applied = false;
    if (pt && pt->active) {
        /* Temporarily fold verify[0..verify_n-1] into base_count for 1-row apply. */
        uint32_t orig_n = pt->n;
        int added_verify[P36_MTP_MAX_DRAFT];
        int n_added_v = 0;
        if (pt->pen_active) {
            for (int j = 0; j < verify_n; j++) {
                int tok = verify[j];
                if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
                int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
                if (idx >= 0) {
                    pt->entries[idx].base_count++;
                    added_verify[n_added_v++] = idx;
                }
            }
        }
        if (pt->n > 0u &&
            p36_gpu_logits_penalize_upload(pt->entries, pt->n) &&
            p36_gpu_logits_penalize_rows_apply(rt->mtp_logits, 1u, P36_N_VOCAB, pt->n,
                                               pt->repeat_penalty, pt->presence_penalty,
                                               pt->frequency_penalty, pt->pen_active)) {
            gpu_pen_applied = true;
        }
        /* Restore base_count and drop any temporary entries added for verify[]. */
        for (int k = n_added_v - 1; k >= 0; k--) {
            pt->entries[added_verify[k]].base_count--;
        }
        while (pt->n > orig_n) {
            pt->n--;
            s->spec_pen_map[pt->entries[pt->n].id] = -1;
        }
    }

    if (!stochastic) {
        if (gpu_pen_applied || !(pt && pt->active)) {
            int32_t ids[2] = {-1, -1};
            if (p36_gpu_spec_verify_tops(NULL, rt->spec_tops, rt->mtp_logits,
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
        }
        if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                                (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
        if ((pt && pt->active) && !gpu_pen_applied) {
            /* CPU fallback apply penalties+bias directly onto scratch s->mtp_logits. */
            int total_hist = (sp->history && sp->n_history > 0 ? sp->n_history : 0) + verify_n;
            int *htmp = total_hist > 0 ? xmalloc((size_t)total_hist * sizeof(*htmp)) : NULL;
            int nh = 0;
            if (sp->history && sp->n_history > 0) {
                memcpy(htmp, sp->history, (size_t)sp->n_history * sizeof(*htmp));
                nh = sp->n_history;
            }
            for (int j = 0; j < verify_n; j++) htmp[nh++] = verify[j];
            uint64_t dummy_rng = 1;
            int tok = p36_sample_logits_penalized(
                s->mtp_logits, P36_N_VOCAB, 0.0f, 0, 1.0f, 0.0f,
                htmp, nh, pt->presence_penalty, pt->frequency_penalty,
                pt->repeat_penalty, sp->bias, &dummy_rng, s->sample_probs);
            free(htmp);
            if (margin) *margin = 0.0f;
            return tok;
        }
        return sample_argmax_margin(s->mtp_logits, P36_N_VOCAB, margin);
    }

    /* Stochastic full-vocab MTP draft: GPU pack -> exact draft distribution. */
    bool use_pack = false, need_full_sum = false;
    float cut_scaled = P36_NEG_INF;
    p36_spec_pack_choose_params(sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                                &use_pack, &cut_scaled, &need_full_sum);
    bool got_dist = false;
    if (use_pack && rt->spec_pack && (gpu_pen_applied || !(pt && pt->active))) {
        if (p36_gpu_spec_logits_pack(rt->spec_pack, rt->mtp_logits, 1u, P36_N_VOCAB,
                                     sp->temperature, cut_scaled, need_full_sum)) {
            uint32_t pack_buf[P36_GPU_SPEC_PACK_WORDS(1u)];
            if (p36_gpu_tensor_read(rt->spec_pack, 0, pack_buf, sizeof(pack_buf))) {
                got_dist = p36_spec_dist_from_packed(
                    out_dist, pack_buf, 0u, 1u, P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                    sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                    cut_scaled, need_full_sum);
            }
        }
    }
    if (!got_dist) {
        if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                                (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
        if ((pt && pt->active) && !gpu_pen_applied) {
            int total_hist = (sp->history && sp->n_history > 0 ? sp->n_history : 0) + verify_n;
            int *htmp = total_hist > 0 ? xmalloc((size_t)total_hist * sizeof(*htmp)) : NULL;
            int nh = 0;
            if (sp->history && sp->n_history > 0) {
                memcpy(htmp, sp->history, (size_t)sp->n_history * sizeof(*htmp));
                nh = sp->n_history;
            }
            for (int j = 0; j < verify_n; j++) htmp[nh++] = verify[j];
            got_dist = p36_spec_dist_from_full_logits(
                out_dist, s->mtp_logits, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                htmp, nh, pt->presence_penalty, pt->frequency_penalty,
                pt->repeat_penalty, sp->bias, s->sample_probs);
            free(htmp);
        } else {
            got_dist = p36_spec_dist_from_full_logits(
                out_dist, s->mtp_logits, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                NULL, 0, 0.0f, 0.0f, 1.0f, NULL, s->sample_probs);
        }
    }
    if (!got_dist) return -1;
    int tok = p36_spec_dist_sample(out_dist, sp->rng);
    p36_spec_dist_sort_by_id(out_dist);
    return tok;
}

/* Host fallback: read raw row `row` from rt->spec_logits and build its exact
 * target distribution with penalties (history + verify[0..row]) and bias. */
static bool p36_spec_target_row_cpu_fallback(p36_session *s,
                                             uint32_t row,
                                             const int *verify,
                                             const p36_spec_params *sp,
                                             const p36_spec_pen_table *pt,
                                             p36_spec_dist *out) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!p36_gpu_tensor_read(rt->spec_logits,
                             (uint64_t)row * P36_N_VOCAB * sizeof(*s->logits),
                             s->logits,
                             (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) return false;
    s->logits_host_valid = false;
    int nh = (pt && pt->pen_active && sp->history && sp->n_history > 0) ? sp->n_history : 0;
    int total = (pt && pt->pen_active) ? (nh + (int)row + 1) : 0;
    int *htmp = total > 0 ? xmalloc((size_t)total * sizeof(*htmp)) : NULL;
    if (total > 0) {
        if (nh > 0) memcpy(htmp, sp->history, (size_t)nh * sizeof(*htmp));
        for (uint32_t j = 0; j <= row; j++) htmp[nh + (int)j] = verify[j];
    }
    bool ok = p36_spec_dist_from_full_logits(
        out, s->logits, P36_N_VOCAB,
        sp->temperature, sp->top_k, sp->top_p, sp->min_p,
        htmp, total,
        pt ? pt->presence_penalty : 0.0f,
        pt ? pt->frequency_penalty : 0.0f,
        pt ? pt->repeat_penalty : 1.0f,
        sp->bias, s->sample_probs);
    free(htmp);
    return ok;
}

/* Target verification supporting GPU-side penalties/logit_bias and exact
 * stochastic rejection + residual sampling.  Always leaves rt->spec_logits
 * and rt->logits containing exact RAW (unpenalized, unbiased) logits. */
static bool p36_vulkan_verify_suffix_spec(p36_session *s,
                                          const int *verify,
                                          int verify_n,
                                          uint32_t start_pos,
                                          int eos_token,
                                          const p36_spec_params *sp,
                                          const p36_spec_pen_table *pt,
                                          const p36_spec_dist *draft_dists,
                                          bool stochastic,
                                          int *out_commit_n,
                                          int *out_bonus,
                                          bool *out_have_bonus) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits || !rt->spec_tops || verify_n <= 0 ||
        verify_n > P36_MTP_MAX_DRAFT) return false;

    const uint64_t row_bytes = (uint64_t)P36_N_VOCAB * sizeof(float);
    bool pen_uploaded = false;
    if (pt && pt->active && pt->n > 0u) {
        pen_uploaded = p36_gpu_logits_penalize_upload(pt->entries, pt->n) != 0;
    }

    if (!p36_vulkan_verify_suffix_forward(s, verify, (uint32_t)verify_n, start_pos))
        return false;

    bool pen_applied = false;
    if (pt && pt->active && pt->n > 0u && pen_uploaded) {
        pen_applied = p36_gpu_logits_penalize_rows_apply(
            rt->spec_logits, (uint32_t)verify_n, P36_N_VOCAB, pt->n,
            pt->repeat_penalty, pt->presence_penalty, pt->frequency_penalty,
            pt->pen_active) != 0;
    }

    *out_commit_n = 1;
    *out_bonus = -1;
    *out_have_bonus = false;

    if (!stochastic) {
        /* Greedy with penalties and/or logit_bias. */
        int32_t tops[2 * P36_MTP_MAX_DRAFT];
        bool gpu_ok = false;
        if (pen_applied || !(pt && pt->active)) {
            gpu_ok = p36_gpu_spec_verify_tops(NULL, rt->spec_tops, rt->spec_logits,
                                              (uint32_t)verify_n, P36_N_VOCAB) != 0;
        }
        if (pen_applied) {
            if (!p36_gpu_logits_penalize_rows_restore(rt->spec_logits, (uint32_t)verify_n,
                                                      P36_N_VOCAB, pt->n)) return false;
        }
        if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                                 (uint64_t)(verify_n - 1) * row_bytes, row_bytes)) return false;
        s->gpu_top2_valid = false;
        s->spec_tail_tops_raw = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;

        if (gpu_ok &&
            p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                                (uint64_t)verify_n * 2u * sizeof(int32_t))) {
            int commit_n = 1;
            for (int i = 1; i < verify_n; i++) {
                if (tops[2 * (i - 1)] != verify[i]) break;
                commit_n++;
            }
            for (int i = 0; i < commit_n; i++) {
                if (verify[i] == eos_token) {
                    commit_n = i + 1;
                    break;
                }
            }
            *out_commit_n = commit_n;
            if (verify[commit_n - 1] != eos_token && tops[2 * (commit_n - 1)] >= 0) {
                *out_bonus = tops[2 * (commit_n - 1)];
                *out_have_bonus = true;
            }
            return true;
        }
        /* CPU fallback when GPU argmax or GPU penalty apply is unavailable. */
        int row_tops[P36_MTP_MAX_DRAFT];
        p36_spec_dist pd = {0};
        for (int r = 0; r < verify_n; r++) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)r, verify, sp, pt, &pd)) {
                p36_spec_dist_free(&pd);
                return false;
            }
            row_tops[r] = pd.top1_id;
        }
        p36_spec_dist_free(&pd);
        int commit_n = 1;
        for (int i = 1; i < verify_n; i++) {
            if (row_tops[i - 1] != verify[i]) break;
            commit_n++;
        }
        for (int i = 0; i < commit_n; i++) {
            if (verify[i] == eos_token) { commit_n = i + 1; break; }
        }
        *out_commit_n = commit_n;
        if (verify[commit_n - 1] != eos_token && row_tops[commit_n - 1] >= 0) {
            *out_bonus = row_tops[commit_n - 1];
            *out_have_bonus = true;
        }
        return true;
    }

    /* Stochastic verification: GPU multi-row candidate pack -> exact rejection + residual. */
    bool use_pack = false, need_full_sum = false;
    float cut_scaled = P36_NEG_INF;
    p36_spec_pack_choose_params(sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                                &use_pack, &cut_scaled, &need_full_sum);
    bool pack_dispatched = false;
    if (use_pack && rt->spec_pack && (pen_applied || !(pt && pt->active))) {
        pack_dispatched = p36_gpu_spec_logits_pack(
            rt->spec_pack, rt->spec_logits, (uint32_t)verify_n, P36_N_VOCAB,
            sp->temperature, cut_scaled, need_full_sum) != 0;
    }
    if (pen_applied) {
        if (!p36_gpu_logits_penalize_rows_restore(rt->spec_logits, (uint32_t)verify_n,
                                                  P36_N_VOCAB, pt->n)) return false;
    }
    if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                             (uint64_t)(verify_n - 1) * row_bytes, row_bytes)) return false;
    s->gpu_top2_valid = false;
    s->spec_tail_tops_raw = false;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;

    uint32_t *pack_u = NULL;
    if (pack_dispatched) {
        const uint64_t pbytes = P36_GPU_SPEC_PACK_BYTES((uint32_t)verify_n);
        pack_u = xmalloc((size_t)pbytes);
        if (!p36_gpu_tensor_read(rt->spec_pack, 0, pack_u, pbytes)) {
            free(pack_u);
            pack_u = NULL;
        }
    }

    p36_spec_dist p_row = {0};
    int commit_n = 1;
    bool rejected = false;
    for (int i = 0; i + 1 < verify_n; i++) {
        if (verify[i] == eos_token) break;
        bool got_p = false;
        if (pack_u) {
            got_p = p36_spec_dist_from_packed(
                &p_row, pack_u, (uint32_t)i, (uint32_t)verify_n,
                P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                cut_scaled, need_full_sum);
        }
        if (!got_p) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)i, verify, sp, pt, &p_row)) {
                p36_spec_dist_free(&p_row);
                free(pack_u);
                return false;
            }
        }
        int bonus = p_row.top1_id;
        if (p36_spec_reject_and_resample(&p_row, &draft_dists[i], verify[i + 1],
                                         sp->rng, &bonus)) {
            commit_n++;
            if (verify[i + 1] == eos_token) break;
        } else {
            rejected = true;
            *out_bonus = bonus;
            *out_have_bonus = (bonus >= 0);
            break;
        }
    }

    if (!rejected && commit_n == verify_n && verify[verify_n - 1] != eos_token) {
        bool got_p = false;
        if (pack_u) {
            got_p = p36_spec_dist_from_packed(
                &p_row, pack_u, (uint32_t)(verify_n - 1), (uint32_t)verify_n,
                P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                cut_scaled, need_full_sum);
        }
        if (!got_p) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)(verify_n - 1),
                                                  verify, sp, pt, &p_row)) {
                p36_spec_dist_free(&p_row);
                free(pack_u);
                return false;
            }
        }
        int bonus = p36_spec_dist_sample(&p_row, sp->rng);
        *out_bonus = bonus;
        *out_have_bonus = (bonus >= 0);
    }

    p36_spec_dist_free(&p_row);
    free(pack_u);
    *out_commit_n = commit_n;
    return true;
}

/* Prompt lookup: the newest earlier copy of the last `order` tokens predicts
 * the continuation.  Pure host work over the live token history -- no model,
 * no GPU -- so a repeat-heavy turn (code blocks, file rewrites, echoed tool
 * output) gets drafts for free.  Returns the number of proposed tokens. */
static int p36_lookup_propose(const p36_session *s, int order, int k, int *out) {
    const int *v;
    uint32_t len, suffix, i, avail;
    if (!s || !out || order <= 0 || k <= 0) return 0;
    v = s->checkpoint.v;
    len = s->checkpoint.len;
    if (!v || len <= (uint32_t)order) return 0;
    suffix = len - (uint32_t)order;
    for (i = suffix; i-- > 0u; ) {
        if (memcmp(v + i, v + suffix, (size_t)order * sizeof(*v)) != 0) continue;
        avail = len - (i + (uint32_t)order);
        if (avail == 0u) continue;
        if (avail > (uint32_t)k) avail = (uint32_t)k;
        memcpy(out, v + i + (uint32_t)order, (size_t)avail * sizeof(*out));
        return (int)avail;
    }
    return 0;
}

/* One prompt-lookup speculative step: evaluate the pending token, draft from
 * the token history, then reuse the MTP verifier and commit path so the
 * accept/rollback numerics never fork by draft source. */
static int p36_session_eval_lookup(p36_session *s, int first_token, int max_tokens,
                                   int eos_token, int *accepted, int accepted_cap,
                                   char *err, size_t errlen) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int verify[P36_MTP_MAX_DRAFT];
    int row_tops[P36_MTP_MAX_DRAFT];
    int k, verify_n, rc;
    uint32_t start_pos;
    if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    if (!rt || !rt->last_h || !rt->logits) return 1;
    k = e->lookup_k;
    if (k > P36_MTP_MAX_DRAFT) k = P36_MTP_MAX_DRAFT;
    if (k > accepted_cap - 1) k = accepted_cap - 1;
    if (k > max_tokens - 1) k = max_tokens - 1;
    if (k > s->ctx_size - s->checkpoint.len) k = s->ctx_size - s->checkpoint.len;
    if (first_token == eos_token || k <= 1) return 1;
    verify_n = p36_lookup_propose(s, e->lookup_order, k, verify);
    if (verify_n <= 1) return 1;
    /* The greedy token at this position is already known from the logits of
     * the token just committed.  A proposal that disagrees cannot be right,
     * so skip the verify batch rather than pay for it. */
    if (verify[0] != p36_session_argmax(s)) return 1;
    start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_vulkan_spec_frontier_snapshot(rt)) return 1;
    if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
        if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
        if (err && errlen) snprintf(err, errlen, "lookup verifier failed at pos %u", start_pos);
        return -1;
    }
    rc = p36_spec_commit_tokens(s, verify, verify_n, start_pos, row_tops,
                                eos_token, accepted, err, errlen);
    if (rc > 1) {
        s->spec_tail_valid = true;
        s->spec_tail_start = start_pos;
        s->spec_tail_commit = rc - 1;
    }
    return rc < 0 ? -1 : rc;
}
#endif /* !P36_NO_GPU: speculative helpers need the Vulkan runtime */
#ifndef P36_NO_GPU
/* Clover block-diffusion self-speculative step (draft-self):
 * 1. Run a bidirectional block-diffusion preview over [first_token, mask, ..., mask]
 *    of length `block_len` (divisor of clover_block_size, up to 16) without mutating
 *    recurrent state or advancing full-attention KV cache.
 * 2. Read the argmax of the masked rows as `draft[0 .. block_len - 2]`.
 * 3. Verify `[first_token, draft[0], ..., draft[block_len - 2]]` causally in one
 *    batch and commit the accepted prefix via p36_spec_commit_pending_n. */
static int p36_session_eval_clover_step(p36_session *s, int first_token, int max_tokens,
                                        int eos_token, const p36_spec_params *sp,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int draft[P36_MTP_MAX_DRAFT];
    int verify[P36_MTP_MAX_DRAFT];
    int row_tops[P36_MTP_MAX_DRAFT];
    int target_block = 8;
    const char *env_bs = getenv("P36_CLOVER_BLOCK");
    if (env_bs && env_bs[0]) {
        int v = atoi(env_bs);
        if (v >= 2 && v <= P36_MTP_MAX_DRAFT) target_block = v;
    }
    if (!rt || !rt->logits) return 0;
    int draft_cap = target_block;
    if (draft_cap > P36_MTP_MAX_DRAFT) draft_cap = P36_MTP_MAX_DRAFT;
    if (draft_cap > accepted_cap) draft_cap = accepted_cap;
    if (draft_cap > max_tokens) draft_cap = max_tokens;
    if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
    if (rt->prefill_cap > 0 && draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
    uint32_t cbs = e->clover_block_size ? e->clover_block_size : 32u;
    int block_len = 0;
    static const int cand_lens[] = { 16, 8, 4, 2 };
    for (size_t ci = 0; ci < sizeof(cand_lens) / sizeof(cand_lens[0]); ci++) {
        int c = cand_lens[ci];
        if (c <= draft_cap && (cbs % (uint32_t)c) == 0u) {
            block_len = c;
            break;
        }
    }
    if (first_token == eos_token || block_len <= 1 || getenv("P36_CLOVER_DISABLE") != NULL) {
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    uint32_t start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_session_reserve_kv(s, start_pos + (uint32_t)block_len, start_pos)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow Clover KV cache");
        return -1;
    }
    const bool mtp_timing = getenv("P36_MTP_TIMING") != NULL;
    double tc0 = 0.0, tc_draft = 0.0, tc_snap = 0.0, tc_verify = 0.0;
    uint64_t tr0 = 0, tf0 = 0;
    if (mtp_timing) {
        tc0 = p36_now_sec();
        tr0 = p36_gpu_read_bytes();
        tf0 = p36_gpu_read_flushes();
    }
    int n_draft = p36_clover_preview_draft(s, first_token, start_pos, (uint32_t)block_len, draft);
    if (mtp_timing) tc_draft = p36_now_sec();
    if (n_draft <= 0) {
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    verify[0] = first_token;
    int verify_n = 1;
    for (int i = 0; i < n_draft && verify_n < block_len; i++) {
        verify[verify_n++] = draft[i];
        if (draft[i] == eos_token) break;
    }
    const bool stochastic = (sp && sp->temperature > 0.0f && sp->rng != NULL);
    p36_spec_pen_table pt = {0};
    if (!p36_spec_pen_init(s, sp, &pt)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover penalty table init failed");
        return -1;
    }
    const bool use_spec_path = stochastic || pt.active;
    if (use_spec_path && !p36_spec_pen_finalize_verify(s, &pt, verify, verify_n)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover penalty finalize failed");
        return -1;
    }
    if (!p36_vulkan_spec_frontier_snapshot(rt)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover state snapshot failed");
        return -1;
    }
    if (mtp_timing) tc_snap = p36_now_sec();
    int commit_n = -1;
    int bonus_tok = -1;
    bool have_bonus = false;
    if (!use_spec_path) {
        if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "Clover target verifier failed at pos %u", start_pos);
            return -1;
        }
        if (mtp_timing) tc_verify = p36_now_sec();
        commit_n = p36_spec_commit_pending(s, verify, verify_n, start_pos, row_tops,
                                           eos_token, accepted, verify_n, 0,
                                           err, errlen);
    } else {
        p36_spec_dist draft_dists[P36_MTP_MAX_DRAFT];
        memset(draft_dists, 0, sizeof(draft_dists));
        for (int i = 0; i + 1 < verify_n; i++) {
            p36_spec_dist_set_onehot(&draft_dists[i], verify[i + 1]);
        }
        int v_commit = 1;
        bool vok = p36_vulkan_verify_suffix_spec(s, verify, verify_n, start_pos, eos_token,
                                                 sp, &pt, draft_dists, stochastic,
                                                 &v_commit, &bonus_tok, &have_bonus);
        for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
        if (!vok) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "Clover target verifier failed at pos %u", start_pos);
            return -1;
        }
        if (mtp_timing) tc_verify = p36_now_sec();
        commit_n = p36_spec_commit_pending_n(s, verify, verify_n, v_commit, start_pos,
                                             accepted, verify_n, 0, err, errlen);
        if (commit_n > 0 && have_bonus) {
            p36_session_set_spec_bonus(s, bonus_tok, sp, verify, commit_n);
        }
    }
    p36_spec_pen_cleanup(s, &pt);
    if (commit_n < 0) return -1;
    if (mtp_timing) {
        p36_mtp_timing_report(start_pos,
                              commit_n == verify_n ? "full-accept" : "partial",
                              verify_n, commit_n, n_draft, tc0, tc0, tc_draft,
                              tc_snap, tc_verify, p36_now_sec(), tr0, tf0);
    }
    return commit_n;
}

/* Blocks past 4 rows take the multi-row matvec routes only here; see
 * p36_gpu_set_wide_rows. */
static int p36_session_eval_clover(p36_session *s, int first_token, int max_tokens,
                                   int eos_token, const p36_spec_params *sp,
                                   int *accepted, int accepted_cap,
                                   char *err, size_t errlen) {
    p36_gpu_set_wide_rows(true);
    int rc = p36_session_eval_clover_step(s, first_token, max_tokens, eos_token, sp,
                                          accepted, accepted_cap, err, errlen);
    p36_gpu_set_wide_rows(false);
    return rc;
}
#endif

int p36_session_eval_speculative(p36_session *s, int first_token,
                                 int max_tokens, int eos_token,
                                 const p36_spec_params *params,
                                 int *accepted, int accepted_cap,
                                 char *err, size_t errlen) {
    p36_engine *e;
    if (!s || !accepted || accepted_cap <= 0 || max_tokens <= 0) return 0;
    e = s->engine;
#ifndef P36_NO_GPU
    if (e && e->variant == P36_VARIANT_CLOVER_35B_A3B &&
        p36_engine_uses_vulkan_runtime(e)) {
        return p36_session_eval_clover(s, first_token, max_tokens, eos_token, params,
                                       accepted, accepted_cap, err, errlen);
    }
#endif
    if (!e || !p36_engine_has_mtp(e) || e->mtp_draft_tokens <= 1 ||
        !p36_engine_uses_vulkan_runtime(e)) {
        /* No MTP head available: prompt lookup is the only draft source. */
#ifndef P36_NO_GPU
        const bool plain_greedy = !params ||
            (params->temperature <= 0.0f &&
             params->presence_penalty == 0.0f &&
             params->frequency_penalty == 0.0f &&
             (params->repeat_penalty == 0.0f || params->repeat_penalty == 1.0f) &&
             (!params->bias || params->bias->n <= 0));
        if (plain_greedy && e && e->lookup_k > 1 && p36_engine_uses_vulkan_runtime(e))
            return p36_session_eval_lookup(s, first_token, max_tokens, eos_token,
                                           accepted, accepted_cap, err, errlen);
#endif
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
#ifndef P36_NO_GPU
    {
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        int verify[P36_MTP_MAX_DRAFT];
        int row_tops[P36_MTP_MAX_DRAFT];
        int lookup[P36_MTP_MAX_DRAFT];
        p36_spec_dist draft_dists[P36_MTP_MAX_DRAFT];
        memset(draft_dists, 0, sizeof(draft_dists));
        int mtp_cap = e->mtp_draft_tokens - 1;
        int draft_cap = mtp_cap;
        int lookup_n = 0;
        int n_lookup = 0;
        int head_covered = 0;
        int verify_n;
        int commit_n = -1;
        uint32_t start_pos;
        int prev_token;
        if (!rt || !rt->last_h || !rt->logits) return 0;

        const bool stochastic = (params && params->temperature > 0.0f && params->rng != NULL);
        p36_spec_pen_table pt = {0};

        /* P36_MTP_TIMING: per-phase wall clock for one speculative cycle plus
         * the host readback volume and the GPU drains it caused.  Diagnostic
         * only: nothing below changes the tokens produced. */
        const bool mtp_timing = getenv("P36_MTP_TIMING") != NULL;
        double tc0 = 0.0, tc_fwd = 0.0, tc_draft = 0.0, tc_snap = 0.0;
        double tc_verify = 0.0;
        uint64_t tr0 = 0, tf0 = 0;
        int n_draft = 0;
        if (mtp_timing) {
            tc0 = p36_now_sec();
            tr0 = p36_gpu_read_bytes();
            tf0 = p36_gpu_read_flushes();
        }

        if (draft_cap > P36_MTP_MAX_DRAFT) draft_cap = P36_MTP_MAX_DRAFT;
        if (draft_cap > accepted_cap) draft_cap = accepted_cap;
        if (draft_cap > max_tokens) draft_cap = max_tokens;
        if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
        if (rt->prefill_cap > 0 && draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
        if (mtp_cap > draft_cap) mtp_cap = draft_cap;
        /* Lookup drafts ride the same verifier: a repeat-heavy turn gets rows
         * for free, so the row budget is whichever source asks for more. */
        if (e->lookup_k > draft_cap) draft_cap = e->lookup_k;
        if (mtp_cap > draft_cap) mtp_cap = draft_cap;
        if (first_token == eos_token || draft_cap <= 1) {
            if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
            accepted[0] = first_token;
            return 1;
        }
        start_pos = (uint32_t)s->checkpoint.len;
        if (!p36_session_reserve_kv(s, start_pos + (uint32_t)draft_cap, start_pos)) {
            if (err && errlen) snprintf(err, errlen, "failed to grow MTP KV cache");
            return -1;
        }
        if (!p36_spec_pen_init(s, params, &pt)) {
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "MTP penalty table init failed");
            return -1;
        }
        const bool use_spec_path = stochastic || pt.active;

        /* Draft from the hidden the previous cycle left in last_h, before the
         * target runs: the verify pass below covers the pending token and every
         * draft in one target forward, so a cycle costs one forward no matter
         * how deep the draft goes. */
        if (e->lookup_k > 1 && draft_cap > 2)
            lookup_n = p36_lookup_propose(s, e->lookup_order, draft_cap - 1, lookup);
        verify[0] = first_token;
        verify_n = 1;
        prev_token = first_token;
        rt->q4_mtp_fh_want_topk = use_spec_path;
        while (verify_n < mtp_cap && prev_token != eos_token) {
            float margin = 0.0f;
            const p36_gpu_tensor *h = verify_n == 1
                ? (g_p36_qwen4.mtp_bcq_ready ? rt->q4_last_h
                                             : (rt->last_h_raw ? rt->last_h_raw : rt->last_h))
                : (g_p36_qwen4.mtp_bcq_ready ? rt->q4_mtp_cur : rt->mtp_cur);
            if (!p36_mtp_eval_vulkan(s, prev_token, start_pos + (uint32_t)verify_n - 1u, h)) {
                rt->q4_mtp_fh_want_topk = false;
                for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
                p36_spec_pen_cleanup(s, &pt);
                if (err && errlen)
                    snprintf(err, errlen, "MTP draft failed at pos %u",
                             start_pos + (uint32_t)verify_n - 1u);
                p36_session_invalidate(s);
                return -1;
            }
            if (verify_n == 1 && rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
                (void)p36_gpu_tensor_copy(rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                          rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                          4u * 128u * sizeof(float));
            }
            int tok = use_spec_path
                ? p36_mtp_pick_spec(s, params, &pt, verify, verify_n, stochastic,
                                    &margin, &draft_dists[verify_n - 1])
                : p36_mtp_pick(s, &margin);
            if (tok < 0) break;
            /* The margin gate reads only the draft, never the target, so it
             * stays lossless under rejection sampling.  Without it sampled
             * decode verified ~4 rows to commit 1.75 (79 vs 90 t/s plain). */
            if (e->mtp_margin > 0.0f && margin < e->mtp_margin) break;
            verify[verify_n++] = tok;
            prev_token = tok;
            n_draft++;
            if (lookup_n > 2 && verify_n == 2 && lookup[0] == first_token &&
                tok == lookup[1] && tok != eos_token) {
                /* The draft agreed with the chain's first step: take the rest
                 * of the chain, it costs verify rows and no head forward. */
                for (int li = 2; li < lookup_n && verify_n < draft_cap; li++) {
                    if (stochastic) {
                        p36_spec_dist_set_onehot(&draft_dists[verify_n - 1], lookup[li]);
                    }
                    verify[verify_n++] = lookup[li];
                    n_lookup++;
                    if (lookup[li] == eos_token) break;
                }
                break;
            }
        }
        rt->q4_mtp_fh_want_topk = false;
        head_covered = verify_n;
        if (mtp_timing) {
            tc_fwd = p36_now_sec();
            tc_draft = tc_fwd;
        }
        if (verify_n <= 1 && lookup_n > 1 && lookup[0] == first_token &&
            first_token != eos_token) {
            /* No usable MTP draft, but the history repeats verbatim: verify the
             * lookup continuation in the same single target forward. */
            for (int li = 1; li < lookup_n && verify_n < draft_cap; li++) {
                if (stochastic) {
                    p36_spec_dist_set_onehot(&draft_dists[verify_n - 1], lookup[li]);
                }
                verify[verify_n++] = lookup[li];
                n_lookup++;
                if (lookup[li] == eos_token) break;
            }
        }
        if (verify_n <= 1) {
            for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
            p36_spec_pen_cleanup(s, &pt);
            /* The gate took every draft: decode the pending token plainly. */
            if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
            accepted[0] = first_token;
            if (mtp_timing) {
                p36_mtp_timing_report(start_pos, "no-draft", 0, 1, 0, tc0, tc_draft,
                                      tc_draft, tc_draft, tc_draft, p36_now_sec(), tr0, tf0);
            }
            return 1;
        }
        if (use_spec_path && !p36_spec_pen_finalize_verify(s, &pt, verify, verify_n)) {
            for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "MTP penalty finalize failed");
            return -1;
        }
        if (!p36_vulkan_spec_frontier_snapshot(rt)) {
            for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "MTP state snapshot failed");
            return -1;
        }
        if (mtp_timing) tc_snap = p36_now_sec();

        int bonus_tok = -1;
        bool have_bonus = false;
        if (!use_spec_path) {
            if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
                if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
                for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
                p36_spec_pen_cleanup(s, &pt);
                if (err && errlen) snprintf(err, errlen, "MTP target verifier failed at pos %u", start_pos);
                return -1;
            }
            if (mtp_timing) tc_verify = p36_now_sec();
            s->spec_tail_valid = g_p36_qwen4.mtp_bcq_ready;
            commit_n = p36_spec_commit_pending(s, verify, verify_n, start_pos, row_tops,
                                               eos_token, accepted, head_covered, n_lookup,
                                               err, errlen);
        } else {
            int v_commit = 1;
            if (!p36_vulkan_verify_suffix_spec(s, verify, verify_n, start_pos, eos_token,
                                               params, &pt, draft_dists, stochastic,
                                               &v_commit, &bonus_tok, &have_bonus)) {
                if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
                for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
                p36_spec_pen_cleanup(s, &pt);
                if (err && errlen) snprintf(err, errlen, "MTP target verifier failed at pos %u", start_pos);
                return -1;
            }
            if (mtp_timing) tc_verify = p36_now_sec();
            s->spec_tail_valid = g_p36_qwen4.mtp_bcq_ready;
            commit_n = p36_spec_commit_pending_n(s, verify, verify_n, v_commit, start_pos,
                                                 accepted, head_covered, n_lookup,
                                                 err, errlen);
            if (commit_n > 0 && have_bonus) {
                p36_session_set_spec_bonus(s, bonus_tok, params, verify, commit_n);
            }
        }
        for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
        p36_spec_pen_cleanup(s, &pt);
        if (commit_n < 0) return -1;
        s->spec_tail_start = start_pos;
        s->spec_tail_commit = commit_n;
        if (mtp_timing) {
            p36_mtp_timing_report(start_pos,
                                  commit_n == verify_n ? "full-accept" : "partial",
                                  verify_n, commit_n, n_draft, tc0, tc_fwd, tc_draft,
                                  tc_snap, tc_verify, p36_now_sec(), tr0, tf0);
        }
        s->mtp_draft_valid = false;
        s->mtp_draft_token = -1;
        return commit_n;
    }
#else
    (void)eos_token;
    (void)params;
    if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    return 1;
#endif
}

int p36_session_eval_speculative_argmax(p36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    return p36_session_eval_speculative(s, first_token, max_tokens, eos_token,
                                        NULL, accepted, accepted_cap, err, errlen);
}

const float *p36_session_logits(p36_session *s, int *n_vocab) {
    if (n_vocab) *n_vocab = P36_N_VOCAB;
    return p36_session_ensure_logits_host(s) ? s->logits : NULL;
}

static void p36_session_reset_runtime(p36_session *s) {
    if (!s) return;
    s->spec_tail_valid = false;
    s->spec_tail_tops_raw = false;
    s->spec_bonus_valid = false;
    s->logits_stale = false;
    s->logits_host_valid = false;
    s->gpu_top2_valid = false;
    if (p36_engine_uses_vulkan_runtime(s->engine)) {
#ifndef P36_NO_GPU
        (void)p36_vulkan_runtime_reset((p36_vulkan_runtime *)s->runtime);
#endif
    } else {
        p36_cpu_runtime_reset((p36_cpu_runtime *)s->runtime);
    }
}

void p36_session_invalidate(p36_session *s) {
    if (!s) return;
    p36_session_reset_runtime(s);
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint_valid = false;
    s->checkpoint.len = 0;
    s->vision_state = false;
    free(s->vision_spans);
    s->vision_spans = NULL;
    s->vision_count = 0;
    s->rope_delta = 0;
    P36_SESSION_ASSERT(s, "invalidate");
}

void p36_session_rewind(p36_session *s, int pos) {
    p36_tokens prefix = {0};
    if (!s) return;
    if (s->vision_state) {
        p36_session_invalidate(s);
        return;
    }
    if (pos < 0) pos = 0;
    if (pos > s->checkpoint.len) pos = s->checkpoint.len;
    if (pos == s->checkpoint.len) return;
    s->spec_bonus_valid = false;
#ifndef P36_NO_GPU
    /* Cheap path: the cut is inside the verified tail of the last speculative step. */
    if (s->spec_tail_valid && !getenv("P36_REWIND_FULL") && p36_engine_uses_vulkan_runtime(s->engine) &&
        s->checkpoint.len == (int)s->spec_tail_start + s->spec_tail_commit &&
        pos >= (int)s->spec_tail_start && pos < s->checkpoint.len) {
        uint32_t keep_n = (uint32_t)(pos - (int)s->spec_tail_start);
        s->spec_tail_valid = false;
        if (p36_vulkan_spec_rewind(s, keep_n)) {
            if (getenv("P36_LOOKUP_TIME")) fprintf(stderr, "rewind: cheap keep_n=%u\n", keep_n);
            s->checkpoint.len = pos;
            return;
        }
        /* partial replay failed: fall through to the full resync below */
    }
#endif
    s->spec_tail_valid = false;
    if (getenv("P36_LOOKUP_TIME")) fprintf(stderr, "rewind: FULL resync to pos=%d (len=%d tail_start=%u tail_commit=%d)\n", pos, s->checkpoint.len, s->spec_tail_start, s->spec_tail_commit);
    for (int i = 0; i < pos; i++) p36_tokens_push(&prefix, s->checkpoint.v[i]);
    p36_session_reset_runtime(s);
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    if (pos > 0) {
        if (p36_session_sync(s, &prefix, NULL, 0) != 0) {
            p36_session_invalidate(s);
        }
    }
    p36_tokens_free(&prefix);
}

int p36_session_pos(p36_session *s) {
    return s ? s->checkpoint.len : 0;
}

int p36_session_ctx(p36_session *s) {
    return s ? s->ctx_size : 0;
}

int p36_engine_routed_quant_bits(p36_engine *e) {
    return e ? e->routed_quant_bits : 0;
}

bool p36_engine_is_qwen4(p36_engine *e) {
    return e && e->variant == P36_VARIANT_QWEN4EXP;
}

bool p36_engine_has_mtp(p36_engine *e) {
    return e && p36_backend_uses_graph(e->backend) && e->mtp_ready;
}

int p36_engine_mtp_draft_tokens(p36_engine *e) {
    return p36_engine_has_mtp(e) ? e->mtp_draft_tokens : 1;
}

/* Drafts per prompt-lookup step; 0 disables the lookup route. */
int p36_engine_lookup_k(p36_engine *e) {
    return e && p36_engine_uses_vulkan_runtime(e) ? e->lookup_k : 0;
}

/* Greedy decode can speculate when any draft source is armed. */
bool p36_engine_spec_enabled(p36_engine *e) {
    return p36_engine_mtp_draft_tokens(e) > 1 || p36_engine_lookup_k(e) > 1 ||
           /* Clover block speculation is opt-in: draft + verify measured
            * slower than plain decode (72 vs ~82 t/s at block 4). */
           (e && e->variant == P36_VARIANT_CLOVER_35B_A3B && getenv("P36_CLOVER_BLOCK") &&
            p36_engine_uses_vulkan_runtime(e));
}

const p36_tokens *p36_session_tokens(p36_session *s) {
    return s ? &s->checkpoint : NULL;
}

static void p36_payload_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg ? msg : "session payload error");
}

static int p36_payload_copy_file_bytes(FILE *src, FILE *dst, uint64_t bytes,
                                       char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    while (bytes) {
        size_t n = bytes < sizeof(buf) ? (size_t)bytes : sizeof(buf);
        if (fread(buf, 1, n, src) != n) {
            p36_payload_set_err(err, errlen, "failed to read staged session payload");
            return 1;
        }
        if (fwrite(buf, 1, n, dst) != n) {
            p36_payload_set_err(err, errlen, "failed to write staged session payload");
            return 1;
        }
        bytes -= n;
    }
    return 0;
}

static uint64_t p36_full_k_bytes(uint32_t rows, p36_kv_cache_type type) {
    return (uint64_t)rows * p36_kv_cache_row_bytes(type, P36_N_HEAD_KV * P36_N_HEAD_DIM);
}

static uint64_t p36_full_v_bytes(uint32_t rows, p36_kv_cache_type type) {
    return (uint64_t)rows * p36_kv_cache_row_bytes(type, P36_N_HEAD_KV * P36_N_VALUE_DIM);
}

static uint64_t p36_recurrent_conv_bytes(void) {
    return (uint64_t)(P36_N_SSM_CONV - 1u) * P36_N_SSM_CONV_DIM * sizeof(float);
}

static uint64_t p36_recurrent_state_bytes(void) {
    return (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK * sizeof(float);
}

static int p36_payload_write_bytes(FILE *fp, const void *ptr, uint64_t bytes,
                                   char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!ptr || fwrite(ptr, 1, (size_t)bytes, fp) != bytes) {
        p36_payload_set_err(err, errlen, "failed to write session payload");
        return 1;
    }
    return 0;
}

static int p36_payload_read_bytes(FILE *fp, void *ptr, uint64_t bytes,
                                  uint64_t *remaining, char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!remaining || *remaining < bytes || !ptr ||
        fread(ptr, 1, (size_t)bytes, fp) != bytes)
    {
        p36_payload_set_err(err, errlen, "failed to read session payload");
        return 1;
    }
    *remaining -= bytes;
    return 0;
}

static int p36_payload_write_u32(FILE *fp, uint32_t v, char *err, size_t errlen) {
    return p36_payload_write_bytes(fp, &v, sizeof(v), err, errlen);
}

static int p36_payload_read_u32(FILE *fp, uint32_t *v, uint64_t *remaining,
                                char *err, size_t errlen) {
    return p36_payload_read_bytes(fp, v, sizeof(*v), remaining, err, errlen);
}

#ifndef P36_NO_GPU
static int p36_payload_write_tensor(FILE *fp, const p36_gpu_tensor *tensor,
                                    uint64_t bytes, char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    uint64_t off = 0;
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > sizeof(buf)) n = sizeof(buf);
        if (!p36_gpu_tensor_read(tensor, off, buf, n) ||
            fwrite(buf, 1, (size_t)n, fp) != n)
        {
            p36_payload_set_err(err, errlen, "failed to write GPU session payload");
            return 1;
        }
        off += n;
    }
    return 0;
}

static int p36_payload_read_tensor(p36_gpu_tensor *tensor, FILE *fp,
                                   uint64_t bytes, uint64_t *remaining,
                                   char *err, size_t errlen) {
    unsigned char buf[64 * 1024];
    uint64_t off = 0;
    if (!remaining || *remaining < bytes) {
        p36_payload_set_err(err, errlen, "truncated GPU session payload");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > sizeof(buf)) n = sizeof(buf);
        if (fread(buf, 1, (size_t)n, fp) != n ||
            !p36_gpu_tensor_write(tensor, off, buf, n))
        {
            p36_payload_set_err(err, errlen, "failed to read GPU session payload");
            return 1;
        }
        off += n;
    }
    *remaining -= bytes;
    return 0;
}

static int p36_payload_write_recurrent_state(FILE *fp,
                                              const p36_gpu_tensor *tensor,
                                              bool f16,
                                              char *err, size_t errlen) {
    if (!f16)
        return p36_payload_write_tensor(fp, tensor,
                                        p36_recurrent_state_bytes(), err, errlen);
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = p36_recurrent_state_bytes() / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (!p36_gpu_tensor_read(tensor, off * sizeof(uint16_t), half,
                                  n * sizeof(uint16_t))) {
            p36_payload_set_err(err, errlen, "failed to read FP16 recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) full[i] = p36_f16_to_f32(half[i]);
        if (fwrite(full, sizeof(float), (size_t)n, fp) != n) {
            p36_payload_set_err(err, errlen, "failed to write recurrent state");
            return 1;
        }
    }
    return 0;
}

static int p36_payload_read_recurrent_state(p36_gpu_tensor *tensor, FILE *fp,
                                             bool f16, uint64_t *remaining,
                                             char *err, size_t errlen) {
    uint64_t bytes = p36_recurrent_state_bytes();
    if (!f16)
        return p36_payload_read_tensor(tensor, fp, bytes, remaining, err, errlen);
    if (!remaining || *remaining < bytes) {
        p36_payload_set_err(err, errlen, "truncated recurrent state");
        return 1;
    }
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = bytes / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (fread(full, sizeof(float), (size_t)n, fp) != n) {
            p36_payload_set_err(err, errlen, "failed to read recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) half[i] = p36_f32_to_f16(full[i]);
        if (!p36_gpu_tensor_write(tensor, off * sizeof(uint16_t), half,
                                   n * sizeof(uint16_t))) {
            p36_payload_set_err(err, errlen, "failed to upload FP16 recurrent state");
            return 1;
        }
    }
    *remaining -= bytes;
    return 0;
}
#endif

/* Qwen4 (qwen4exp: GGUF and BCQ) carries state outside the Qwen3.5 layout:
 * the PLE conv history, the last-row residuals (MTP input), the QSA pooled
 * index keys of every full-attention layer (+ the MTP layer) and the MTP KV.
 * None of it can be rebuilt from the attention KV.  Without this section a
 * restored session ran with another prompt's PLE/QSA state (different logits
 * from the first decoded token, wrong sparse-attention picks past 2048) and
 * an empty MTP history.  One walker sizes, writes and reads it so the three
 * cannot drift apart. */
enum { P36_PAYLOAD_Q4_MAGIC = 0x54533451u }; /* "Q4ST" */
enum { P36_Q4W_SIZE, P36_Q4W_WRITE, P36_Q4W_READ };

#ifndef P36_NO_GPU
static bool p36_payload_has_q4(const p36_session *s) {
    return s && s->engine && s->engine->variant == P36_VARIANT_QWEN4EXP &&
           p36_engine_uses_vulkan_runtime(s->engine) && s->runtime &&
           ((const p36_vulkan_runtime *)s->runtime)->q4_ple_state;
}

static uint32_t p36_q4_payload_flags(const p36_vulkan_runtime *rt) {
    return (rt->qsa_max_blocks ? 1u : 0u) | (rt->mtp_full.k ? 2u : 0u) |
           (rt->last_h_raw ? 4u : 0u) | (rt->qsa_kpool_q8[P36_N_LAYER] ? 8u : 0u);
}

static int p36_q4_payload_walk(p36_session *s, uint32_t rows, int mode, FILE *fp,
                               uint64_t *bytes, uint64_t *remaining,
                               char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint32_t flags = p36_q4_payload_flags(rt);
    if (mode == P36_Q4W_SIZE) {
        *bytes += 3u * sizeof(uint32_t);
    } else if (mode == P36_Q4W_WRITE) {
        if (p36_payload_write_u32(fp, P36_PAYLOAD_Q4_MAGIC, err, errlen) != 0 ||
            p36_payload_write_u32(fp, flags, err, errlen) != 0 ||
            p36_payload_write_u32(fp, rows, err, errlen) != 0) return 1;
    } else {
        uint32_t magic = 0, saved_flags = 0, saved_rows = 0;
        if (p36_payload_read_u32(fp, &magic, remaining, err, errlen) != 0 ||
            p36_payload_read_u32(fp, &saved_flags, remaining, err, errlen) != 0 ||
            p36_payload_read_u32(fp, &saved_rows, remaining, err, errlen) != 0) return 1;
        if (magic != P36_PAYLOAD_Q4_MAGIC || saved_rows != rows) {
            p36_payload_set_err(err, errlen, "KV checkpoint lacks Qwen4 PLE/QSA/MTP state");
            return 1;
        }
        if (saved_flags != flags) {
            p36_payload_set_err(err, errlen, "KV checkpoint Qwen4 state layout differs (QSA/MTP settings)");
            return 1;
        }
    }

    const uint32_t nblk_all = (rows + 3u) / 4u;
    const uint32_t nblk = nblk_all < rt->qsa_max_blocks ? nblk_all : rt->qsa_max_blocks;
    struct { p36_gpu_tensor *t; uint64_t n; } part[8 + 3 * (P36_MAX_LAYER + 1)];
    int np = 0;
    part[np].t = rt->q4_ple_state; part[np++].n = p36_gpu_tensor_bytes(rt->q4_ple_state);
    part[np].t = rt->q4_last_h;    part[np++].n = p36_gpu_tensor_bytes(rt->q4_last_h);
    part[np].t = rt->last_h;       part[np++].n = (uint64_t)P36_N_EMBD * sizeof(float);
    if (rt->last_h_raw) { part[np].t = rt->last_h_raw; part[np++].n = (uint64_t)P36_N_EMBD * sizeof(float); }
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        if (!rt->qsa_kpool_q8[il]) continue;
        part[np].t = rt->qsa_kpool_q8[il];  part[np++].n = (uint64_t)nblk * 128u;
        part[np].t = rt->qsa_kpool_sc[il];  part[np++].n = (uint64_t)nblk * sizeof(float);
        part[np].t = rt->qsa_kraw_tail[il]; part[np++].n = 4u * 128u * sizeof(float);
    }
    if (rt->mtp_full.k) {
        if (rt->mtp_full.cap < rows) {
            p36_payload_set_err(err, errlen, "Vulkan MTP KV cache is shorter than checkpoint");
            return 1;
        }
        part[np].t = rt->mtp_full.k; part[np++].n = (uint64_t)rows * rt->mtp_full.k_row_bytes;
        part[np].t = rt->mtp_full.v; part[np++].n = (uint64_t)rows * rt->mtp_full.v_row_bytes;
    }
    for (int i = 0; i < np; i++) {
        if (!part[i].t || part[i].n > p36_gpu_tensor_bytes(part[i].t)) {
            p36_payload_set_err(err, errlen, "Qwen4 session state tensor missing or too small");
            return 1;
        }
        if (mode == P36_Q4W_SIZE) *bytes += part[i].n;
        else if (mode == P36_Q4W_WRITE) {
            if (p36_payload_write_tensor(fp, part[i].t, part[i].n, err, errlen) != 0) return 1;
        } else if (p36_payload_read_tensor(part[i].t, fp, part[i].n, remaining, err, errlen) != 0) {
            return 1;
        }
    }
    if (mode == P36_Q4W_READ) {
        rt->q4_mtp_fh_valid = false;
        rt->q4_mtp_fh_topk_valid = false;
        rt->q4_mtp_fh_want_topk = false;
    }
    return 0;
}
#endif

uint64_t p36_session_payload_bytes(p36_session *s) {
    if (!s || s->vision_state) return 0;
    uint32_t rows = (uint32_t)s->checkpoint.len;
    bool typed = s->engine &&
        (s->engine->cache_type_k != P36_KV_CACHE_F16 ||
         s->engine->cache_type_v != P36_KV_CACHE_F16);
    uint64_t bytes = (uint64_t)(typed ? P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS) * sizeof(uint32_t);
    bytes += (uint64_t)rows * sizeof(int32_t);
    bytes += (uint64_t)P36_N_VOCAB * sizeof(float);
    if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
        /* Must equal ink->swa_kv_cap (core_inkling2.inc, 1024), which is what
         * p36_session_save_payload writes and p36_session_load_payload reads.
         * It was 2048 here, so for rows > 1024 the declared payload was larger
         * than the bytes written (89,128,960 bytes too many at rows >= 2048)
         * and the disk KV store rejected every such file as truncated.
         * Nabu 2026-11-29. */
        uint32_t swa_cap = 1024u;
        uint32_t swa_rows = rows < swa_cap ? rows : swa_cap;
        uint64_t conv_layer_bytes = (2ull * 3ull * 1024ull + 2ull * 3ull * 2304ull) * sizeof(float);
        for (uint32_t il = 0; il < 48u; il++) {
            bool is_swa = ((il % 6u) != 5u);
            uint32_t kv_rows = is_swa ? swa_rows : ((rows + 31u) & ~31u);
            bytes += sizeof(uint32_t) + 2ull * (uint64_t)kv_rows * p36_ink_kv_row_bytes() + conv_layer_bytes;
        }
        return bytes;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            bytes += sizeof(uint32_t) +
                     p36_full_k_bytes(rows, s->engine->cache_type_k) +
                     p36_full_v_bytes(rows, s->engine->cache_type_v);
        } else {
            bytes += p36_recurrent_conv_bytes() + p36_recurrent_state_bytes();
        }
    }
#ifndef P36_NO_GPU
    if (p36_payload_has_q4(s) &&
        p36_q4_payload_walk(s, rows, P36_Q4W_SIZE, NULL, &bytes, NULL, NULL, 0) != 0) return 0;
#endif
    return bytes;
}

int p36_session_write_staged_payload(const p36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen) {
    if (!payload || !payload->path || !fp) {
        p36_payload_set_err(err, errlen, "invalid staged session payload");
        return 1;
    }
    FILE *src = fopen(payload->path, "rb");
    if (!src) {
        p36_payload_set_err(err, errlen, "failed to open staged session payload");
        return 1;
    }
    int rc = p36_payload_copy_file_bytes(src, fp, payload->bytes, err, errlen);
    if (fclose(src) != 0 && rc == 0) {
        p36_payload_set_err(err, errlen, "failed to close staged session payload");
        return 1;
    }
    return rc;
}

void p36_session_payload_file_free(p36_session_payload_file *payload) {
    if (!payload) return;
    if (payload->path) {
        unlink(payload->path);
        free(payload->path);
    }
    memset(payload, 0, sizeof(*payload));
}

int p36_session_stage_payload(p36_session *s, p36_session_payload_file *out,
                              char *err, size_t errlen) {
    if (!out) {
        p36_payload_set_err(err, errlen, "invalid session payload staging request");
        return 1;
    }
    memset(out, 0, sizeof(*out));
    if (!s || !s->checkpoint_valid || s->vision_state) {
        p36_payload_set_err(err, errlen, "session has no valid checkpoint to stage");
        return 1;
    }

    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";
    size_t tmpl_len = strlen(tmpdir) + sizeof("/p36-session-payload.XXXXXX");
    char *tmpl = xmalloc(tmpl_len);
    snprintf(tmpl, tmpl_len, "%s/p36-session-payload.XXXXXX", tmpdir);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        free(tmpl);
        p36_payload_set_err(err, errlen, "failed to create staged session payload");
        return 1;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err && errlen)
            snprintf(err, errlen, "failed to open staged session payload: %s",
                     strerror(saved));
        return 1;
    }

    int rc = p36_session_save_payload(s, fp, err, errlen);
    if (rc == 0 && fflush(fp) != 0) {
        p36_payload_set_err(err, errlen, "failed to flush staged session payload");
        rc = 1;
    }
    off_t pos = -1;
    if (rc == 0) {
        pos = ftello(fp);
        if (pos < 0) {
            p36_payload_set_err(err, errlen, "failed to measure staged session payload");
            rc = 1;
        }
    }
    if (fclose(fp) != 0 && rc == 0) {
        p36_payload_set_err(err, errlen, "failed to close staged session payload");
        rc = 1;
    }
    if (rc != 0) {
        unlink(tmpl);
        free(tmpl);
        return 1;
    }
    out->path = p36_strdup(tmpl);
    out->bytes = (uint64_t)pos;
    free(tmpl);
    return 0;
}

int p36_session_save_payload(p36_session *s, FILE *fp, char *err, size_t errlen) {
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload save arguments");
        return 1;
    }
    if (!s->checkpoint_valid) {
        p36_payload_set_err(err, errlen, "session has no valid checkpoint to save");
        return 1;
    }
    if (s->vision_state) {
        p36_payload_set_err(err, errlen, "image-conditioned checkpoints are not persistent");
        return 1;
    }
    /* A cheap rewind to the start of the verified tail restores the state but not
     * the logits; rt->logits then holds the verifier's rows, and a payload that
     * stored them would answer an identical prompt with the wrong next token. */
    if (s->logits_stale) {
        p36_payload_set_err(err, errlen, "checkpoint logits are stale after a speculative rollback");
        return 1;
    }
    uint32_t rows = (uint32_t)s->checkpoint.len;
    bool typed = s->engine &&
        (s->engine->cache_type_k != P36_KV_CACHE_F16 ||
         s->engine->cache_type_v != P36_KV_CACHE_F16);
    uint32_t h[P36_PAYLOAD_U32_FIELDS_TYPED_KV] = {
        P36_PAYLOAD_MAGIC,
        typed ? P36_PAYLOAD_VERSION_TYPED_KV : P36_PAYLOAD_VERSION,
        (uint32_t)s->ctx_size,
        s->engine && s->engine->backend == P36_BACKEND_CPU ?
            ((p36_cpu_runtime *)s->runtime)->prefill_cap :
#ifndef P36_NO_GPU
            ((p36_vulkan_runtime *)s->runtime)->prefill_cap,
#else
            0,
#endif
        rows,
        P36_N_VOCAB,
        P36_N_LAYER,
        P36_N_HEAD_KV,
        P36_N_HEAD_DIM,
        P36_N_VALUE_DIM,
        P36_N_SSM_CONV,
        P36_N_SSM_CONV_DIM,
        P36_N_SSM_STATE,
        P36_N_SSM_DT_RANK,
        s->engine ? (uint32_t)s->engine->cache_type_k : 0,
        s->engine ? (uint32_t)s->engine->cache_type_v : 0,
    };
    uint32_t nfields = typed ? P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS;
    for (uint32_t i = 0; i < nfields; i++) {
        if (p36_payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    }
    if (p36_payload_write_bytes(fp, s->checkpoint.v,
                                (uint64_t)rows * sizeof(int32_t),
                                err, errlen) != 0) return 1;
    if (s->engine->backend == P36_BACKEND_CPU) {
        p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            if (p36_layer_is_full_attention(il)) {
                p36_full_attn_cache *c = &rt->full[il];
                if (!c->k || !c->v || c->len < rows) {
                    p36_payload_set_err(err, errlen, "CPU KV cache is shorter than checkpoint");
                    return 1;
                }
                if (p36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->k, p36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->v, p36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                    return 1;
            } else {
                p36_recurrent_cache *c = &rt->recurrent[il];
                if (p36_payload_write_bytes(fp, c->conv, p36_recurrent_conv_bytes(), err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->state, p36_recurrent_state_bytes(), err, errlen) != 0)
                    return 1;
            }
        }
        return 0;
    }
#ifdef P36_NO_GPU
    return p36_unsupported_runtime(err, errlen);
#else
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt) return p36_unsupported_runtime(err, errlen);
    if (s->logits_host_valid) {
        if (p36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
    } else if (p36_payload_write_tensor(fp, rt->logits,
                                        (uint64_t)P36_N_VOCAB * sizeof(float),
                                        err, errlen) != 0) {
        return 1;
    }
    if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
        p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
        if (!ink) return p36_unsupported_runtime(err, errlen);
        const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
        const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            uint32_t kv_rows = ink->is_swa_logical[il]
                ? (rows < ink->swa_kv_cap ? rows : ink->swa_kv_cap)
                : ((rows + 31u) & ~31u);
            uint32_t cap = ink->is_swa_logical[il] ? ink->swa_kv_cap : ink->full_kv_cap;
            if (!ink->kv_k[il] || !ink->kv_v[il] || cap < kv_rows) {
                p36_payload_set_err(err, errlen, "Vulkan Inkling2 KV cache is shorter than checkpoint");
                return 1;
            }
            uint64_t kv_bytes = (uint64_t)kv_rows * p36_ink_kv_row_bytes();
            if (p36_payload_write_u32(fp, kv_rows, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->kv_k[il], kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->kv_v[il], kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_k[il], conv_kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_v[il], conv_kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_attn_post[il], conv_post_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_ffn_post[il], conv_post_bytes, err, errlen) != 0)
                return 1;
        }
        return 0;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            p36_vulkan_full_attn_cache *c = &rt->full[il];
            if (!c->k || !c->v || c->cap < rows) {
                p36_payload_set_err(err, errlen, "Vulkan KV cache is shorter than checkpoint");
                return 1;
            }
            if (p36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, c->k, p36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                p36_payload_write_tensor(fp, c->v, p36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                return 1;
        } else {
            p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
            if (p36_payload_write_tensor(fp, c->conv, p36_recurrent_conv_bytes(), err, errlen) != 0 ||
                p36_payload_write_recurrent_state(fp, c->state,
                                                  rt->recur_state_f16,
                                                  err, errlen) != 0)
                return 1;
        }
    }
    if (p36_payload_has_q4(s) &&
        p36_q4_payload_walk(s, rows, P36_Q4W_WRITE, fp, NULL, NULL, err, errlen) != 0) return 1;
    return 0;
#endif
}

static int p36_session_load_payload_impl(p36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) {
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload load arguments");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    uint32_t magic = 0, version = 0, third = 0;
    if (p36_payload_read_u32(fp, &magic, &remaining, err, errlen) != 0 ||
        p36_payload_read_u32(fp, &version, &remaining, err, errlen) != 0 ||
        p36_payload_read_u32(fp, &third, &remaining, err, errlen) != 0)
    {
        if (err && errlen) snprintf(err, errlen, "failed to read session payload header");
        return 1;
    }
    if (magic != P36_PAYLOAD_MAGIC) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload format");
        return 1;
    }
    if (version == P36_PAYLOAD_VERSION_TOKEN_ONLY) {
        uint32_t n_tokens = third;
        if (n_tokens >= (uint32_t)s->ctx_size) {
            p36_payload_set_err(err, errlen, "token-only checkpoint does not fit current context");
            return 1;
        }
        if (remaining != (uint64_t)n_tokens * sizeof(int32_t)) {
            if (err && errlen) snprintf(err, errlen, "mismatched token-only payload size");
            return 1;
        }
        p36_tokens prompt = {0};
        for (uint32_t i = 0; i < n_tokens; i++) {
            int32_t tok = 0;
            if (p36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen) != 0) {
                p36_tokens_free(&prompt);
                return 1;
            }
            p36_tokens_push(&prompt, tok);
        }
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        int rc = prompt.len ? p36_session_sync(s, &prompt, err, errlen) : 0;
        if (!prompt.len) p36_session_reset_runtime(s);
        p36_tokens_free(&prompt);
        if (rc != 0) return 1;
        s->checkpoint_valid = true;
        return 0;
    }
    if (version != P36_PAYLOAD_VERSION && version != P36_PAYLOAD_VERSION_TYPED_KV) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload version");
        return 1;
    }

    uint32_t nfields = version == P36_PAYLOAD_VERSION_TYPED_KV ?
        P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS;
    uint32_t h[P36_PAYLOAD_U32_FIELDS_TYPED_KV] = {0};
    h[0] = magic;
    h[1] = version;
    h[2] = third;
    for (uint32_t i = 3; i < nfields; i++) {
        if (p36_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    }
    uint32_t saved_ctx = h[2];
    uint32_t n_tokens = h[4];
    if (saved_ctx > (uint32_t)s->ctx_size || n_tokens >= (uint32_t)s->ctx_size) {
        p36_payload_set_err(err, errlen, "KV checkpoint does not fit current context");
        return 1;
    }
    if (h[5] != P36_N_VOCAB || h[6] != P36_N_LAYER ||
        h[7] != P36_N_HEAD_KV || h[8] != P36_N_HEAD_DIM ||
        h[9] != P36_N_VALUE_DIM || h[10] != P36_N_SSM_CONV ||
        h[11] != P36_N_SSM_CONV_DIM || h[12] != P36_N_SSM_STATE ||
        h[13] != P36_N_SSM_DT_RANK)
    {
        p36_payload_set_err(err, errlen, "KV checkpoint was written for a different p36 layout");
        return 1;
    }
    p36_kv_cache_type payload_type_k = version == P36_PAYLOAD_VERSION_TYPED_KV ?
        (p36_kv_cache_type)h[14] : P36_KV_CACHE_F16;
    p36_kv_cache_type payload_type_v = version == P36_PAYLOAD_VERSION_TYPED_KV ?
        (p36_kv_cache_type)h[15] : P36_KV_CACHE_F16;
    if (payload_type_k > P36_KV_CACHE_Q4_0 || payload_type_v > P36_KV_CACHE_Q4_0 ||
        !s->engine ||
        s->engine->cache_type_k != payload_type_k ||
        s->engine->cache_type_v != payload_type_v)
    {
        p36_payload_set_err(err, errlen, "KV checkpoint was written with a different cache type");
        return 1;
    }

    /* From here the live state is overwritten: drop vision spans, rope_delta and
     * any pending MTP draft along with the checkpoint, not just the tokens. */
    p36_session_invalidate(s);
    if (!p36_session_reserve_kv(s, n_tokens, 0)) {
        p36_payload_set_err(err, errlen, "failed to grow KV cache for checkpoint");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t tok = 0;
        if (p36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen) != 0) return 1;
        p36_tokens_push(&s->checkpoint, tok);
    }
    if (s->engine->backend == P36_BACKEND_CPU) {
        p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_read_bytes(fp, s->logits,
                                   (uint64_t)P36_N_VOCAB * sizeof(float),
                                   &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            if (p36_layer_is_full_attention(il)) {
                uint32_t rows = 0;
                p36_full_attn_cache *c = &rt->full[il];
                if (p36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                if (rows != n_tokens || rows > c->cap) {
                    p36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                    return 1;
                }
                c->len = rows;
                if (p36_payload_read_bytes(fp, c->k, p36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                    p36_payload_read_bytes(fp, c->v, p36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                    return 1;
            } else {
                p36_recurrent_cache *c = &rt->recurrent[il];
                if (p36_payload_read_bytes(fp, c->conv, p36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                    p36_payload_read_bytes(fp, c->state, p36_recurrent_state_bytes(), &remaining, err, errlen) != 0)
                    return 1;
            }
        }
    } else {
#ifdef P36_NO_GPU
        return p36_unsupported_runtime(err, errlen);
#else
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_read_tensor(rt->logits, fp,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = false;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
        if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
            p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
            if (!ink) return p36_unsupported_runtime(err, errlen);
            const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
            const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
            for (uint32_t il = 0; il < ink->n_logical; il++) {
                uint32_t expected_rows = ink->is_swa_logical[il]
                    ? (n_tokens < ink->swa_kv_cap ? n_tokens : ink->swa_kv_cap)
                    : ((n_tokens + 31u) & ~31u);
                uint32_t cap = ink->is_swa_logical[il] ? ink->swa_kv_cap : ink->full_kv_cap;
                uint32_t kv_rows = 0;
                if (p36_payload_read_u32(fp, &kv_rows, &remaining, err, errlen) != 0) return 1;
                if (kv_rows != expected_rows || kv_rows > cap) {
                    p36_payload_set_err(err, errlen, "KV checkpoint Inkling2 KV length mismatch");
                    return 1;
                }
                uint64_t kv_bytes = (uint64_t)kv_rows * p36_ink_kv_row_bytes();
                if (p36_payload_read_tensor(ink->kv_k[il], fp, kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->kv_v[il], fp, kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_k[il], fp, conv_kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_v[il], fp, conv_kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_attn_post[il], fp, conv_post_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_ffn_post[il], fp, conv_post_bytes, &remaining, err, errlen) != 0)
                    return 1;
            }
        } else {
            for (uint32_t il = 0; il < P36_N_LAYER; il++) {
                if (p36_layer_is_full_attention(il)) {
                    uint32_t rows = 0;
                    p36_vulkan_full_attn_cache *c = &rt->full[il];
                    if (p36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                    if (rows != n_tokens || rows > c->cap) {
                        p36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                        return 1;
                    }
                    if (p36_payload_read_tensor(c->k, fp, p36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                        p36_payload_read_tensor(c->v, fp, p36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                        return 1;
                } else {
                    p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
                    if (p36_payload_read_tensor(c->conv, fp, p36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                        p36_payload_read_recurrent_state(c->state, fp,
                                                         rt->recur_state_f16,
                                                         &remaining, err, errlen) != 0)
                        return 1;
                }
            }
            if (p36_payload_has_q4(s) &&
                p36_q4_payload_walk(s, n_tokens, P36_Q4W_READ, fp, NULL, &remaining, err, errlen) != 0)
                return 1;
        }
#endif
    }
    if (remaining != 0) {
        p36_payload_set_err(err, errlen, "trailing bytes in session payload");
        p36_session_invalidate(s);
        return 1;
    }
    s->checkpoint_valid = true;
    return 0;
}

int p36_session_load_payload(p36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) {
    int rc = p36_session_load_payload_impl(s, fp, payload_bytes, err, errlen);
    /* A load that fails after pushing tokens leaves valid=false with len>0
     * (BROKEN); make that an explicit empty session instead. */
    if (rc != 0 && s && !s->checkpoint_valid && s->checkpoint.len > 0) p36_session_invalidate(s);
    if (rc == 0) P36_SESSION_ASSERT(s, "load_payload");
    return rc;
}

int p36_session_save_snapshot(p36_session *s, p36_session_snapshot *snap, char *err, size_t errlen) {
    p36_payload_header hdr;
    uint64_t bytes;
    uint8_t *p;
    if (!s || !snap) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot save arguments");
        return 1;
    }
    bytes = sizeof(hdr) + (uint64_t)s->checkpoint.len * sizeof(int32_t);
    if (snap->cap < bytes) {
        snap->ptr = xrealloc(snap->ptr, (size_t)bytes);
        snap->cap = bytes;
    }
    hdr.magic = P36_PAYLOAD_MAGIC;
    hdr.version = P36_PAYLOAD_VERSION_TOKEN_ONLY;
    hdr.n_tokens = (uint32_t)s->checkpoint.len;
    memcpy(snap->ptr, &hdr, sizeof(hdr));
    p = snap->ptr + sizeof(hdr);
    if (hdr.n_tokens) memcpy(p, s->checkpoint.v, (size_t)hdr.n_tokens * sizeof(int32_t));
    snap->len = bytes;
    (void)err;
    (void)errlen;
    return 0;
}

int p36_session_load_snapshot(p36_session *s, const p36_session_snapshot *snap, char *err, size_t errlen) {
    const p36_payload_header *hdr;
    const int32_t *tok;
    if (!s || !snap || !snap->ptr || snap->len < sizeof(p36_payload_header)) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot payload");
        return 1;
    }
    hdr = (const p36_payload_header *)snap->ptr;
    if (hdr->magic != P36_PAYLOAD_MAGIC ||
        hdr->version != P36_PAYLOAD_VERSION_TOKEN_ONLY)
    {
        if (err && errlen) snprintf(err, errlen, "unsupported snapshot format");
        return 1;
    }
    if (snap->len != sizeof(*hdr) + (uint64_t)hdr->n_tokens * sizeof(int32_t)) {
        if (err && errlen) snprintf(err, errlen, "mismatched snapshot size");
        return 1;
    }
    tok = (const int32_t *)(snap->ptr + sizeof(*hdr));
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    for (uint32_t i = 0; i < hdr->n_tokens; i++) p36_tokens_push(&s->checkpoint, tok[i]);
    if (s->checkpoint.len > 0) {
        p36_tokens prompt = {0};
        p36_tokens_copy(&prompt, &s->checkpoint);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        if (p36_session_sync(s, &prompt, err, errlen) != 0) {
            p36_tokens_free(&prompt);
            return 1;
        }
        p36_tokens_free(&prompt);
    } else {
        p36_session_reset_runtime(s);
    }
    s->checkpoint_valid = true;
    return 0;
}

void p36_session_snapshot_free(p36_session_snapshot *snap) {
    if (!snap) return;
    free(snap->ptr);
    memset(snap, 0, sizeof(*snap));
}

int p36_qwen35_n_layer(void) {
    return P36_N_LAYER;
}

int p36_qwen35_n_embd(void) {
    return P36_N_EMBD;
}

int p36_qwen35_n_vocab(void) {
    return P36_N_VOCAB;
}

int p36_engine_prefill_layers(p36_engine *e,
                              const p36_tokens *prompt,
                              int ctx_size,
                              float *layer_out,
                              float *logits,
                              char *err,
                              size_t errlen) {
    (void)e;
    (void)prompt;
    (void)ctx_size;
    (void)layer_out;
    (void)logits;
    return p36_unsupported_runtime(err, errlen);
}

int p36_compare_prefill_layers(p36_engine *p36_e,
                               p36_engine *other_e,
                               const p36_tokens *prompt,
                               int ctx_size,
                               float *p36_layer_out,
                               float *other_layer_out,
                               float *p36_logits,
                               float *other_logits,
                               char *err,
                               size_t errlen) {
    (void)p36_e;
    (void)other_e;
    (void)prompt;
    (void)ctx_size;
    (void)p36_layer_out;
    (void)other_layer_out;
    (void)p36_logits;
    (void)other_logits;
    return p36_unsupported_runtime(err, errlen);
}

/* Teacher-forced scoring for perplexity.  Runs tokens[0..len) through the
 * batched prefill graph with logits for every row, and for each position
 * p in [first, len) writes the negative log-likelihood of tokens[p] given
 * tokens[0..p), the argmax token, and the argmax probability.  Output arrays
 * hold len - first entries (any may be NULL except nll_out).  The session is
 * invalidated before and after: this is a measurement path, not a cache. */
int p36_session_score_tokens(p36_session *s, const p36_tokens *tokens, int first,
                             float *nll_out, int *argmax_out, float *pmax_out,
                             char *err, size_t errlen) {
    if (!s || !tokens || !nll_out || first < 1 || first >= tokens->len) {
        if (err && errlen) snprintf(err, errlen, "bad score arguments");
        return 1;
    }
#ifndef P36_NO_GPU
    if (!p36_engine_uses_vulkan_runtime(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "scoring needs the Vulkan backend");
        return 1;
    }
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint32_t n_vocab = P36_N_VOCAB;
    uint32_t stride = n_vocab;
    if (e->variant == P36_VARIANT_INKLING2_LOOP && e->ink_hparams) {
        stride = ((const p36_inkling2_hparams *)e->ink_hparams)->n_vocab_padded;
    }
    uint32_t cap = rt ? rt->prefill_cap : 0u;
    if (!cap) {
        if (err && errlen) snprintf(err, errlen, "no Vulkan runtime");
        return 1;
    }
    if ((uint32_t)tokens->len < cap) cap = (uint32_t)tokens->len;
    /* Host-readable, not scratch: scratch can come from the device-private
     * pool, which has no host mapping, and these rows are read back. */
    p36_gpu_tensor *all = p36_gpu_tensor_alloc((uint64_t)cap * stride * sizeof(float));
    float *row = malloc((size_t)stride * sizeof(float) * cap);
    if (!all || !row) {
        p36_gpu_tensor_free(all);
        free(row);
        if (err && errlen) snprintf(err, errlen, "out of memory for %u-row logits", cap);
        return 1;
    }
    int rc = 0;
    p36_session_invalidate(s);
    p36_gpu_stream_expert_cache_reset_route_hotness();
    for (int i = 0; i < tokens->len && rc == 0; ) {
        int n = tokens->len - i;
        if (n > (int)cap) n = (int)cap;
        /* Row r predicts tokens[i + r + 1]; only keep rows feeding [first, len). */
        int r0 = first - 1 - i;
        if (r0 < 0) r0 = 0;
        int r1 = tokens->len - 1 - i;      /* exclusive */
        if (r1 > n) r1 = n;
        const bool want = r0 < r1;
        if (!p36_session_reserve_kv(s, (uint32_t)(i + n), (uint32_t)s->checkpoint.len) ||
            !p36_forward_tokens_vulkan_into(s, tokens->v + i, NULL, NULL, (uint32_t)n,
                                            (uint32_t)i, want ? all : NULL, want)) {
            if (err && errlen) snprintf(err, errlen, "score forward failed at token %d", i);
            rc = 1;
            break;
        }
        for (int j = 0; j < n; j++) p36_tokens_push(&s->checkpoint, tokens->v[i + j]);
        s->checkpoint_valid = true;
        if (want) {
            if (!p36_gpu_tensor_read(all, (uint64_t)r0 * stride * sizeof(float), row,
                                     (uint64_t)(r1 - r0) * stride * sizeof(float))) {
                if (err && errlen) snprintf(err, errlen, "logits readback failed");
                rc = 1;
                break;
            }
            for (int r = r0; r < r1; r++) {
                const float *lg = row + (size_t)(r - r0) * stride;
                const int target = tokens->v[i + r + 1];
                float mx = -INFINITY;
                int am = 0;
                for (uint32_t k = 0; k < n_vocab; k++) if (lg[k] > mx) { mx = lg[k]; am = (int)k; }
                double sum = 0.0;
                for (uint32_t k = 0; k < n_vocab; k++) sum += exp((double)lg[k] - mx);
                const double lse = (double)mx + log(sum);
                const int o = i + r + 1 - first;
                nll_out[o] = (target >= 0 && (uint32_t)target < n_vocab)
                    ? (float)(lse - lg[target]) : NAN;
                if (argmax_out) argmax_out[o] = am;
                if (pmax_out) pmax_out[o] = (float)exp((double)mx - lse);
            }
        }
        i += n;
    }
    p36_gpu_tensor_free(all);
    free(row);
    p36_session_invalidate(s);
    return rc;
#else
    (void)argmax_out;
    (void)pmax_out;
    return p36_unsupported_runtime(err, errlen);
#endif
}
