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
        if (rt->rod04_split_snapshot) {
            if (err && errlen) snprintf(err, errlen, "split GDN replay failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }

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
            /* Qwen4 verification writes token embeddings to the
             * previous ping-pong stage. All accepted rows are a prefix,
             * including after a partial commit or accepted-prefix replay. */
            const p36_gpu_tensor *rows = (s->rod04.mode & 8u) &&
                s->engine->variant == P36_VARIANT_QWEN4EXP
                ? rt->embed_stage[(rt->embed_flip ^ 1u) & 1u] : NULL;
            bool ok = h_slice && p36_qwen4_mtp_forward_slice(
                s, verify + 1, h_slice, start_pos + 1u, (uint32_t)(commit_n - 1), false, true, rows, 1u);
            if (!ok && (rows || rt->rod04_split_snapshot)) {
                p36_gpu_tensor_free(h_slice);
                if (err && errlen) snprintf(err, errlen, "MTP refresh failed at pos %u", start_pos);
                p36_session_invalidate(s);
                return -1;
            }
            s->rod04.block.reuse = rows && ok ? commit_n - 1 : 0;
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

/* P36_SPEC_COUPLING_PROBE: diagnostic only.  For a verify row with target
 * distribution p and draft distribution q, log the acceptance probability of
 * the maximal coupling used here (sum_x min(p,q)) next to a Monte-Carlo
 * estimate for a Gumbel-max coupling (shared noise per token id).  Uses its
 * own generator: the request RNG stream is not touched. */
static double p36_probe_u01(uint64_t *x) {
    *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17;
    return ((double)(*x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static void p36_spec_coupling_probe(const p36_spec_dist *p, const p36_spec_dist *q,
                                    int row, int draft_token) {
    static int enabled = -1;
    static uint64_t st = 0x2545f4914f6cdd1dull;
    if (enabled < 0) enabled = getenv("P36_SPEC_COUPLING_PROBE") != NULL;
    if (!enabled || !p || !q || p->n <= 0 || q->n <= 0) return;
    double amax = 0.0;
    for (int k = 0; k < p->n; k++) {
        float qv = p36_spec_dist_lookup_sorted(q, p->ids[k]);
        amax += p->probs[k] < qv ? p->probs[k] : qv;
    }
    enum { NS = 512 };
    int agree = 0;
    for (int t = 0; t < NS; t++) {
        uint64_t seed = st;
        (void)p36_probe_u01(&st);
        /* noise must be a function of token id only within one sample */
        double by = -1e300, bx = -1e300;
        int y = -1, x = -1;
        for (int k = 0; k < p->n; k++) {
            if (!(p->probs[k] > 0.0f)) continue;
            uint64_t h = seed ^ ((uint64_t)(uint32_t)p->ids[k] * 0x9e3779b97f4a7c15ull);
            double g = -log(-log(p36_probe_u01(&h)));
            double v = log((double)p->probs[k]) + g;
            if (v > by) { by = v; y = p->ids[k]; }
        }
        for (int k = 0; k < q->n; k++) {
            if (!(q->probs[k] > 0.0f)) continue;
            uint64_t h = seed ^ ((uint64_t)(uint32_t)q->ids[k] * 0x9e3779b97f4a7c15ull);
            double g = -log(-log(p36_probe_u01(&h)));
            double v = log((double)q->probs[k]) + g;
            if (v > bx) { bx = v; x = q->ids[k]; }
        }
        agree += (x >= 0 && x == y);
    }
    fprintf(stderr, "p36: coupling row=%d np=%d nq=%d amax=%.4f agumbel=%.4f draft_top=%d\n",
            row, p->n, q->n, amax, (double)agree / NS, draft_token == q->top1_id);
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
        p36_spec_coupling_probe(&p_row, &draft_dists[i], i, verify[i + 1]);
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
    s->rod04.block.vn = verify_n + 1;
    s->rod04.block.lookup = verify_n;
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

/* ---------------------------------------------------------------------------
 * HR_COPYRUN: verify long verbatim copies from the context through the
 * prefill path.
 *
 * A turn that rewrites a file, echoes an Edit tool's old_string or quotes
 * code emits long stretches that already exist in the context.  Prompt lookup
 * proposes them for free; verifying N of them is a prefill of N tokens with
 * logits for every row, which runs on the batched (GEMM) path at prefill
 * speed instead of the <=16-row verifier.  Greedy only, exact: a row is kept
 * only while the target's argmax of the previous row equals it.
 *
 * Environment (read once):
 *   HR_COPYRUN=1          enable (default off: behaviour unchanged)
 *   HR_COPYRUN_MAX=N      largest window (default 256, <= P36_COPYRUN_MAX_W)
 *   HR_COPYRUN_MIN=N      smallest window worth a prefill pass (default 32)
 *   HR_COPYRUN_START=N    first window after a miss (default 64)
 *   HR_COPYRUN_ORDER=N    tokens that must match before a copy is proposed (12)
 *   HR_COPYRUN_STREAK=N   the copy must already have held for N tokens (default 64):
 *                         a prefill window costs ~130 ms + ~1 ms/row on the BC250,
 *                         so only long, proven copies pay; short ones stay with MTP
 *   HR_COPYRUN_COOL=N     after a miss, no copy run for N tokens (default 16); a miss
 *                         that kept fewer than HR_COPYRUN_MIN rows also doubles the
 *                         streak requirement (up to 256) until a window fully holds
 *   HR_COPYRUN_ESC=0      no escape proposer (see p36_copyrun_propose_escaped)
 *   HR_COPYRUN_ESC_CHARS=N  escaped copies must already match N characters (default 160)
 *   HR_COPYRUN_HEADG=N    output-projection rows per group (default 64)
 *   HR_COPYRUN_MARGIN=X   greedy: a row's verdict counts only when its top-1/top-2
 *                         logit gap is >= X (default 0 = off).  The prefill GEMMs
 *                         accumulate in FP16, the decode kernels in FP32; a near tie
 *                         is then decided by a plain one-token decode.  Measured
 *                         14.12.: does not restore text identity (the state of the
 *                         copied rows already carries batch numerics), so off.
 *   HR_COPYRUN_LOG=1      one stderr line per window
 *   HR_COPYRUN_SWITCH=F   A/B in one process: copy runs only while file F exists
 *   HR_COPYRUN_PROF=N     diagnostics: sync after forward/head (timings in the log line);
 *                         with P36_VK_PROF_KERNEL=1 a kernel table for the first N windows
 * ------------------------------------------------------------------------- */
static p36_gpu_tensor *g_copyrun_prev_h;   /* q4_last_h before the last copy run */

typedef struct {
    bool enabled;
    bool log;
    const char *switch_path;
    int max_w;
    int min_w;
    int start_w;
    int order;
    int head_g;
    int streak;
    int cool;
    int esc;
    int esc_chars;
    int prof;
    float margin;
} p36_copyrun_cfg_t;

static int p36_copyrun_env_int(const char *name, int def, int lo, int hi) {
    const char *v = getenv(name);
    int x = def;
    if (v && v[0]) x = atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

static const p36_copyrun_cfg_t *p36_copyrun_cfg(void) {
    static p36_copyrun_cfg_t c;
    static bool init;
    if (!init) {
        const char *v = getenv("HR_COPYRUN");
        init = true;
        c.enabled = v && v[0] && v[0] != '0';
        c.log = getenv("HR_COPYRUN_LOG") != NULL;
        c.switch_path = getenv("HR_COPYRUN_SWITCH");
        if (c.switch_path && !c.switch_path[0]) c.switch_path = NULL;
        c.max_w = p36_copyrun_env_int("HR_COPYRUN_MAX", 256, 2, P36_COPYRUN_MAX_W);
        c.min_w = p36_copyrun_env_int("HR_COPYRUN_MIN", 32, 2, c.max_w);
        c.start_w = p36_copyrun_env_int("HR_COPYRUN_START", 64, c.min_w, c.max_w);
        c.order = p36_copyrun_env_int("HR_COPYRUN_ORDER", 12, 1, 256);
        c.streak = p36_copyrun_env_int("HR_COPYRUN_STREAK", 64, 0, 1 << 20);
        c.cool = p36_copyrun_env_int("HR_COPYRUN_COOL", 16, 0, 1 << 20);
        c.esc = p36_copyrun_env_int("HR_COPYRUN_ESC", 1, 0, 1);
        c.esc_chars = p36_copyrun_env_int("HR_COPYRUN_ESC_CHARS", 160, 16, 1 << 20);
        {
            const char *mv = getenv("HR_COPYRUN_MARGIN");
            c.margin = (mv && mv[0]) ? (float)atof(mv) : 0.0f;
            if (!(c.margin >= 0.0f)) c.margin = 0.0f;
        }
        c.head_g = p36_copyrun_env_int("HR_COPYRUN_HEADG", 64, 1, P36_COPYRUN_MAX_W);
        c.prof = p36_copyrun_env_int("HR_COPYRUN_PROF", 0, 0, 1000000);
        if (getenv("HR_COPYRUN_PROF") && c.prof == 0) c.prof = 1;
        if (c.enabled)
            fprintf(stderr, "p36: copyrun on: window %d..%d (start %d), order %d, streak %d, head rows %d, margin %.2f\n",
                    c.min_w, c.max_w, c.start_w, c.order, c.streak, c.head_g, (double)c.margin);
    }
    return &c;
}

/* The switch file may carry overrides "min=N start=N max=N streak=N cool=N esc_chars=N"
 * (A/B of copy-run settings in one process); an empty file keeps the environment settings.
 * Re-parsed when the file's mtime/size change. */
static void p36_copyrun_switch_overrides(p36_copyrun_cfg_t *c) {
    static p36_copyrun_cfg_t base;
    static bool have_base;
    static struct timespec last_m;
    static off_t last_sz = -1;
    struct stat st;
    if (!have_base) { base = *c; have_base = true; }
    if (stat(c->switch_path, &st) != 0) return;
    if (st.st_size == last_sz && st.st_mtim.tv_sec == last_m.tv_sec && st.st_mtim.tv_nsec == last_m.tv_nsec) return;
    last_sz = st.st_size;
    last_m = st.st_mtim;
    c->min_w = base.min_w; c->start_w = base.start_w; c->max_w = base.max_w;
    c->streak = base.streak; c->cool = base.cool; c->esc_chars = base.esc_chars;
    char buf[256];
    FILE *f = fopen(c->switch_path, "r");
    if (!f) return;
    const size_t n = fread(buf, 1, sizeof(buf) - 1u, f);
    fclose(f);
    buf[n] = '\0';
    for (char *tok = strtok(buf, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
        char *eq = strchr(tok, '=');
        if (!eq) continue;
        *eq = '\0';
        const int x = atoi(eq + 1);
        if (!strcmp(tok, "min")) c->min_w = x;
        else if (!strcmp(tok, "start")) c->start_w = x;
        else if (!strcmp(tok, "max")) c->max_w = x;
        else if (!strcmp(tok, "streak")) c->streak = x;
        else if (!strcmp(tok, "cool")) c->cool = x;
        else if (!strcmp(tok, "esc_chars")) c->esc_chars = x;
    }
    if (c->max_w < 2) c->max_w = 2;
    if (c->max_w > P36_COPYRUN_MAX_W) c->max_w = P36_COPYRUN_MAX_W;
    if (c->min_w < 2) c->min_w = 2;
    if (c->min_w > c->max_w) c->min_w = c->max_w;
    if (c->start_w < c->min_w) c->start_w = c->min_w;
    if (c->start_w > c->max_w) c->start_w = c->max_w;
    if (c->streak < 0) c->streak = 0;
    if (c->cool < 0) c->cool = 0;
    if (c->esc_chars < 16) c->esc_chars = 16;
    if (c->log)
        fprintf(stderr, "p36: copyrun switch: window %d..%d (start %d), streak %d, cool %d, esc_chars %d\n",
                c->min_w, c->max_w, c->start_w, c->streak, c->cool, c->esc_chars);
}

/* HR_SPEC_STATS=1 - cumulative MTP cycle statistics split by FlashHead router state, printed
 * every 8 cycles (no device sync): cycles, committed tokens, per draft depth reached/accepted.
 * Only cycles with verify_n <= 6 (MTP drafts; copy-run/lookup windows are wider) are counted. */
static void hr_specstat_note(int verify_n, int commit_n) {
    static int on = -1;
    static long cyc[2], tok[2], reach[2][6], acc[2][6], n;
    if (on < 0) { const char *e = getenv("HR_SPEC_STATS"); on = e && e[0] == '1'; }
    if (!on || verify_n < 1 || verify_n > 6) return;
    const int r = p36_gpu_bcq_fh_router_active() ? 1 : 0;
    cyc[r]++; tok[r] += commit_n;
    for (int d = 1; d < verify_n && d < 6; d++) { reach[r][d]++; if (commit_n > d) acc[r][d]++; }
    if ((++n & 7) == 0) {
        for (int a = 0; a < 2; a++)
            fprintf(stderr, "p36: specstat router=%d cycles=%ld tokens=%ld d1=%ld/%ld d2=%ld/%ld d3=%ld/%ld d4=%ld/%ld\n",
                    a, cyc[a], tok[a], acc[a][1], reach[a][1], acc[a][2], reach[a][2], acc[a][3], reach[a][3],
                    acc[a][4], reach[a][4]);
    }
}

/* HR_ORACLE=1 with HR_ORACLE_SWITCH=F - measurement only (greedy).  File content "r": record the
 * tokens of the running generation by position.  Content "<W>" (2..16): replay - the verify window is the
 * pending token plus the next W-1 recorded tokens, no MTP draft is evaluated (a perfect, free drafter).
 * Rows beyond 4 need the per-row buffers (HR_LOOKUP_K > 1, lookup rows off via HR_LOOKUP_SWITCH). */
enum { HR_ORC_CAP = 1 << 17 };
static int32_t *hr_orc;
static uint32_t hr_orc_last;
static int hr_oracle_mode(void) {   /* 0 off, -1 record, W >= 2 play */
    static int init, on, cur;
    static const char *sw;
    static double last;
    if (!init) {
        const char *e = getenv("HR_ORACLE");
        init = 1;
        sw = getenv("HR_ORACLE_SWITCH");
        on = e && e[0] == '1' && sw && sw[0];
        if (on) {
            hr_orc = malloc((size_t)HR_ORC_CAP * sizeof(int32_t));
            if (hr_orc) memset(hr_orc, 0xff, (size_t)HR_ORC_CAP * sizeof(int32_t)); else on = 0;
        }
    }
    if (!on) return 0;
    const double now = p36_now_sec();
    if (now - last > 0.02) {
        char b[16] = {0};
        last = now;
        cur = 0;
        FILE *f = fopen(sw, "rb");
        if (f) {
            if (fgets(b, sizeof(b), f)) cur = b[0] == 'r' ? -1 : atoi(b);
            fclose(f);
        }
        if (cur > P36_MTP_MAX_DRAFT) cur = P36_MTP_MAX_DRAFT;
        if (cur == 1) cur = 0;
    }
    return cur;
}
static void hr_oracle_rec(uint32_t pos, int tok) {
    if (!hr_orc || pos >= (uint32_t)HR_ORC_CAP) return;
    if (pos + 8u < hr_orc_last)   /* a new request started: forget the old tail */
        memset(hr_orc, 0xff, (size_t)HR_ORC_CAP * sizeof(int32_t));
    hr_orc[pos] = tok;
    hr_orc_last = pos;
}
static int hr_oracle_fill(uint32_t pos, int first, int *verify, int w, int eos) {
    int n = 1;
    if (!hr_orc || pos >= (uint32_t)HR_ORC_CAP || hr_orc[pos] != first) return 1;
    while (n < w && pos + (uint32_t)n < (uint32_t)HR_ORC_CAP && hr_orc[pos + (uint32_t)n] >= 0 && verify[n - 1] != eos) {
        verify[n] = hr_orc[pos + (uint32_t)n];
        n++;
    }
    return n;
}

/* HR_SD_DUMP records (little endian):
 *   draft: "SDR1" u32 req, u32 pos (position the draft is for), u16 depth (1 = first draft), u16 flags (1 sampled,
 *          2 beyond the verify window), i32 input token, i32 draft token, i32 draft runner-up (-1), f32 draft margin,
 *          f16[2048] head input (the vector the output head / FlashHead sees)
 *   token: "SDT1" u32 req, u32 pos, i32 committed token, f32 temperature
 *   main:  "SDM1" u32 req, u32 pos, i32 target top-1, i32 target top-2, f32 top1-top2 logit gap   (greedy only)
 * A draft record is valid for training when the committed tokens at pos-depth+1 .. pos-1 equal the chain's inputs. */
static void hr_sd_draft(p36_vulkan_runtime *rt, uint32_t pos, int depth, int flags, int in_tok, int tok, int tok2, float margin) {
    float m[P36_N_EMBD];
    uint16_t h[P36_N_EMBD];
    if (!hr_sd_fp || !rt->mtp_head || !p36_gpu_tensor_read(rt->mtp_head, 0, m, sizeof(m))) return;
    for (uint32_t i = 0; i < P36_N_EMBD; i++) h[i] = p36_f32_to_f16(m[i]);
    const uint16_t dw[2] = { (uint16_t)depth, (uint16_t)flags };
    const int32_t iw[3] = { in_tok, tok, tok2 };
    fwrite("SDR1", 1, 4, hr_sd_fp); fwrite(&hr_sd_req, 4, 1, hr_sd_fp); fwrite(&pos, 4, 1, hr_sd_fp);
    fwrite(dw, 2, 2, hr_sd_fp); fwrite(iw, 4, 3, hr_sd_fp); fwrite(&margin, 4, 1, hr_sd_fp); fwrite(h, 2, P36_N_EMBD, hr_sd_fp);
    if (hr_sd_v2() && !(flags & 2)) {
        /* v2: the draft layer's 4-stream output state g (input of the head mixer); for the first HR_SD_CHK drafts
         * also the state right after fc + embedding add (x0) and, at depth 1, the layer input h (= target residual) */
        hr_sd_w8192("SDG1", pos, depth, rt->q4_mtp_cur);
        if (hr_sd_chk_left > 0) {
            hr_sd_chk_left--;
            if (hr_sd_chk_x) hr_sd_w8192("SDX1", pos, depth, hr_sd_chk_x);
            if (depth == 1) hr_sd_w8192("SDI1", pos, in_tok, rt->q4_last_h);
        }
    }
    fflush(hr_sd_fp);   /* whole records on disk at any request boundary, also when a cycle ends without a commit */
}
static void hr_sd_commit(uint32_t start_pos, const int *verify, int commit_n, float temp, bool greedy) {
    if (!hr_sd_fp) return;
    for (int i = 0; i < commit_n; i++) {
        const uint32_t pos = start_pos + (uint32_t)i;
        const int32_t t = verify[i];
        fwrite("SDT1", 1, 4, hr_sd_fp); fwrite(&hr_sd_req, 4, 1, hr_sd_fp); fwrite(&pos, 4, 1, hr_sd_fp);
        fwrite(&t, 4, 1, hr_sd_fp); fwrite(&temp, 4, 1, hr_sd_fp);
        if (greedy && (uint32_t)i < hr_tv_n) {
            const uint32_t p1 = pos + 1u;
            float v0, v1;
            memcpy(&v0, &hr_tv[4 * i + 2], sizeof(v0));
            memcpy(&v1, &hr_tv[4 * i + 3], sizeof(v1));
            const float gap = v0 - v1;
            fwrite("SDM1", 1, 4, hr_sd_fp); fwrite(&hr_sd_req, 4, 1, hr_sd_fp); fwrite(&p1, 4, 1, hr_sd_fp);
            fwrite(&hr_tv[4 * i], 4, 2, hr_sd_fp); fwrite(&gap, 4, 1, hr_sd_fp);
        }
    }
    if (hr_sd_v2() && hr_sd_rt && hr_sd_rt->q4_x) hr_sd_rows(hr_sd_rt->q4_x, verify, start_pos, (uint32_t)commit_n);
    hr_sd_last_pos = start_pos + (uint32_t)commit_n;   /* where the next cycle of this request starts */
    fflush(hr_sd_fp);
}

static void hr_rj_tok(p36_engine *e, int tok) {
    static uint8_t *seen;
    if (tok < 0 || tok >= (int)P36_N_VOCAB) return;
    if (!seen) { seen = calloc((size_t)P36_N_VOCAB / 8u + 1u, 1); if (!seen) return; }
    if (seen[tok >> 3] & (1u << (tok & 7))) return;
    seen[tok >> 3] |= (uint8_t)(1u << (tok & 7));
    size_t n = 0;
    char *t = p36_token_text(e, tok, &n);
    fprintf(stderr, "p36: tk %d ", tok);
    for (size_t i = 0; t && i < n; i++) fprintf(stderr, "%02x", (unsigned char)t[i]);
    fputc('\n', stderr);
    free(t);
}

/* HR_LOOKUP_SWITCH=F - prompt-lookup rows in the MTP cycle only while file F exists. */
static int p36_lookup_k_eff(const p36_engine *e) {
    static int init;
    static const char *sw;
    if (!init) {
        init = 1;
        sw = getenv("HR_LOOKUP_SWITCH");
        if (sw && !sw[0]) sw = NULL;
    }
    if (e->lookup_k <= 1 || !sw) return e->lookup_k;
    return access(sw, F_OK) == 0 ? e->lookup_k : 0;
}

/* Opt-in: HR_MTP_DEEP=N continues the MTP draft chain up to N verify rows (<= 16) while every
 * extra draft's margin is >= HR_MTP_DEEP_MARGIN (default 4.0); needs the per-row spec buffers, i.e. the
 * runtime created with HR_LOOKUP_K > 1 (lookup rows may stay off via HR_LOOKUP_SWITCH).
 * HR_MTP_DEEP_SWITCH=F: only while file F exists. */
static int p36_mtp_deep_rows(const p36_engine *e, float *margin) {
    static int init, rows;
    static float m;
    static const char *sw;
    if (!init) {
        const char *v = getenv("HR_MTP_DEEP"), *mv = getenv("HR_MTP_DEEP_MARGIN");
        init = 1;
        rows = (v && v[0]) ? atoi(v) : 0;
        if (rows > 16) rows = 16;
        if (rows > P36_MTP_MAX_DRAFT) rows = P36_MTP_MAX_DRAFT;
        m = (mv && mv[0]) ? (float)atof(mv) : 4.0f;
        sw = getenv("HR_MTP_DEEP_SWITCH");
        if (sw && !sw[0]) sw = NULL;
        if (rows > 0 && e->lookup_k <= 1) {
            fprintf(stderr, "p36: HR_MTP_DEEP ignored (needs HR_LOOKUP_K > 1 for the per-row buffers)\n");
            rows = 0;
        }
        if (rows > 0) fprintf(stderr, "p36: mtp deep chain up to %d rows, margin >= %.2f\n", rows, (double)m);
    }
    *margin = m;
    if (rows <= 0 || (sw && access(sw, F_OK) != 0)) return 0;
    return rows;
}

static bool p36_copyrun_active(void) {
    p36_copyrun_cfg_t *c = (p36_copyrun_cfg_t *)p36_copyrun_cfg();
    if (!c->enabled) return false;
    if (!c->switch_path) return true;
    if (access(c->switch_path, F_OK) != 0) return false;
    p36_copyrun_switch_overrides(c);
    return true;
}

/* Continuation of the newest earlier copy of the last `order` tokens of
 * history = checkpoint + first_token whose match already extends back at
 * least `streak` tokens.  Prefers the newest such match whose continuation
 * fills k tokens, else the longest of the newest 32 matches.  Stops a
 * proposal after EOS.  Returns the number of tokens written. */
static int p36_copyrun_propose(const p36_session *s, int first_token, int order,
                               int streak, int k, int eos_token, int *out) {
    const int *v = s->checkpoint.v;
    const uint32_t len = (uint32_t)s->checkpoint.len;
    int cand[P36_COPYRUN_MAX_W];
    int best = 0, seen = 0;
    if (!v || order < 1 || k <= 0 || len < (uint32_t)order + 1u) return 0;
    if (k > P36_COPYRUN_MAX_W) k = P36_COPYRUN_MAX_W;
    const uint32_t L = len + 1u;                    /* history length incl. first_token */
    const int *suf = v + (len - (uint32_t)(order - 1));  /* order-1 tokens before first_token */
    for (uint32_t i = L - (uint32_t)order; i-- > 0u; ) {
        if (v[i + (uint32_t)order - 1u] != first_token) continue;
        if (order > 1 && memcmp(v + i, suf, (size_t)(order - 1) * sizeof(*v)) != 0) continue;
        if (streak > order) {
            /* history H[x] == v[x] for x < len; the suffix starts at L - order */
            uint32_t m = (uint32_t)order;
            while (m < (uint32_t)streak && i >= m - (uint32_t)order + 1u &&
                   v[i - (m - (uint32_t)order) - 1u] == v[L - (uint32_t)order - (m - (uint32_t)order) - 1u])
                m++;
            if (m < (uint32_t)streak) { if (++seen >= 32) break; continue; }
        }
        const uint32_t c0 = i + (uint32_t)order;
        uint32_t avail = L - c0;
        if (avail > (uint32_t)k) avail = (uint32_t)k;
        int n = 0;
        for (uint32_t t = 0; t < avail; t++) {
            int tok = c0 + t < len ? v[c0 + t] : first_token;
            cand[n++] = tok;
            if (tok == eos_token) break;
        }
        if (n > best) {
            best = n;
            memcpy(out, cand, (size_t)n * sizeof(*out));
        }
        if (best >= k || ++seen >= 32) break;
    }
    return best;
}

/* --- escape proposer -------------------------------------------------------
 * Pi's edit tool takes `edits` as a JSON array inside the XML tool call, so
 * oldText/newText arrive JSON-escaped (\n, \", \\) while the file came in
 * raw through the read tool: the token sequences differ at every line end and
 * the token proposer above never sees a long copy.  This one works on text:
 * unescape the tail of the current JSON string, find it in the raw context
 * text, escape the continuation and tokenize it together with the last few
 * generated tokens (the proposal is used only if that re-tokenization
 * reproduces those tokens, i.e. the boundary is the model's own). */
static bool p36_copyrun_text_sync(p36_session *s) {
    const int *v = s->checkpoint.v;
    const int len = s->checkpoint.len;
    if (!v) return false;
    if (s->copyrun_text_n > len ||
        (s->copyrun_text_n > 0 &&
         memcmp(s->copyrun_text_ids, v, (size_t)s->copyrun_text_n * sizeof(int)) != 0)) {
        s->copyrun_text_n = 0;
        s->copyrun_text_len = 0;
    }
    if (len > s->copyrun_text_ids_cap) {
        int cap = s->copyrun_text_ids_cap ? s->copyrun_text_ids_cap : 4096;
        while (cap < len) cap *= 2;
        int *ni = realloc(s->copyrun_text_ids, (size_t)cap * sizeof(int));
        if (!ni) return false;
        s->copyrun_text_ids = ni;
        s->copyrun_text_ids_cap = cap;
    }
    for (int i = s->copyrun_text_n; i < len; i++) {
        size_t n = 0;
        char *piece = p36_token_text(s->engine, v[i], &n);
        if (s->copyrun_text_len + n + 1 > s->copyrun_text_cap) {
            size_t cap = s->copyrun_text_cap ? s->copyrun_text_cap : 65536;
            while (cap < s->copyrun_text_len + n + 1) cap *= 2;
            char *nt = realloc(s->copyrun_text, cap);
            if (!nt) { free(piece); return false; }
            s->copyrun_text = nt;
            s->copyrun_text_cap = cap;
        }
        memcpy(s->copyrun_text + s->copyrun_text_len, piece, n);
        s->copyrun_text_len += n;
        s->copyrun_text[s->copyrun_text_len] = '\0';
        s->copyrun_text_ids[i] = v[i];
        free(piece);
    }
    s->copyrun_text_n = len;
    return true;
}

static void p36_copyrun_buf_put(char **b, size_t *n, size_t *cap, const char *p, size_t k) {
    if (*n + k + 1 > *cap) {
        size_t c = *cap ? *cap : 1024;
        while (c < *n + k + 1) c *= 2;
        *b = xrealloc(*b, c);
        *cap = c;
    }
    memcpy(*b + *n, p, k);
    *n += k;
    (*b)[*n] = '\0';
}

static int p36_copyrun_propose_escaped(p36_session *s, int first_token, int min_chars,
                                       int k, int eos_token, int *out) {
    enum { TAIL_TOK = 160, KEEP = 6 };
    const int len = s->checkpoint.len;
    int best = 0;
    if (k <= 0 || len < TAIL_TOK || !p36_copyrun_text_sync(s)) return 0;
    /* text of the last TAIL_TOK tokens (incl. first_token) */
    char *t = NULL; size_t tn = 0, tcap = 0;
    size_t keep_off = 0;   /* offset in t where the last KEEP tokens start */
    for (int i = len - (TAIL_TOK - 1); i <= len; i++) {
        size_t n = 0;
        char *piece = p36_token_text(s->engine, i < len ? s->checkpoint.v[i] : first_token, &n);
        if (i == len - (KEEP - 1)) keep_off = tn;
        p36_copyrun_buf_put(&t, &tn, &tcap, piece, n);
        free(piece);
    }
    /* current JSON string content: back to an unescaped quote or a raw newline */
    size_t st = tn;
    while (st > 0) {
        char c = t[st - 1];
        if (c == '\n') break;
        if (c == '"') {
            size_t bs = 0;
            while (st - 1 > bs && t[st - 2 - bs] == '\\') bs++;
            if ((bs & 1u) == 0) break;
        }
        st--;
    }
    if (st >= keep_off || tn - st < 16) { free(t); return 0; }
    /* unescape t[st..tn) */
    char *u = xmalloc(tn - st + 1); size_t un = 0; bool esc_seen = false;
    for (size_t i = st; i < tn; i++) {
        char c = t[i];
        if (c == '\\' && i + 1 < tn) {
            char d = t[++i];
            esc_seen = true;
            switch (d) {
            case 'n': u[un++] = '\n'; break;
            case 't': u[un++] = '\t'; break;
            case 'r': u[un++] = '\r'; break;
            case 'b': u[un++] = '\b'; break;
            case 'f': u[un++] = '\f'; break;
            case 'u':
                if (i + 4 < tn) {
                    unsigned cp = 0;
                    for (int q = 1; q <= 4; q++) {
                        char h = t[i + q]; cp <<= 4;
                        cp |= (unsigned)(h >= '0' && h <= '9' ? h - '0' : (h | 32) - 'a' + 10) & 15u;
                    }
                    i += 4;
                    if (cp < 0x80) u[un++] = (char)cp; else { free(u); free(t); return 0; }
                } else { free(u); free(t); return 0; }
                break;
            default: u[un++] = d; break;
            }
        } else if (c == '\\') {
            break;   /* dangling backslash: the escape is split across tokens */
        } else {
            u[un++] = c;
        }
    }
    if (!esc_seen || un < 16) { free(u); free(t); return 0; }
    /* newest occurrence in the context text of the unescaped tail, extended back */
    const char *ctx = s->copyrun_text;
    const size_t cn = s->copyrun_text_len;
    const size_t probe = un < 32 ? un : 32;
    const char *key = u + un - probe;
    size_t hit = (size_t)-1, matched = 0;
    for (size_t e = cn; e >= probe; e--) {
        if (ctx[e - 1] != key[probe - 1] || memcmp(ctx + e - probe, key, probe) != 0) continue;
        size_t m = probe;
        while (m < un && m < e && ctx[e - 1 - m] == u[un - 1 - m]) m++;
        if (m >= (size_t)min_chars) { hit = e; matched = m; break; }
    }
    free(u);
    if (hit == (size_t)-1 || matched < (size_t)min_chars) { free(t); return 0; }
    /* escape the continuation, re-tokenize with the last KEEP tokens */
    char *x = NULL; size_t xn = 0, xcap = 0;
    bool cut_at_block = false;
    p36_copyrun_buf_put(&x, &xn, &xcap, t + keep_off, tn - keep_off);
    size_t limit = (size_t)k * 6u + 64u;
    /* An edit's oldText is one block: end the proposal where the source block
     * ends (blank line), so the window fits the copy instead of overshooting
     * into a miss and a replay. */
    for (size_t i = hit; i < cn && xn < limit; i++) {
        unsigned char c = (unsigned char)ctx[i];
        if (c == '\n' && i + 1 < cn && ctx[i + 1] == '\n') { cut_at_block = true; break; }
        char e2[8];
        if (c == '"') p36_copyrun_buf_put(&x, &xn, &xcap, "\\\"", 2);
        else if (c == '\\') p36_copyrun_buf_put(&x, &xn, &xcap, "\\\\", 2);
        else if (c == '\n') p36_copyrun_buf_put(&x, &xn, &xcap, "\\n", 2);
        else if (c == '\t') p36_copyrun_buf_put(&x, &xn, &xcap, "\\t", 2);
        else if (c == '\r') p36_copyrun_buf_put(&x, &xn, &xcap, "\\r", 2);
        else if (c < 0x20) { snprintf(e2, sizeof(e2), "\\u%04x", c); p36_copyrun_buf_put(&x, &xn, &xcap, e2, 6); }
        else { char cc = (char)c; p36_copyrun_buf_put(&x, &xn, &xcap, &cc, 1); }
    }
    free(t);
    p36_tokens tk = {0};
    p36_tokenize_text(s->engine, x, &tk);
    free(x);
    /* the re-tokenization must start with the last KEEP real tokens */
    bool same = tk.len > KEEP;
    for (int q = 0; same && q < KEEP; q++) {
        int real = (len - (KEEP - 1) + q) < len ? s->checkpoint.v[len - (KEEP - 1) + q] : first_token;
        if (tk.v[q] != real) same = false;
    }
    if (same) {
        /* drop the last token(s): the tail may be cut mid-word (length limit) or
         * merge differently with the closing quote (block end) */
        int n = tk.len - KEEP - (cut_at_block ? 1 : 2);
        if (n > k) n = k;
        for (int q = 0; q < n; q++) {
            out[best++] = tk.v[KEEP + q];
            if (tk.v[KEEP + q] == eos_token) break;
        }
    }
    p36_tokens_free(&tk);
    return best;
}

/* Output projection + per-row top-2 (ids and logits, 4 words per row) for the
 * n final hidden rows in rt->norm, in groups of g rows (the logits never leave
 * the device).  The last row's logits end in rt->logits for the next step. */
static bool p36_copyrun_head_tops(p36_session *s, p36_vulkan_runtime *rt,
                                  uint32_t n, uint32_t g, p36_gpu_tensor *tops) {
    static p36_gpu_tensor *big;
    static uint32_t big_rows;
    p36_engine *e = s->engine;
    p36_gpu_tensor *buf = rt->spec_logits;
    const uint64_t erow = (uint64_t)P36_N_EMBD * sizeof(float);
    const float out_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
    const bool rot = p36_hadamard_rotate_enabled(e->weights.output);
    if (g > (uint32_t)P36_MTP_MAX_DRAFT) {
        if (!big || big_rows < g) {
            p36_gpu_tensor_free(big);
            big = p36_gpu_tensor_alloc((uint64_t)g * P36_N_VOCAB * sizeof(float));
            big_rows = big ? g : 0u;
        }
        if (big) buf = big;
        else g = (uint32_t)P36_MTP_MAX_DRAFT;
    }
    for (uint32_t r0 = 0; r0 < n; r0 += g) {
        const uint32_t rows = n - r0 < g ? n - r0 : g;
        p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, (uint64_t)r0 * erow, (uint64_t)rows * erow);
        p36_gpu_tensor *ids = p36_gpu_tensor_view(tops, (uint64_t)r0 * 4u * sizeof(int32_t),
                                                  (uint64_t)rows * 4u * sizeof(int32_t));
        bool ok = in && ids;
        if (ok) {
            if (rot) {
                ok = p36_hadamard_prepare(rt, in, P36_N_EMBD, rows) &&
                     p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                              in, rt->had_q8, buf,
                                                              P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
            } else {
                ok = p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, in, buf,
                                                  P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
            }
        }
        ok = ok && p36_gpu_spec_verify_tops_vals(ids, buf, rows, P36_N_VOCAB);
        if (ok && r0 + rows == n)
            ok = p36_gpu_tensor_copy(rt->logits, 0, buf,
                                     (uint64_t)(rows - 1u) * P36_N_VOCAB * sizeof(float),
                                     (uint64_t)P36_N_VOCAB * sizeof(float)) != 0;
        p36_gpu_tensor_free(in);
        p36_gpu_tensor_free(ids);
        if (!ok) return false;
    }
    return true;
}

/* Sampled copy run (temperature > 0, no penalties/bias): exact speculative
 * sampling against a one-hot draft.  Row i's target distribution p_i accepts
 * verify[i+1] with probability p_i(verify[i+1]); a rejection draws the next
 * token from the residual (p_i without that token), a full accept draws the
 * bonus from the last row.  Groups of <= 16 rows through rt->spec_logits and
 * rt->spec_pack; groups after a rejection are never projected. */
static bool p36_copyrun_sampled(p36_session *s, p36_vulkan_runtime *rt,
                                const int *verify, int w, int eos_token,
                                const p36_spec_params *sp,
                                int *out_commit, int *out_bonus) {
    p36_engine *e = s->engine;
    const uint32_t g = (uint32_t)P36_MTP_MAX_DRAFT;
    const uint64_t erow = (uint64_t)P36_N_EMBD * sizeof(float);
    const float out_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
    const bool rot = p36_hadamard_rotate_enabled(e->weights.output);
    bool use_pack = false, need_full_sum = false;
    float cut_scaled = P36_NEG_INF;
    p36_spec_pack_choose_params(sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                                &use_pack, &cut_scaled, &need_full_sum);
    uint32_t *pack_u = NULL;
    p36_spec_dist p_row = {0}, q = {0};
    bool ok = true, done = false;
    int commit_n = 1, bonus = -1;
    if (use_pack && rt->spec_pack) pack_u = xmalloc((size_t)P36_GPU_SPEC_PACK_BYTES(g));
    for (uint32_t r0 = 0; ok && !done && r0 < (uint32_t)w; r0 += g) {
        const uint32_t rows = (uint32_t)w - r0 < g ? (uint32_t)w - r0 : g;
        const bool last_group = r0 + rows == (uint32_t)w;
        p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, (uint64_t)r0 * erow, (uint64_t)rows * erow);
        ok = in != NULL;
        if (ok) {
            if (rot) {
                ok = p36_hadamard_prepare(rt, in, P36_N_EMBD, rows) &&
                     p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                              in, rt->had_q8, rt->spec_logits,
                                                              P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
            } else {
                ok = p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, in, rt->spec_logits,
                                                  P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
            }
        }
        p36_gpu_tensor_free(in);
        bool packed = false;
        if (ok && pack_u &&
            p36_gpu_spec_logits_pack(rt->spec_pack, rt->spec_logits, rows, P36_N_VOCAB,
                                     sp->temperature, cut_scaled, need_full_sum)) {
            packed = p36_gpu_tensor_read(rt->spec_pack, 0, pack_u, P36_GPU_SPEC_PACK_BYTES(rows)) != 0;
        }
        for (uint32_t r = 0; ok && r < rows; r++) {
            const int i = (int)(r0 + r);         /* row i predicts the token after verify[i] */
            bool got = packed && p36_spec_dist_from_packed(
                &p_row, pack_u, r, rows, P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p, cut_scaled, need_full_sum);
            if (!got) got = p36_spec_target_row_cpu_fallback(s, r, verify, sp, NULL, &p_row);
            if (!got) { ok = false; break; }
            if (i + 1 < w) {
                int b = -1;
                p36_spec_dist_set_onehot(&q, verify[i + 1]);
                if (p36_spec_reject_and_resample(&p_row, &q, verify[i + 1], sp->rng, &b)) {
                    commit_n++;
                    if (verify[i + 1] == eos_token) { done = true; break; }
                } else {
                    bonus = b;
                    done = true;
                    break;
                }
            } else {
                bonus = p36_spec_dist_sample(&p_row, sp->rng);
                done = true;
            }
        }
        if (ok && last_group && commit_n == w &&
            !p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                                 (uint64_t)(rows - 1u) * P36_N_VOCAB * sizeof(float),
                                 (uint64_t)P36_N_VOCAB * sizeof(float))) ok = false;
    }
    p36_spec_dist_free(&p_row);
    p36_spec_dist_free(&q);
    free(pack_u);
    *out_commit = commit_n;
    *out_bonus = bonus;
    return ok;
}

/* One copy-run step.  Returns 0 when not taken (the caller runs its normal
 * cycle), else the number of committed tokens (accepted[0..rc-1], accepted[0]
 * == first_token), or -1 on error. */
static int p36_session_eval_copyrun(p36_session *s, int first_token, int max_tokens,
                                    int eos_token, const p36_spec_params *params,
                                    int *accepted, int accepted_cap,
                                    char *err, size_t errlen) {
    static p36_gpu_tensor *tops_t;
    const p36_copyrun_cfg_t *cfg = p36_copyrun_cfg();
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int verify[P36_COPYRUN_MAX_W];
    int32_t tops[4 * P36_COPYRUN_MAX_W];
    bool decode_last = false;   /* the deciding row is a near tie: redo it as a decode */
    if (!p36_copyrun_active() || !rt || !rt->logits || !rt->spec_logits || !rt->norm ||
        first_token == eos_token || e->variant != P36_VARIANT_QWEN4EXP) return 0;
    if (params && (params->presence_penalty != 0.0f || params->frequency_penalty != 0.0f ||
                   (params->repeat_penalty != 0.0f && params->repeat_penalty != 1.0f) ||
                   (params->bias && params->bias->n > 0))) return 0;
    const bool stochastic = params && params->temperature > 0.0f && params->rng != NULL;
    if (params && params->temperature > 0.0f && !stochastic) return 0;
    if (stochastic && getenv("HR_COPYRUN_GREEDY_ONLY")) return 0;
    int w = s->copyrun_w > 0 ? s->copyrun_w : cfg->start_w;
    if (w > cfg->max_w) w = cfg->max_w;
    if (w > accepted_cap) w = accepted_cap;
    if (w > max_tokens) w = max_tokens;
    if (w > s->ctx_size - s->checkpoint.len) w = s->ctx_size - s->checkpoint.len;
    if (rt->prefill_cap > 0 && w > (int)rt->prefill_cap) w = (int)rt->prefill_cap;
    if (w < cfg->min_w) return 0;
    if ((uint32_t)s->checkpoint.len < s->copyrun_cool_until &&
        s->copyrun_cool_until - (uint32_t)s->checkpoint.len <= (uint32_t)cfg->cool) return 0;
    const int streak_need = s->copyrun_streak_need > cfg->streak ? s->copyrun_streak_need : cfg->streak;
    verify[0] = first_token;
    int n_prop = p36_copyrun_propose(s, first_token, cfg->order, streak_need, w - 1,
                                     eos_token, verify + 1);
    bool escaped = false;
    if (n_prop + 1 < cfg->min_w && cfg->esc) {
        const int chars = (int)((int64_t)cfg->esc_chars * streak_need / (cfg->streak > 0 ? cfg->streak : 1));
        const int ne = p36_copyrun_propose_escaped(s, first_token, chars, w - 1, eos_token, verify + 1);
        if (ne > n_prop) { n_prop = ne; escaped = true; }
    }
    if (n_prop + 1 < cfg->min_w) return 0;
    if (w > n_prop + 1) w = n_prop + 1;

    if (!tops_t) tops_t = p36_gpu_tensor_alloc((uint64_t)P36_COPYRUN_MAX_W * 4u * sizeof(int32_t));
    if (!g_copyrun_prev_h)
        g_copyrun_prev_h = p36_gpu_tensor_alloc((uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float));
    p36_gpu_tensor *prev_h = g_copyrun_prev_h;
    if (!tops_t || !prev_h || !rt->q4_last_h || !rt->q4_x) return 0;

    const uint32_t start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_session_reserve_kv(s, start_pos + (uint32_t)w, start_pos)) return 0;
    /* The pre-window residual is needed by the MTP KV fill below and by a
     * later rewind into this run (p36_session_rewind). */
    if (!p36_gpu_tensor_copy(prev_h, 0, rt->q4_last_h, 0,
                             (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float)) ||
        !p36_vulkan_spec_frontier_snapshot(rt)) return 0;
    static int prof_left = -1;
    if (prof_left < 0) prof_left = cfg->prof;
    const bool kprof = cfg->prof > 0 && prof_left > 0 && w >= 32;
    if (kprof) p36_gpu_prof_reset();
    const double t0 = p36_now_sec();
    double t_host = 0.0, t_fwd = 0.0;

    /* All rows through the batched path; logits_all_rows=true also keeps the
     * Qwen4 forward from filling the MTP KV for rows that may be rejected. */
    p36_gpu_set_micro_batch(false);
    int commit_n = 1, bonus = -1;
    bool ok = p36_forward_tokens_vulkan_into(s, verify, NULL, NULL, (uint32_t)w, start_pos,
                                             NULL, true);
    if (cfg->prof > 0) {
        t_host = p36_now_sec();
        p36_gpu_synchronize();
        t_fwd = p36_now_sec();
    }
    if (ok && stochastic) {
        ok = p36_copyrun_sampled(s, rt, verify, w, eos_token, params, &commit_n, &bonus);
    } else if (ok) {
        ok = p36_copyrun_head_tops(s, rt, (uint32_t)w, (uint32_t)cfg->head_g, tops_t) &&
             p36_gpu_tensor_read(tops_t, 0, tops, (uint64_t)w * 4u * sizeof(int32_t));
        if (ok) {
            /* Row r is trusted when its gap top1-top2 >= margin.  Accept while
             * trusted rows agree with the copy; the row that decides the next
             * token (commit_n - 1) is redone as a decode if it is a near tie. */
            for (int i = 1; i < w; i++) {
                float v0, v1;
                memcpy(&v0, &tops[4 * (i - 1) + 2], sizeof(v0));
                memcpy(&v1, &tops[4 * (i - 1) + 3], sizeof(v1));
                if (!(v0 - v1 >= cfg->margin)) { decode_last = true; break; }
                if (tops[4 * (i - 1)] != verify[i]) break;
                commit_n++;
            }
            if (commit_n == w) {
                float v0, v1;
                memcpy(&v0, &tops[4 * (w - 1) + 2], sizeof(v0));
                memcpy(&v1, &tops[4 * (w - 1) + 3], sizeof(v1));
                if (!(v0 - v1 >= cfg->margin)) decode_last = true;
            }
            for (int i = 0; i < commit_n; i++) {
                if (verify[i] == eos_token) { commit_n = i + 1; decode_last = false; break; }
            }
        }
    }
    if (!ok) {
        if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
        if (err && errlen) snprintf(err, errlen, "copy-run verify failed at pos %u", start_pos);
        return -1;
    }
    const double t1 = p36_now_sec();
    if (kprof) {
        char lab[64];
        snprintf(lab, sizeof(lab), "copyrun w=%d", w);
        p36_gpu_prof_report(lab);
        prof_left--;
    }

    if (commit_n == w && !decode_last) {
        /* Full accept: the window's forward is the state.  Keep its frontier,
         * then fill the MTP head's KV for these rows (slot p pairs token p
         * with the target residual of p-1) so the next draft sees them. */
        ok = p36_vulkan_update_last_h(rt, (uint32_t)w - 1u);
        if (ok && rt->mtp_enabled && g_p36_qwen4.mtp_bcq_ready) {
            ok = p36_qwen4_mtp_prefill_kv(s, verify, prev_h, rt->q4_x, NULL,
                                          start_pos, (uint32_t)w);
        }
        if (!ok) {
            if (err && errlen) snprintf(err, errlen, "copy-run commit failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
        if (!stochastic) {
            s->gpu_top2[0] = tops[4 * (w - 1)];
            s->gpu_top2[1] = tops[4 * (w - 1) + 1];
            s->gpu_top2_valid = s->gpu_top2[0] >= 0 && s->gpu_top2[1] >= 0;
        } else {
            s->gpu_top2_valid = false;
        }
        s->logits_host_valid = false;
    } else {
        /* Miss at row commit_n: back to the snapshot, replay the kept prefix
         * (its last row's argmax is the token the copy missed). */
        if (!p36_vulkan_spec_frontier_restore(rt)) {
            if (err && errlen) snprintf(err, errlen, "copy-run rollback failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
        if (decode_last) {
            /* Near tie on the deciding row: the kept prefix minus its last token
             * goes through the batch path, the last token through a plain
             * one-token decode whose logits pick the next token. */
            ok = true;
            if (commit_n > 1) {
                p36_gpu_set_micro_batch(commit_n - 1 <= P36_MTP_MAX_DRAFT);
                ok = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n - 1u, start_pos, false);
                p36_gpu_set_micro_batch(false);
            }
            ok = ok && p36_forward_tokens_vulkan(s, verify + commit_n - 1, 1u,
                                                 start_pos + (uint32_t)commit_n - 1u, true);
        } else {
            p36_gpu_set_micro_batch(commit_n <= P36_MTP_MAX_DRAFT);
            ok = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n, start_pos, true);
            p36_gpu_set_micro_batch(false);
        }
        if (!ok) {
            if (err && errlen) snprintf(err, errlen, "copy-run replay failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    }
    s->spec_bonus_valid = false;
    s->spec_tail_tops_raw = false;
    s->spec_tail_valid = false;
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    for (int i = 0; i < commit_n; i++) {
        accepted[i] = verify[i];
        p36_tokens_push(&s->checkpoint, verify[i]);
    }
    s->checkpoint_valid = true;
    p36_mtp_stats_add(w, commit_n, commit_n == w);
    s->rod04.block.vn = w;
    s->rod04.block.copy = w - 1;
    s->rod04.block.tie = decode_last;
    if (stochastic && bonus >= 0 && verify[commit_n - 1] != eos_token)
        p36_session_set_spec_bonus(s, bonus, params, verify, commit_n);
    s->copyrun_tail_valid = true;
    s->copyrun_tail_start = start_pos;
    s->copyrun_tail_commit = commit_n;
    /* Doubling while copies hold, back to the start width after a miss. */
    if (commit_n == w && !decode_last) {
        s->copyrun_w = w * 2 > cfg->max_w ? cfg->max_w : w * 2;
        s->copyrun_streak_need = cfg->streak;
    } else {
        s->copyrun_w = cfg->start_w;
        s->copyrun_cool_until = start_pos + (uint32_t)commit_n + (uint32_t)cfg->cool;
        if (commit_n < cfg->min_w) {
            int need = streak_need * 2;
            s->copyrun_streak_need = need > 256 ? 256 : need;
        }
    }
    if (cfg->log) {
        const double t2 = p36_now_sec();
        fprintf(stderr, "p36: copyrun pos=%u w=%d commit=%d prop=%d verify=%.2f commit=%.2f total=%.2f ms%s",
                start_pos, w, commit_n, n_prop, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0,
                (t2 - t0) * 1000.0, stochastic ? " sampled" : (decode_last ? " tie" : ""));
        if (escaped) fputs(" esc", stderr);
        if (cfg->prof > 0)
            fprintf(stderr, " host=%.2f fwd=%.2f head=%.2f", (t_host - t0) * 1000.0,
                    (t_fwd - t0) * 1000.0, (t1 - t_fwd) * 1000.0);
        fputc('\n', stderr);
    }
    return commit_n;
}
#endif

#ifndef P36_NO_GPU
/* Diagnostic only. After draining the tier queue, fingerprint all main ring
 * slots (including cold slots), page indirection, index data, recurrent state,
 * prompt tokens, PLE and output state. No allocation proportional to context. */
static bool hrdyn04_digest(p36_session *s, uint64_t *digest, uint64_t *bytes) {
    p36_vulkan_runtime *rt = s->runtime;
    uint64_t n = (uint64_t)s->checkpoint.len * sizeof(*s->checkpoint.v);
    uint64_t h = hash_bytes(s->checkpoint.v, n);
    uint32_t frontier[] = {hrt.gen, hrt.ring_lo, hrt.ring_hi, hrt.persist_hi};
    h ^= hash_bytes(frontier, sizeof(frontier));
    p36_gpu_tensor *list[6 * P36_MAX_LAYER + 6];
    int count = 0;
    for (uint32_t il = 0; il < P36_N_LAYER; ++il) {
        if (p36_layer_is_full_attention(il)) {
            list[count++] = rt->full[il].k;
            list[count++] = rt->full[il].v;
            list[count++] = rt->qsa_kpool_q8[il];
            list[count++] = rt->qsa_kpool_sc[il];
            list[count++] = rt->qsa_kraw_tail[il];
        } else {
            list[count++] = rt->recurrent[il].conv;
            list[count++] = rt->recurrent[il].state;
        }
    }
    for (uint32_t li = 0; li < hrt.n_main; ++li) list[count++] = hrt.L[li].g_tab;
    list[count++] = rt->q4_ple_state;
    list[count++] = rt->q4_last_h;
    list[count++] = rt->last_h;
    list[count++] = rt->last_h_raw;
    list[count++] = rt->logits;
    for (int i = 0; i < count; ++i) {
        if (!list[i]) return false;
        uint64_t len = p36_gpu_tensor_bytes(list[i]);
        const void *p = p36_gpu_tensor_contents_named(list[i], "submit_wait_tensor_read");
        if (!p) return false;
        h = (h ^ hash_bytes(p, len)) * 1099511628211ull;
        n += len;
    }
    *digest = h;
    *bytes = n;
    return true;
}

/* A changed prompt may still hit a verified text anchor. Treat that
 * situation as reuse, so an optional restart cannot force a full prefill. */
static bool hrdyn04_reuse(p36_session *s, int common, int prompt) {
    if (!s->checkpoint_valid || s->vision_state) return false;
    for (int i = 0; i < P36_HR_ANCHOR_MAX; ++i) {
        p36_hr_anchor *a = &g_hr_anchor[i];
        if (!a->valid || a->owner != s || a->pos > common || a->pos > s->checkpoint.len) continue;
        if (a->has_logits ? a->pos != prompt : a->pos >= prompt) continue;
        if (hr_rw_safe(a)) return true;
    }
    return false;
}
#endif
#ifndef P36_NO_GPU
typedef struct {
    p36_gpu_tensor **slot;
    uint64_t bytes;
} hrdyn04_tensor;

static int hrdyn04_slots(p36_vulkan_runtime *rt, hrdyn04_tensor *items) {
    int n = 0;
#define HR04_ADD(x) do { items[n++].slot = &rt->x; } while (0)
    HR04_ADD(mtp_full.k); HR04_ADD(mtp_full.v);
    HR04_ADD(mtp_tok_embd); HR04_ADD(mtp_e_norm); HR04_ADD(mtp_h_norm);
    HR04_ADD(mtp_concat); HR04_ADD(mtp_cur); HR04_ADD(mtp_next);
    HR04_ADD(mtp_head); HR04_ADD(mtp_logits);
    HR04_ADD(q4_mtp_cur); HR04_ADD(q4_mtp_x); HR04_ADD(q4_mtp_h_in);
    HR04_ADD(q4_mtp_h_norm); HR04_ADD(q4_mtp_e_proj); HR04_ADD(q4_mtp_tok_embd);
    HR04_ADD(q4_mtp_e_norm);
    HR04_ADD(qsa_kpool_q8[P36_N_LAYER]); HR04_ADD(qsa_kpool_sc[P36_N_LAYER]);
    HR04_ADD(qsa_kraw_tail[P36_N_LAYER]);
    HR04_ADD(spec_logits); HR04_ADD(spec_tops); HR04_ADD(spec_pack);
    HR04_ADD(q4_ple_spec_state); HR04_ADD(q4_ple_spec_seq);
    for (uint32_t il = 0; il <= P36_N_LAYER; ++il) {
        if (il == P36_N_LAYER || p36_layer_is_full_attention(il)) {
            HR04_ADD(qsa_spec_kraw_tail[il]);
            if (il < P36_N_LAYER) HR04_ADD(qsa_spec_qk_rows[il]);
        } else {
            HR04_ADD(spec_recurrent[il].conv); HR04_ADD(spec_recurrent[il].state);
            HR04_ADD(spec_recur_qkv[il]); HR04_ADD(spec_recur_gb[il]);
        }
    }
#undef HR04_ADD
    return n;
}

static uint64_t hrdyn04_available(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    unsigned long long kb = 0;
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f))
            if (sscanf(line, "MemAvailable: %llu", &kb) == 1) break;
        fclose(f);
    }
    return kb * 1024ull;
}

static void hrdyn04_release(hrdyn04_tensor *items, int count) {
    for (int i = 0; i < count; ++i) {
        hrdyn04_destroy(*items[i].slot);
        *items[i].slot = NULL;
    }
}

static void hrdyn04_boundary(p36_session *s, int prompt, int output, int cached, int common, bool vision) {
    if (!hrdyn04_enabled() || !p36_engine_uses_vulkan_runtime(s->engine)) return;
    p36_vulkan_runtime *rt = s->runtime;
    if (!rt || !rt->hrdyn04_blocks || P36_N_LAYER != 40) return;
    const uint64_t weights = hrdyn04_weights(-1);
    if (!weights) return;
    const uint64_t mib = 1ull << 20;
    const char *reserve = getenv("HR_DYNAMIC_RESERVE_MIB");
    /* c2: 996 MiB at boot, 1298 MiB after release, 350 MiB required
     * for the head and verifier. Keep 200 MiB above the external guard;
     * c4 after live release: 1225..1239 MiB. Allow 48 MiB of hysteresis
     * on top of the original 200 MiB guard cushion. */
    long floor_mib = reserve ? strtol(reserve, NULL, 10) : 800;
    if (floor_mib < 800 || floor_mib > 16384) floor_mib = 800;
    const char *margin = getenv("HR_DYNAMIC_HYSTERESIS_MIB");
    long gap_mib = margin ? strtol(margin, NULL, 10) : 48;
    if (gap_mib < 32 || gap_mib > 16384) gap_mib = 48;
    const char *path = getenv("HR_DYNAMIC_TEST_OFF");
    bool force = path && *path && !access(path, F_OK);
    uint32_t need = (uint32_t)prompt;
    if (output > 0) need += (uint32_t)output;
    const uint32_t next = hrdyn04_blocks(need, rt->qsa_max_blocks);
    const bool fresh = !cached && !vision && !hrdyn04_reuse(s, common, prompt);
    const double t0 = hrt_now_ms();
    if (fresh && next < rt->hrdyn04_blocks) {
        /* No continuation or restorable anchor. Reclaim the previous
         * conversation's large index before testing the reload budget. */
        p36_session_invalidate(s);
        if (!hrdyn04_index(rt, need, true)) rt->hrdyn04_blocks = next;
    }
    const uint64_t extra = next > rt->hrdyn04_blocks ?
        (uint64_t)(next - rt->hrdyn04_blocks) * 132u * 11u + next * 128ull : 0;
    const uint64_t available = hrdyn04_available();
    const uint64_t low = (uint64_t)floor_mib * mib + extra;
    const bool off = force || vision || available < low;
    const bool on = rt->mtp_enabled;
    /* Only the one live runtime of a single-slot BCQ server may transition. */
    static hrdyn04_tensor items[32 + 4 * P36_MAX_LAYER];
    static int lookup;
    static uint64_t scratch;
    int count = hrdyn04_slots(rt, items);
    const bool resume = !on && fresh && !off && scratch &&
        available >= low + weights + scratch + (uint64_t)gap_mib * mib;
    fprintf(stderr, "HR_DYNAMIC check mtp=%d pos=%d cached=%d need=%u available_mib=%llu growth_mib=%llu force=%d vision=%d\n",
            on, s->checkpoint.len, cached, need, (unsigned long long)(available/mib),
            (unsigned long long)(extra/mib), force, vision);
    if (!(on && off) && !resume) return;
    const char *check = getenv("HR_DYNAMIC_AUDIT");
    const bool audit = on && check && !strcmp(check, "1");
    uint64_t before = 0, after = 0, n_before = 0, n_after = 0;
    if (!p36_gpu_synchronize() || !hrt_init(rt, rt->prefill_cap) ||
        hrt.n_main != 10 || !hrt.L[10].g_tab) return;
    if (on) {
        /* Finish queued reads with the old layer set. NVMe offsets are
         * layer-major, so removing the final layer moves no main pages. */
        pthread_mutex_lock(&hrt.mu);
        while (hrt.inflight) pthread_cond_wait(&hrt.cv_done, &hrt.mu);
        pthread_mutex_unlock(&hrt.mu);
        hrt_apply(rt);
        hrt_flush_tabs();
        if (hrt.failed || !p36_gpu_synchronize()) return;
        scratch = 0;
        for (int i = 0; i < count; ++i) {
            if (!*items[i].slot) return;
            items[i].bytes = p36_gpu_tensor_bytes(*items[i].slot);
            scratch += items[i].bytes;
        }
        if (audit && !hrdyn04_digest(s, &before, &n_before)) {
            fprintf(stderr, "HR_DYNAMIC audit failed to read initial state\n");
            return;
        }
        if (!hrdyn04_weights(0)) return;
        lookup = s->engine->lookup_k;
        s->engine->lookup_k = 0;
        hrt.n_layers = hrt.n_main;
        hrt.head_lo = 0;
        hrdyn04_release(items, count);
        /* Fixed checkpoint layout keeps the main frontier reusable. */
    } else {
        /* Restore only on an actual cache miss. An active continuation
         * keeps the main KV, even if the free-memory estimate rebounds. */
        for (int i = 0; i < count; ++i) {
            uint64_t size = items[i].bytes;
            if (items[i].slot == &rt->qsa_kpool_q8[P36_N_LAYER]) size = next * 128ull;
            if (items[i].slot == &rt->qsa_kpool_sc[P36_N_LAYER]) size = next * 4ull;
            if (!(*items[i].slot = p36_gpu_tensor_alloc(size))) {
                hrdyn04_release(items, i);
                fprintf(stderr, "HR_DYNAMIC deferred: scratch allocation failed\n");
                return;
            }
        }
        if (!hrdyn04_weights(1)) {
            hrdyn04_release(items, count);
            fprintf(stderr, "HR_DYNAMIC deferred: weight allocation failed\n");
            return;
        }
        s->engine->lookup_k = lookup;
        hrt.n_layers = hrt.n_main + 1;
    }
    rt->mtp_enabled = s->engine->mtp_ready = g_p36_qwen4.mtp_bcq_ready = !on;
    s->mtp_draft_valid = s->spec_tail_valid = s->copyrun_tail_valid = false;
    s->spec_tail_tops_raw = s->spec_bonus_valid = false;
    s->mtp_draft_token = -1;
    rt->q4_mtp_fh_valid = rt->q4_mtp_fh_topk_valid = rt->q4_mtp_fh_want_topk = false;
    if (!on) {
        p36_session_invalidate(s);
        /* The normal prefill now repopulates every MTP row from token zero. */
    } else if (audit) {
        bool ok = hrdyn04_digest(s, &after, &n_after) && before == after && n_before == n_after;
        fprintf(stderr, "HR_DYNAMIC audit pos=%d bytes=%llu before=%016llx after=%016llx match=%d\n",
                s->checkpoint.len, (unsigned long long)n_before, (unsigned long long)before,
                (unsigned long long)after, ok);
        if (!ok) p36_die("HR_DYNAMIC main state changed during release");
    }
    fprintf(stderr, "HR_DYNAMIC %s weights=%llu scratch=%llu tensors=%d layers=%u pos=%d available_mib=%llu ms=%.2f\n",
            on ? "released" : "restored", (unsigned long long)weights,
            (unsigned long long)scratch, count, hrt.n_layers, s->checkpoint.len,
            (unsigned long long)(hrdyn04_available()/mib), hrt_now_ms()-t0);
}
#endif

void p36_hrdyn04_boundary(p36_session *s, int prompt, int output, int cached, int common, bool vision) {
#ifndef P36_NO_GPU
    hrdyn04_boundary(s, prompt, output, cached, common, vision);
#else
    (void)s; (void)prompt; (void)output; (void)cached; (void)common; (void)vision;
#endif
}


#include "hr04_image.inc"

static unsigned hr04_wide(void) {
    const char *path = getenv("HR04_WIDE_FILE"), *value = getenv("HR04_WIDE");
    char buf[16];
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return 0;
        size_t n = fread(buf, 1, sizeof(buf), f);
        bool ok = !ferror(f) && n < sizeof(buf) && !memchr(buf, 0, n);
        fclose(f);
        if (!ok) return 0;
        buf[n] = 0;
        value = buf;
    }
    if (!value || (*value != '4' && *value != '8')) return 0;
    unsigned config = (unsigned)(*value++ - '0');
    if (config == 8u) {
        if (*value == 'd') { config |= 16u; ++value; }
        else if (*value == 'u') { config |= 32u; ++value; }
        else if (*value == 'h') { config |= 48u; ++value; }
    }
    return value[strspn(value, " \t\r\n")] ? 0u : config;
}

static unsigned hr04_mask(void) {
    const char *path = getenv("HR04_MODE_FILE");
    const char *value = getenv("HR04_MODE");
    char buf[32], *end;
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return 0;
        size_t n = fread(buf, 1, sizeof(buf), f);
        bool ok = !ferror(f) && n < sizeof(buf) && !memchr(buf, 0, n);
        fclose(f);
        if (!ok) return 0;
        buf[n] = 0;
        value = buf;
    }
    if (!value || !*value) return 0;
    unsigned long mask = strtoul(value, &end, 10);
    if (end == value || mask > 255) return 0;
    return end[strspn(end, " \t\r\n")] ? 0 : (unsigned)mask;
}


static unsigned hr05_request_mode(void) {
    const char *path = getenv("HR05_DEC_FILE");
    const char *value = getenv("HR05_DEC");
    char buf[32], *end;
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        if (!f) return 0;
        size_t n = fread(buf, 1, sizeof(buf), f);
        bool ok = !ferror(f) && n < sizeof(buf) && !memchr(buf, 0, n);
        fclose(f);
        if (!ok) return 0;
        buf[n] = 0;
        value = buf;
    }
    if (!value || *value < '0' || *value > '9') return 0;
    unsigned long mode = strtoul(value, &end, 10);
    if (mode > 63 || end[strspn(end, " \t\r\n")]) return 0;
    return (unsigned)mode;
}

void p36_rod04_begin(p36_session *s) {
    const char *v = getenv("HR04_STATS");
    memset(&s->rod04, 0, sizeof(s->rod04));
    s->rod04.mode = hr04_mask();
    s->rod04.dec05 = hr05_request_mode();
    s->rod04.stats = v && !strcmp(v, "1");
}

void p36_rod04_block(p36_session *s, int kind) {
    s->rod04.kind = kind;
    memset(&s->rod04.block, 0, sizeof(s->rod04.block));
}

void p36_rod04_note(p36_session *s, int pos, int cn, int kept, bool sampled) {
    hr04_policy *p = &s->rod04;
    hr04_block *b = &p->block;
    if (p->mode & 1u) {
        /* Estimate the chance that an additional head call contributes a
         * committed token, including margin gates and upstream misses. */
        for (int d = 2; d <= b->attempts && d < P36_MTP_MAX_DRAFT; ++d) {
            unsigned k = b->bucket[d];
            if (p->depth[p->kind][d][k].tries >= 32) {
                p->depth[p->kind][d][k].tries /= 2;
                p->depth[p->kind][d][k].hits /= 2;
            }
            p->depth[p->kind][d][k].tries++;
            if (cn > d && b->mtp >= d) p->depth[p->kind][d][k].hits++;
        }
    }
    if (!p->stats || cn <= 0) return;
    const int vn = b->vn ? b->vn : cn;
    const int ma = cn - 1 < b->mtp ? cn - 1 : b->mtp;
    const int la = b->lookup ? cn - 1 - ma : 0;
    const int mr = ma < b->mtp;
    const int lr = !mr && la < b->lookup;
    const int reject = cn < vn && !b->tie;
    fprintf(stderr, "p36: rod04 pos=%d mode=%u kind=%d st=%d vn=%d cn=%d kept=%d "
            "calls=%d mtp=%d ma=%d mr=%d lookup=%d la=%d lr=%d copy=%d ca=%d "
            "reject=%d tie=%d gate=%d stop=%d pair=%d reuse=%d split=%d "
            "m1=%.3f m2=%.3f m3=%.3f dec=%u gu05=%u dn05=%u q805=%u extra05=%d q605=%u\n",
            pos, p->mode, p->kind, sampled, vn, cn, kept, b->attempts, b->mtp,
            ma, mr, b->lookup, la, lr, b->copy, b->copy ? cn - 1 : 0, reject,
            b->tie, b->gate, b->stop, b->pairs, b->reuse, b->split,
            (double)b->margin[1], (double)b->margin[2], (double)b->margin[3],
            p->dec05, b->dispatch05[0], b->dispatch05[1], b->dispatch05[2], b->extra05, b->dispatch05[3]);
}

#ifndef P36_NO_GPU
static bool hr04_continue(hr04_policy *p, int d) {
    if (!(p->mode & 1u) || d < 2) return true;
    const unsigned k = p->block.margin[d - 1] >= 2.0f;
    p->block.bucket[d] = (int)k;
    /* Probe every eighth skipped opportunity. Never inspect a candidate
     * before deciding to draw it. The threshold is an experimental prior. */
    unsigned n = p->depth[p->kind][d][k].tries;
    if (n < 8 || 4u * p->depth[p->kind][d][k].hits >= n) return true;
    return (++p->depth[p->kind][d][k].probes % 8u) == 0;
}

static int hr04_recent(const p36_session *s, int first, int cap, int *out) {
    /* Four previous IDs plus pending ID. Only use the continuation after
     * the first actual MTP draw agrees. Never truncate the target context. */
    const int n = s->checkpoint.len;
    if (cap < 3 || n < 7) return 0;
    const int *v = s->checkpoint.v;
    const int lo = n > 2048 ? n - 2048 : 4;
    for (int i = n - 3; i >= lo; --i) {
        if (v[i] != first || memcmp(v + i - 4, v + n - 4, 4 * sizeof(*v))) continue;
        int count = n - i < cap ? n - i : cap;
        memcpy(out, v + i, count * sizeof(*v));
        return count;
    }
    return 0;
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
        if (p36_copyrun_active()) {
            int crc = p36_session_eval_copyrun(s, first_token, max_tokens, eos_token, params,
                                               accepted, accepted_cap, err, errlen);
            if (crc != 0) return crc;
        }

        const bool stochastic = (params && params->temperature > 0.0f && params->rng != NULL);
        p36_spec_pen_table pt = {0};

        /* P36_MTP_TIMING: per-phase wall clock for one speculative cycle plus
         * the host readback volume and the GPU drains it caused.  Diagnostic
         * only: nothing below changes the tokens produced. */
        uint64_t hrc0[8];
        const bool hr_cyc = p36_gpu_hr_cyc_get(hrc0) != 0;
        static double hr_cyc_prev_end;
        const bool mtp_timing = hr_cyc || getenv("P36_MTP_TIMING") != NULL;
        double tc0 = 0.0, tc_fwd = 0.0, tc_draft = 0.0, tc_snap = 0.0;
        double tc_verify = 0.0;
        uint64_t tr0 = 0, tf0 = 0;
        int n_draft = 0;
        if (mtp_timing) {
            tc0 = p36_now_sec();
            tr0 = p36_gpu_read_bytes();
            tf0 = p36_gpu_read_flushes();
        }

        const int lookup_k_eff = p36_lookup_k_eff(e);
        if (lookup_k_eff > draft_cap) draft_cap = lookup_k_eff;
        float deep_margin = 0.0f;
        const int deep_rows = p36_mtp_deep_rows(e, &deep_margin);
        if (deep_rows > draft_cap) draft_cap = deep_rows;
        const int hr_orc_m = stochastic ? 0 : hr_oracle_mode();
        if (hr_orc_m > draft_cap) draft_cap = (e->lookup_k > 1 || hr_orc_m <= mtp_cap) ? hr_orc_m : draft_cap;
        if (draft_cap > P36_MTP_MAX_DRAFT) draft_cap = P36_MTP_MAX_DRAFT;
        if (draft_cap > accepted_cap) draft_cap = accepted_cap;
        if (draft_cap > max_tokens) draft_cap = max_tokens;
        if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
        if (rt->prefill_cap > 0 && draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
        if (mtp_cap > draft_cap) mtp_cap = draft_cap;
        const int mtp_cap_base = mtp_cap;
        if (deep_rows > mtp_cap) mtp_cap = deep_rows < draft_cap ? deep_rows : draft_cap;
        /* Lookup drafts ride the same verifier: a repeat-heavy turn gets rows
         * for free, so the row budget is whichever source asks for more. */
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
        hr04_block *r04 = &s->rod04.block;
        const bool pair = (s->rod04.mode & 4u) && stochastic && !pt.active;

        /* Draft from the hidden the previous cycle left in last_h, before the
         * target runs: the verify pass below covers the pending token and every
         * draft in one target forward, so a cycle costs one forward no matter
         * how deep the draft goes. */
        if (lookup_k_eff > 1 && draft_cap > 2)
            lookup_n = p36_lookup_propose(s, e->lookup_order, draft_cap - 1, lookup);
        verify[0] = first_token;
        verify_n = 1;
        prev_token = first_token;
        rt->q4_mtp_fh_want_topk = use_spec_path && !pair;
        if (hr_orc_m == -1) hr_oracle_rec(start_pos, first_token);
        bool hr_orc_used = false;
        if (hr_orc_m >= 2 && !use_spec_path) {
            verify_n = hr_oracle_fill(start_pos, first_token, verify, hr_orc_m < draft_cap ? hr_orc_m : draft_cap, eos_token);
            hr_orc_used = verify_n > 1;
            if (hr_orc_used && rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER])
                (void)p36_gpu_tensor_copy(rt->qsa_spec_kraw_tail[P36_N_LAYER], 0, rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                          4u * 128u * sizeof(float));
        }
        const bool hr_sd = !hr_orc_used && hr_sd_on() && hr_sd_open(start_pos) &&
                           p36_session_reserve_kv(s, start_pos + (uint32_t)hr_sd_depth() + 2u, start_pos);
        const bool hr_rj = !use_spec_path && hr_rejlog_on();
        float hr_rj_m[P36_MTP_MAX_DRAFT];
        int hr_rj_gate_tok = -1;
        float hr_rj_gate_m = 0.0f;
        hr_ple_prefetch(s, verify, 0u, start_pos);
        while (!hr_orc_used && verify_n < mtp_cap && prev_token != eos_token) {
            if (!hr_sd && !hr04_continue(&s->rod04, verify_n)) {
                r04->stop = verify_n;
                break;
            }
            r04->attempts++;
            float margin = 0.0f;
            const p36_gpu_tensor *h = verify_n == 1
                ? (g_p36_qwen4.mtp_bcq_ready ? rt->q4_last_h
                                             : (rt->last_h_raw ? rt->last_h_raw : rt->last_h))
                : (g_p36_qwen4.mtp_bcq_ready ? rt->q4_mtp_cur : rt->mtp_cur);
            hr_mtp_depth = verify_n;
            const bool hr_ev = p36_mtp_eval_vulkan(s, prev_token, start_pos + (uint32_t)verify_n - 1u, h);
            hr_mtp_depth = 0;
            if (!hr_ev) {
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

            if (pair && rt->q4_mtp_fh_valid) {
                /* Shift logits by -max. Sampling and rejection use exactly
                 * the same q; the target still uses full-vocabulary logits. */
                rt->q4_mtp_fh_topk_ids[0] = rt->q4_mtp_fh_top1;
                rt->q4_mtp_fh_topk_ids[1] = rt->q4_mtp_fh_top2;
                rt->q4_mtp_fh_topk_vals[0] = 0.0f;
                rt->q4_mtp_fh_topk_vals[1] = -rt->q4_mtp_fh_margin;
                rt->q4_mtp_fh_topk_n = rt->q4_mtp_fh_top2 >= 0 ? 2 : 1;
                rt->q4_mtp_fh_topk_valid = true;
                rt->q4_mtp_fh_valid = false;
                r04->pairs++;
            }
            int tok = use_spec_path
                ? p36_mtp_pick_spec(s, params, &pt, verify, verify_n, stochastic,
                                    &margin, &draft_dists[verify_n - 1])
                : p36_mtp_pick(s, &margin);
            r04->margin[verify_n] = margin;
            if (tok < 0) break;
            if (!use_spec_path && margin < 2.0f && rt->q4_mtp_fh_top2 >= 0 && (hr_ple_prefetch_on() == 2 || hr_ple_prefetch_on() == 4)) {
                /* near tie: the runner-up is the likeliest correction = next cycle's first token */
                int alt[P36_MTP_MAX_DRAFT];
                memcpy(alt, verify, (size_t)verify_n * sizeof(int));
                alt[verify_n] = rt->q4_mtp_fh_top2;
                hr_ple_prefetch(s, alt, (uint32_t)verify_n, start_pos);
            }
            /* The margin gate reads only the draft, never the target, so it
             * stays lossless under rejection sampling.  Without it sampled
             * decode verified ~4 rows to commit 1.75 (79 vs 90 t/s plain). */
            if (hr_sd)
                hr_sd_draft(rt, start_pos + (uint32_t)verify_n, verify_n, stochastic ? 1 : 0, prev_token, tok,
                            use_spec_path ? -1 : rt->q4_mtp_fh_top2, margin);
            const bool extra05 = (s->rod04.dec05 & 8u) && !use_spec_path &&
                !hr_sd && !hr_rj && !s->rod04.kind && g_p36_qwen4.mtp_bcq_ready &&
                verify_n == 3 && mtp_cap_base == 4 && mtp_cap == 4 && e->mtp_margin == 1.0f &&
                margin >= 0.0f && margin < 1.0f && r04->margin[1] >= 2.0f && r04->margin[2] >= 2.0f;
            if (extra05) r04->extra05 = 1;
            if (!extra05 && !hr_sd && e->mtp_margin > 0.0f && margin < e->mtp_margin) {
                hr_rj_gate_tok = tok;
                hr_rj_gate_m = margin;
                r04->gate = verify_n;
                break;
            }
            if (hr_rj) hr_rj_m[verify_n] = margin;
            /* HR_MTP_DEEP: rows beyond the normal chain only while the draft stays sure */
            if (verify_n >= mtp_cap_base && margin < deep_margin) break;
            verify[verify_n++] = tok;
            prev_token = tok;
            n_draft++;
            hr_ple_prefetch(s, verify, (uint32_t)verify_n - 1u, start_pos);

            if ((s->rod04.mode & 64u) && lookup_k_eff <= 1 && verify_n == 2 &&
                !hr_sd && !hr_rj && g_p36_qwen4.mtp_bcq_ready)
                lookup_n = hr04_recent(s, first_token, draft_cap, lookup);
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
        if (hr_sd && !use_spec_path && verify_n == mtp_cap && prev_token != eos_token) {
            /* deeper drafts for the data only (not verified): same recursion, positions beyond the window */
            int ptok = prev_token;
            for (int d = verify_n; d <= hr_sd_depth() && ptok != eos_token; d++) {
                float mg = 0.0f;
                hr_mtp_depth = d;
                const bool hr_ev2 = p36_mtp_eval_vulkan(s, ptok, start_pos + (uint32_t)d - 1u, rt->q4_mtp_cur);
                hr_mtp_depth = 0;
                if (!hr_ev2) break;
                const int tk = p36_mtp_pick(s, &mg);
                if (tk < 0) break;
                hr_sd_draft(rt, start_pos + (uint32_t)d, d, 2, ptok, tk, rt->q4_mtp_fh_top2, mg);
                ptok = tk;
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
            if (hr_cyc) {
                uint64_t c1[8]; const double te = p36_now_sec();
                (void)p36_gpu_hr_cyc_get(c1);
                fprintf(stderr, "p36: cyc t0=%.6f pos=%u vn=1 cn=1 st=%d gap=%.3f draft=%.3f snap=0 verify=%.3f commit=0 wait=%.3f submit=%.3f "
                        "waits=%" PRIu64 " blocked=%" PRIu64 " submits=%" PRIu64 " flushes=%" PRIu64 " disp=%" PRIu64 "\n",
                        tc0, start_pos, (int)stochastic, hr_cyc_prev_end > 0 ? (tc0 - hr_cyc_prev_end) * 1e3 : 0.0,
                        (tc_draft - tc0) * 1e3, (te - tc_draft) * 1e3, (double)(c1[0] - hrc0[0]) / 1e6,
                        (double)(c1[3] - hrc0[3]) / 1e6, c1[1] - hrc0[1], c1[2] - hrc0[2], c1[4] - hrc0[4],
                        c1[5] - hrc0[5], c1[7] - hrc0[7]);
                hr_cyc_prev_end = te;
            } else if (mtp_timing) {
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
        const unsigned wide = verify_n >= 5 && verify_n <= 8 && e->model.is_bcq &&
                              (s->rod04.mode & 128u) ? hr04_wide() : 0;
        const bool split = (s->rod04.mode & 128u) && e->variant == P36_VARIANT_QWEN4EXP &&
                           rt->recur_state_f16 && rt->recur_conv_fused &&
                           P36_N_SSM_STATE == 128u && (verify_n <= 4 || wide) && !rt->clover_preview &&
                           p36_gpu_rod04_supported();
        r04->split = split;
        rt->rod04_wide_tile = split ? wide : 0;
        if (!hr04_snapshot(rt, split)) {
            for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
            p36_spec_pen_cleanup(s, &pt);
            if (split) p36_session_invalidate(s);
            if (err && errlen) snprintf(err, errlen, "MTP state snapshot failed");
            return -1;
        }
        if (mtp_timing) tc_snap = p36_now_sec();

        int bonus_tok = -1;
        bool have_bonus = false;
        if (!use_spec_path) {
            if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
                if (!p36_vulkan_spec_frontier_restore(rt) || split) p36_session_invalidate(s);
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
                if (!p36_vulkan_spec_frontier_restore(rt) || split) p36_session_invalidate(s);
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
        if (hr_orc_m == -1) for (int i = 0; i < commit_n; i++) hr_oracle_rec(start_pos + (uint32_t)i, verify[i]);
        hr_sd_rt = rt;
        if (hr_sd) hr_sd_commit(start_pos, verify, commit_n, stochastic && params ? params->temperature : 0.0f, !use_spec_path);
        if (hr_rj && !hr_orc_used) {
            /* one line per cycle: drafts with their margins, the gated draft, and per row the target's top-2 and gap */
            fprintf(stderr, "p36: rj pos=%u vn=%d cn=%d gate=%d:%.2f d=%d", start_pos, verify_n, commit_n,
                    hr_rj_gate_tok, (double)hr_rj_gate_m, verify[0]);
            for (int i = 1; i < verify_n; i++) { fprintf(stderr, ",%d:%.2f", verify[i], (double)hr_rj_m[i]); }
            fputs(" m=", stderr);
            for (uint32_t i = 0; i < hr_tv_n && i < (uint32_t)verify_n; i++) {
                float v0, v1;
                memcpy(&v0, &hr_tv[4u * i + 2u], sizeof(v0));
                memcpy(&v1, &hr_tv[4u * i + 3u], sizeof(v1));
                fprintf(stderr, "%s%d:%d:%.2f", i ? "," : "", hr_tv[4u * i], hr_tv[4u * i + 1u], (double)(v0 - v1));
            }
            fputc('\n', stderr);
            hr_rj_tok(e, hr_rj_gate_tok);   /* token texts only after the cycle line is complete */
            for (int i = 0; i < verify_n; i++) hr_rj_tok(e, verify[i]);
            for (uint32_t i = 0; i < hr_tv_n && i < (uint32_t)verify_n; i++) hr_rj_tok(e, hr_tv[4u * i]);
        }
        r04->vn = verify_n;
        r04->mtp = n_draft;
        r04->lookup = n_lookup;
        hr_specstat_note(verify_n, commit_n);
        s->spec_tail_start = start_pos;
        s->spec_tail_commit = commit_n;
        if (hr_cyc) {
            uint64_t c1[8]; const double te = p36_now_sec();
            (void)p36_gpu_hr_cyc_get(c1);
            fprintf(stderr, "p36: cyc t0=%.6f pos=%u vn=%d cn=%d st=%d gap=%.3f draft=%.3f snap=%.3f verify=%.3f commit=%.3f wait=%.3f submit=%.3f "
                    "waits=%" PRIu64 " blocked=%" PRIu64 " submits=%" PRIu64 " flushes=%" PRIu64 " disp=%" PRIu64 "\n",
                    tc0, start_pos, verify_n, commit_n, (int)stochastic, hr_cyc_prev_end > 0 ? (tc0 - hr_cyc_prev_end) * 1e3 : 0.0,
                    (tc_draft - tc0) * 1e3, (tc_snap - tc_draft) * 1e3, (tc_verify - tc_snap) * 1e3, (te - tc_verify) * 1e3,
                    (double)(c1[0] - hrc0[0]) / 1e6, (double)(c1[3] - hrc0[3]) / 1e6, c1[1] - hrc0[1], c1[2] - hrc0[2],
                    c1[4] - hrc0[4], c1[5] - hrc0[5], c1[7] - hrc0[7]);
            hr_cyc_prev_end = te;
        } else if (mtp_timing) {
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
#ifndef P36_NO_GPU
    p36_hr_anchor_drop(s);
#endif
    s->spec_tail_valid = false;
    s->copyrun_tail_valid = false;
    s->copyrun_cool_until = 0;
    s->copyrun_streak_need = 0;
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
    /* Cut inside the last copy run: restore its pre-window snapshot and
     * replay the kept prefix (the copy run's rows have no per-row spec
     * buffers, so p36_vulkan_spec_rewind cannot be used for them). */
    if (s->copyrun_tail_valid && !getenv("P36_REWIND_FULL") &&
        p36_engine_uses_vulkan_runtime(s->engine) &&
        s->checkpoint.len == (int)s->copyrun_tail_start + s->copyrun_tail_commit &&
        pos > (int)s->copyrun_tail_start && pos < s->checkpoint.len) {
        const uint32_t start = s->copyrun_tail_start;
        const uint32_t keep_n = (uint32_t)(pos - (int)start);
        p36_vulkan_runtime *crt = (p36_vulkan_runtime *)s->runtime;
        s->copyrun_tail_valid = false;
        s->spec_tail_valid = false;
        if (crt && g_copyrun_prev_h && crt->q4_last_h &&
            p36_gpu_tensor_copy(crt->q4_last_h, 0, g_copyrun_prev_h, 0,
                                (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float)) &&
            p36_vulkan_spec_frontier_restore(crt)) {
            bool ok;
            p36_gpu_set_micro_batch(keep_n <= (uint32_t)P36_MTP_MAX_DRAFT);
            ok = p36_forward_tokens_vulkan(s, s->checkpoint.v + start, keep_n, start, true);
            p36_gpu_set_micro_batch(false);
            if (ok) {
                if (getenv("HR_COPYRUN_LOG"))
                    fprintf(stderr, "p36: copyrun rewind keep_n=%u\n", keep_n);
                s->checkpoint.len = pos;
                return;
            }
        }
        /* fall through to the full resync below */
    }
    s->copyrun_tail_valid = false;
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
#ifndef P36_NO_GPU
    if (pos > 0 && p36_hr_anchor_restore_for(s, pos, pos)) {
        /* the session stands at the anchor: the sync below only appends [anchor, pos) */
        if (p36_session_sync(s, &prefix, NULL, 0) != 0) p36_session_invalidate(s);
        p36_tokens_free(&prefix);
        return;
    }
#endif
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
    /* Prefill diagnostics: P36_SCORE_CHUNK=<rows> scores the rows feeding [first, len) in chunks of
     * that size (the prefix before first-1 still runs in prefill_cap chunks, no logits), so the logit
     * buffer stays small; P36_SCORE_LOGITS=<file> appends every scored logit row as f16. */
    const char *sc_env = getenv("P36_SCORE_CHUNK");
    const uint32_t score_chunk = (sc_env && atoi(sc_env) > 0) ? (uint32_t)atoi(sc_env) : 0u;
    const char *lg_path = getenv("P36_SCORE_LOGITS");
    FILE *lg_f = (lg_path && lg_path[0]) ? fopen(lg_path, "ab") : NULL;
    uint16_t *lg_half = lg_f ? malloc((size_t)n_vocab * sizeof(uint16_t)) : NULL;
    const uint32_t buf_rows = (score_chunk && score_chunk < cap) ? score_chunk : cap;
    /* Host-readable, not scratch: scratch can come from the device-private
     * pool, which has no host mapping, and these rows are read back. */
    p36_gpu_tensor *all = p36_gpu_tensor_alloc((uint64_t)buf_rows * stride * sizeof(float));
    float *row = malloc((size_t)stride * sizeof(float) * buf_rows);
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
        if (score_chunk) {
            if (i < first - 1 && i + n > first - 1) n = first - 1 - i;   /* end the prefix at first-1 */
            else if (i >= first - 1 && n > (int)score_chunk) n = (int)score_chunk;
        }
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
                if (lg_f && lg_half) {
                    for (uint32_t k = 0; k < n_vocab; k++) {
                        _Float16 hv = (_Float16)lg[k];
                        memcpy(&lg_half[k], &hv, 2);
                    }
                    fwrite(lg_half, sizeof(uint16_t), n_vocab, lg_f);
                }
            }
        }
        i += n;
    }
    p36_gpu_tensor_free(all);
    free(row);
    if (lg_f) fclose(lg_f);
    free(lg_half);
    p36_session_invalidate(s);
    return rc;
#else
    (void)argmax_out;
    (void)pmax_out;
    return p36_unsupported_runtime(err, errlen);
#endif
}
