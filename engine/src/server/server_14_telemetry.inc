/* Telemetry: llama.cpp-compatible /metrics and /slots.
 *
 * Collection is deliberately outside the token loop. Request totals are added
 * once at generation end; decode-step counters are incremented at the existing
 * model-work coordination points; per-stream progress is derived from session
 * positions only while a scrape is being served.
 */

typedef struct {
    /* Last request snapshot, retained while the slot is idle like llama's
     * task_prev behavior. */
    bool has_snapshot;
    bool is_processing;
    bool has_next_token;
    bool has_new_line;
    int id;
    int id_task;
    int n_ctx;
    int n_prompt_tokens;
    int n_prompt_tokens_processed;
    int n_prompt_tokens_cache;
    int n_decoded;
    int n_remain;
    int max_tokens;
    /* Sampling parameters exposed through llama's metrics-only params object. */
    uint64_t seed;
    int top_k;
    float temperature;
    float top_p;
    float min_p;
    float presence_penalty;
    float frequency_penalty;
    float repeat_penalty;
    bool ignore_eos;
    bool stream;
    bool task_pending;
    bool progress_started;
    bool window_rebase;
    /* Scrape bookkeeping. */
    int counted_processed;
    int counted_generated;
    int last_pos;
} telemetry_slot;

typedef struct server_telemetry {
    pthread_mutex_t mu;
    int slot_count;
    telemetry_slot *slots;
    int next_task_id;
    int64_t t_start;
    uint64_t prompt_tokens_total;
    uint64_t prompt_tokens_cached_total;
    uint64_t prompt_time_us_total;
    uint64_t predict_tokens_total;
    uint64_t predict_time_us_total;
    uint64_t n_decode_total;
    uint64_t n_busy_slots_total;
    uint64_t n_tokens_max;
    uint64_t window_prompt_tokens;
    uint64_t window_predict_tokens;
    double window_start;
} server_telemetry;

typedef struct {
    int slot_count;
    telemetry_slot *slots;
    int requests_processing;
    int requests_deferred;
    int idle_slots;
    double prompt_tokens_seconds;
    double predicted_tokens_seconds;
    uint64_t prompt_tokens_total;
    uint64_t prompt_tokens_cached_total;
    double prompt_seconds_total;
    uint64_t tokens_predicted_total;
    double tokens_predicted_seconds_total;
    uint64_t n_decode_total;
    uint64_t n_tokens_max;
    double n_busy_slots_per_decode;
    uint64_t spec_draft_tokens_total;
    uint64_t spec_draft_accepted_total;
    uint64_t spec_draft_verif_steps_total;
} telemetry_snapshot;

static int64_t g_process_start_unix;

static server_telemetry *telemetry_create(int slot_count) {
    server_telemetry *t = xmalloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    pthread_mutex_init(&t->mu, NULL);
    t->slot_count = slot_count > 0 ? slot_count : 1;
    t->slots = xmalloc((size_t)t->slot_count * sizeof(t->slots[0]));
    memset(t->slots, 0, (size_t)t->slot_count * sizeof(t->slots[0]));
    t->t_start = g_process_start_unix ? g_process_start_unix : (int64_t)time(NULL);
    t->window_start = now_sec();
    return t;
}

static void telemetry_free(server_telemetry *t) {
    if (!t) return;
    pthread_mutex_destroy(&t->mu);
    free(t->slots);
    free(t);
}

static void telemetry_atomic_add(uint64_t *dst, uint64_t value) {
    if (value) __atomic_fetch_add(dst, value, __ATOMIC_RELAXED);
}

static void telemetry_atomic_max(uint64_t *dst, uint64_t value) {
    uint64_t old = __atomic_load_n(dst, __ATOMIC_RELAXED);
    while (value > old &&
           !__atomic_compare_exchange_n(dst, &old, value, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}

static uint64_t telemetry_seconds_to_us(double seconds) {
    return seconds > 0.0 ? (uint64_t)(seconds * 1.0e6 + 0.5) : 0;
}

/* Split a live session position into processed prompt tokens and generated
 * tokens. Cached tokens are excluded from the processed count. */
static void telemetry_progress_values(int pos, int prompt, int cached,
                                      int *processed, int *generated) {
    if (cached < 0) cached = 0;
    if (cached > prompt) cached = prompt;
    int p = pos > prompt ? prompt : pos;
    int proc = p < cached ? 0 : p - cached;
    int gen = pos > prompt ? pos - prompt : 0;
    if (processed) *processed = proc;
    if (generated) *generated = gen;
}

static uint64_t telemetry_positive_delta(int now, int last) {
    return now > last ? (uint64_t)(now - last) : 0;
}

static void telemetry_note_decode(server *s, int busy_slots) {
    if (!s || !s->telemetry_enabled || !s->telemetry) return;
    if (busy_slots <= 0) busy_slots = 1;
    telemetry_atomic_add(&s->telemetry->n_decode_total, 1);
    telemetry_atomic_add(&s->telemetry->n_busy_slots_total, (uint64_t)busy_slots);
}

static void telemetry_begin_request(server *s, server_slot *slot,
                                    const request *r, int prompt_tokens,
                                    int cached) {
    if (!s || !s->telemetry || !slot || !r) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    if (cached < 0) cached = 0;
    if (cached > prompt_tokens) cached = prompt_tokens;

    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    const bool pending = ts->task_pending;
    const int id_task = pending ? ts->id_task : 0;
    memset(ts, 0, sizeof(*ts));
    ts->has_snapshot = true;
    ts->is_processing = true;
    ts->task_pending = true;
    ts->has_next_token = true;
    ts->has_new_line = false;
    ts->id = slot->id;
    ts->id_task = pending ? id_task : ++t->next_task_id;
    ts->n_ctx = p36_session_ctx(slot->session);
    ts->n_prompt_tokens = prompt_tokens;
    ts->n_prompt_tokens_processed = 0;
    ts->n_prompt_tokens_cache = cached;
    ts->n_decoded = 0;
    ts->n_remain = r->max_tokens;
    ts->max_tokens = r->max_tokens;
    ts->seed = r->seed;
    ts->top_k = r->top_k;
    ts->temperature = r->temperature;
    ts->top_p = r->top_p;
    ts->min_p = r->min_p;
    ts->presence_penalty = r->presence_penalty;
    ts->frequency_penalty = r->frequency_penalty;
    ts->repeat_penalty = r->repeat_penalty;
    ts->ignore_eos = r->ignore_eos;
    ts->stream = r->stream;
    const int pos = p36_session_pos(slot->session);
    ts->counted_processed = 0;
    ts->counted_generated = 0;
    ts->progress_started = false;
    ts->last_pos = pos;
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_mark_processing(server *s, server_slot *slot,
                                      const request *r) {
    telemetry_begin_request(s, slot, r, r ? r->prompt.len : 0, 0);
}

static void telemetry_record_request(server *s, server_slot *slot,
                                     const request *r, int prompt_tokens,
                                     int completion) {
    if (!s || !s->telemetry) return;
    int cached = r ? r->cached_tokens : 0;
    if (cached < 0) cached = 0;
    if (cached > prompt_tokens) cached = prompt_tokens;
    const int processed = prompt_tokens - cached;
    if (completion < 0) completion = 0;

    if (s->telemetry_enabled) {
        server_telemetry *t = s->telemetry;
        telemetry_atomic_add(&t->prompt_tokens_total, (uint64_t)processed);
        telemetry_atomic_add(&t->prompt_tokens_cached_total, (uint64_t)cached);
        telemetry_atomic_add(&t->prompt_time_us_total,
                             telemetry_seconds_to_us(r ? r->prefill_s : 0.0));
        telemetry_atomic_add(&t->predict_tokens_total, (uint64_t)completion);
        telemetry_atomic_add(&t->predict_time_us_total,
                             telemetry_seconds_to_us(r ? r->decode_s : 0.0));
        telemetry_atomic_max(&t->n_tokens_max,
                             (uint64_t)(prompt_tokens + completion));
    }

    if (!slot) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    const int pos = p36_session_pos(slot->session);
    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    if (ts->has_snapshot) {
        const bool rebase = ts->window_rebase || pos < ts->last_pos;
        ts->last_pos = pos;
        ts->window_rebase = false;
        if (s->telemetry_enabled) {
            /* Account for work done since the last scrape so a request that
             * finishes between scrapes still contributes to the window rate.
             * A rebase adopts the new sample without re-adding an interval
             * that a previous scrape may already have counted. */
            if (!rebase) {
                const int delta_processed =
                    processed > ts->counted_processed ? processed - ts->counted_processed : 0;
                const int delta_generated =
                    completion > ts->counted_generated ? completion - ts->counted_generated : 0;
                t->window_prompt_tokens += (uint64_t)delta_processed;
                t->window_predict_tokens += (uint64_t)delta_generated;
            }
        }
        ts->is_processing = false;
        ts->has_next_token = false;
        ts->task_pending = false;
        ts->n_prompt_tokens_processed = processed;
        ts->n_decoded = completion;
        ts->n_remain = ts->max_tokens > completion ? ts->max_tokens - completion : 0;
        ts->counted_processed = processed;
        ts->counted_generated = completion;
    }
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_finish_request(server *s, server_slot *slot) {
    if (!s || !s->telemetry || !slot) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    ts->is_processing = false;
    ts->has_next_token = false;
    ts->task_pending = false;
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_record_interrupted(server *s, server_slot *slot, request *r,
                                         int prompt_tokens, double prefill_start) {
    if (!r) return;
    r->prefill_s = now_sec() - prefill_start;
    r->decode_s = 0.0;
    telemetry_record_request(s, slot, r, prompt_tokens, 0);
}

static bool telemetry_snapshot_build(server *s, telemetry_snapshot *out,
                                     bool advance_window) {
    memset(out, 0, sizeof(*out));
    if (!s || !s->telemetry) return false;
    server_telemetry *t = s->telemetry;

    const int n = t->slot_count;
    out->slot_count = n;
    out->slots = xmalloc((size_t)n * sizeof(out->slots[0]));
    memset(out->slots, 0, (size_t)n * sizeof(out->slots[0]));

    pthread_mutex_lock(&s->mu);
    out->requests_processing = s->active_requests;
    for (job *j = s->head; j; j = j->next) out->requests_deferred++;
    bool *slot_busy = xmalloc((size_t)n * sizeof(*slot_busy));
    for (int i = 0; i < n; i++) slot_busy[i] = s->slots[i].busy;
    pthread_mutex_unlock(&s->mu);

    int *pos = xmalloc((size_t)n * sizeof(*pos));
    int *ctx = xmalloc((size_t)n * sizeof(*ctx));
    pthread_mutex_lock(&s->inference_mu);
    for (int i = 0; i < n; i++) {
        pos[i] = p36_session_pos(s->slots[i].session);
        ctx[i] = p36_session_ctx(s->slots[i].session);
    }
    pthread_mutex_unlock(&s->inference_mu);

    const double now = now_sec();
    pthread_mutex_lock(&t->mu);
    uint64_t window_prompt = 0;
    uint64_t window_predict = 0;
    for (int i = 0; i < n; i++) {
        telemetry_slot *dst = &out->slots[i];
        *dst = t->slots[i];
        dst->id = i;
        dst->n_ctx = ctx[i];
        const bool request_active = dst->is_processing;
        dst->is_processing = request_active || slot_busy[i];
        if (!dst->has_snapshot) {
            if (!dst->is_processing) out->idle_slots++;
            continue;
        }
        /* Retain the final counters after record_request while the worker runs
         * post-response canonicalization; a busy slot is still processing. */
        if (!request_active) {
            if (!dst->is_processing) out->idle_slots++;
            continue;
        }

        int prompt = dst->n_prompt_tokens;
        int cached = dst->n_prompt_tokens_cache;
        if (cached < 0) cached = 0;
        if (cached > prompt) cached = prompt;
        const bool position_changed = pos[i] != dst->last_pos;
        if (pos[i] < dst->last_pos) {
            dst->window_rebase = true;
            t->slots[i].window_rebase = true;
        }
        if (!dst->progress_started) {
            if (!position_changed) {
                /* The session still holds the previous request's position
                 * until the first sync; report no progress yet. */
                dst->has_next_token = dst->is_processing;
                dst->has_new_line = false;
                dst->n_prompt_tokens_processed = 0;
                dst->n_decoded = 0;
                dst->n_remain = dst->max_tokens;
                continue;
            }
            dst->progress_started = true;
            t->slots[i].progress_started = true;
        }
        int processed = 0;
        int generated = 0;
        telemetry_progress_values(pos[i], prompt, cached, &processed, &generated);

        dst->has_next_token = dst->is_processing;
        dst->has_new_line = false;
        if (position_changed) {
            dst->n_prompt_tokens_processed = processed;
            dst->n_decoded = generated;
            dst->n_remain = dst->max_tokens > generated ? dst->max_tokens - generated : 0;
            t->slots[i].n_prompt_tokens_processed = dst->n_prompt_tokens_processed;
            t->slots[i].n_decoded = dst->n_decoded;
            t->slots[i].n_remain = dst->n_remain;
            t->slots[i].has_next_token = dst->has_next_token;
            t->slots[i].has_new_line = false;
            t->slots[i].last_pos = pos[i];
        }
        if (advance_window) {
            const bool rebase = dst->window_rebase || pos[i] < dst->last_pos;
            if (!rebase) {
                uint64_t delta = telemetry_positive_delta(processed, dst->counted_processed);
                if (delta) window_prompt += delta;
                delta = telemetry_positive_delta(generated, dst->counted_generated);
                if (delta) window_predict += delta;
            }
            dst->counted_processed = processed;
            dst->counted_generated = generated;
            dst->window_rebase = false;
            t->slots[i].counted_processed = processed;
            t->slots[i].counted_generated = generated;
            t->slots[i].window_rebase = false;
        }
    }

    if (advance_window) {
        t->window_prompt_tokens += window_prompt;
        t->window_predict_tokens += window_predict;
        const double elapsed = now - t->window_start;
        out->prompt_tokens_seconds =
            elapsed > 0.0 ? (double)t->window_prompt_tokens / elapsed : 0.0;
        out->predicted_tokens_seconds =
            elapsed > 0.0 ? (double)t->window_predict_tokens / elapsed : 0.0;
        t->window_prompt_tokens = 0;
        t->window_predict_tokens = 0;
        t->window_start = now;
    }

    out->prompt_tokens_total =
        __atomic_load_n(&t->prompt_tokens_total, __ATOMIC_RELAXED);
    out->prompt_tokens_cached_total =
        __atomic_load_n(&t->prompt_tokens_cached_total, __ATOMIC_RELAXED);
    out->prompt_seconds_total =
        (double)__atomic_load_n(&t->prompt_time_us_total, __ATOMIC_RELAXED) / 1.0e6;
    out->tokens_predicted_total =
        __atomic_load_n(&t->predict_tokens_total, __ATOMIC_RELAXED);
    out->tokens_predicted_seconds_total =
        (double)__atomic_load_n(&t->predict_time_us_total, __ATOMIC_RELAXED) / 1.0e6;
    out->n_decode_total =
        __atomic_load_n(&t->n_decode_total, __ATOMIC_RELAXED);
    out->n_tokens_max =
        __atomic_load_n(&t->n_tokens_max, __ATOMIC_RELAXED);
    const uint64_t busy_slots =
        __atomic_load_n(&t->n_busy_slots_total, __ATOMIC_RELAXED);
    out->n_busy_slots_per_decode =
        out->n_decode_total > 0 ? (double)busy_slots / (double)out->n_decode_total : 0.0;
    p36_spec_stats_get(&out->spec_draft_tokens_total,
                       &out->spec_draft_accepted_total,
                       &out->spec_draft_verif_steps_total);
    pthread_mutex_unlock(&t->mu);

    free(ctx);
    free(pos);
    free(slot_busy);
    return true;
}

static void telemetry_snapshot_free(telemetry_snapshot *snap) {
    if (!snap) return;
    free(snap->slots);
    memset(snap, 0, sizeof(*snap));
}

static void telemetry_metric(buf *b, const char *type, const char *name,
                             const char *help, double value) {
    buf_printf(b,
               "# HELP llamacpp:%s %s\n"
               "# TYPE llamacpp:%s %s\n"
               "llamacpp:%s %.6g\n",
               name, help, name, type, name, value);
}

static void telemetry_append_metrics(buf *b, const telemetry_snapshot *s) {
    telemetry_metric(b, "counter", "prompt_tokens_total",
                     "Number of prompt tokens processed, excluding cached tokens",
                     (double)s->prompt_tokens_total);
    telemetry_metric(b, "counter", "prompt_tokens_cached_total",
                     "Number of prompt tokens reused from the cache",
                     (double)s->prompt_tokens_cached_total);
    telemetry_metric(b, "counter", "prompt_seconds_total",
                     "Total time spent processing prompts",
                     s->prompt_seconds_total);
    telemetry_metric(b, "counter", "tokens_predicted_total",
                     "Number of generation tokens processed",
                     (double)s->tokens_predicted_total);
    telemetry_metric(b, "counter", "tokens_predicted_seconds_total",
                     "Total time spent generating tokens",
                     s->tokens_predicted_seconds_total);
    telemetry_metric(b, "counter", "n_decode_total",
                     "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
                     (double)s->n_decode_total);
    telemetry_metric(b, "counter", "n_tokens_max",
                     "Largest observed sequence length (prompt + generation)",
                     (double)s->n_tokens_max);
    telemetry_metric(b, "counter", "spec_decode_num_draft_tokens_total",
                     "Speculative: Total draft tokens generated",
                     (double)s->spec_draft_tokens_total);
    telemetry_metric(b, "counter", "spec_decode_num_accepted_tokens_total",
                     "Speculative: Total draft tokens accepted by the target model",
                     (double)s->spec_draft_accepted_total);
    telemetry_metric(b, "counter", "spec_decode_num_drafts_total",
                     "Total speculative decoding verification steps",
                     (double)s->spec_draft_verif_steps_total);

    telemetry_metric(b, "gauge", "prompt_tokens_seconds",
                     "Average prompt throughput in tokens/s",
                     s->prompt_tokens_seconds);
    telemetry_metric(b, "gauge", "predicted_tokens_seconds",
                     "Average generation throughput in tokens/s",
                     s->predicted_tokens_seconds);
    telemetry_metric(b, "gauge", "requests_processing",
                     "Number of requests processing",
                     (double)s->requests_processing);
    telemetry_metric(b, "gauge", "requests_deferred",
                     "Number of requests deferred",
                     (double)s->requests_deferred);
    telemetry_metric(b, "gauge", "n_busy_slots_per_decode",
                     "Average number of busy slots per llama_decode() call",
                     s->n_busy_slots_per_decode);
}

static void telemetry_append_params(buf *b, const telemetry_slot *slot) {
    buf_printf(b,
        "{\"seed\":%llu,"
        "\"temperature\":%.9g,"
        "\"dynatemp_range\":0,"
        "\"dynatemp_exponent\":1,"
        "\"top_k\":%d,"
        "\"top_p\":%.9g,"
        "\"min_p\":%.9g,"
        "\"top_n_sigma\":-1,"
        "\"xtc_probability\":0,"
        "\"xtc_threshold\":0.1,"
        "\"typical_p\":1,"
        "\"repeat_last_n\":-1,"
        "\"repeat_penalty\":%.9g,"
        "\"presence_penalty\":%.9g,"
        "\"frequency_penalty\":%.9g,"
        "\"dry_multiplier\":0,"
        "\"dry_base\":1.75,"
        "\"dry_allowed_length\":2,"
        "\"dry_penalty_last_n\":-1,"
        "\"mirostat\":0,"
        "\"mirostat_tau\":5,"
        "\"mirostat_eta\":0.1,"
        "\"adaptive_target\":-1,"
        "\"adaptive_decay\":0,"
        "\"max_tokens\":%d,"
        "\"n_predict\":%d,"
        "\"n_keep\":0,"
        "\"n_discard\":0,"
        "\"ignore_eos\":%s,"
        "\"stream\":%s,"
        "\"n_probs\":0,"
        "\"min_keep\":0,"
        "\"chat_format\":\"content-only\","
        "\"reasoning_format\":\"none\","
        "\"reasoning_in_content\":false,"
        "\"generation_prompt\":\"\","
        "\"samplers\":[\"penalties\",\"top_k\",\"top_p\",\"min_p\",\"temperature\"],"
        "\"speculative.types\":\"none\","
        "\"timings_per_token\":false,"
        "\"post_sampling_probs\":false,"
        "\"backend_sampling\":false,"
        "\"lora\":[]}",
        (unsigned long long)slot->seed,
        slot->temperature,
        slot->top_k,
        slot->top_p,
        slot->min_p,
        slot->repeat_penalty,
        slot->presence_penalty,
        slot->frequency_penalty,
        slot->max_tokens,
        slot->max_tokens,
        slot->ignore_eos ? "true" : "false",
        slot->stream ? "true" : "false");
}

static void telemetry_append_slots(buf *b, const telemetry_snapshot *s) {
    buf_putc(b, '[');
    for (int i = 0; i < s->slot_count; i++) {
        const telemetry_slot *slot = &s->slots[i];
        if (i) buf_putc(b, ',');
        buf_printf(b,
                   "{\"id\":%d,\"n_ctx\":%d,\"speculative\":false,\"is_processing\":%s",
                   slot->id, slot->n_ctx,
                   slot->is_processing ? "true" : "false");
        if (slot->has_snapshot) {
            buf_printf(b,
                       ",\"id_task\":%d,"
                       "\"n_prompt_tokens\":%d,"
                       "\"n_prompt_tokens_processed\":%d,"
                       "\"n_prompt_tokens_cache\":%d",
                       slot->id_task, slot->n_prompt_tokens,
                       slot->n_prompt_tokens_processed,
                       slot->n_prompt_tokens_cache);
            buf_puts(b, ",\"params\":");
            telemetry_append_params(b, slot);
            buf_printf(b,
                       ",\"next_token\":[{\"has_next_token\":%s,"
                       "\"has_new_line\":%s,\"n_remain\":%d,\"n_decoded\":%d}]",
                       slot->has_next_token ? "true" : "false",
                       slot->has_new_line ? "true" : "false",
                       slot->n_remain, slot->n_decoded);
        }
        buf_putc(b, '}');
    }
    buf_putc(b, ']');
}

static bool send_metrics(server *s, int fd) {
    if (!s || !s->telemetry_enabled) {
        return http_error_not_supported(
            fd, "This server does not support metrics endpoint.");
    }
    if (!s->engine) return http_error(fd, 503, "no model currently loaded");

    telemetry_snapshot snap;
    if (!telemetry_snapshot_build(s, &snap, true))
        return http_error(fd, 500, "metrics snapshot failed");
    buf b = {0};
    telemetry_append_metrics(&b, &snap);
    telemetry_snapshot_free(&snap);
    char header[64];
    snprintf(header, sizeof(header), "Process-Start-Time-Unix: %lld\r\n",
             (long long)s->telemetry->t_start);
    bool ok = http_response_ex(fd, 200, "text/plain; version=0.0.4", b.ptr, header);
    buf_free(&b);
    return ok;
}

static bool send_slots(server *s, int fd, bool fail_on_no_slot) {
    if (!s || !s->slots_enabled) {
        return http_error_not_supported(
            fd, "This server does not support slots endpoint.");
    }
    if (!s->engine) return http_error(fd, 503, "no model currently loaded");

    telemetry_snapshot snap;
    if (!telemetry_snapshot_build(s, &snap, false))
        return http_error(fd, 500, "slots snapshot failed");
    if (fail_on_no_slot && snap.idle_slots == 0) {
        telemetry_snapshot_free(&snap);
        return http_error(fd, 503, "no slot available");
    }
    buf b = {0};
    telemetry_append_slots(&b, &snap);
    buf_putc(&b, '\n');
    telemetry_snapshot_free(&snap);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}
