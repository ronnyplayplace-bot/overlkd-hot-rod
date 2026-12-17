/* One in-flight PLE chunk, request scoped. The worker reads only immutable
 * weights and its own row IDs. It never uses the engine's shared CPU pool. */
#ifdef __linux__
#include <sys/resource.h>
#endif
typedef struct hr04_lookahead {
    pthread_t thread;
    bool running;
    const p36_tokens *prompt;
    uint64_t *rows;
    float *emb;
    uint32_t pos, count, hits, misses;
    double work, wait;
    long major, minor;
} hr04_lookahead;

static bool hr04_ple_enabled(void) {
    const char *path = getenv("HR04_PLE_FILE");
    if (path && *path) {
        char b[8] = {0};
        FILE *f = fopen(path, "rb");
        if (!f) return false;
        size_t n = fread(b, 1, sizeof b, f);
        fclose(f);
        while (n && (b[n-1] == '\r' || b[n-1] == '\n')) --n;
        return n == 1 && *b == '1';
    }
    const char *e = getenv("HR04_PLE");
    return e && !strcmp(e, "1");
}

static void *hr04_ple_worker(void *arg) {
    hr04_lookahead *j = arg;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_tensor *tab = q->ple_table;
    const uint64_t width = tab->bytes / tab->dim[1];
    const uintptr_t mask = (uintptr_t)sysconf(_SC_PAGESIZE)-1u;
    const double t = p36_now_sec();
    for (uint32_t i = 0; i < j->count * P36_Q4_PLE_HEADS; ++i) {
        uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset + j->rows[i] * width);
        madvise((void *)(a & ~mask), (a & mask) + width, MADV_WILLNEED);
    }
    p36_qwen4_ple_fetch_ctx c = { j->rows, j->emb };
    p36_qwen4_ple_fetch_worker(&c, 0, j->count);
    j->work += p36_now_sec() - t;
#if defined(__linux__) && defined(RUSAGE_THREAD)
    struct rusage usage;
    if (!getrusage(RUSAGE_THREAD, &usage)) {
        j->major += usage.ru_majflt;
        j->minor += usage.ru_minflt;
    }
#endif
    return NULL;
}

static void hr04_ple_join(hr04_lookahead *j) {
    if (!j->running) return;
    double t = p36_now_sec();
    pthread_join(j->thread, NULL);
    j->wait += p36_now_sec() - t;
    j->running = false;
}

static void hr04_ple_clear(hr04_lookahead *j) {
    hr04_ple_join(j);
    free(j->rows); j->rows = NULL;
    free(j->emb); j->emb = NULL;
}

static void hr04_ple_finish(hr04_lookahead *j) {
    if (!j->prompt) return;
    hr04_ple_clear(j);
    fprintf(stderr, "HR04_PLE hits_rows=%u misses_rows=%u worker_ms=%.2f wait_ms=%.2f major=%ld minor=%ld\n",
            j->hits, j->misses, 1000*j->work, 1000*j->wait, j->major, j->minor);
    j->prompt = NULL;
}

static unsigned hr04_available(void);
static void hr04_ple_launch(hr04_lookahead *j, p36_session *s, uint32_t pos, uint32_t n) {
    if (!j || !j->prompt || n < 128 || n > 1024 || pos >= (uint32_t)j->prompt->len) return;
    const uint32_t left = (uint32_t)j->prompt->len - pos;
    if (left < 128 || hr04_available() < 832u) return;
    if (n > left) n = left;
    j->count = n; j->pos = pos;
    j->rows = malloc((size_t)n * P36_Q4_PLE_HEADS * sizeof(uint64_t));
    j->emb = malloc((size_t)n * P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM * sizeof(float));
    if (!j->rows || !j->emb) { hr04_ple_clear(j); return; }
    for (uint32_t i = 0; i < n; ++i)
        p36_qwen4_ple_rows(s, j->prompt->v, pos+i, 0, j->rows + i*P36_Q4_PLE_HEADS);
    j->running = pthread_create(&j->thread, NULL, hr04_ple_worker, j) == 0;
    if (!j->running) hr04_ple_clear(j);
}

/* Never consume a prediction on position alone. Verify every hash including
 * both predecessor IDs against the checkpoint seen by the current forward. */
static float *hr04_ple_take(hr04_lookahead *j, p36_session *s, const int *tokens,
                           uint32_t pos, uint32_t n) {
    if (!j) return NULL;
    bool match = j->running && pos == j->pos && n <= j->count;
    for (uint32_t i = 0; match && i < n; ++i) {
        uint64_t row[P36_Q4_PLE_HEADS];
        p36_qwen4_ple_rows(s, tokens, i, pos, row);
        match = !memcmp(row, j->rows + i*P36_Q4_PLE_HEADS, sizeof row);
    }
    hr04_ple_join(j);
    float *result = NULL;
    if (match) {
        result = j->emb; j->emb = NULL;
        j->hits += n;
    } else j->misses += n;
    hr04_ple_clear(j);
    return result;
}
