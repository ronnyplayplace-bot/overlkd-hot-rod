/* Disk KV payload round-trip: a session restored from p36_session_save_payload
 * must continue bit-identically to the live session it was saved from.
 *
 *   tests/test_payload_roundtrip MODEL [CTX] [PROMPT_TOKENS] [GEN]
 *
 * The prompt is long enough (> 2048 tokens by default) that Qwen4's QSA sparse
 * attention selects from its pooled index keys, and the restore target first
 * processes a different prompt so any state the payload omits is stale, not
 * zero.  Compares greedy tokens and the full logits row after every step. */
#include "p36.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void build_prompt(p36_engine *e, int seed, int want, p36_tokens *out) {
    char line[256];
    size_t cap = 1 << 16, len = 0;
    char *text = malloc(cap);
    text[0] = 0;
    for (int i = 0; out->len < want; i++) {
        int n = snprintf(line, sizeof(line),
                         "Entry %d (set %d): the %s fox carried %d stones across bridge %d before noon.\n",
                         i, seed, (i * 7 + seed) % 3 ? "brown" : "silver", (i * 31 + seed * 17) % 997,
                         (i * 13 + seed) % 89);
        if (len + (size_t)n + 1 > cap) text = realloc(text, cap *= 2);
        memcpy(text + len, line, (size_t)n + 1);
        len += (size_t)n;
        if (i % 16 == 15) {
            out->len = 0;
            p36_tokenize_text(e, text, out);
        }
    }
    out->len = want;
    free(text);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [CTX] [PROMPT_TOKENS] [GEN]\n", argv[0]);
        return 2;
    }
    const int ctx = argc > 2 ? atoi(argv[2]) : 4096;
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 2600;
    const int n_gen = argc > 4 ? atoi(argv[4]) : 48;
    p36_engine_options opt = {
        .model_path = argv[1],
        .backend = P36_BACKEND_VULKAN,
        .context_size = ctx,
        .session_count = 2,
        .mtp_draft_tokens = getenv("P36_TEST_MTP") ? atoi(getenv("P36_TEST_MTP")) : 0,
        .mtp_margin = 1.0f,
    };
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0) { fprintf(stderr, "engine open failed\n"); return 1; }
    char err[256] = {0};
    p36_tokens prompt = {0}, other = {0};
    build_prompt(e, 1, n_prompt, &prompt);
    build_prompt(e, 2, n_prompt + 77, &other);

    p36_session *a = NULL, *b = NULL;
    if (p36_session_create(&a, e, ctx) != 0 || p36_session_create(&b, e, ctx) != 0) {
        fprintf(stderr, "session create failed\n");
        return 1;
    }
    if (p36_session_sync(a, &prompt, err, sizeof(err)) != 0) { fprintf(stderr, "sync a: %s\n", err); return 1; }

    char path[] = "/var/tmp/p36-payload-rt.XXXXXX";
    int fd = mkstemp(path);
    FILE *fp = fd >= 0 ? fdopen(fd, "w+b") : NULL;
    if (!fp) { perror("payload tmp"); return 1; }
    unlink(path);
    if (p36_session_save_payload(a, fp, err, sizeof(err)) != 0) { fprintf(stderr, "save: %s\n", err); return 1; }
    const uint64_t written = (uint64_t)ftello(fp);
    const uint64_t declared = p36_session_payload_bytes(a);
    printf("payload: written=%llu declared=%llu\n", (unsigned long long)written, (unsigned long long)declared);
    if (written != declared) { fprintf(stderr, "FAIL: declared payload size != written\n"); return 1; }

    /* Dirty b with a different long prompt, then restore a's checkpoint into it. */
    if (!getenv("P36_TEST_NODIRTY") &&
        p36_session_sync(b, &other, err, sizeof(err)) != 0) { fprintf(stderr, "sync b: %s\n", err); return 1; }
    rewind(fp);
    if (getenv("P36_TEST_CONTROL")) {
        /* Control: no payload, b re-prefills the same prompt after the dirty one. */
        if (p36_session_sync(b, &prompt, err, sizeof(err)) != 0) { fprintf(stderr, "sync b2: %s\n", err); return 1; }
        printf("control: re-prefill instead of payload load\n");
    } else if (p36_session_load_payload(b, fp, written, err, sizeof(err)) != 0) {
        fprintf(stderr, "load: %s\n", err);
        return 1;
    }
    fclose(fp);

    int n_vocab = 0;
    int bad_logits = 0, bad_tok = -1;
    float max_diff = 0.0f;
    /* Sessions are stepped one after the other, never interleaved
     * (P36_TEST_INTERLEAVE=1 interleaves them to probe cross-session state). */
    const bool interleave = getenv("P36_TEST_INTERLEAVE") != NULL;
    float *ref = NULL;
    int *toks = malloc((size_t)n_gen * sizeof(int));
    const int passes[2] = {interleave ? 2 : 0, 1};
    for (int pi = 0; pi < (interleave ? 1 : 2); pi++) {
        const int pass = passes[pi]; /* 0: a only, 1: b only, 2: both per step */
        if (pass == 1 && getenv("P36_TEST_SAME")) {
            /* Determinism probe: replay on a itself after a fresh re-prefill. */
            p36_session_invalidate(a);
            if (p36_session_sync(a, &prompt, err, sizeof(err)) != 0) { fprintf(stderr, "resync a: %s\n", err); return 1; }
            p36_session_free(b);
            b = a;
            a = NULL;
            printf("same-session replay\n");
        }
        for (int i = 0; i < n_gen; i++) {
            if (pass != 1) {
                const float *la = p36_session_logits(a, &n_vocab);
                if (!ref) ref = malloc((size_t)n_gen * n_vocab * sizeof(float));
                memcpy(ref + (size_t)i * n_vocab, la, (size_t)n_vocab * sizeof(float));
                toks[i] = p36_session_argmax(a);
                if (p36_session_eval(a, toks[i], err, sizeof(err)) != 0) { fprintf(stderr, "eval a: %s\n", err); return 1; }
            }
            if (pass != 0) {
                const float *lb = p36_session_logits(b, &n_vocab);
                const float *ca = ref + (size_t)i * n_vocab;
                if (memcmp(ca, lb, (size_t)n_vocab * sizeof(float)) != 0) bad_logits++;
                for (int v = 0; v < n_vocab; v++) {
                    float d = ca[v] > lb[v] ? ca[v] - lb[v] : lb[v] - ca[v];
                    if (d > max_diff) max_diff = d;
                }
                if (p36_session_argmax(b) != toks[i] && bad_tok < 0) bad_tok = i;
                if (p36_session_eval(b, toks[i], err, sizeof(err)) != 0) { fprintf(stderr, "eval b: %s\n", err); return 1; }
            }
        }
    }
    free(ref);
    free(toks);
    printf("steps=%d logits_mismatch_steps=%d max_abs_diff=%g first_token_mismatch=%d\n",
           n_gen, bad_logits, max_diff, bad_tok);
    if (a) p36_session_free(a);
    p36_session_free(b);
    p36_engine_close(e);
    p36_tokens_free(&prompt);
    p36_tokens_free(&other);
    if (bad_logits || bad_tok >= 0) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
