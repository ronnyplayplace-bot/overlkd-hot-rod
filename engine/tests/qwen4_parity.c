/* Greedy parity probe: feeds prompt token ids, decodes N tokens greedily and
 * prints each step's top-5 (id logprob).  Input lines: "<n_gen> id id id ...".
 * Usage: qwen4_parity MODEL INPUT [prefill_chunk]
 * Compared against llama.cpp by tests/qwen4_parity.py. */
#include "p36.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL INPUT [chunk]\n", argv[0]); return 2; }
    p36_engine_options opt = {0};
    opt.model_path = argv[1];
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = 2048;
    if (argc > 3) opt.prefill_chunk = (uint32_t)atoi(argv[3]);
    opt.quality = getenv("P36_PARITY_QUALITY") != NULL;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0) return 1;
    FILE *fp = fopen(argv[2], "r");
    if (!fp) return 1;
    char line[1 << 16];
    char err[256];
    while (fgets(line, sizeof(line), fp)) {
        p36_session *s = NULL;
        p36_tokens prompt = {0};
        char *p = line, *end;
        int n_gen = (int)strtol(p, &end, 10);
        for (p = end;; p = end) {
            long v = strtol(p, &end, 10);
            if (end == p) break;
            p36_tokens_push(&prompt, (int)v);
        }
        if (p36_session_create(&s, e, 2048) != 0 ||
            p36_session_sync(s, &prompt, err, sizeof(err)) != 0) {
            fprintf(stderr, "sync failed: %s\n", err);
            return 1;
        }
        for (int i = 0; i < n_gen; i++) {
            p36_token_score top[5];
            int n = p36_session_top_logprobs(s, top, 5);
            printf("%d", i);
            for (int k = 0; k < n; k++) printf(getenv("P36_PARITY_HEX") ? " %d:%a" : " %d:%.4f", top[k].id, top[k].logprob);
            printf("\n");
            if (p36_session_eval(s, top[0].id, err, sizeof(err)) != 0) {
                fprintf(stderr, "eval failed: %s\n", err);
                return 1;
            }
        }
        printf("END\n");
        fflush(stdout);
        p36_session_free(s);
        free(prompt.v);
    }
    fclose(fp);
    p36_engine_close(e);
    return 0;
}
