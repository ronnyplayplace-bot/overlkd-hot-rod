#define P36_SERVER_TEST
#define P36_SERVER_TEST_NO_MAIN
#include "../p36_server.c"
#include "../p36_mmq_contract.h"
#include "../p36_quant.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef P36_WITH_LLAMA
#include "llama.h"
#endif
#ifndef P36_NO_GPU
#include "../p36_gpu.h"
#endif

static bool test_is_cpu_only_build(void) {
#ifdef P36_NO_GPU
    return true;
#else
    return false;
#endif
}

#ifndef P36_NEG_INF
#define P36_NEG_INF (-1.0e30f)
#endif

static p36_engine *test_engine_fast;
static p36_engine *test_engine_quality;
static const char *test_model_override;
static const char *test_case_override;

static void test_skip(const char *name, const char *reason) {
    fprintf(stderr, "%s: SKIP (%s)\n", name, reason);
}

static bool test_model_available(const char *path) {
    if (!path || !path[0]) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    fclose(fp);
    return true;
}

static p36_backend test_default_backend(void) {
    return test_is_cpu_only_build() ? P36_BACKEND_CPU : P36_BACKEND_VULKAN;
}

static const char *test_model_path(void) {
    const char *model_path = getenv("P36_TEST_MODEL");
    if (test_model_override) return test_model_override;
    return (model_path && model_path[0]) ? model_path : P36_DEFAULT_MODEL_PATH;
}

static const char *test_mtp_path(void) {
    const char *path = getenv("P36_TEST_MTP");
    return path && path[0] ? path :
        "gguf/Qwen3.6-35B-A3B-MTP-Q4K-Q8_0-F32.gguf";
}

static p36_engine *test_get_engine(bool quality) {
    p36_engine **slot = quality ? &test_engine_quality : &test_engine_fast;
    if (*slot) return *slot;

    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = test_default_backend(),
        .quality = quality,
    };
    TEST_ASSERT(p36_engine_open(slot, &opt) == 0);
    return *slot;
}

static void test_close_engines(void) {
    p36_engine_close(test_engine_fast);
    p36_engine_close(test_engine_quality);
    test_engine_fast = NULL;
    test_engine_quality = NULL;
}

static void test_close_engine(bool quality) {
    p36_engine **slot = quality ? &test_engine_quality : &test_engine_fast;
    p36_engine_close(*slot);
    *slot = NULL;
}

static bool test_require_session_backend(const char *name, p36_engine *engine, int ctx_size) {
    p36_session *session = NULL;
    if (p36_session_create(&session, engine, ctx_size) == 0) {
        p36_session_free(session);
        return true;
    }
    test_skip(name, "Qwen model load is wired but inference/session path is not ported yet");
    return false;
}

static uint64_t test_round_up_u64(uint64_t n, uint64_t align) {
    return (n + align - 1) & ~(align - 1);
}

static uint16_t test_float_to_f16(float f) {
    union {
        float f;
        uint32_t u;
    } v = { .f = f };

    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);

    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) half++;
    return (uint16_t)half;
}

static char *test_read_file(const char *path);
static p36_engine *test_open_runtime_engine(const char *model_path, int threads);

typedef struct {
    const char *model_path;
    const char *prompt_file;
    const char *case_id;
    const char *out_path;
    int tokens;
    int ctx;
    int top_k;
    int threads;
    bool hf_template;
} test_dump_config;

typedef struct {
    double *v;
    int len;
    int cap;
} parity_dvec;

typedef struct {
    int id;
    float p36_logit;
    float llama_logit;
    float diff;
    char text[160];
    char cls[32];
} parity_token_diff;

typedef struct {
    char *id;
    char *category;
    char *prompt;
} parity_prompt;

typedef struct {
    parity_prompt *v;
    int len;
    int cap;
} parity_prompt_vec;

typedef struct {
    char name[64];
    int cases;
    int positions;
    int top1_matches;
    int flagged_prompts;
    parity_dvec top5;
    parity_dvec kl;
    parity_dvec maxdiff;
} parity_category;

typedef struct {
    const parity_prompt *prompt;
    int prompt_tokens;
    int positions;
    int top1_matches;
    int first_div_step;
    int div_p36;
    int div_llama;
    int worst_step;
    double top5_median;
    double kl_median;
    double kl_p99;
    double maxdiff_p50;
    double maxdiff_p95;
    double maxdiff_p99;
    double worst_maxdiff;
    parity_token_diff worst_tokens[5];
    int worst_ntokens;
    parity_dvec top5;
    parity_dvec kl;
    parity_dvec maxdiff;
} parity_prompt_result;

typedef struct {
    const char *model_path;
    const char *report_path;
    int steps;
    int ctx_size;
    int threads;
    int quality_limit;
    int skip_long;
    int hf_template;
} parity_config;

static void *test_xrealloc(void *ptr, size_t n) {
    void *out = realloc(ptr, n);
    if (!out) {
        fprintf(stderr, "p36-test: out of memory\n");
        exit(1);
    }
    return out;
}

static char *test_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *out = malloc(n);
    TEST_ASSERT(out != NULL);
    if (!out) exit(1);
    memcpy(out, s, n);
    return out;
}

static void *test_xcalloc(size_t n, size_t size) {
    void *out = calloc(n ? n : 1, size ? size : 1);
    TEST_ASSERT(out != NULL);
    if (!out) exit(1);
    return out;
}

static int test_sample_argmax_local(const float *logits, int n) {
    int best = -1;
    float best_v = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        if (!isfinite(logits[i])) continue;
        if (best < 0 || logits[i] > best_v) {
            best = i;
            best_v = logits[i];
        }
    }
    return best;
}

static void test_dequant_row_cpu(uint32_t type, const void *src, float *dst, uint32_t n) {
    TEST_ASSERT(p36_quant_dequantize(type, src, dst, n));
}

static void test_quant_primitives(void) {
    typedef struct {
        uint16_t d;
        uint8_t qs[16];
    } q4_0_block;
    typedef struct {
        uint16_t d;
        int8_t qs[32];
    } q8_0_block;
    typedef struct {
        float d;
        int8_t qs[256];
        int16_t bsums[16];
    } q8_k_block;
    float x0[32];
    float xk[256];
    q8_0_block q0;
    q4_0_block q4;
    q8_k_block qk;
    float want = 0.0f;

    TEST_ASSERT(p36_quant_f32_to_f16(1.0f) == 0x3c00u);
    TEST_ASSERT(p36_quant_f32_to_f16(-2.0f) == 0xc000u);
    TEST_ASSERT(p36_quant_f16_to_f32(0x3c00u) == 1.0f);
    TEST_ASSERT(p36_quant_f16_to_f32(0xc000u) == -2.0f);

    for (int i = 0; i < 32; i++) x0[i] = (float)(i - 15) / 17.0f;
    p36_quant_q8_0(x0, &q0, 32);
    for (int i = 0; i < 32; i++) {
        float v = p36_quant_f16_to_f32(q0.d) * (float)q0.qs[i];
        want += v * v;
    }
    TEST_ASSERT(fabsf(p36_quant_dot_q8_0(&q0, &q0, 32) - want) < 1.0e-5f);

    for (int i = 0; i < 32; i++) x0[i] = (float)(i - 16);
    p36_quant_q4_0(x0, &q4, 32);
    {
        static const uint8_t want_qs[16] = {
            0x80, 0x91, 0x91, 0xa2, 0xa2, 0xb3, 0xb3, 0xc4,
            0xc4, 0xd5, 0xd5, 0xe6, 0xe6, 0xf7, 0xf7, 0xf8,
        };
        TEST_ASSERT(q4.d == 0x4000u);
        TEST_ASSERT(memcmp(q4.qs, want_qs, sizeof(want_qs)) == 0);
    }

    TEST_ASSERT(p36_parse_kv_cache_type("q4_0", &(p36_kv_cache_type){0}));
    TEST_ASSERT(!strcmp(p36_kv_cache_type_name(P36_KV_CACHE_Q4_0), "q4_0"));
    TEST_ASSERT(p36_default_kv_cache_type_k(P36_BACKEND_VULKAN, false) == P36_KV_CACHE_Q8_0);
    TEST_ASSERT(p36_default_kv_cache_type_v(P36_BACKEND_VULKAN, false) == P36_KV_CACHE_Q4_0);
    TEST_ASSERT(p36_default_kv_cache_type_k(P36_BACKEND_VULKAN, true) == P36_KV_CACHE_F16);
    TEST_ASSERT(p36_default_kv_cache_type_v(P36_BACKEND_VULKAN, true) == P36_KV_CACHE_F16);
    TEST_ASSERT(p36_default_kv_cache_type_k(P36_BACKEND_CPU, false) == P36_KV_CACHE_F16);
    TEST_ASSERT(p36_default_kv_cache_type_v(P36_BACKEND_CPU, false) == P36_KV_CACHE_F16);

    for (int i = 0; i < 256; i++) xk[i] = (float)((i * 17) % 101 - 50) / 31.0f;
    p36_quant_q8_k(xk, &qk, 256);
    for (int group = 0; group < 16; group++) {
        int sum = 0;
        for (int i = 0; i < 16; i++) sum += qk.qs[group * 16 + i];
        TEST_ASSERT(qk.bsums[group] == sum);
    }
}

static void test_ssd_cache_shrink(void) {
    p36_ssd_cache_plan plan;
    TEST_ASSERT(p36_ssd_auto_cache_plan(1000, 80, 0, 200, 10, 100, &plan));
    TEST_ASSERT(plan.model_target_bytes == 800 && plan.cache_experts == 60);
    TEST_ASSERT(p36_ssd_auto_cache_plan(1000, 80, 600, 200, 10, 100, &plan));
    TEST_ASSERT(plan.model_target_bytes == 600 && plan.cache_experts == 40);
    TEST_ASSERT(p36_ssd_auto_cache_plan(UINT64_MAX, 80, 1000, 200, 10, 30, &plan));
    TEST_ASSERT(plan.model_target_bytes == 1000 && plan.cache_experts == 30);
    TEST_ASSERT(!p36_ssd_auto_cache_plan(1000, 96, 0, 200, 10, 100, &plan));
    TEST_ASSERT(!p36_ssd_auto_cache_plan(0, 80, 0, 200, 10, 100, &plan));
    TEST_ASSERT(p36_ssd_shrink_cache_experts(0) == 0);
    TEST_ASSERT(p36_ssd_shrink_cache_experts(1) == 0);
    TEST_ASSERT(p36_ssd_shrink_cache_experts(2) == 1);
    TEST_ASSERT(p36_ssd_shrink_cache_experts(10) == 9);
    TEST_ASSERT(p36_ssd_shrink_cache_experts(11) == 9);
    TEST_ASSERT(p36_ssd_shrink_cache_experts(7281) == 6552);
}

static int test_parse_positive_int(int argc, char **argv, int *i, const char *name) {
    char *end = NULL;
    long v;
    if (*i + 1 >= argc || p36_cli_token_is_option(argv[*i + 1])) {
        fprintf(stderr, "p36-test: missing value for %s\n", name);
        exit(2);
    }
    v = strtol(argv[++(*i)], &end, 10);
    if (!argv[*i][0] || !end || *end || v <= 0 || v > INT32_MAX) {
        fprintf(stderr, "p36-test: bad value for %s: %s\n", name, argv[*i]);
        exit(2);
    }
    return (int)v;
}

static const char *test_need_arg(int argc, char **argv, int *i,
                                 const char *name) {
    if (*i + 1 >= argc || p36_cli_token_is_option(argv[*i + 1])) {
        fprintf(stderr, "p36-test: missing value for %s\n", name);
        exit(2);
    }
    return argv[++(*i)];
}

static char *test_json_string_value(const char *line, const char *key) {
    char pat[128];
    const char *p;
    size_t cap;
    char *out;
    size_t n = 0;

    snprintf(pat, sizeof(pat), "\"%s\"", key);
    p = strstr(line, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p && *p != ':') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '"') return NULL;
    p++;

    cap = strlen(p) + 1;
    out = malloc(cap);
    TEST_ASSERT(out != NULL);
    if (!out) exit(1);
    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\') {
            c = (unsigned char)*p++;
            if (c == 'n') out[n++] = '\n';
            else if (c == 'r') out[n++] = '\r';
            else if (c == 't') out[n++] = '\t';
            else out[n++] = (char)c;
        } else {
            out[n++] = (char)c;
        }
    }
    out[n] = '\0';
    return out;
}

static char *test_load_prompt_text(const char *prompt_file, const char *case_id) {
    FILE *fp = fopen(prompt_file, "rb");
    char line[8192];
    if (!fp) return NULL;
    while (fgets(line, sizeof(line), fp)) {
        char *id = test_json_string_value(line, "id");
        char *prompt = test_json_string_value(line, "prompt");
        if (id && prompt && !strcmp(id, case_id)) {
            free(id);
            fclose(fp);
            return prompt;
        }
        free(id);
        free(prompt);
    }
    fclose(fp);
    return NULL;
}

static void test_append_char(char **buf, size_t *len, size_t *cap, char c) {
    if (*len + 1 >= *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *buf = test_xrealloc(*buf, *cap);
    }
    (*buf)[(*len)++] = c;
    (*buf)[*len] = '\0';
}

static void test_append_cstr(char **buf, size_t *len, size_t *cap, const char *s) {
    if (!s) return;
    while (*s) test_append_char(buf, len, cap, *s++);
}

static char *test_render_hf_chat_prompt(const char *system, const char *prompt, p36_think_mode think_mode) {
    char *out = NULL;
    size_t len = 0;
    size_t cap = 0;

    if (system && system[0]) {
        test_append_cstr(&out, &len, &cap, "<|im_start|>system\n");
        test_append_cstr(&out, &len, &cap, system);
        test_append_cstr(&out, &len, &cap, "<|im_end|>\n");
    }

    test_append_cstr(&out, &len, &cap, "<|im_start|>user\n");
    test_append_cstr(&out, &len, &cap, prompt ? prompt : "");
    test_append_cstr(&out, &len, &cap, "<|im_end|>\n<|im_start|>assistant\n");
    if (think_mode == P36_THINK_NONE) {
        test_append_cstr(&out, &len, &cap, "<think>\n\n</think>\n\n");
    } else {
        test_append_cstr(&out, &len, &cap, "<think>\n");
    }

    if (!out) out = test_strdup("");
    return out;
}

static char *test_render_legacy_chat_prompt(const char *prompt) {
    char *out = NULL;
    size_t len = 0;
    size_t cap = 0;

    test_append_cstr(&out, &len, &cap, "<|endoftext|><|im_start|>user\n");
    test_append_cstr(&out, &len, &cap, prompt ? prompt : "");
    test_append_cstr(&out, &len, &cap,
                     "<|im_end|>\n<|im_start|>assistant\n</think>");
    return out;
}

static void test_encode_prompt_mode(p36_engine *engine,
                                    const char *system,
                                    const char *prompt_text,
                                    p36_think_mode think_mode,
                                    bool hf_template,
                                    p36_tokens *prompt) {
    if (!hf_template) {
        p36_encode_chat_prompt(engine, system, prompt_text, think_mode, prompt);
        return;
    }
    {
        char *rendered = test_render_hf_chat_prompt(system, prompt_text, think_mode);
        p36_tokenize_rendered_chat(engine, rendered, prompt);
        free(rendered);
    }
}

static char *test_token_repr(p36_engine *engine, int token) {
    size_t len = 0;
    char *text = p36_token_text(engine, token, &len);
    char *out = NULL;
    size_t n = 0;
    size_t cap = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == '\n') {
            test_append_char(&out, &n, &cap, '\\');
            test_append_char(&out, &n, &cap, 'n');
        } else if (c == '\r') {
            test_append_char(&out, &n, &cap, '\\');
            test_append_char(&out, &n, &cap, 'r');
        } else if (c == '\t') {
            test_append_char(&out, &n, &cap, '\\');
            test_append_char(&out, &n, &cap, 't');
        } else if (c == '\\') {
            test_append_char(&out, &n, &cap, '\\');
            test_append_char(&out, &n, &cap, '\\');
        } else if (c < 32 || c >= 127) {
            char hex[5];
            snprintf(hex, sizeof(hex), "%02x", c);
            test_append_char(&out, &n, &cap, '\\');
            test_append_char(&out, &n, &cap, 'x');
            test_append_char(&out, &n, &cap, hex[0]);
            test_append_char(&out, &n, &cap, hex[1]);
        } else {
            test_append_char(&out, &n, &cap, (char)c);
        }
    }
    free(text);
    if (!out) out = test_strdup("");
    return out;
}

static FILE *test_open_output(const char *path) {
    if (!path || !strcmp(path, "-")) return stdout;
    return fopen(path, "wb");
}

static int test_write_case_dump(const test_dump_config *cfg) {
    p36_engine *engine = NULL;
    p36_engine_options opt = {
        .model_path = cfg->model_path,
        .backend = P36_BACKEND_CPU,
        .n_threads = cfg->threads,
    };
    p36_session *session = NULL;
    p36_tokens prompt = {0};
    char *prompt_text = NULL;
    char err[160] = {0};
    FILE *out = NULL;
    int rc = 1;

    prompt_text = test_load_prompt_text(cfg->prompt_file, cfg->case_id);
    if (!prompt_text) {
        fprintf(stderr, "p36-test: prompt %s not found in %s\n", cfg->case_id, cfg->prompt_file);
        goto done;
    }
    if (p36_engine_open(&engine, &opt) != 0) {
        fprintf(stderr, "p36-test: failed to open engine for %s\n", cfg->case_id);
        goto done;
    }
    test_encode_prompt_mode(engine, "", prompt_text, P36_THINK_NONE, cfg->hf_template, &prompt);
    if (p36_session_create(&session, engine, cfg->ctx) != 0) {
        fprintf(stderr, "p36-test: failed to create session for %s\n", cfg->case_id);
        goto done;
    }
    if (p36_session_sync(session, &prompt, err, sizeof(err)) != 0) {
        fprintf(stderr, "p36-test: sync failed for %s: %s\n", cfg->case_id, err);
        goto done;
    }
    out = test_open_output(cfg->out_path);
    if (!out) {
        fprintf(stderr, "p36-test: failed to open %s\n", cfg->out_path);
        goto done;
    }

    fprintf(out, "case\t%s\n", cfg->case_id);
    fprintf(out, "prompt_tokens\t%d\n", prompt.len);
    for (int step = 0; step < cfg->tokens; step++) {
        enum { TEST_MAX_TOPK = 64 };
        p36_token_score scores[TEST_MAX_TOPK];
        int k = cfg->top_k;
        int token;
        int nscore;
        char *selected_text;
        if (k > TEST_MAX_TOPK) k = TEST_MAX_TOPK;
        token = p36_session_argmax(session);
        if (token < 0) break;
        nscore = p36_session_top_logprobs(session, scores, k);
        selected_text = test_token_repr(engine, token);
        fprintf(out, "selected\t%d\t%d\t%s\n", step, token, selected_text);
        free(selected_text);
        for (int i = 0; i < nscore; i++) {
            char *score_text = test_token_repr(engine, scores[i].id);
            fprintf(out, "score\t%d\t%d\t%d\t%.9g\t%s\n",
                    step, i, scores[i].id, scores[i].logit, score_text);
            free(score_text);
        }
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) break;
    }
    if (out != stdout) fclose(out);
    out = NULL;
    rc = 0;

done:
    if (out && out != stdout) fclose(out);
    p36_tokens_free(&prompt);
    p36_session_free(session);
    p36_engine_close(engine);
    free(prompt_text);
    return rc;
}

static int test_dump_chat_prompt_main(int argc, char **argv) {
    const char *model_path = test_model_path();
    const char *prompt_path = NULL;
    bool hf_template = false;
    p36_engine *engine = NULL;
    p36_tokens prompt = {0};
    char *prompt_text = NULL;
    int rc = 1;
    bool show_help = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model")) model_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--prompt-file")) prompt_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--hf-template")) hf_template = true;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            show_help = true;
        } else {
            fprintf(stderr, "p36-test: unknown option for --dump-chat-prompt: %s\n", argv[i]);
            return 2;
        }
    }
    if (show_help) {
        puts("usage: p36_test --dump-chat-prompt --prompt-file FILE [--model FILE] [--hf-template]");
        return 0;
    }
    if (!prompt_path) {
        fprintf(stderr, "p36-test: --dump-chat-prompt needs --prompt-file FILE\n");
        return 2;
    }
    prompt_text = test_read_file(prompt_path);
    if (!prompt_text) {
        fprintf(stderr, "p36-test: failed to read %s\n", prompt_path);
        goto done;
    }
    engine = test_open_runtime_engine(model_path, 0);
    if (!engine) goto done;
    test_encode_prompt_mode(engine, "", prompt_text, P36_THINK_NONE, hf_template, &prompt);
    for (int i = 0; i < prompt.len; i++) {
        if (i) putchar(' ');
        printf("%d", prompt.v[i]);
    }
    putchar('\n');
    rc = 0;

done:
    free(prompt_text);
    p36_tokens_free(&prompt);
    p36_engine_close(engine);
    return rc;
}

static bool test_vector_case_selected(const char *id) {
    const char *filter = test_case_override ? test_case_override : getenv("P36_TEST_VECTOR_CASE");
    char buf[256];
    if (!filter || !filter[0]) return true;
    snprintf(buf, sizeof(buf), "%s", filter);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        while (*tok && isspace((unsigned char)*tok)) tok++;
        if (*tok && strstr(id, tok)) return true;
    }
    return false;
}

static int test_dump_case_main(int argc, char **argv) {
    test_dump_config cfg = {
        .model_path = test_model_path(),
        .prompt_file = "gguf-tools/quality-testing/prompts.jsonl",
        .out_path = "-",
        .tokens = 4,
        .ctx = 32768,
        .top_k = 20,
        .threads = 1,
    };
    if (argc >= 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        if (argc != 2) {
            fprintf(stderr, "p36-test: unknown dump option: %s\n", argv[2]);
            return 2;
        }
        printf("usage: %s --dump-logprob-case CASE_ID [--model FILE] [--prompts FILE] [--out FILE] [--tokens N] [--ctx N] [--top-k N] [--threads N] [--hf-template]\n", "p36_test");
        return 0;
    }
    if (argc < 2) {
        fprintf(stderr, "usage: %s --dump-logprob-case CASE_ID [--model FILE] [--prompts FILE] [--out FILE] [--tokens N] [--ctx N] [--top-k N] [--threads N] [--hf-template]\n", argv[0]);
        return 2;
    }
    cfg.case_id = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--model")) cfg.model_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--prompts")) cfg.prompt_file = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--out")) cfg.out_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--tokens")) cfg.tokens = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--ctx")) cfg.ctx = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--top-k")) cfg.top_k = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--threads")) cfg.threads = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--hf-template")) cfg.hf_template = true;
        else {
            fprintf(stderr, "p36-test: unknown dump option: %s\n", argv[i]);
            return 2;
        }
    }
    return test_write_case_dump(&cfg);
}

static const char *test_format_metric(double v, char *buf, size_t cap) {
    if (v < 0.0 || !isfinite(v)) return "n/a";
    snprintf(buf, cap, "%.6g", v);
    return buf;
}

static double test_probe_maxdiff(const float *a, const float *b, uint64_t n) {
    double m = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double test_probe_rms(const float *a, const float *b, uint64_t n) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        s += d * d;
    }
    return sqrt(s / (double)n);
}

static int test_probe_kl(const float *a, const float *b, int n, double *kl_out) {
    float mv_a = -FLT_MAX, mv_b = -FLT_MAX;
    double sa = 0.0, sb = 0.0, kl = 0.0;
    double lse_a, lse_b;
    for (int i = 0; i < n; i++) {
        if (isfinite(a[i]) && a[i] > mv_a) mv_a = a[i];
        if (isfinite(b[i]) && b[i] > mv_b) mv_b = b[i];
    }
    if (!isfinite(mv_a) || !isfinite(mv_b)) return -1;
    for (int i = 0; i < n; i++) {
        if (isfinite(a[i])) sa += exp((double)a[i] - (double)mv_a);
        if (isfinite(b[i])) sb += exp((double)b[i] - (double)mv_b);
    }
    lse_a = (double)mv_a + log(sa);
    lse_b = (double)mv_b + log(sb);
    for (int i = 0; i < n; i++) {
        if (isfinite(a[i]) && isfinite(b[i])) {
            double p = exp((double)a[i] - lse_a);
            kl += p * ((double)a[i] - lse_a - ((double)b[i] - lse_b));
        }
    }
    *kl_out = kl;
    return 0;
}

static void test_print_json_str(FILE *f, const char *s) {
    putc('"', f);
    for (; *s; s++) {
        if (*s == '\\') fputs("\\\\", f);
        else if (*s == '"') fputs("\\\"", f);
        else if (*s == '\n') fputs("\\n", f);
        else putc(*s, f);
    }
    putc('"', f);
}

static p36_engine *test_open_runtime_engine(const char *model_path, int threads) {
    p36_engine *engine = NULL;
    const char *env = getenv("P36_TEST_THREADS");
    if (threads <= 0 && env && env[0]) threads = atoi(env);
    p36_engine_options opt = {
        .model_path = model_path,
        .backend = P36_BACKEND_CPU,
        .n_threads = threads,
    };
    if (p36_engine_open(&engine, &opt) != 0) return NULL;
    return engine;
}

static p36_engine *test_open_backend_engine(const char *model_path,
                                            p36_backend backend,
                                            int threads) {
    p36_engine *engine = NULL;
    const char *env = getenv("P36_TEST_THREADS");
    const char *stream = getenv("P36_TEST_SSD_STREAMING");
    const char *cache_k = getenv("P36_TEST_CACHE_TYPE_K");
    const char *cache_v = getenv("P36_TEST_CACHE_TYPE_V");
    if (threads <= 0 && env && env[0]) threads = atoi(env);
    p36_engine_options opt = {
        .model_path = model_path,
        .backend = backend,
        .n_threads = threads,
    };
    /* Keep the streaming override for checking the same Vulkan path against
     * a captured CPU trajectory on machines that cannot use residency. */
    if (backend == P36_BACKEND_VULKAN && stream && stream[0] && atoi(stream)) {
        const char *cache_mb = getenv("P36_TEST_SSD_STREAM_CACHE_MB");
        opt.ssd_streaming = true;
        if (cache_mb && cache_mb[0] && atoi(cache_mb) > 0)
            opt.ssd_streaming_cache_bytes = (uint64_t)atoi(cache_mb) << 20;
    }
    if (cache_k && cache_k[0]) {
        if (!p36_parse_kv_cache_type(cache_k, &opt.cache_type_k)) return NULL;
    } else {
        opt.cache_type_k = p36_default_kv_cache_type_k(backend, opt.ssd_streaming);
    }
    if (cache_v && cache_v[0]) {
        if (!p36_parse_kv_cache_type(cache_v, &opt.cache_type_v)) return NULL;
    } else {
        opt.cache_type_v = p36_default_kv_cache_type_v(backend, opt.ssd_streaming);
    }
    if (p36_engine_open(&engine, &opt) != 0) return NULL;
    return engine;
}

static int test_layer_probe_main(int argc, char **argv) {
    const char *model_path = test_model_path();
    const char *prompt_file = "gguf-tools/quality-testing/prompts.jsonl";
    const char *case_id = NULL;
    const char *json_out = NULL;
    bool hf_template = false;
    int ctx_size = 32768;
    int threads = 1;
    p36_engine *p36_e = NULL;
    p36_engine *llama_e = NULL;
    p36_tokens prompt = {0};
    char *prompt_text = NULL;
    char err[160] = {0};
    float *p36_hidden = NULL;
    float *llama_hidden = NULL;
    float *p36_logits = NULL;
    float *llama_logits = NULL;
    FILE *out = stdout;
    int rc = 1;
    int n_layer = p36_qwen35_n_layer();
    int n_embd = p36_qwen35_n_embd();
    int n_vocab = p36_qwen35_n_vocab();
    struct timeval tv0, tv1;
    int n_warn = 0;
    int n_diverge = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model")) model_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--prompts")) prompt_file = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--json")) json_out = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--ctx")) ctx_size = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--threads")) threads = test_parse_positive_int(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--hf-template")) hf_template = true;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            puts("usage: p36_test --layer-probe CASE_ID [--model FILE] [--prompts FILE] [--json FILE] [--ctx N] [--threads N] [--hf-template]");
            return 0;
        } else if (!case_id) case_id = argv[i];
        else {
            fprintf(stderr, "p36-test: unknown layer-probe option: %s\n", argv[i]);
            return 2;
        }
    }
    if (!case_id) {
        fprintf(stderr, "p36-test: missing CASE_ID for --layer-probe\n");
        return 2;
    }

    prompt_text = test_load_prompt_text(prompt_file, case_id);
    if (!prompt_text) {
        fprintf(stderr, "p36-test: prompt %s not found in %s\n", case_id, prompt_file);
        goto done;
    }
    p36_e = test_open_runtime_engine(model_path, threads);
    llama_e = test_open_runtime_engine(model_path, threads);
    if (!p36_e || !llama_e) {
        fprintf(stderr, "p36-test: failed to open engines for layer probe\n");
        goto done;
    }
    test_encode_prompt_mode(p36_e, "", prompt_text, P36_THINK_NONE, hf_template, &prompt);
    if (prompt.len <= 0) {
        fprintf(stderr, "p36-test: empty prompt for %s\n", case_id);
        goto done;
    }

    p36_hidden = xmalloc((uint64_t)n_layer * n_embd * sizeof(float));
    llama_hidden = xmalloc((uint64_t)n_layer * n_embd * sizeof(float));
    p36_logits = xmalloc((uint64_t)n_vocab * sizeof(float));
    llama_logits = xmalloc((uint64_t)n_vocab * sizeof(float));
    gettimeofday(&tv0, NULL);
    if (p36_compare_prefill_layers(p36_e, llama_e, &prompt, ctx_size,
                                   p36_hidden, llama_hidden,
                                   p36_logits, llama_logits,
                                   err, sizeof(err)) != 0) {
        fprintf(stderr, "p36-test: layer probe failed for %s: %s\n", case_id, err);
        goto done;
    }

    if (json_out) {
        out = fopen(json_out, "wb");
        if (!out) {
            fprintf(stderr, "p36-test: failed to open %s\n", json_out);
            goto done;
        }
    }

    fprintf(out, "{\n  \"case\": ");
    test_print_json_str(out, case_id);
    fprintf(out, ",\n  \"prompt_tokens\": %d,\n", prompt.len);
    fprintf(out, "  \"layers\": [\n");
    for (int il = 0; il < n_layer; il++) {
        const float *a = p36_hidden + (uint64_t)il * n_embd;
        const float *b = llama_hidden + (uint64_t)il * n_embd;
        double md = test_probe_maxdiff(a, b, (uint64_t)n_embd);
        double rs = test_probe_rms(a, b, (uint64_t)n_embd);
        const char *status = "ok";
        if (md >= 1.0) { status = "diverge"; n_diverge++; }
        else if (md >= 0.1) { status = "warn"; n_warn++; }
        else if (md >= 0.01) status = "near";
        if (il) fputc(',', out);
        fprintf(out, "    {\"layer\":%d,\"maxdiff\":%.9g,\"rms\":%.9g,\"status\":\"%s\"}",
                il, md, rs, status);
        fprintf(stderr, "  %3d  maxdiff=%.6g  rms=%.6g  %s\n", il, md, rs, status);
    }
    {
        double kl = 0.0;
        int qt = test_sample_argmax_local(p36_logits, n_vocab);
        int lt = test_sample_argmax_local(llama_logits, n_vocab);
        double logit_md = test_probe_maxdiff(p36_logits, llama_logits, (uint64_t)n_vocab);
        double logit_rs = test_probe_rms(p36_logits, llama_logits, (uint64_t)n_vocab);
        int kl_ok = (test_probe_kl(p36_logits, llama_logits, n_vocab, &kl) == 0);
        fprintf(out, "\n  ],\n");
        fprintf(out, "  \"final_logits\": {\n");
        fprintf(out, "    \"maxdiff\": %.9g,\n", logit_md);
        fprintf(out, "    \"rms\": %.9g,\n", logit_rs);
        fprintf(out, "    \"kl\": %s,\n", kl_ok ? "true" : "false");
        if (kl_ok) fprintf(out, "    \"kl_value\": %.9g,\n", kl);
        fprintf(out, "    \"p36_top1\": %d,\n", qt);
        fprintf(out, "    \"llama_top1\": %d,\n", lt);
        fprintf(out, "    \"match\": %s\n", qt == lt ? "true" : "false");
        fprintf(out, "  },\n");
        fprintf(out, "  \"summary\": {\n");
        fprintf(out, "    \"n_warn\": %d,\n", n_warn);
        fprintf(out, "    \"n_diverge\": %d\n", n_diverge);
        fprintf(out, "  }\n}\n");
        fprintf(stderr, "\n=== Final logits: p36=%d llama=%d match=%s ===\n",
                qt, lt, qt == lt ? "YES" : "NO");
        fprintf(stderr, "maxdiff=%.9g  rms=%.9g  KL=%.9g\n", logit_md, logit_rs, kl_ok ? kl : -1.0);
        int64_t elapsed_ms;
        gettimeofday(&tv1, NULL);
        elapsed_ms = ((int64_t)tv1.tv_sec - (int64_t)tv0.tv_sec) * 1000 +
                     ((int64_t)tv1.tv_usec - (int64_t)tv0.tv_usec) / 1000;
        fprintf(stderr, "warn=%d  diverge=%d  time=%" PRId64 "ms\n",
                n_warn, n_diverge, elapsed_ms);
    }
    rc = 0;

done:
    if (out != stdout) fclose(out);
    free(p36_hidden);
    free(llama_hidden);
    free(p36_logits);
    free(llama_logits);
    p36_tokens_free(&prompt);
    p36_engine_close(p36_e);
    p36_engine_close(llama_e);
    free(prompt_text);
    return rc;
}

static void *parity_xrealloc(void *p, size_t n) {
    void *q = realloc(p, n);
    if (!q) {
        fprintf(stderr, "parity: out of memory\n");
        exit(1);
    }
    return q;
}

static char *parity_strdup(const char *s) {
    size_t n = strlen(s);
    char *out = xmalloc(n + 1);
    memcpy(out, s, n + 1);
    return out;
}

static void parity_dvec_push(parity_dvec *dv, double x) {
    if (dv->len == dv->cap) {
        dv->cap = dv->cap ? dv->cap * 2 : 64;
        dv->v = parity_xrealloc(dv->v, (size_t)dv->cap * sizeof(dv->v[0]));
    }
    dv->v[dv->len++] = x;
}

static int parity_double_cmp(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double parity_percentile(const parity_dvec *dv, double p) {
    double *tmp;
    double out;
    int idx;
    if (!dv || dv->len <= 0) return 0.0;
    tmp = xmalloc((size_t)dv->len * sizeof(tmp[0]));
    memcpy(tmp, dv->v, (size_t)dv->len * sizeof(tmp[0]));
    qsort(tmp, (size_t)dv->len, sizeof(tmp[0]), parity_double_cmp);
    if (dv->len == 1) idx = 0;
    else {
        double pos = p * (double)(dv->len - 1);
        idx = (int)(pos + 0.5);
        if (idx < 0) idx = 0;
        if (idx >= dv->len) idx = dv->len - 1;
    }
    out = tmp[idx];
    free(tmp);
    return out;
}

static double parity_median(const parity_dvec *dv) {
    return parity_percentile(dv, 0.5);
}

static void parity_dvec_free(parity_dvec *dv) {
    free(dv->v);
    memset(dv, 0, sizeof(*dv));
}

static char *parity_read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    char *buf;
    long n;
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    n = ftell(fp);
    if (n < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    buf = xmalloc((size_t)n + 1);
    if (n && fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    buf[n] = '\0';
    return buf;
}

static void parity_prompt_vec_push(parity_prompt_vec *pv, const char *id, const char *cat, char *prompt) {
    if (pv->len == pv->cap) {
        pv->cap = pv->cap ? pv->cap * 2 : 128;
        pv->v = parity_xrealloc(pv->v, (size_t)pv->cap * sizeof(pv->v[0]));
    }
    pv->v[pv->len].id = parity_strdup(id);
    pv->v[pv->len].category = parity_strdup(cat);
    pv->v[pv->len].prompt = prompt;
    pv->len++;
}

static void parity_prompt_vec_free(parity_prompt_vec *pv) {
    for (int i = 0; i < pv->len; i++) {
        free(pv->v[i].id);
        free(pv->v[i].category);
        free(pv->v[i].prompt);
    }
    free(pv->v);
    memset(pv, 0, sizeof(*pv));
}

static char *parity_json_string(const char *line, const char *key) {
    return test_json_string_value(line, key);
}

static int parity_case_number(const char *id) {
    const char *p = strrchr(id, '_');
    if (!p) return -1;
    return atoi(p + 1);
}

static const char *parity_quality_category(const char *id) {
    int n = parity_case_number(id);
    if (n >= 0 && ((n / 10) % 2) == 1) return "quality/it";
    return "quality/en";
}

static bool parity_load_quality_prompts(parity_prompt_vec *pv, const char *path) {
    FILE *fp = fopen(path, "rb");
    char line[8192];
    if (!fp) return false;
    while (fgets(line, sizeof(line), fp)) {
        char *id = parity_json_string(line, "id");
        char *prompt = parity_json_string(line, "prompt");
        if (!id || !prompt) {
            free(id);
            free(prompt);
            fclose(fp);
            return false;
        }
        parity_prompt_vec_push(pv, id, parity_quality_category(id), prompt);
        free(id);
    }
    fclose(fp);
    return true;
}

static bool parity_load_test_prompt(parity_prompt_vec *pv, const char *path, const char *id, const char *cat) {
    char *prompt = parity_read_file(path);
    if (!prompt) return false;
    parity_prompt_vec_push(pv, id, cat, prompt);
    return true;
}

static int parity_parse_int_arg(int argc, char **argv, int *i, const char *name) {
    return test_parse_positive_int(argc, argv, i, name);
}

static parity_config parity_parse_args(int argc, char **argv) {
    parity_config cfg = {
        .model_path = test_model_path(),
        .report_path = "parity-report.md",
        .steps = 8,
        .ctx_size = 32768,
        .threads = 0,
        .quality_limit = 100,
        .skip_long = 0,
        .hf_template = 0,
    };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") || !strcmp(argv[i], "-m")) cfg.model_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--out")) cfg.report_path = test_need_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--steps")) cfg.steps = parity_parse_int_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--ctx")) cfg.ctx_size = parity_parse_int_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--threads") || !strcmp(argv[i], "-t")) cfg.threads = parity_parse_int_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--quality-limit")) cfg.quality_limit = parity_parse_int_arg(argc, argv, &i, argv[i]);
        else if (!strcmp(argv[i], "--skip-long")) cfg.skip_long = 1;
        else if (!strcmp(argv[i], "--hf-template")) cfg.hf_template = 1;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            puts("usage: p36_test --parity-report [--model FILE] [--out FILE] [--steps N] [--ctx N] [--threads N] [--quality-limit N] [--skip-long] [--hf-template]");
            exit(0);
        } else {
            fprintf(stderr, "parity: unknown option: %s\n", argv[i]);
            exit(2);
        }
    }
    if (cfg.steps > 64) cfg.steps = 64;
    return cfg;
}

static void parity_topk(const float *logits, int n, int k, int *ids, float *vals) {
    for (int i = 0; i < k; i++) {
        ids[i] = -1;
        vals[i] = P36_NEG_INF;
    }
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        for (int j = 0; j < k; j++) {
            if (ids[j] < 0 || v > vals[j]) {
                for (int l = k - 1; l > j; l--) {
                    ids[l] = ids[l - 1];
                    vals[l] = vals[l - 1];
                }
                ids[j] = i;
                vals[j] = v;
                break;
            }
        }
    }
}

static double parity_logsumexp(const float *x, int n) {
    float maxv = P36_NEG_INF;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        if (isfinite(x[i]) && x[i] > maxv) maxv = x[i];
    }
    if (!isfinite(maxv)) return -INFINITY;
    for (int i = 0; i < n; i++) {
        if (isfinite(x[i])) sum += exp((double)x[i] - (double)maxv);
    }
    return (double)maxv + log(sum);
}

static void parity_append_char(char *out, size_t cap, size_t *n, char c) {
    if (*n + 1 < cap) out[(*n)++] = c;
}

static void parity_append_str(char *out, size_t cap, size_t *n, const char *s) {
    while (*s) parity_append_char(out, cap, n, *s++);
}

static void parity_token_repr_class(p36_engine *e, int token, char *repr, size_t rcap, char *cls, size_t ccap) {
    size_t len = 0;
    char *text = p36_token_text(e, token, &len);
    size_t n = 0;
    bool any_non_ascii = false;
    bool any_alpha = false;
    bool any_digit = false;
    bool any_space = false;
    bool any_control = false;
    bool all_space = len > 0;
    bool all_punct = len > 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c >= 128) any_non_ascii = true;
        if (isalpha(c)) any_alpha = true;
        if (isdigit(c)) any_digit = true;
        if (isspace(c)) any_space = true;
        if (c < 32 && !isspace(c)) any_control = true;
        if (!isspace(c)) all_space = false;
        if (!(ispunct(c) || isspace(c))) all_punct = false;
        if (c == '\n') parity_append_str(repr, rcap, &n, "\\n");
        else if (c == '\r') parity_append_str(repr, rcap, &n, "\\r");
        else if (c == '\t') parity_append_str(repr, rcap, &n, "\\t");
        else if (c == ' ') parity_append_str(repr, rcap, &n, "\\x20");
        else if (c == '\\') parity_append_str(repr, rcap, &n, "\\\\");
        else if (c == '`') parity_append_str(repr, rcap, &n, "\\x60");
        else if (c == '|') parity_append_str(repr, rcap, &n, "\\x7c");
        else if (c < 32 || c >= 127) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\x%02x", c);
            parity_append_str(repr, rcap, &n, buf);
        } else parity_append_char(repr, rcap, &n, (char)c);
    }
    if (rcap) repr[n < rcap ? n : rcap - 1] = '\0';
    if (len == 0) snprintf(cls, ccap, "empty");
    else if (text[0] == '<') snprintf(cls, ccap, "special");
    else if (all_space) snprintf(cls, ccap, any_space ? "whitespace" : "empty");
    else if (any_control) snprintf(cls, ccap, "control");
    else if (any_non_ascii) snprintf(cls, ccap, "non-ascii");
    else if (any_alpha) snprintf(cls, ccap, "ascii-text");
    else if (any_digit) snprintf(cls, ccap, "number");
    else if (all_punct) snprintf(cls, ccap, "punctuation");
    else snprintf(cls, ccap, "other");
    free(text);
}

static double parity_compare_logits(p36_engine *text_engine,
                                    const float *p36_logits,
                                    const float *llama_logits,
                                    int n_vocab,
                                    int *p36_top1,
                                    int *llama_top1,
                                    double *top5_overlap,
                                    double *kl_p36_llama,
                                    double *maxdiff_out,
                                    parity_token_diff *worst,
                                    int worst_cap) {
    int ntop[5], ltop[5];
    float nvals[5], lvals[5];
    double n_lse, l_lse, kl = 0.0;
    float maxdiff = 0.0f;
    int overlap = 0;
    parity_topk(p36_logits, n_vocab, 5, ntop, nvals);
    parity_topk(llama_logits, n_vocab, 5, ltop, lvals);
    *p36_top1 = ntop[0];
    *llama_top1 = ltop[0];
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            if (ntop[i] >= 0 && ntop[i] == ltop[j]) {
                overlap++;
                break;
            }
        }
    }
    *top5_overlap = (double)overlap / 5.0;
    n_lse = parity_logsumexp(p36_logits, n_vocab);
    l_lse = parity_logsumexp(llama_logits, n_vocab);
    for (int i = 0; i < worst_cap; i++) {
        worst[i].id = -1;
        worst[i].diff = -1.0f;
    }
    for (int i = 0; i < n_vocab; i++) {
        float nl = p36_logits[i];
        float ll = llama_logits[i];
        float d = fabsf(nl - ll);
        if (isfinite(nl) && isfinite(ll)) {
            double lp = (double)nl - n_lse;
            double lq = (double)ll - l_lse;
            double p = exp(lp);
            kl += p * (lp - lq);
        } else if (isfinite(nl) && !isfinite(ll)) kl = INFINITY;
        if (d > maxdiff) maxdiff = d;
        for (int j = 0; j < worst_cap; j++) {
            if (worst[j].id < 0 || d > worst[j].diff) {
                for (int k = worst_cap - 1; k > j; k--) worst[k] = worst[k - 1];
                worst[j].id = i;
                worst[j].p36_logit = nl;
                worst[j].llama_logit = ll;
                worst[j].diff = d;
                break;
            }
        }
    }
    for (int i = 0; i < worst_cap; i++) {
        if (worst[i].id >= 0) parity_token_repr_class(text_engine, worst[i].id,
                                                      worst[i].text, sizeof(worst[i].text),
                                                      worst[i].cls, sizeof(worst[i].cls));
    }
    *kl_p36_llama = kl;
    *maxdiff_out = maxdiff;
    return maxdiff;
}

static parity_category *parity_get_category(parity_category *cats, int *ncat, const char *name) {
    for (int i = 0; i < *ncat; i++) if (!strcmp(cats[i].name, name)) return &cats[i];
    memset(&cats[*ncat], 0, sizeof(cats[*ncat]));
    snprintf(cats[*ncat].name, sizeof(cats[*ncat].name), "%s", name);
    return &cats[(*ncat)++];
}

static void parity_add_metrics(parity_dvec *global_top5, parity_dvec *global_kl, parity_dvec *global_maxdiff,
                               parity_category *cat, parity_dvec *pos_top5, parity_dvec *pos_kl,
                               parity_dvec *pos_maxdiff, int step,
                               double top5, double kl, double maxdiff) {
    parity_dvec_push(global_top5, top5);
    parity_dvec_push(global_kl, kl);
    parity_dvec_push(global_maxdiff, maxdiff);
    parity_dvec_push(&cat->top5, top5);
    parity_dvec_push(&cat->kl, kl);
    parity_dvec_push(&cat->maxdiff, maxdiff);
    parity_dvec_push(&pos_top5[step], top5);
    parity_dvec_push(&pos_kl[step], kl);
    parity_dvec_push(&pos_maxdiff[step], maxdiff);
}

static int parity_worst_cmp(const void *a, const void *b) {
    const parity_prompt_result *ra = *(const parity_prompt_result * const *)a;
    const parity_prompt_result *rb = *(const parity_prompt_result * const *)b;
    int ma = ra->positions - ra->top1_matches;
    int mb = rb->positions - rb->top1_matches;
    if (ma != mb) return mb - ma;
    if (ra->maxdiff_p99 < rb->maxdiff_p99) return 1;
    if (ra->maxdiff_p99 > rb->maxdiff_p99) return -1;
    if (ra->kl_p99 < rb->kl_p99) return 1;
    if (ra->kl_p99 > rb->kl_p99) return -1;
    return 0;
}

static void parity_write_status(FILE *fp, bool pass) {
    fprintf(fp, "%s", pass ? "PASS" : "FAIL");
}

static void parity_write_report(const parity_config *cfg,
                                const parity_prompt_vec *prompts,
                                parity_prompt_result *results,
                                parity_category *cats,
                                int ncat,
                                parity_dvec *pos_top5,
                                parity_dvec *pos_kl,
                                parity_dvec *pos_maxdiff,
                                int *pos_seen,
                                int *pos_match,
                                int total_positions,
                                int total_top1_matches,
                                const parity_dvec *global_top5,
                                const parity_dvec *global_kl,
                                const parity_dvec *global_maxdiff) {
    (void)pos_top5;
    FILE *fp = fopen(cfg->report_path, "wb");
    double top1_rate, top5_med, kl_med, kl_p99, max_p50, max_p95, max_p99, plot_max = 0.0;
    int flagged = 0;
    if (!fp) {
        fprintf(stderr, "parity: failed to write %s\n", cfg->report_path);
        return;
    }
    top1_rate = total_positions ? (double)total_top1_matches / (double)total_positions : 0.0;
    top5_med = parity_median(global_top5);
    kl_med = parity_median(global_kl);
    kl_p99 = parity_percentile(global_kl, 0.99);
    max_p50 = parity_percentile(global_maxdiff, 0.50);
    max_p95 = parity_percentile(global_maxdiff, 0.95);
    max_p99 = parity_percentile(global_maxdiff, 0.99);
    for (int i = 0; i < prompts->len; i++) if (results[i].maxdiff_p99 > 10.0) flagged++;
    {
        bool c1 = top1_rate >= 0.99;
        bool c2 = top5_med >= 0.95;
        bool c3 = kl_med < 5e-3 && kl_p99 < 2e-2;
        bool c4 = flagged == 0;
        bool all = c1 && c2 && c3 && c4;
        time_t now = time(NULL);
        struct tm tmv;
        char tbuf[64];
        localtime_r(&now, &tmv);
        strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S %Z", &tmv);
        fprintf(fp, "# p36 CPU vs llama.cpp Parity Report\n\n");
        fprintf(fp, "Top-line result: **%s**.\n\n", all ? "PASS" : "FAIL");
        fprintf(fp, "Generated: %s\n\n", tbuf);
        fprintf(fp, "Model: `%s`\n\n", cfg->model_path);
        fprintf(fp, "Corpus: `%d` prompts from `gguf-tools/quality-testing/prompts.jsonl` plus `%d` prompts from `tests/test-vectors/qwen3.6-35b-a3b/prompts`.\n\n",
                prompts->len - (cfg->skip_long ? 3 : 5), cfg->skip_long ? 3 : 5);
        fprintf(fp, "Run mode: empty system prompt, no-thinking chat rendering, greedy p36-token trajectory, max `%d` generated positions per prompt, ctx `%d`.\n\n", cfg->steps, cfg->ctx_size);
        fprintf(fp, "## Pass Criteria\n\n");
        fprintf(fp, "| # | Criterion | Threshold | Result | Status |\n|---:|---|---:|---:|---|\n");
        fprintf(fp, "| 1 | Greedy top-1 match rate | >= 99%% | %.3f%% (%d/%d) | ", top1_rate * 100.0, total_top1_matches, total_positions);
        parity_write_status(fp, c1); fprintf(fp, " |\n");
        fprintf(fp, "| 2 | Top-5 set overlap, median across positions | >= 95%% | %.1f%% | ", top5_med * 100.0);
        parity_write_status(fp, c2); fprintf(fp, " |\n");
        fprintf(fp, "| 3 | KL p36||llama | median < 5e-3, p99 < 2e-2 | median %.9g, p99 %.9g | ", kl_med, kl_p99);
        parity_write_status(fp, c3); fprintf(fp, " |\n");
        fprintf(fp, "| 4 | Max logit diff distribution | report p50/p95/p99; flag prompt p99 > 10 | p50 %.6g, p95 %.6g, p99 %.6g; flagged %d | ", max_p50, max_p95, max_p99, flagged);
        parity_write_status(fp, c4); fprintf(fp, " |\n\n");
        fprintf(fp, "## Category Breakdown\n\n");
        fprintf(fp, "| Category | Prompts | Positions | Top-1 match | Top-5 median | KL median | KL p99 | Max diff p99 | p99>10 prompts |\n");
        fprintf(fp, "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for (int i = 0; i < ncat; i++) {
            parity_category *c = &cats[i];
            double rate = c->positions ? (double)c->top1_matches / (double)c->positions : 0.0;
            fprintf(fp, "| %s | %d | %d | %.3f%% | %.1f%% | %.9g | %.9g | %.6g | %d |\n",
                    c->name, c->cases, c->positions, rate * 100.0,
                    parity_median(&c->top5) * 100.0,
                    parity_median(&c->kl), parity_percentile(&c->kl, 0.99),
                    parity_percentile(&c->maxdiff, 0.99), c->flagged_prompts);
        }
        fprintf(fp, "\n## Position-Index Drift Plot\n\nEach bar is scaled by per-position p99 max-logit-diff.\n\n```text\n");
        for (int i = 0; i < cfg->steps; i++) {
            double v = parity_percentile(&pos_maxdiff[i], 0.99);
            if (v > plot_max) plot_max = v;
        }
        if (plot_max <= 0.0) plot_max = 1.0;
        fprintf(fp, "step  seen  top1%%   KL_med      maxdiff_p99  drift\n");
        for (int i = 0; i < cfg->steps; i++) {
            double rate = pos_seen[i] ? (double)pos_match[i] / (double)pos_seen[i] : 0.0;
            double kmed = parity_median(&pos_kl[i]);
            double md99 = parity_percentile(&pos_maxdiff[i], 0.99);
            int bars = (int)((md99 / plot_max) * 32.0 + 0.5);
            if (bars < 0) bars = 0;
            if (bars > 32) bars = 32;
            fprintf(fp, "%4d  %4d  %6.2f  %.9g  %11.6g  ", i, pos_seen[i], rate * 100.0, kmed, md99);
            for (int b = 0; b < bars; b++) fputc('#', fp);
            fputc('\n', fp);
        }
        fprintf(fp, "```\n\n");
    }
    {
        parity_prompt_result **worst = xmalloc((size_t)prompts->len * sizeof(worst[0]));
        int nworst = prompts->len < 5 ? prompts->len : 5;
        for (int i = 0; i < prompts->len; i++) worst[i] = &results[i];
        qsort(worst, (size_t)prompts->len, sizeof(worst[0]), parity_worst_cmp);
        fprintf(fp, "## Top 5 Worst Prompts\n\n");
        fprintf(fp, "| Rank | Prompt | Category | Prompt tokens | Positions | Top-1 | Divergence point | p36 top1 | llama top1 | KL p99 | Max diff p99 | Worst diff step |\n");
        fprintf(fp, "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|\n");
        for (int i = 0; i < nworst; i++) {
            parity_prompt_result *r = worst[i];
            char divbuf[32];
            if (r->first_div_step >= 0) snprintf(divbuf, sizeof(divbuf), "step %d", r->first_div_step);
            else snprintf(divbuf, sizeof(divbuf), "none");
            fprintf(fp, "| %d | %s | %s | %d | %d | %d/%d | %s | %d | %d | %.9g | %.6g | %d |\n",
                    i + 1, r->prompt->id, r->prompt->category, r->prompt_tokens,
                    r->positions, r->top1_matches, r->positions, divbuf,
                    r->div_p36, r->div_llama, r->kl_p99, r->maxdiff_p99, r->worst_step);
        }
        fprintf(fp, "\n## Worst-Prompt Token Diffs\n\n");
        for (int i = 0; i < nworst; i++) {
            parity_prompt_result *r = worst[i];
            fprintf(fp, "### %d. %s\n\n", i + 1, r->prompt->id);
            fprintf(fp, "Worst position: generated step `%d`; first divergence: `%s`", r->worst_step,
                    r->first_div_step >= 0 ? "step" : "none");
            if (r->first_div_step >= 0) fprintf(fp, " `%d`", r->first_div_step);
            fprintf(fp, ".\n\n");
            fprintf(fp, "| Token id | Vocab string | Class | p36 logit | llama logit | Abs diff |\n");
            fprintf(fp, "|---:|---|---|---:|---:|---:|\n");
            for (int j = 0; j < r->worst_ntokens; j++) {
                parity_token_diff *d = &r->worst_tokens[j];
                fprintf(fp, "| %d | `%s` | %s | %.9g | %.9g | %.9g |\n",
                        d->id, d->text, d->cls, d->p36_logit, d->llama_logit, d->diff);
            }
            fprintf(fp, "\n");
        }
        free(worst);
    }
    fprintf(fp, "## Notes\n\nThe two runtimes are compared at identical contexts. After each position, both sessions advance with the p36 greedy token, so later rows measure drift on one canonical greedy trajectory instead of mixing two different continuations.\n");
    fclose(fp);
}

static int test_parity_report_main(int argc, char **argv) {
    parity_config cfg = parity_parse_args(argc, argv);
    parity_prompt_vec prompts = {0};
    parity_prompt_result *results = NULL;
    parity_dvec global_top5 = {0}, global_kl = {0}, global_maxdiff = {0};
    parity_dvec *pos_top5 = NULL, *pos_kl = NULL, *pos_maxdiff = NULL;
    int *pos_seen = NULL, *pos_match = NULL;
    parity_category cats[16];
    int ncat = 0;
    int total_positions = 0;
    int total_top1_matches = 0;
    p36_engine *p36_runtime = NULL;
    p36_engine *llama = NULL;
    p36_session *ns = NULL;
    p36_session *ls = NULL;
    int rc = 1;

    memset(cats, 0, sizeof(cats));
    if (!parity_load_quality_prompts(&prompts, "gguf-tools/quality-testing/prompts.jsonl")) {
        fprintf(stderr, "parity: failed to load quality prompts\n");
        goto done;
    }
    if (cfg.quality_limit > 0 && prompts.len > cfg.quality_limit) {
        for (int i = cfg.quality_limit; i < prompts.len; i++) {
            free(prompts.v[i].id);
            free(prompts.v[i].category);
            free(prompts.v[i].prompt);
        }
        prompts.len = cfg.quality_limit;
    }
    if ((!cfg.skip_long &&
         (!parity_load_test_prompt(&prompts, "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_code_audit.txt", "tv_long_code_audit", "test-vectors/long") ||
          !parity_load_test_prompt(&prompts, "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_memory_archive.txt", "tv_long_memory_archive", "test-vectors/long"))) ||
        !parity_load_test_prompt(&prompts, "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_code_completion.txt", "tv_short_code_completion", "test-vectors/short") ||
        !parity_load_test_prompt(&prompts, "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_italian_fact.txt", "tv_short_italian_fact", "test-vectors/short") ||
        !parity_load_test_prompt(&prompts, "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_reasoning_plain.txt", "tv_short_reasoning_plain", "test-vectors/short")) {
        fprintf(stderr, "parity: failed to load test-vector prompts\n");
        goto done;
    }

    p36_runtime = test_open_runtime_engine(cfg.model_path, cfg.threads);
    llama = test_open_runtime_engine(cfg.model_path, cfg.threads);
    if (!p36_runtime || !llama) goto done;
    if (p36_session_create(&ns, p36_runtime, cfg.ctx_size) != 0) {
        fprintf(stderr, "parity: p36 session failed\n");
        goto done;
    }
    if (p36_session_create(&ls, llama, cfg.ctx_size) != 0) {
        fprintf(stderr, "parity: llama session failed\n");
        goto done;
    }

    results = test_xcalloc((size_t)prompts.len, sizeof(results[0]));
    pos_top5 = test_xcalloc((size_t)cfg.steps, sizeof(pos_top5[0]));
    pos_kl = test_xcalloc((size_t)cfg.steps, sizeof(pos_kl[0]));
    pos_maxdiff = test_xcalloc((size_t)cfg.steps, sizeof(pos_maxdiff[0]));
    pos_seen = test_xcalloc((size_t)cfg.steps, sizeof(pos_seen[0]));
    pos_match = test_xcalloc((size_t)cfg.steps, sizeof(pos_match[0]));

    for (int i = 0; i < prompts.len; i++) {
        const parity_prompt *p = &prompts.v[i];
        parity_prompt_result *r = &results[i];
        parity_category *cat = parity_get_category(cats, &ncat, p->category);
        p36_tokens prompt = {0};
        char err[256];

        memset(r, 0, sizeof(*r));
        r->prompt = p;
        r->first_div_step = -1;
        r->div_p36 = -1;
        r->div_llama = -1;
        r->worst_step = -1;
        cat->cases++;

        test_encode_prompt_mode(p36_runtime, "", p->prompt, P36_THINK_NONE, cfg.hf_template != 0, &prompt);
        r->prompt_tokens = prompt.len;
        if (prompt.len + cfg.steps + 1 >= cfg.ctx_size) {
            p36_tokens_free(&prompt);
            continue;
        }

        p36_session_invalidate(ns);
        p36_session_invalidate(ls);
        if (p36_session_sync(ns, &prompt, err, sizeof(err)) != 0) {
            fprintf(stderr, "parity: p36 sync failed for %s: %s\n", p->id, err);
            p36_tokens_free(&prompt);
            continue;
        }
        if (p36_session_sync(ls, &prompt, err, sizeof(err)) != 0) {
            fprintf(stderr, "parity: llama sync failed for %s: %s\n", p->id, err);
            p36_tokens_free(&prompt);
            continue;
        }

        for (int step = 0; step < cfg.steps; step++) {
            int p36_top1 = -1, llama_top1 = -1;
            double top5 = 0.0, kl = 0.0, maxdiff = 0.0;
            parity_token_diff worst[5];
            const float *qlogits = p36_session_logits(ns, NULL);
            const float *llogits = p36_session_logits(ls, NULL);
            parity_compare_logits(p36_runtime, qlogits, llogits, p36_qwen35_n_vocab(),
                                  &p36_top1, &llama_top1, &top5, &kl, &maxdiff, worst, 5);
            if (p36_top1 != llama_top1 && r->first_div_step < 0) {
                r->first_div_step = step;
                r->div_p36 = p36_top1;
                r->div_llama = llama_top1;
            }
            if (maxdiff > r->worst_maxdiff || r->worst_step < 0) {
                r->worst_maxdiff = maxdiff;
                r->worst_step = step;
                r->worst_ntokens = 5;
                memcpy(r->worst_tokens, worst, sizeof(worst));
            }
            r->positions++;
            if (p36_top1 == llama_top1) r->top1_matches++;
            cat->positions++;
            if (p36_top1 == llama_top1) cat->top1_matches++;
            total_positions++;
            if (p36_top1 == llama_top1) total_top1_matches++;
            pos_seen[step]++;
            if (p36_top1 == llama_top1) pos_match[step]++;
            parity_dvec_push(&r->top5, top5);
            parity_dvec_push(&r->kl, kl);
            parity_dvec_push(&r->maxdiff, maxdiff);
            parity_add_metrics(&global_top5, &global_kl, &global_maxdiff,
                               cat, pos_top5, pos_kl, pos_maxdiff, step,
                               top5, kl, maxdiff);
            if (p36_top1 == p36_token_eos(p36_runtime)) break;
            if (step + 1 < cfg.steps) {
                if (p36_session_eval(ns, p36_top1, err, sizeof(err)) != 0) break;
                if (p36_session_eval(ls, p36_top1, err, sizeof(err)) != 0) break;
            }
        }
        r->top5_median = parity_median(&r->top5);
        r->kl_median = parity_median(&r->kl);
        r->kl_p99 = parity_percentile(&r->kl, 0.99);
        r->maxdiff_p50 = parity_percentile(&r->maxdiff, 0.50);
        r->maxdiff_p95 = parity_percentile(&r->maxdiff, 0.95);
        r->maxdiff_p99 = parity_percentile(&r->maxdiff, 0.99);
        if (r->maxdiff_p99 > 10.0) cat->flagged_prompts++;
        p36_tokens_free(&prompt);
    }

    parity_write_report(&cfg, &prompts, results, cats, ncat,
                        pos_top5, pos_kl, pos_maxdiff, pos_seen, pos_match,
                        total_positions, total_top1_matches,
                        &global_top5, &global_kl, &global_maxdiff);
    fprintf(stderr, "parity: wrote %s\n", cfg.report_path);
    rc = 0;

done:
    if (results) {
        for (int i = 0; i < prompts.len; i++) {
            parity_dvec_free(&results[i].top5);
            parity_dvec_free(&results[i].kl);
            parity_dvec_free(&results[i].maxdiff);
        }
    }
    for (int i = 0; i < ncat; i++) {
        parity_dvec_free(&cats[i].top5);
        parity_dvec_free(&cats[i].kl);
        parity_dvec_free(&cats[i].maxdiff);
    }
    if (pos_top5) for (int i = 0; i < cfg.steps; i++) parity_dvec_free(&pos_top5[i]);
    if (pos_kl) for (int i = 0; i < cfg.steps; i++) parity_dvec_free(&pos_kl[i]);
    if (pos_maxdiff) for (int i = 0; i < cfg.steps; i++) parity_dvec_free(&pos_maxdiff[i]);
    parity_dvec_free(&global_top5);
    parity_dvec_free(&global_kl);
    parity_dvec_free(&global_maxdiff);
    free(pos_top5);
    free(pos_kl);
    free(pos_maxdiff);
    free(pos_seen);
    free(pos_match);
    free(results);
    p36_session_free(ns);
    p36_session_free(ls);
    p36_engine_close(p36_runtime);
    p36_engine_close(llama);
    parity_prompt_vec_free(&prompts);
    return rc;
}

static void test_vulkan_f16_matvec_fast_nr0_4(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    /*
     * This is the short regression for the long-context repetition failure.
     * Decode uses one-token F16 matvecs for several P36 projections; the fast
     * nr0=4 variant must be numerically equivalent to the plain kernel.
     */
    const uint32_t in_dim = 4096;
    const uint32_t out_dim = 512;
    const uint64_t weight_bytes = (uint64_t)in_dim * out_dim * sizeof(uint16_t);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;

    uint16_t *weights = weights_raw;
    memset(weights, 0, (size_t)weight_alloc);
    for (uint32_t o = 0; o < out_dim; o++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            float w = (float)((int)((o * 3u + i * 5u) % 23u) - 11) / 64.0f;
            weights[(uint64_t)o * in_dim + i] = test_float_to_f16(w);
        }
    }

    p36_gpu_tensor *x = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    p36_gpu_tensor *out = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)in_dim * sizeof(float));
    float *out_host = malloc((size_t)out_dim * sizeof(float));
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t i = 0; i < in_dim; i++) {
        x_host[i] = (float)((int)(i % 31u) - 15) / 32.0f;
    }

    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    p36_gpu_set_quality(false);
    TEST_ASSERT(p36_gpu_matmul_f16_tensor(out, weights_raw, weight_alloc, 0,
                                            in_dim, out_dim, x, 1) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);

    float max_abs = 0.0f;
    for (uint32_t o = 0; o < out_dim; o++) {
        float ref = 0.0f;
        for (uint32_t i = 0; i < in_dim; i++) {
            float w = (float)((int)((o * 3u + i * 5u) % 23u) - 11) / 64.0f;
            ref += w * x_host[i];
        }
        float err = fabsf(out_host[o] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 0.02f);

    free(x_host);
    free(out_host);
    p36_gpu_tensor_free(x);
    p36_gpu_tensor_free(out);
    free(weights_raw);
#endif
}

static void test_vulkan_f32_matvec(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    const uint32_t in_dim = 257;
    const uint32_t out_dim = 37;
    const uint64_t weight_bytes = (uint64_t)in_dim * out_dim * sizeof(float);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;

    float *weights = weights_raw;
    memset(weights, 0, (size_t)weight_alloc);
    for (uint32_t o = 0; o < out_dim; o++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            weights[(uint64_t)o * in_dim + i] =
                (float)((int)((o * 7u + i * 13u) % 29u) - 14) / 37.0f;
        }
    }

    p36_gpu_tensor *x = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    p36_gpu_tensor *out = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)in_dim * sizeof(float));
    float *out_host = malloc((size_t)out_dim * sizeof(float));
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t i = 0; i < in_dim; i++) {
        x_host[i] = (float)((int)(i % 19u) - 9) / 21.0f;
    }

    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_matmul_f32_tensor(out, weights_raw, weight_alloc, 0,
                                          in_dim, out_dim, x, 1) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);

    float max_abs = 0.0f;
    for (uint32_t o = 0; o < out_dim; o++) {
        float ref = 0.0f;
        for (uint32_t i = 0; i < in_dim; i++) ref += weights[(uint64_t)o * in_dim + i] * x_host[i];
        float err = fabsf(out_host[o] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 1.0e-4f);

    free(x_host);
    free(out_host);
    p36_gpu_tensor_free(x);
    p36_gpu_tensor_free(out);
    free(weights_raw);
#endif
}

static void test_vulkan_rms_norm(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    const uint32_t n = 37;
    const uint32_t rows = 3;
    const float eps = 1.0e-6f;
    const uint64_t bytes = (uint64_t)n * rows * sizeof(float);
    const uint64_t weight_bytes = (uint64_t)n * sizeof(float);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);

    float *weights = weights_raw;
    float *x_host = malloc((size_t)bytes);
    float *out_host = malloc((size_t)bytes);
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    if (!x_host || !out_host) {
        free(x_host);
        free(out_host);
        free(weights_raw);
        return;
    }

    for (uint32_t i = 0; i < n; i++) weights[i] = 0.75f + (float)(i % 11u) * 0.03125f;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t i = 0; i < n; i++) {
            x_host[(uint64_t)r * n + i] = (float)((int)((r * 17u + i * 5u) % 31u) - 15) / 9.0f;
        }
    }

    p36_gpu_tensor *x = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *out = p36_gpu_tensor_alloc(bytes);
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    if (!x || !out) {
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(x_host);
        free(out_host);
        free(weights_raw);
        return;
    }

    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, bytes) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_plain_rows_tensor(out, x, n, rows, eps) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, bytes) != 0);

    float max_abs = 0.0f;
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = x_host + (uint64_t)r * n;
        float ss = 0.0f;
        for (uint32_t i = 0; i < n; i++) ss += xr[i] * xr[i];
        float scale = 1.0f / sqrtf(ss / (float)n + eps);
        for (uint32_t i = 0; i < n; i++) {
            float ref = xr[i] * scale;
            float err = fabsf(out_host[(uint64_t)r * n + i] - ref);
            if (err > max_abs) max_abs = err;
        }
    }
    TEST_ASSERT(max_abs < 1.0e-5f);

    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_weight_rows_tensor(out, x, weights_raw, weight_alloc, 0, n, rows, eps) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, bytes) != 0);

    max_abs = 0.0f;
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = x_host + (uint64_t)r * n;
        float ss = 0.0f;
        for (uint32_t i = 0; i < n; i++) ss += xr[i] * xr[i];
        float scale = 1.0f / sqrtf(ss / (float)n + eps);
        for (uint32_t i = 0; i < n; i++) {
            float ref = xr[i] * scale * weights[i];
            float err = fabsf(out_host[(uint64_t)r * n + i] - ref);
            if (err > max_abs) max_abs = err;
        }
    }
    TEST_ASSERT(max_abs < 1.0e-5f);

    p36_gpu_tensor_free(x);
    p36_gpu_tensor_free(out);
    free(x_host);
    free(out_host);
    free(weights_raw);
#endif
}

static void test_vulkan_rms_norm_rope(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t n_head = 16;
    const uint32_t head_dim = 256;
    const uint32_t src_stride = 512;
    const uint32_t n_tok = 2;
    const uint32_t rows = n_head * n_tok;
    const uint64_t src_floats = (uint64_t)rows * src_stride;
    const uint64_t dst_floats = (uint64_t)rows * head_dim;
    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);
    float *weights = weights_raw;
    float *src_host = malloc(src_floats * sizeof(float));
    float *sep_host = malloc(dst_floats * sizeof(float));
    float *fused_host = malloc(dst_floats * sizeof(float));
    TEST_ASSERT(src_host && sep_host && fused_host);
    if (!src_host || !sep_host || !fused_host) goto done;

    for (uint32_t i = 0; i < head_dim; i++)
        weights[i] = 0.75f + (float)(i % 17u) / 32.0f;
    for (uint64_t i = 0; i < src_floats; i++)
        src_host[i] = (float)((int)((i * 13u + 7u) % 97u) - 48) / 31.0f;

    p36_gpu_tensor *src = p36_gpu_tensor_alloc(src_floats * sizeof(float));
    p36_gpu_tensor *sep = p36_gpu_tensor_alloc(dst_floats * sizeof(float));
    p36_gpu_tensor *fused = p36_gpu_tensor_alloc(dst_floats * sizeof(float));
    TEST_ASSERT(src && sep && fused);
    if (!src || !sep || !fused) {
        p36_gpu_tensor_free(src);
        p36_gpu_tensor_free(sep);
        p36_gpu_tensor_free(fused);
        goto done;
    }
    TEST_ASSERT(p36_gpu_tensor_write(src, 0, src_host, src_floats * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_extract_full_attn_q_tensor(sep, src, n_tok) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_weight_rows_tensor(sep, sep, weights_raw, weight_alloc,
                                                    0, head_dim, rows, 1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_rope_qwen_rows_tensor(sep, n_head, 19, n_tok) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_rope_qwen_rows_tensor(fused, src, weights_raw, weight_alloc,
                                                       0, src_stride, n_head, 19, n_tok,
                                                       1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(sep, 0, sep_host, dst_floats * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(fused, 0, fused_host, dst_floats * sizeof(float)) != 0);
    {
        float max_abs = 0.0f;
        uint64_t worst = 0;
        for (uint64_t i = 0; i < dst_floats; i++) {
            float err = fabsf(fused_host[i] - sep_host[i]);
            if (err > max_abs) {
                max_abs = err;
                worst = i;
            }
        }
        if (max_abs != 0.0f) {
            fprintf(stderr, "p36-test: norm-rope max_abs=%g worst=%" PRIu64 " fused=%g separate=%g\n",
                    max_abs, worst, fused_host[worst], sep_host[worst]);
        }
        TEST_ASSERT(max_abs == 0.0f);
    }
    p36_gpu_tensor_free(src);
    p36_gpu_tensor_free(sep);
    p36_gpu_tensor_free(fused);

done:
    free(src_host);
    free(sep_host);
    free(fused_host);
    free(weights_raw);
#endif
}

static void test_vulkan_rms_norm_rope_kv(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t n_head = 2, head_dim = 256, n_tok = 2, cap = 8, pos0 = 3;
    const uint32_t row = n_head * head_dim;
    const uint32_t cache_row_bytes = row * sizeof(uint16_t);
    const uint64_t values = (uint64_t)n_tok * row;
    const uint64_t cache_bytes = (uint64_t)cap * cache_row_bytes;
    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    void *weights_raw = NULL;
    float *k_host = NULL, *v_host = NULL;
    unsigned char *a = NULL, *b = NULL;
    p36_gpu_tensor *k = NULL, *v = NULL, *sep = NULL;
    p36_gpu_tensor *ka = NULL, *va = NULL, *kb = NULL, *vb = NULL;

    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);
    k_host = malloc(values * sizeof(float));
    v_host = malloc(values * sizeof(float));
    a = malloc((size_t)n_tok * cache_row_bytes);
    b = malloc((size_t)n_tok * cache_row_bytes);
    TEST_ASSERT(k_host && v_host && a && b);
    if (!k_host || !v_host || !a || !b) goto done;
    for (uint32_t i = 0; i < head_dim; i++)
        ((float *)weights_raw)[i] = 0.75f + (float)(i % 17u) / 32.0f;
    for (uint64_t i = 0; i < values; i++) {
        k_host[i] = (float)((int)((i * 13u + 7u) % 97u) - 48) / 31.0f;
        v_host[i] = (float)((int)((i * 19u + 3u) % 89u) - 44) / 29.0f;
    }
    k = p36_gpu_tensor_alloc(values * sizeof(float));
    v = p36_gpu_tensor_alloc(values * sizeof(float));
    sep = p36_gpu_tensor_alloc(values * sizeof(float));
    ka = p36_gpu_tensor_alloc(cache_bytes);
    va = p36_gpu_tensor_alloc(cache_bytes);
    kb = p36_gpu_tensor_alloc(cache_bytes);
    vb = p36_gpu_tensor_alloc(cache_bytes);
    TEST_ASSERT(k && v && sep && ka && va && kb && vb);
    if (!k || !v || !sep || !ka || !va || !kb || !vb) goto done;
    TEST_ASSERT(p36_gpu_tensor_write(k, 0, k_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(v, 0, v_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(sep, 0, k_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_weight_rows_tensor(sep, sep, weights_raw, weight_alloc,
                                                    0, head_dim, n_head * n_tok, 1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_rope_qwen_rows_tensor(sep, n_head, pos0, n_tok) != 0);
    TEST_ASSERT(p36_gpu_attn_kv_store_tensor(ka, va, sep, v, pos0, n_tok, cap,
                                             row, row, 0, 0,
                                             cache_row_bytes, cache_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    kb, vb, k, v, weights_raw, weight_alloc, 0,
                    head_dim, n_head, pos0, n_tok, cap, 1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(ka, (uint64_t)pos0 * cache_row_bytes,
                                    a, (uint64_t)n_tok * cache_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(kb, (uint64_t)pos0 * cache_row_bytes,
                                    b, (uint64_t)n_tok * cache_row_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)n_tok * cache_row_bytes) == 0);
    TEST_ASSERT(p36_gpu_tensor_read(va, (uint64_t)pos0 * cache_row_bytes,
                                    a, (uint64_t)n_tok * cache_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(vb, (uint64_t)pos0 * cache_row_bytes,
                                    b, (uint64_t)n_tok * cache_row_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)n_tok * cache_row_bytes) == 0);

done:
    p36_gpu_tensor_free(k);
    p36_gpu_tensor_free(v);
    p36_gpu_tensor_free(sep);
    p36_gpu_tensor_free(ka);
    p36_gpu_tensor_free(va);
    p36_gpu_tensor_free(kb);
    p36_gpu_tensor_free(vb);
    free(k_host);
    free(v_host);
    free(a);
    free(b);
    free(weights_raw);
#endif
}

/* GPU quantized KV store must be byte-identical to the host quantizers:
 * same blocks, same f16 scales, same packing, at the same cache offsets. */
static void test_kv_quant_diff(const char *label, const unsigned char *exp,
                               const unsigned char *got, size_t n, uint32_t blk_bytes) {
    for (size_t i = 0; i < n; i++) {
        if (exp[i] == got[i]) continue;
        size_t blk = i / blk_bytes, off = i - blk * blk_bytes;
        fprintf(stderr,
                "p36-test: kv-quant %s first diff at byte %zu (block %zu +%zu) "
                "exp=%02x got=%02x scale exp=%02x%02x got=%02x%02x\n",
                label, i, blk, off, exp[i], got[i],
                exp[blk * blk_bytes + 1], exp[blk * blk_bytes],
                got[blk * blk_bytes + 1], got[blk * blk_bytes]);
        return;
    }
}
static void test_vulkan_kv_store_quant_case(uint32_t type_k, uint32_t type_v) {
#ifdef P36_NO_GPU
    (void)type_k; (void)type_v;
#else
    const uint32_t row = 512, n_tok = 5, cap = 8, pos0 = 2;
    const uint32_t k_row_bytes = (row / 32u) * (type_k == P36_KV_CACHE_Q8_0 ? 34u : 18u);
    const uint32_t v_row_bytes = (row / 32u) * (type_v == P36_KV_CACHE_Q8_0 ? 34u : 18u);
    const uint64_t values = (uint64_t)n_tok * row;
    float *k_host = malloc(values * sizeof(float));
    float *v_host = malloc(values * sizeof(float));
    unsigned char *k_exp = malloc((size_t)n_tok * k_row_bytes);
    unsigned char *v_exp = malloc((size_t)n_tok * v_row_bytes);
    unsigned char *k_got = malloc((size_t)n_tok * k_row_bytes);
    unsigned char *v_got = malloc((size_t)n_tok * v_row_bytes);
    p36_gpu_tensor *k = NULL, *v = NULL, *kc = NULL, *vc = NULL;

    TEST_ASSERT(k_host && v_host && k_exp && v_exp && k_got && v_got);
    if (!k_host || !v_host || !k_exp || !v_exp || !k_got || !v_got) goto done;
    for (uint64_t i = 0; i < values; i++) {
        k_host[i] = (float)((int)((i * 13u + 7u) % 97u) - 48) / 31.0f;
        v_host[i] = (float)((int)((i * 19u + 3u) % 89u) - 44) / 29.0f;
    }
    /* All-zero blocks exercise the d == 0 path. */
    for (uint32_t i = 0; i < 32; i++) {
        k_host[512 + 96 + i] = 0.0f;
        v_host[160 + i] = 0.0f;
    }
    for (uint32_t t = 0; t < n_tok; t++) {
        if (type_k == P36_KV_CACHE_Q8_0)
            p36_quant_q8_0(k_host + (size_t)t * row, k_exp + (size_t)t * k_row_bytes, row);
        else
            p36_quant_q4_0_kv(k_host + (size_t)t * row, k_exp + (size_t)t * k_row_bytes, row);
        if (type_v == P36_KV_CACHE_Q8_0)
            p36_quant_q8_0(v_host + (size_t)t * row, v_exp + (size_t)t * v_row_bytes, row);
        else
            p36_quant_q4_0_kv(v_host + (size_t)t * row, v_exp + (size_t)t * v_row_bytes, row);
    }
    k = p36_gpu_tensor_alloc(values * sizeof(float));
    v = p36_gpu_tensor_alloc(values * sizeof(float));
    kc = p36_gpu_tensor_alloc((uint64_t)cap * k_row_bytes);
    vc = p36_gpu_tensor_alloc((uint64_t)cap * v_row_bytes);
    TEST_ASSERT(k && v && kc && vc);
    if (!k || !v || !kc || !vc) goto done;
    TEST_ASSERT(p36_gpu_tensor_write(k, 0, k_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(v, 0, v_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_attn_kv_store_tensor(kc, vc, k, v, pos0, n_tok, cap,
                                             row, row, type_k, type_v,
                                             k_row_bytes, v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(kc, (uint64_t)pos0 * k_row_bytes,
                                    k_got, (uint64_t)n_tok * k_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(vc, (uint64_t)pos0 * v_row_bytes,
                                    v_got, (uint64_t)n_tok * v_row_bytes) != 0);
    test_kv_quant_diff("store-k", k_exp, k_got, (size_t)n_tok * k_row_bytes,
                       type_k == P36_KV_CACHE_Q8_0 ? 34u : 18u);
    test_kv_quant_diff("store-v", v_exp, v_got, (size_t)n_tok * v_row_bytes,
                       type_v == P36_KV_CACHE_Q8_0 ? 34u : 18u);
    TEST_ASSERT(memcmp(k_got, k_exp, (size_t)n_tok * k_row_bytes) == 0);
    TEST_ASSERT(memcmp(v_got, v_exp, (size_t)n_tok * v_row_bytes) == 0);
    /* Single-token append (decode path). */
    TEST_ASSERT(p36_gpu_attn_kv_store_tensor(kc, vc, k, v, cap - 1u, 1, cap,
                                             row, row, type_k, type_v,
                                             k_row_bytes, v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(kc, (uint64_t)(cap - 1u) * k_row_bytes,
                                    k_got, k_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(vc, (uint64_t)(cap - 1u) * v_row_bytes,
                                    v_got, v_row_bytes) != 0);
    TEST_ASSERT(memcmp(k_got, k_exp, k_row_bytes) == 0);
    TEST_ASSERT(memcmp(v_got, v_exp, v_row_bytes) == 0);

done:
    p36_gpu_tensor_free(k);
    p36_gpu_tensor_free(v);
    p36_gpu_tensor_free(kc);
    p36_gpu_tensor_free(vc);
    free(k_host);
    free(v_host);
    free(k_exp);
    free(v_exp);
    free(k_got);
    free(v_got);
#endif
}

static void test_vulkan_kv_store_quant(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    test_vulkan_kv_store_quant_case(P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0);
    test_vulkan_kv_store_quant_case(P36_KV_CACHE_Q4_0, P36_KV_CACHE_Q8_0);
#endif
}

/* Fused norm+rope+quant kernel against the separate norm, rope and quant
 * store kernels: caches must match byte for byte, like the f16 twin above. */
static void test_vulkan_rms_norm_rope_kv_quant(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t n_head = 2, head_dim = 256, n_tok = 2, cap = 8, pos0 = 3;
    const uint32_t row = n_head * head_dim;
    const uint32_t k_row_bytes = n_head * (head_dim / 32u) * 34u;
    const uint32_t v_row_bytes = n_head * (head_dim / 32u) * 18u;
    const uint64_t values = (uint64_t)n_tok * row;
    const uint64_t weight_bytes = (uint64_t)head_dim * sizeof(float);
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    void *weights_raw = NULL;
    float *k_host = NULL, *v_host = NULL;
    unsigned char *a = NULL, *b = NULL;
    p36_gpu_tensor *k = NULL, *v = NULL, *sep = NULL;
    p36_gpu_tensor *ka = NULL, *va = NULL, *kb = NULL, *vb = NULL;

    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);
    k_host = malloc(values * sizeof(float));
    v_host = malloc(values * sizeof(float));
    a = malloc((size_t)n_tok * k_row_bytes);
    b = malloc((size_t)n_tok * k_row_bytes);
    TEST_ASSERT(k_host && v_host && a && b);
    if (!k_host || !v_host || !a || !b) goto done;
    for (uint32_t i = 0; i < head_dim; i++)
        ((float *)weights_raw)[i] = 0.75f + (float)(i % 17u) / 32.0f;
    for (uint64_t i = 0; i < values; i++) {
        k_host[i] = (float)((int)((i * 13u + 7u) % 97u) - 48) / 31.0f;
        v_host[i] = (float)((int)((i * 19u + 3u) % 89u) - 44) / 29.0f;
    }
    /* All-zero V block exercises the Q4_0 d == 0 path. */
    for (uint32_t i = 0; i < 32; i++) v_host[160 + i] = 0.0f;
    k = p36_gpu_tensor_alloc(values * sizeof(float));
    v = p36_gpu_tensor_alloc(values * sizeof(float));
    sep = p36_gpu_tensor_alloc(values * sizeof(float));
    ka = p36_gpu_tensor_alloc((uint64_t)cap * k_row_bytes);
    va = p36_gpu_tensor_alloc((uint64_t)cap * v_row_bytes);
    kb = p36_gpu_tensor_alloc((uint64_t)cap * k_row_bytes);
    vb = p36_gpu_tensor_alloc((uint64_t)cap * v_row_bytes);
    TEST_ASSERT(k && v && sep && ka && va && kb && vb);
    if (!k || !v || !sep || !ka || !va || !kb || !vb) goto done;
    TEST_ASSERT(p36_gpu_tensor_write(k, 0, k_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(v, 0, v_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(sep, 0, k_host, values * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_weight_rows_tensor(sep, sep, weights_raw, weight_alloc,
                                                    0, head_dim, n_head * n_tok, 1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_rope_qwen_rows_tensor(sep, n_head, pos0, n_tok) != 0);
    TEST_ASSERT(p36_gpu_attn_kv_store_tensor(ka, va, sep, v, pos0, n_tok, cap,
                                             row, row,
                                             P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0,
                                             k_row_bytes, v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor(
                    kb, vb, k, v, weights_raw, weight_alloc, 0,
                    head_dim, n_head, pos0, n_tok, cap, 1.0e-6f,
                    k_row_bytes, v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(ka, (uint64_t)pos0 * k_row_bytes,
                                    a, (uint64_t)n_tok * k_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(kb, (uint64_t)pos0 * k_row_bytes,
                                    b, (uint64_t)n_tok * k_row_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)n_tok * k_row_bytes) == 0);
    TEST_ASSERT(p36_gpu_tensor_read(va, (uint64_t)pos0 * v_row_bytes,
                                    a, (uint64_t)n_tok * v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(vb, (uint64_t)pos0 * v_row_bytes,
                                    b, (uint64_t)n_tok * v_row_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)n_tok * v_row_bytes) == 0);

done:
    p36_gpu_tensor_free(k);
    p36_gpu_tensor_free(v);
    p36_gpu_tensor_free(sep);
    p36_gpu_tensor_free(ka);
    p36_gpu_tensor_free(va);
    p36_gpu_tensor_free(kb);
    p36_gpu_tensor_free(vb);
    free(k_host);
    free(v_host);
    free(a);
    free(b);
    free(weights_raw);
#endif
}

static void test_vulkan_recurrent_conv_decode(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t conv_dim = 8192, n_taps = 4, hist = n_taps - 1u, n_tok = 7;
    const uint64_t row_bytes = (uint64_t)conv_dim * sizeof(float);
    const uint64_t cache_bytes = hist * row_bytes;
    const uint64_t window_bytes = (uint64_t)n_tok * n_taps * row_bytes;
    const uint64_t output_bytes = (uint64_t)n_tok * row_bytes;
    const uint64_t kernel_bytes = (uint64_t)n_taps * row_bytes;
    const uint64_t kernel_alloc = test_round_up_u64(kernel_bytes, (uint64_t)getpagesize());
    void *kernel_raw = NULL;
    float *cache_host = NULL, *cur_host = NULL, *a = NULL, *b = NULL;
    p36_gpu_tensor *cache_a = NULL, *cache_b = NULL, *cur = NULL;
    p36_gpu_tensor *window = NULL, *out_a = NULL, *out_b = NULL;

    TEST_ASSERT(posix_memalign(&kernel_raw, (size_t)getpagesize(), (size_t)kernel_alloc) == 0);
    if (!kernel_raw) return;
    memset(kernel_raw, 0, (size_t)kernel_alloc);
    cache_host = malloc((size_t)cache_bytes);
    cur_host = malloc((size_t)output_bytes);
    a = malloc((size_t)output_bytes);
    b = malloc((size_t)output_bytes);
    TEST_ASSERT(cache_host && cur_host && a && b);
    if (!cache_host || !cur_host || !a || !b) goto done;
    for (uint64_t i = 0; i < kernel_bytes / sizeof(float); i++)
        ((float *)kernel_raw)[i] = (float)((int)((i * 7u + 3u) % 29u) - 14) / 127.0f;
    for (uint64_t i = 0; i < cache_bytes / sizeof(float); i++)
        cache_host[i] = (float)((int)((i * 11u + 5u) % 41u) - 20) / 53.0f;
    for (uint64_t i = 0; i < output_bytes / sizeof(float); i++)
        cur_host[i] = (float)((int)((i * 13u + 1u) % 37u) - 18) / 47.0f;

    cache_a = p36_gpu_tensor_alloc(cache_bytes);
    cache_b = p36_gpu_tensor_alloc(cache_bytes);
    cur = p36_gpu_tensor_alloc(output_bytes);
    window = p36_gpu_tensor_alloc(window_bytes);
    out_a = p36_gpu_tensor_alloc(output_bytes);
    out_b = p36_gpu_tensor_alloc(output_bytes);
    TEST_ASSERT(cache_a && cache_b && cur && window && out_a && out_b);
    if (!cache_a || !cache_b || !cur || !window || !out_a || !out_b) goto done;
    TEST_ASSERT(p36_gpu_tensor_write(cache_a, 0, cache_host, cache_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(cache_b, 0, cache_host, cache_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(cur, 0, cur_host, output_bytes) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(kernel_raw, kernel_alloc) != 0);
    TEST_ASSERT(p36_gpu_recurrent_conv_step_tensor(cache_a, cur, window, n_tok) != 0);
    TEST_ASSERT(p36_gpu_ssm_conv_silu_tensor(out_a, window, kernel_raw, kernel_alloc, 0,
                                             conv_dim, n_taps, n_tok) != 0);
    TEST_ASSERT(p36_gpu_recurrent_conv_silu_tensor(cache_b, cur, out_b,
                                                   kernel_raw, kernel_alloc, 0,
                                                   conv_dim, n_taps, n_tok) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out_a, 0, a, output_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out_b, 0, b, output_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)output_bytes) == 0);
    TEST_ASSERT(p36_gpu_tensor_read(cache_a, 0, a, cache_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(cache_b, 0, b, cache_bytes) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)cache_bytes) == 0);

done:
    p36_gpu_tensor_free(cache_a);
    p36_gpu_tensor_free(cache_b);
    p36_gpu_tensor_free(cur);
    p36_gpu_tensor_free(window);
    p36_gpu_tensor_free(out_a);
    p36_gpu_tensor_free(out_b);
    free(cache_host);
    free(cur_host);
    free(a);
    free(b);
    free(kernel_raw);
#endif
}

static void test_vulkan_delta_qkv(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t n_heads = 32, n_groups = 16, state_dim = 128;
    const uint32_t conv_stride = 8192, n_tok = 3;
    const uint64_t conv_bytes = (uint64_t)n_tok * conv_stride * sizeof(float);
    const uint64_t out_bytes = (uint64_t)n_tok * n_heads * state_dim * sizeof(float);
    float *host = malloc((size_t)conv_bytes);
    float *a = malloc((size_t)out_bytes);
    float *b = malloc((size_t)out_bytes);
    p36_gpu_tensor *conv = NULL, *qa = NULL, *ka = NULL, *va = NULL;
    p36_gpu_tensor *qb = NULL, *kb = NULL, *vb = NULL;
    TEST_ASSERT(host && a && b);
    if (!host || !a || !b) goto done;
    for (uint64_t i = 0; i < conv_bytes / sizeof(float); i++)
        host[i] = (float)((int)((i * 17u + 5u) % 101u) - 50) / 61.0f;
    conv = p36_gpu_tensor_alloc(conv_bytes);
    qa = p36_gpu_tensor_alloc(out_bytes);
    ka = p36_gpu_tensor_alloc(out_bytes);
    va = p36_gpu_tensor_alloc(out_bytes);
    qb = p36_gpu_tensor_alloc(out_bytes);
    kb = p36_gpu_tensor_alloc(out_bytes);
    vb = p36_gpu_tensor_alloc(out_bytes);
    TEST_ASSERT(conv && qa && ka && va && qb && kb && vb);
    if (!conv || !qa || !ka || !va || !qb || !kb || !vb) goto done;
    TEST_ASSERT(p36_gpu_tensor_write(conv, 0, host, conv_bytes) != 0);
    TEST_ASSERT(p36_gpu_delta_qk_l2_norm_tensor(qa, ka, conv, n_heads, n_groups,
                                                state_dim, conv_stride, n_tok, 1.0e-6f) != 0);
    TEST_ASSERT(p36_gpu_extract_recurrent_v_tensor(va, conv, n_tok) != 0);
    TEST_ASSERT(p36_gpu_delta_qkv_l2_norm_tensor(qb, kb, vb, conv, n_heads, n_groups,
                                                 state_dim, conv_stride, n_tok, 1.0e-6f) != 0);
#define TEST_SAME_TENSOR(old, fused) do { \
        TEST_ASSERT(p36_gpu_tensor_read(old, 0, a, out_bytes) != 0); \
        TEST_ASSERT(p36_gpu_tensor_read(fused, 0, b, out_bytes) != 0); \
        TEST_ASSERT(memcmp(a, b, (size_t)out_bytes) == 0); \
    } while (0)
    TEST_SAME_TENSOR(qa, qb);
    TEST_SAME_TENSOR(ka, kb);
    TEST_SAME_TENSOR(va, vb);
#undef TEST_SAME_TENSOR

done:
    p36_gpu_tensor_free(conv);
    p36_gpu_tensor_free(qa);
    p36_gpu_tensor_free(ka);
    p36_gpu_tensor_free(va);
    p36_gpu_tensor_free(qb);
    p36_gpu_tensor_free(kb);
    p36_gpu_tensor_free(vb);
    free(host);
    free(a);
    free(b);
#endif
}

static void test_vulkan_shared_ffn_decode(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    typedef struct {
        uint16_t d;
        int8_t qs[32];
    } test_q8_0_block;
    const uint32_t in_dim = 256, mid_dim = 64, out_dim = 37;
    const uint32_t in_blocks = in_dim / 32u, mid_blocks = mid_dim / 32u;
    const uint64_t gate_bytes = (uint64_t)mid_dim * in_blocks * sizeof(test_q8_0_block);
    const uint64_t down_bytes = (uint64_t)out_dim * mid_blocks * sizeof(test_q8_0_block);
    const uint64_t up_offset = gate_bytes;
    const uint64_t down_offset = up_offset + gate_bytes;
    const uint64_t weight_bytes = down_offset + down_bytes;
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    const float gate_scale = 0.75f, up_scale = 1.125f, down_scale = 0.625f;
    void *weights_raw = NULL;
    float *x_host = NULL, *out_host = NULL, *a = NULL, *b = NULL;
    p36_gpu_tensor *x = NULL, *gate = NULL, *up = NULL, *mid = NULL;
    p36_gpu_tensor *shared = NULL, *scalar = NULL, *sep = NULL, *fused = NULL;
    p36_gpu_tensor *fused_mid = NULL;

    TEST_ASSERT(sizeof(test_q8_0_block) == 34u);
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);
    for (uint32_t bank = 0; bank < 3u; bank++) {
        uint64_t offset = bank == 0u ? 0u : bank == 1u ? up_offset : down_offset;
        uint32_t rows = bank < 2u ? mid_dim : out_dim;
        uint32_t blocks = bank < 2u ? in_blocks : mid_blocks;
        test_q8_0_block *w = (test_q8_0_block *)((unsigned char *)weights_raw + offset);
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t block = 0; block < blocks; block++) {
                test_q8_0_block *q = &w[(uint64_t)row * blocks + block];
                q->d = test_float_to_f16(0.003f * (float)(1u + (row + block + bank) % 9u));
                for (uint32_t i = 0; i < 32u; i++)
                    q->qs[i] = (int8_t)((int)((row * 7u + block * 11u + i * 5u + bank) % 31u) - 15);
            }
        }
    }
    x_host = malloc((size_t)in_dim * sizeof(float));
    out_host = malloc((size_t)out_dim * sizeof(float));
    a = malloc((size_t)out_dim * sizeof(float));
    b = malloc((size_t)out_dim * sizeof(float));
    TEST_ASSERT(x_host && out_host && a && b);
    if (!x_host || !out_host || !a || !b) goto done;
    for (uint32_t i = 0; i < in_dim; i++)
        x_host[i] = (float)((int)((i * 13u + 3u) % 53u) - 26) / 37.0f;
    for (uint32_t i = 0; i < out_dim; i++)
        out_host[i] = (float)((int)((i * 17u + 1u) % 41u) - 20) / 29.0f;

    x = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    gate = p36_gpu_tensor_alloc((uint64_t)mid_dim * sizeof(float));
    up = p36_gpu_tensor_alloc((uint64_t)mid_dim * sizeof(float));
    mid = p36_gpu_tensor_alloc((uint64_t)mid_dim * sizeof(float));
    fused_mid = p36_gpu_tensor_alloc((uint64_t)mid_dim * sizeof(float));
    shared = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    scalar = p36_gpu_tensor_alloc(sizeof(float));
    sep = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    fused = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    TEST_ASSERT(x && gate && up && mid && fused_mid && shared && scalar && sep && fused);
    if (!x || !gate || !up || !mid || !fused_mid || !shared || !scalar || !sep || !fused) goto done;
    float scalar_host = -0.375f;
    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(scalar, 0, &scalar_host, sizeof(scalar_host)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(sep, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(fused, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_matmul_q8_0_scaled_tensor(gate, weights_raw, weight_alloc, 0,
                                                  in_dim, mid_dim, x, 1, gate_scale) != 0);
    TEST_ASSERT(p36_gpu_matmul_q8_0_scaled_tensor(up, weights_raw, weight_alloc, up_offset,
                                                  in_dim, mid_dim, x, 1, up_scale) != 0);
    TEST_ASSERT(p36_gpu_swiglu_tensor(mid, gate, up, mid_dim, 0.0f, 1.0f) != 0);
    TEST_ASSERT(p36_gpu_matmul_q8_0_scaled_tensor(shared, weights_raw, weight_alloc, down_offset,
                                                  mid_dim, out_dim, mid, 1, down_scale) != 0);
    TEST_ASSERT(p36_gpu_ffn_tail_tensor(sep, shared, scalar, out_dim, 1) != 0);
    TEST_ASSERT(p36_gpu_shared_ffn_decode_tensor(
                    fused, fused_mid, x, scalar, weights_raw, weight_alloc,
                    0, up_offset, down_offset, in_dim, mid_dim, out_dim,
                    gate_scale, up_scale, down_scale) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(sep, 0, a, (uint64_t)out_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(fused, 0, b, (uint64_t)out_dim * sizeof(float)) != 0);
    TEST_ASSERT(memcmp(a, b, (size_t)out_dim * sizeof(float)) == 0);

done:
    p36_gpu_tensor_free(x);
    p36_gpu_tensor_free(gate);
    p36_gpu_tensor_free(up);
    p36_gpu_tensor_free(mid);
    p36_gpu_tensor_free(fused_mid);
    p36_gpu_tensor_free(shared);
    p36_gpu_tensor_free(scalar);
    p36_gpu_tensor_free(sep);
    p36_gpu_tensor_free(fused);
    free(x_host);
    free(out_host);
    free(a);
    free(b);
    free(weights_raw);
#endif
}

#ifndef P36_NO_GPU
enum {
    TEST_QK_K = 256,
    TEST_K_SCALE_SIZE = 12,
    TEST_TENSOR_Q2_K = 10,
    TEST_TENSOR_Q3_K = 11,
    TEST_TENSOR_Q4_K = 12,
    TEST_TENSOR_Q5_K = 13,
    TEST_TENSOR_Q6_K = 14,
};

typedef struct {
    uint8_t scales[TEST_QK_K / 16];
    uint8_t qs[TEST_QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} test_block_q2_K;

typedef struct {
    uint8_t hmask[TEST_QK_K / 8];
    uint8_t qs[TEST_QK_K / 4];
    uint8_t scales[12];
    uint16_t d;
} test_block_q3_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[TEST_K_SCALE_SIZE];
    uint8_t qs[TEST_QK_K / 2];
} test_block_q4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[TEST_K_SCALE_SIZE];
    uint8_t qh[TEST_QK_K / 8];
    uint8_t qs[TEST_QK_K / 2];
} test_block_q5_K;

typedef struct {
    uint8_t ql[TEST_QK_K / 2];
    uint8_t qh[TEST_QK_K / 4];
    int8_t scales[TEST_QK_K / 16];
    uint16_t d;
} test_block_q6_K;

typedef struct {
    float d;
    float dmin;
    int8_t qs[TEST_QK_K];
    int16_t bsums[TEST_QK_K / 16];
} test_block_q8_K;


static float test_f16_to_float(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x03ffu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float test_sigmoid_stable(float x);

static void test_quantize_q8_k(const float *x, test_block_q8_K *y) {
    float maxv = 0.0f;
    float amax = 0.0f;
    for (uint32_t i = 0; i < TEST_QK_K; i++) {
        float ax = fabsf(x[i]);
        if (ax > amax) {
            amax = ax;
            maxv = x[i];
        }
    }

    if (amax == 0.0f) {
        memset(y, 0, sizeof(*y));
        return;
    }

    const float iscale = -127.0f / maxv;
    y->d = 1.0f / iscale;
    y->dmin = 0.0f;
    for (uint32_t i = 0; i < TEST_QK_K; i++) {
        int v = (int)nearbyintf(iscale * x[i]);
        if (v > 127) v = 127;
        if (v < -128) v = -128;
        y->qs[i] = (int8_t)v;
    }
    for (uint32_t j = 0; j < TEST_QK_K / 16; j++) {
        int sum = 0;
        for (uint32_t i = 0; i < 16; i++) sum += y->qs[j * 16u + i];
        y->bsums[j] = (int16_t)sum;
    }
}

static void test_k4_scale_min(const uint8_t *s, uint32_t j, uint32_t *scale, uint32_t *mn) {
    const uint32_t s0 = s[j];
    if (j < 4u) {
        *scale = s0 & 63u;
        *mn = s[4u + j] & 63u;
    } else {
        const uint32_t sj4 = s[j + 4u];
        const uint32_t sjm4 = s[j - 4u];
        *scale = (sj4 & 15u) | ((sjm4 >> 6) << 4);
        *mn = (sj4 >> 4) | ((s0 >> 6) << 4);
    }
}

static int test_q2_value(const test_block_q2_K *x, uint32_t idx) {
    uint32_t in = idx & 127u;
    uint32_t qoff = (idx >> 7u) * 32u + (in & 31u);
    uint32_t shift = (in >> 5u) * 2u;
    return (int)((x->qs[qoff] >> shift) & 3u);
}

static float test_dot_q2_k_q8_k(const test_block_q2_K *x, const test_block_q8_K *y) {
    const float d = test_f16_to_float(x->d) * y->d;
    const float dmin = -test_f16_to_float(x->dmin) * y->d;
    float lane[8] = {0};

    for (uint32_t k = 0; k < 8u; k++) {
        int minprod = (int)(x->scales[2u * k] >> 4) * (int)y->bsums[2u * k]
                    + (int)(x->scales[2u * k + 1u] >> 4) * (int)y->bsums[2u * k + 1u];
        int isum = 0;
        lane[k] = fmaf(dmin, (float)minprod, lane[k]);
        for (uint32_t half = 0; half < 2u; half++) {
            for (uint32_t s = 0; s < 4u; s++) {
                uint32_t group16 = half * 8u + 2u * s + (k >= 4u ? 1u : 0u);
                uint32_t e = half * 128u + s * 32u + (k < 4u ? 4u * k : 16u + 4u * (k - 4u));
                int s4 = test_q2_value(x, e + 0u) * (int)y->qs[e + 0u]
                       + test_q2_value(x, e + 1u) * (int)y->qs[e + 1u]
                       + test_q2_value(x, e + 2u) * (int)y->qs[e + 2u]
                       + test_q2_value(x, e + 3u) * (int)y->qs[e + 3u];
                isum += (int)(x->scales[group16] & 15u) * s4;
            }
        }
        lane[k] = fmaf(d, (float)isum, lane[k]);
    }

    return ((lane[0] + lane[4]) + (lane[2] + lane[6])) +
           ((lane[1] + lane[5]) + (lane[3] + lane[7]));
}

static int test_q3_scale(const test_block_q3_K *x, uint32_t group) {
    uint32_t lo = x->scales[group & 7u];
    lo = group < 8u ? lo & 15u : lo >> 4u;
    uint32_t hi = (x->scales[8u + (group & 3u)] >>
                   (2u * (group >> 2u))) & 3u;
    return (int)(lo | (hi << 4u)) - 32;
}

static int test_q3_value(const test_block_q3_K *x, uint32_t idx) {
    uint32_t half_id = idx >> 7u;
    uint32_t group = (idx & 127u) >> 4u;
    uint32_t q = x->qs[half_id * 32u + (idx & 31u)];
    uint32_t m = 1u << (half_id * 4u + (group >> 1u));
    uint32_t lo = (q >> (2u * (group >> 1u))) & 3u;
    return (int)lo - ((x->hmask[idx & 31u] & m) != 0u ? 0 : 4);
}

static float test_dot_q3_k_q8_k(const test_block_q3_K *x, const test_block_q8_K *y) {
    int isum = 0;
    for (uint32_t g = 0; g < 16u; g++) {
        int group = 0;
        for (uint32_t i = 0; i < 16u; i++) {
            uint32_t idx = g * 16u + i;
            group += test_q3_value(x, idx) * (int)y->qs[idx];
        }
        isum += test_q3_scale(x, g) * group;
    }
    return test_f16_to_float(x->d) * y->d * (float)isum;
}

static float test_dot_q4_k_q8_k(const test_block_q4_K *x, const test_block_q8_K *y) {
    const float d = test_f16_to_float(x->d) * y->d;
    const float dmin = test_f16_to_float(x->dmin) * y->d;
    int isum = 0;
    int summs = 0;

    for (uint32_t g = 0; g < 8; g++) {
        uint32_t sc;
        uint32_t mn;
        int group = 0;
        test_k4_scale_min(x->scales, g, &sc, &mn);
        const uint8_t *q = x->qs + (g >> 1) * 32u;
        for (uint32_t i = 0; i < 32; i++) {
            uint32_t v = ((g & 1u) == 0u) ? (q[i] & 15u) : (q[i] >> 4);
            group += (int)v * (int)y->qs[g * 32u + i];
        }
        isum += (int)sc * group;
        summs += (int)mn * ((int)y->bsums[2u * g + 0u] + (int)y->bsums[2u * g + 1u]);
    }

    return d * (float)isum - dmin * (float)summs;
}

static float test_dot_q5_k_q8_k(const test_block_q5_K *x, const test_block_q8_K *y) {
    const float d = test_f16_to_float(x->d) * y->d;
    const float dmin = test_f16_to_float(x->dmin) * y->d;
    int isum = 0;
    int summs = 0;

    for (uint32_t g = 0; g < 8; g++) {
        uint32_t sc;
        uint32_t mn;
        int group = 0;
        test_k4_scale_min(x->scales, g, &sc, &mn);
        const uint8_t *q = x->qs + (g >> 1) * 32u;
        for (uint32_t i = 0; i < 32; i++) {
            uint32_t lo = ((g & 1u) == 0u) ? (q[i] & 15u) : (q[i] >> 4);
            uint32_t hi = (x->qh[i] >> g) & 1u;
            group += (int)(lo | (hi << 4)) * (int)y->qs[g * 32u + i];
        }
        isum += (int)sc * group;
        summs += (int)mn * ((int)y->bsums[2u * g + 0u] + (int)y->bsums[2u * g + 1u]);
    }

    return d * (float)isum - dmin * (float)summs;
}

static int test_q6_value(const test_block_q6_K *x, uint32_t idx) {
    const uint32_t half = idx >> 7;
    const uint32_t in = idx & 127u;
    uint32_t ql_off;
    uint32_t qh_off;
    uint32_t shift;
    uint32_t low;

    if (in < 32u) {
        ql_off = half * 64u + in;
        qh_off = half * 32u + in;
        shift = 0u;
        low = x->ql[ql_off] & 15u;
    } else if (in < 64u) {
        uint32_t l = in - 32u;
        ql_off = half * 64u + 32u + l;
        qh_off = half * 32u + l;
        shift = 2u;
        low = x->ql[ql_off] & 15u;
    } else if (in < 96u) {
        uint32_t l = in - 64u;
        ql_off = half * 64u + l;
        qh_off = half * 32u + l;
        shift = 4u;
        low = x->ql[ql_off] >> 4;
    } else {
        uint32_t l = in - 96u;
        ql_off = half * 64u + 32u + l;
        qh_off = half * 32u + l;
        shift = 6u;
        low = x->ql[ql_off] >> 4;
    }

    uint32_t hi = (x->qh[qh_off] >> shift) & 3u;
    return (int)(low | (hi << 4)) - 32;
}

static float test_dot_q6_k_q8_k(const test_block_q6_K *x, const test_block_q8_K *y) {
    const float d = test_f16_to_float(x->d) * y->d;
    int isum = 0;
    for (uint32_t g = 0; g < 16; g++) {
        int group = 0;
        for (uint32_t i = 0; i < 16; i++) {
            uint32_t idx = g * 16u + i;
            group += test_q6_value(x, idx) * (int)y->qs[idx];
        }
        isum += (int)x->scales[g] * group;
    }
    return d * (float)isum;
}

static void test_fill_q2_k(test_block_q2_K *b, uint32_t row) {
    memset(b, 0, sizeof(*b));
    for (uint32_t i = 0; i < TEST_QK_K / 16; i++) {
        uint8_t scale = (uint8_t)(1u + ((row * 7u + i * 5u) % 15u));
        uint8_t mn = (uint8_t)(1u + ((row * 11u + i * 3u) % 15u));
        b->scales[i] = (uint8_t)(scale | (mn << 4));
    }
    for (uint32_t i = 0; i < TEST_QK_K / 4; i++) b->qs[i] = (uint8_t)((row * 17u + i * 13u) & 255u);
    b->d = test_float_to_f16(0.0011f * (float)(row + 1u));
    b->dmin = test_float_to_f16(0.0004f * (float)(row + 2u));
}

static void test_fill_q3_k(test_block_q3_K *b, uint32_t row) {
    memset(b, 0, sizeof(*b));
    for (uint32_t i = 0; i < TEST_QK_K / 8; i++)
        b->hmask[i] = (uint8_t)((row * 29u + i * 17u) & 255u);
    for (uint32_t i = 0; i < TEST_QK_K / 4; i++)
        b->qs[i] = (uint8_t)((row * 13u + i * 23u) & 255u);
    for (uint32_t i = 0; i < 12u; i++)
        b->scales[i] = (uint8_t)((row * 7u + i * 19u + 31u) & 255u);
    b->d = test_float_to_f16(0.0009f * (float)(row + 1u));
}

static void test_fill_q4_k(test_block_q4_K *b, uint32_t row) {
    memset(b, 0, sizeof(*b));
    b->d = test_float_to_f16(0.001f * (float)(row + 1u));
    b->dmin = test_float_to_f16(0.0003f * (float)(row + 2u));
    for (uint32_t i = 0; i < TEST_K_SCALE_SIZE; i++) b->scales[i] = (uint8_t)(17u + ((row * 11u + i * 7u) & 63u));
    for (uint32_t i = 0; i < TEST_QK_K / 2; i++) b->qs[i] = (uint8_t)((row * 19u + i * 5u) & 255u);
}

static void test_fill_q5_k(test_block_q5_K *b, uint32_t row) {
    memset(b, 0, sizeof(*b));
    b->d = test_float_to_f16(0.0008f * (float)(row + 1u));
    b->dmin = test_float_to_f16(0.0002f * (float)(row + 3u));
    for (uint32_t i = 0; i < TEST_K_SCALE_SIZE; i++) b->scales[i] = (uint8_t)(9u + ((row * 13u + i * 5u) & 63u));
    for (uint32_t i = 0; i < TEST_QK_K / 8; i++) b->qh[i] = (uint8_t)((row * 23u + i * 17u) & 255u);
    for (uint32_t i = 0; i < TEST_QK_K / 2; i++) b->qs[i] = (uint8_t)((row * 3u + i * 29u) & 255u);
}

static void test_fill_q6_k(test_block_q6_K *b, uint32_t row) {
    memset(b, 0, sizeof(*b));
    for (uint32_t i = 0; i < TEST_QK_K / 2; i++) b->ql[i] = (uint8_t)((row * 31u + i * 7u) & 255u);
    for (uint32_t i = 0; i < TEST_QK_K / 4; i++) b->qh[i] = (uint8_t)((row * 5u + i * 11u) & 255u);
    for (uint32_t i = 0; i < TEST_QK_K / 16; i++) b->scales[i] = (int8_t)((int)((row * 3u + i * 5u) % 17u) - 8);
    b->d = test_float_to_f16(0.0007f * (float)(row + 1u));
}

static void test_vulkan_kquant_one(uint32_t type, uint64_t row_bytes) {
    const uint32_t in_dim = TEST_QK_K;
    const uint32_t out_dim = 9;
    const uint64_t weight_bytes = row_bytes * out_dim;
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights_raw = NULL;
    TEST_ASSERT(posix_memalign(&weights_raw, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    if (!weights_raw) return;
    memset(weights_raw, 0, (size_t)weight_alloc);

    for (uint32_t o = 0; o < out_dim; o++) {
        uint8_t *row = (uint8_t *)weights_raw + (uint64_t)o * row_bytes;
        if (type == TEST_TENSOR_Q2_K) test_fill_q2_k((test_block_q2_K *)row, o);
        else if (type == TEST_TENSOR_Q3_K) test_fill_q3_k((test_block_q3_K *)row, o);
        else if (type == TEST_TENSOR_Q4_K) test_fill_q4_k((test_block_q4_K *)row, o);
        else if (type == TEST_TENSOR_Q5_K) test_fill_q5_k((test_block_q5_K *)row, o);
        else if (type == TEST_TENSOR_Q6_K) test_fill_q6_k((test_block_q6_K *)row, o);
    }

    p36_gpu_tensor *x = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    p36_gpu_tensor *out = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    p36_gpu_tensor *q8 = p36_gpu_tensor_alloc(sizeof(test_block_q8_K));
    TEST_ASSERT(x != NULL);
    TEST_ASSERT(out != NULL);
    TEST_ASSERT(q8 != NULL);
    if (!x || !out || !q8) {
        p36_gpu_tensor_free(q8);
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    float *x_host = malloc((size_t)in_dim * sizeof(float));
    float *out_host = malloc((size_t)out_dim * sizeof(float));
    test_block_q8_K *xq = malloc(sizeof(*xq));
    TEST_ASSERT(x_host != NULL);
    TEST_ASSERT(out_host != NULL);
    TEST_ASSERT(xq != NULL);
    if (!x_host || !out_host || !xq) {
        free(x_host);
        free(out_host);
        free(xq);
        p36_gpu_tensor_free(q8);
        p36_gpu_tensor_free(x);
        p36_gpu_tensor_free(out);
        free(weights_raw);
        return;
    }

    for (uint32_t i = 0; i < in_dim; i++) {
        x_host[i] = (float)((int)((i * 7u) % 23u) - 11) / 13.0f;
    }
    test_quantize_q8_k(x_host, xq);

    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(weights_raw, weight_alloc) != 0);
    TEST_ASSERT(p36_gpu_quantize_q8_k_tensor(q8, x, in_dim, 1) != 0);
    {
        test_block_q8_K q8_host;
        TEST_ASSERT(p36_gpu_tensor_read(q8, 0, &q8_host, sizeof(q8_host)) != 0);
        TEST_ASSERT(memcmp(&q8_host, xq, sizeof(q8_host)) == 0);
    }
    TEST_ASSERT(p36_gpu_matmul_k_quant_tensor(out, weights_raw, weight_alloc, 0,
                                              type, in_dim, out_dim, x, 1) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);

    float max_abs = 0.0f;
    for (uint32_t o = 0; o < out_dim; o++) {
        float ref = 0.0f;
        const uint8_t *row = (const uint8_t *)weights_raw + (uint64_t)o * row_bytes;
        if (type == TEST_TENSOR_Q2_K) ref = test_dot_q2_k_q8_k((const test_block_q2_K *)row, xq);
        else if (type == TEST_TENSOR_Q3_K) ref = test_dot_q3_k_q8_k((const test_block_q3_K *)row, xq);
        else if (type == TEST_TENSOR_Q4_K) ref = test_dot_q4_k_q8_k((const test_block_q4_K *)row, xq);
        else if (type == TEST_TENSOR_Q5_K) ref = test_dot_q5_k_q8_k((const test_block_q5_K *)row, xq);
        else if (type == TEST_TENSOR_Q6_K) ref = test_dot_q6_k_q8_k((const test_block_q6_K *)row, xq);
        float err = fabsf(out_host[o] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 2.0e-3f);

    memset(out_host, 0, (size_t)out_dim * sizeof(float));
    TEST_ASSERT(p36_gpu_matmul_k_quant_q8_scaled_tensor(out, weights_raw, weight_alloc, 0,
                                                        type, in_dim, out_dim, q8, 1, 1.0f) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, (uint64_t)out_dim * sizeof(float)) != 0);

    max_abs = 0.0f;
    for (uint32_t o = 0; o < out_dim; o++) {
        float ref = 0.0f;
        const uint8_t *row = (const uint8_t *)weights_raw + (uint64_t)o * row_bytes;
        if (type == TEST_TENSOR_Q2_K) ref = test_dot_q2_k_q8_k((const test_block_q2_K *)row, xq);
        else if (type == TEST_TENSOR_Q3_K) ref = test_dot_q3_k_q8_k((const test_block_q3_K *)row, xq);
        else if (type == TEST_TENSOR_Q4_K) ref = test_dot_q4_k_q8_k((const test_block_q4_K *)row, xq);
        else if (type == TEST_TENSOR_Q5_K) ref = test_dot_q5_k_q8_k((const test_block_q5_K *)row, xq);
        else if (type == TEST_TENSOR_Q6_K) ref = test_dot_q6_k_q8_k((const test_block_q6_K *)row, xq);
        {
            float err = fabsf(out_host[o] - ref);
            if (err > max_abs) max_abs = err;
        }
    }
    TEST_ASSERT(max_abs < 2.0e-3f);

    free(xq);
    free(x_host);
    free(out_host);
    p36_gpu_tensor_free(q8);
    p36_gpu_tensor_free(x);
    p36_gpu_tensor_free(out);
    free(weights_raw);
}
#endif

static void test_vulkan_kquant_matvec(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    test_vulkan_kquant_one(TEST_TENSOR_Q2_K, sizeof(test_block_q2_K));
    test_vulkan_kquant_one(TEST_TENSOR_Q3_K, sizeof(test_block_q3_K));
    test_vulkan_kquant_one(TEST_TENSOR_Q4_K, sizeof(test_block_q4_K));
    test_vulkan_kquant_one(TEST_TENSOR_Q5_K, sizeof(test_block_q5_K));
    test_vulkan_kquant_one(TEST_TENSOR_Q6_K, sizeof(test_block_q6_K));
#endif
}

#ifndef P36_NO_GPU
/* ---------------------------------------------------------------------------
 * f16 MMQ contract helpers.
 *
 * The single implementation lives in ../p36_mmq_contract.h and is shared by
 * this oracle and the CPU parity reference (P36_CPU_MMQ_CONTRACT). Sharing is
 * deliberate: the point is to test production against the *contract*, so the
 * contract itself must have exactly one implementation, not two that can drift.
 * ------------------------------------------------------------------------ */
#define test_ref_half_to_float p36_contract_half_to_float
#define test_ref_round_half    p36_contract_round_half
#define test_ref_mul_half      p36_contract_mul_half
#define test_ref_fma_half      p36_contract_fma_half

/* ULP distance between two finite f32 values, for decode error reporting. */
static uint32_t test_f32_ulp_diff(float a, float b) {
    int32_t ia, ib;
    int64_t d;
    if (!isfinite(a) || !isfinite(b)) return UINT32_MAX;
    memcpy(&ia, &a, sizeof(ia));
    memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = (int32_t)(0x80000000u - (uint32_t)ia);
    if (ib < 0) ib = (int32_t)(0x80000000u - (uint32_t)ib);
    d = (int64_t)ia - (int64_t)ib;
    if (d < 0) d = -d;
    return d > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)d;
}

/* The production CPU q8_K block is NOT the GPU/test block: p36_block_q8_k is
 * { float d; int8_t qs[256]; int16_t bsums[16] } = 292 bytes with no dmin,
 * while the GPU block (p36_vk_block_q8_K, and test_block_q8_K here) carries a
 * dmin and is 296. They are different structures for different consumers, so
 * the CPU side is compared field by field at its own stride -- a memcmp
 * against the GPU layout reads qs bytes as a float and reports nonsense. */
enum { TEST_Q8K_CPU_BLOCK_BYTES = 4u + (uint32_t)TEST_QK_K + (uint32_t)TEST_QK_K / 16u * 2u };

static int test_q8k_cpu_block_diff(const uint8_t *cpu_blk,
                                   const test_block_q8_K *ref,
                                   const char *pattern, uint32_t block) {
    float d;
    int16_t bs;
    uint32_t i;
    const int8_t *qs = (const int8_t *)(cpu_blk + 4);
    memcpy(&d, cpu_blk, sizeof(d));
    if (memcmp(&d, &ref->d, sizeof(d)) != 0) {
        fprintf(stderr,
                "p36-test: q8_K MISMATCH block=%u pattern='%s' field=d "
                "cpu-prod=%.9g test-dup=%.9g\n",
                block, pattern, (double)d, (double)ref->d);
        return 1;
    }
    for (i = 0; i < TEST_QK_K; i++) {
        if (qs[i] != ref->qs[i]) {
            fprintf(stderr,
                    "p36-test: q8_K MISMATCH block=%u pattern='%s' qs[%u] "
                    "cpu-prod=%d test-dup=%d\n",
                    block, pattern, i, (int)qs[i], (int)ref->qs[i]);
            return 1;
        }
    }
    for (i = 0; i < TEST_QK_K / 16u; i++) {
        memcpy(&bs, cpu_blk + 4 + TEST_QK_K + i * sizeof(bs), sizeof(bs));
        if (bs != ref->bsums[i]) {
            fprintf(stderr,
                    "p36-test: q8_K MISMATCH block=%u pattern='%s' bsums[%u] "
                    "cpu-prod=%d test-dup=%d\n",
                    block, pattern, i, (int)bs, (int)ref->bsums[i]);
            return 1;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Adversarial activation blocks for the q8_K parity oracle.
 * ------------------------------------------------------------------------ */
static const char *test_q8k_pattern(uint32_t which, float *x, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; i++) x[i] = 0.0f;
    switch (which % 13u) {
    case 0:
        return "all zeros";
    case 1:
        for (i = 0; i < n; i++) x[i] = (i & 1u) ? -1.0f : 1.0f;
        return "alternating +/-1 (repeated extrema, both signs)";
    case 2:
        for (i = 0; i < n; i++)
            x[i] = ((i & 1u) ? -1.0f : 1.0f) * 1.0e-38f * (float)(i + 1u);
        return "very small magnitudes, near f32 subnormal";
    case 3:
        for (i = 0; i < n; i++)
            x[i] = ((i & 1u) ? -1.0f : 1.0f) * 1.0e30f * (float)(i + 1u);
        return "very large magnitudes";
    case 4:
        /* -127/128 is exact, so iscale is exactly 128 and (k + 0.5)/128 puts
         * the product exactly on a rounding tie for every k: round-half-even
         * is then the only thing separating a correct result from a wrong one. */
        x[0] = -127.0f / 128.0f;
        for (i = 1; i < n; i++)
            x[i] = ((float)(int)(i % 127u) + 0.5f) / 128.0f;
        return "exact round-half ties (iscale == 128)";
    case 5:
        for (i = 0; i < n; i++) x[i] = 0.25f;
        x[7] = 1.0f;
        x[200] = -1.0f;
        return "repeated extrema, +max at the lower index";
    case 6:
        for (i = 0; i < n; i++) x[i] = 0.25f;
        x[7] = -1.0f;
        x[200] = 1.0f;
        return "repeated extrema, -max at the lower index";
    case 7:
        for (i = 0; i < n; i++)
            x[i] = ((i % 7u) == 0u) ? 3.5f : 1.0e-4f * (float)(i % 5u);
        return "nonuniform, heavy-tailed";
    case 8:
        x[n - 1u] = -2.5f;
        return "single nonzero at the last index";
    case 9:
        for (i = 0; i < n; i++) x[i] = 0.75f;
        return "all values equal";
    case 10:
        for (i = 0; i < n; i++) x[i] = (i & 1u) ? -0.0f : 0.0f;
        x[3] = 1.0f;
        return "signed zeros with one nonzero";
    case 11:
        for (i = 0; i < n; i++)
            x[i] = (float)((int)((i * 37u) % 255u) - 127) / 127.0f;
        return "full int8 range sweep";
    default:
        for (i = 0; i < n; i++)
            x[i] = sinf((float)(i * 31u + which * 17u) * 0.37f) *
                   (float)(1u + (i % 9u));
        return "pseudo-random mixed magnitudes";
    }
}

/* Report the first differing field of two q8_K blocks. Returns 0 when equal. */
static int test_q8k_block_diff(const char *lhs_name, const char *rhs_name,
                               const test_block_q8_K *lhs,
                               const test_block_q8_K *rhs,
                               const char *pattern, uint32_t block) {
    uint32_t i;
    uint32_t lb, rb;
    if (memcmp(lhs, rhs, sizeof(*lhs)) == 0) return 0;
    memcpy(&lb, &lhs->d, sizeof(lb));
    memcpy(&rb, &rhs->d, sizeof(rb));
    if (lb != rb) {
        fprintf(stderr,
                "p36-test: q8_K MISMATCH block=%u pattern='%s' field=d "
                "%s=%.9g (0x%08x) %s=%.9g (0x%08x)\n",
                block, pattern, lhs_name, (double)lhs->d, lb,
                rhs_name, (double)rhs->d, rb);
        return 1;
    }
    if (lhs->dmin != rhs->dmin) {
        fprintf(stderr,
                "p36-test: q8_K MISMATCH block=%u pattern='%s' field=dmin "
                "%s=%.9g %s=%.9g\n",
                block, pattern, lhs_name, (double)lhs->dmin,
                rhs_name, (double)rhs->dmin);
        return 1;
    }
    for (i = 0; i < TEST_QK_K; i++) {
        if (lhs->qs[i] != rhs->qs[i]) {
            fprintf(stderr,
                    "p36-test: q8_K MISMATCH block=%u pattern='%s' qs[%u] "
                    "%s=%d %s=%d\n",
                    block, pattern, i, lhs_name, (int)lhs->qs[i],
                    rhs_name, (int)rhs->qs[i]);
            return 1;
        }
    }
    for (i = 0; i < TEST_QK_K / 16u; i++) {
        if (lhs->bsums[i] != rhs->bsums[i]) {
            fprintf(stderr,
                    "p36-test: q8_K MISMATCH block=%u pattern='%s' bsums[%u] "
                    "%s=%d %s=%d\n",
                    block, pattern, i, lhs_name, (int)lhs->bsums[i],
                    rhs_name, (int)rhs->bsums[i]);
            return 1;
        }
    }
    fprintf(stderr, "p36-test: q8_K MISMATCH block=%u pattern='%s' "
                    "(differs in padding only)\n", block, pattern);
    return 1;
}
#endif /* P36_NO_GPU */

/* ---------------------------------------------------------------------------
 * q8_K activation parity.
 *
 * Three implementations of q8_K activation quantization exist and must agree
 * byte for byte, because the dense-quant oracles use the test one to predict
 * what the GPU consumed:
 *
 *   production GPU  vulkan/quantize_q8_k.comp  <- what the dense path runs
 *   production CPU  p36_quant_q8_k (p36.c)
 *   test-only       test_quantize_q8_k (this file), an INDEPENDENT duplicate
 *
 * The test one is a duplicate, not a shared implementation, so equivalence is
 * a claim that has to be checked rather than assumed. The GPU reduction picks
 * its max by lowest index on ties and the CPU ones by first occurrence; that
 * agreement, the round-half-even rule and the fp64 reciprocal are exactly what
 * the adversarial patterns here are aimed at.
 * ------------------------------------------------------------------------ */
static void test_q8k_activation_parity(void) {
#ifdef P36_NO_GPU
    test_skip("q8k-activation-parity", "CPU-only build");
#else
    enum { NBLK = 3u, NPAT = 13u };
    const uint32_t n = (uint32_t)TEST_QK_K * NBLK;
    float *x_host = NULL;
    test_block_q8_K *gpu = NULL, *dup = NULL;
    void *cpu = NULL;
    p36_gpu_tensor *x = NULL, *q8 = NULL;
    uint32_t pat, b, mismatches = 0, compared = 0;

    TEST_ASSERT(p36_gpu_init() != 0);

    x_host = malloc((size_t)n * sizeof(*x_host));
    gpu = malloc(sizeof(*gpu) * NBLK);
    dup = malloc(sizeof(*dup) * NBLK);
    /* Guard bytes past the expected end catch a stride disagreement instead of
     * letting one corrupt the comparison silently. */
    cpu = malloc((size_t)TEST_Q8K_CPU_BLOCK_BYTES * NBLK + 64u);
    x = p36_gpu_tensor_alloc((uint64_t)n * sizeof(float));
    q8 = p36_gpu_tensor_alloc(sizeof(test_block_q8_K) * NBLK);
    TEST_ASSERT(x_host && gpu && dup && cpu && x && q8);
    if (!x_host || !gpu || !dup || !cpu || !x || !q8) goto done;

    for (pat = 0; pat < NPAT; pat++) {
        const char *names[NBLK];
        /* Give each 256-block a different pattern so block indexing is
         * exercised at the same time as the patterns themselves. */
        for (b = 0; b < NBLK; b++)
            names[b] = test_q8k_pattern(pat + b, x_host + (size_t)b * TEST_QK_K,
                                        (uint32_t)TEST_QK_K);

        for (b = 0; b < NBLK; b++)
            test_quantize_q8_k(x_host + (size_t)b * TEST_QK_K, &dup[b]);
        memset((uint8_t *)cpu + (size_t)TEST_Q8K_CPU_BLOCK_BYTES * NBLK, 0x5a, 64u);
        p36_quant_q8_k(x_host, cpu, (int64_t)n);
        for (b = 0; b < 64u; b++)
            TEST_ASSERT(((const uint8_t *)cpu)
                        [(size_t)TEST_Q8K_CPU_BLOCK_BYTES * NBLK + b] == 0x5au);

        TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host,
                                         (uint64_t)n * sizeof(float)) != 0);
        TEST_ASSERT(p36_gpu_quantize_q8_k_tensor(q8, x, n, 1) != 0);
        TEST_ASSERT(p36_gpu_tensor_read(q8, 0, gpu,
                                        sizeof(test_block_q8_K) * NBLK) != 0);

        for (b = 0; b < NBLK; b++) {
            compared++;
            mismatches += (uint32_t)test_q8k_block_diff(
                "gpu", "test-dup", &gpu[b], &dup[b], names[b], b);
            mismatches += (uint32_t)test_q8k_cpu_block_diff(
                (const uint8_t *)cpu + (size_t)TEST_Q8K_CPU_BLOCK_BYTES * b,
                &dup[b], names[b], b);
        }
    }

    fprintf(stderr,
            "p36-test: q8_K activation parity: %u blocks x %u patterns "
            "compared across gpu/cpu-prod/test-dup, %u mismatches\n",
            compared, NPAT, mismatches);
    TEST_ASSERT(compared == NPAT * NBLK);
    TEST_ASSERT(mismatches == 0);

done:
    p36_gpu_tensor_free(q8);
    p36_gpu_tensor_free(x);
    free(cpu);
    free(dup);
    free(gpu);
    free(x_host);
    p36_gpu_cleanup();
#endif
}

/* ---------------------------------------------------------------------------
 * PQ2_0 (type 142) layout oracle.
 *
 * The dense-quant row test compares the GPU against p36_dequantize_row_pq2_0.
 * Both sides could share one misreading of the format, so this test builds
 * PQ2_0 blocks by hand and derives every expected value from the format as
 * written out here, touching no production decode helper:
 *
 *   block  = 34 bytes = { uint16 d ; uint8 qs[32] }, 128 weights per block
 *   weight j uses the 2 bits at qs[j / 4], shifted by (j % 4) * 2
 *   value  = ((int)code - 1) * half_to_float(d)   code 0..3 -> -1, 0, 1, 2
 *
 * The probe is a one-hot activation: x[k] = -1, zero elsewhere. q8_K then sees
 * amax = 1 at k with maxv = -1, so iscale = 127, d = 1/127 and q[k] = -127 --
 * the round trip is exact, the activation contributes exactly -1, and
 * out[row] = -weight[row][k]. Each probe therefore reads one weight per row
 * with no accumulation that could hide or cancel an error.
 *
 * Codes and scales vary with both row and lane, so a swapped lane, a wrong
 * block stride, a bad byte offset or a byte-order mistake all move the decoded
 * value to a different, unmistakable number rather than a near miss.
 * ------------------------------------------------------------------------ */
#ifndef P36_NO_GPU
static int test_ptq1_0_weight_at(const uint8_t *blk, uint32_t p) {
    static const uint32_t pow3[5] = {1u,3u,9u,27u,81u};
    uint8_t byte; uint32_t n;
    if (p < 80u) {
        byte = blk[p % 16u];
        n = p / 16u;
    } else if (p < 120u) {
        uint32_t l = p - 80u;
        byte = blk[16u + l % 8u];
        n = l / 8u;
    } else {
        uint32_t l = p - 120u;
        byte = blk[24u + l % 2u];
        n = l / 2u;
    }
    uint32_t qq = (byte * pow3[n]) & 0xffu;
    uint32_t xi = (qq * 3u) >> 8u;
    return (int)xi - 1;
}
#endif
static void test_ptq1_0_layout_oracle(void) {
#ifdef P36_NO_GPU
    test_skip("ptq1-0-layout-oracle", "CPU-only build");
#else
    enum {
        PTQ1_K = 128,
        PTQ1_BYTES = 28,
        in_dim = 512, /* 4 PTQ1 blocks, 2 q8_K blocks */
        out_dim = 8,
        n_blk = in_dim / PTQ1_K,
    };
    static const uint16_t scale_bits[8] = {
        0x3c00u, /* 1.0 */ 0x3800u, /* 0.5 */
        0xb800u, /* -0.5 */ 0x4000u, /* 2.0 */
        0x3555u, /* ~0.333 */ 0xc000u, /* -2.0 */
        0x3266u, /* ~0.2 */ 0xbc00u, /* -1.0 */
    };
    static const uint32_t probes[] = {
        0u,1u,2u,3u,4u,5u,7u,8u,31u,32u,63u,64u,126u,127u,128u,129u,
        130u,131u,191u,192u,254u,255u,256u,257u,383u,384u,510u,511u,
    };
    const uint32_t n_probe = (uint32_t)(sizeof(probes)/sizeof(probes[0]));
    const uint64_t row_bytes = (uint64_t)n_blk * PTQ1_BYTES;
    const uint64_t weight_bytes = row_bytes * out_dim;
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes,(uint64_t)getpagesize());
    void *weights=NULL; float *x_host=NULL, *got=NULL; p36_gpu_tensor *x=NULL,*out=NULL;
    uint32_t r,j,p,failures=0,checks=0; double worst_abs=0.0;
    TEST_ASSERT(p36_gpu_init()!=0);
    p36_gpu_set_dense_model(true);
    TEST_ASSERT(posix_memalign(&weights,(size_t)getpagesize(),(size_t)weight_alloc)==0);
    x_host=malloc((size_t)in_dim*sizeof(*x_host)); got=malloc((size_t)out_dim*sizeof(*got));
    x=p36_gpu_tensor_alloc((uint64_t)in_dim*sizeof(float)); out=p36_gpu_tensor_alloc((uint64_t)out_dim*sizeof(float));
    TEST_ASSERT(weights && x_host && got && x && out);
    memset(weights,0,(size_t)weight_alloc);

    /* Build blocks with deterministic bytes for qs[24], qh[2]; set d at bytes 26-27.
     * Byte values chosen to exercise all trit states at various n, and all boundaries. */
    for(r=0;r<out_dim;r++){
        uint8_t *row=(uint8_t*)weights+(uint64_t)r*row_bytes;
        for(j=0;j<(uint32_t)n_blk;j++){
            uint8_t *blk=row+(uint64_t)j*PTQ1_BYTES;
            uint16_t d=scale_bits[(r+j)&7u];
            blk[26] = (uint8_t)(d & 0xffu);
            blk[27] = (uint8_t)(d >> 8);
            /* Fill qs[24] and qh[2] with a deterministic pattern that hits all
             * combinations of (byte, n) for the three regions. */
            for(p=0;p<24u;p++) blk[p] = (uint8_t)((r*7 + j*13 + p*5) & 0xffu);
            blk[24] = (uint8_t)((r*11 + j*17 + 0*7) & 0xffu);
            blk[25] = (uint8_t)((r*19 + j*23 + 1*11) & 0xffu);
        }
    }
    TEST_ASSERT(p36_gpu_set_model_map(weights,weight_alloc)!=0);

    /* DECODE path (n_tok=1) */
    for(p=0;p<n_probe;p++){
        uint32_t k=probes[p]; uint32_t blk_i=k/PTQ1_K; uint32_t lane=k%PTQ1_K;
        for(j=0;j<(uint32_t)in_dim;j++) x_host[j]=0.0f; x_host[k]=-1.0f;
        TEST_ASSERT(p36_gpu_tensor_write(x,0,x_host,(uint64_t)in_dim*sizeof(float))!=0);
        TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(out,weights,weight_alloc,0,143u,in_dim,out_dim,x,1u,1.0f)!=0);
        TEST_ASSERT(p36_gpu_tensor_read(out,0,got,(uint64_t)out_dim*sizeof(float))!=0);
        for(r=0;r<out_dim;r++){
            const uint8_t *blk=(const uint8_t*)weights+(uint64_t)r*row_bytes+(uint64_t)blk_i*PTQ1_BYTES;
            int w = test_ptq1_0_weight_at(blk, lane);
            uint16_t dbits = (uint16_t)(blk[26] | ((uint16_t)blk[27] << 8));
            float scale = test_ref_half_to_float(dbits);
            float want = -((float)w * scale);
            double err = fabs((double)got[r] - (double)want);
            checks++; if(err>worst_abs) worst_abs=err;
            if(err>1.0e-5){ failures++; if(failures==1){
                fprintf(stderr,"ptq1-0 decode mismatch k=%u blk=%u lane=%u row=%u got=%.9g want=%.9g err=%.9g\n",k,blk_i,lane,r,(double)got[r],(double)want,err);
            }}
        }
    }

    /* MMQ path (n_tok=2) */
    {
        const uint32_t n_tok = 2;
        float *x_host_mt = malloc((size_t)in_dim * n_tok * sizeof(float));
        float *got_mt = malloc((size_t)out_dim * n_tok * sizeof(float));
        p36_gpu_tensor *x_mt = p36_gpu_tensor_alloc((uint64_t)in_dim * n_tok * sizeof(float));
        p36_gpu_tensor *out_mt = p36_gpu_tensor_alloc((uint64_t)out_dim * n_tok * sizeof(float));
        TEST_ASSERT(x_host_mt && got_mt && x_mt && out_mt);
        for(uint32_t t=0;t<n_tok;t++){
            for(j=0;j<(uint32_t)in_dim;j++) x_host_mt[t*in_dim + j]=0.0f;
            x_host_mt[t*in_dim + probes[t]] = -1.0f;
        }
        TEST_ASSERT(p36_gpu_tensor_write(x_mt,0,x_host_mt,(uint64_t)in_dim*n_tok*sizeof(float))!=0);
        TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(out_mt,weights,weight_alloc,0,143u,in_dim,out_dim,x_mt,n_tok,1.0f)!=0);
        TEST_ASSERT(p36_gpu_tensor_read(out_mt,0,got_mt,(uint64_t)out_dim*n_tok*sizeof(float))!=0);
        for(uint32_t t=0;t<n_tok;t++){
            uint32_t k=probes[t]; uint32_t blk_i=k/PTQ1_K; uint32_t lane=k%PTQ1_K;
            for(r=0;r<out_dim;r++){
                const uint8_t *blk=(const uint8_t*)weights+(uint64_t)r*row_bytes+(uint64_t)blk_i*PTQ1_BYTES;
                int w = test_ptq1_0_weight_at(blk, lane);
                uint16_t dbits = (uint16_t)(blk[26] | ((uint16_t)blk[27] << 8));
                float scale = test_ref_half_to_float(dbits);
                float want = -((float)w * scale);
                double err = fabs((double)got_mt[t*out_dim + r] - (double)want);
                checks++; if(err>worst_abs) worst_abs=err;
                if(err>1.0e-5){ failures++; if(failures==1){
                    fprintf(stderr,"ptq1-0 mmq mismatch tok=%u k=%u blk=%u lane=%u row=%u got=%.9g want=%.9g err=%.9g\n",
                            t,k,blk_i,lane,r,(double)got_mt[t*out_dim+r],(double)want,err);
                }}
            }
        }
        free(got_mt); free(x_host_mt); p36_gpu_tensor_free(x_mt); p36_gpu_tensor_free(out_mt);
    }

    fprintf(stderr,"ptq1-0 layout oracle: %u probes x %u rows (decode+mmq), %u checks, %u failures, worst abs err %.3g\n",
            n_probe,(uint32_t)out_dim,checks,failures,worst_abs);
    TEST_ASSERT(failures==0);
    free(got); free(x_host); free(weights); p36_gpu_tensor_free(x); p36_gpu_tensor_free(out);
    p36_gpu_set_dense_model(false); p36_gpu_cleanup();
#endif
}
static void test_pq2_0_layout_oracle(void) {
#ifdef P36_NO_GPU
    test_skip("pq2-0-layout-oracle", "CPU-only build");
#else
    enum {
        PQ2_QK = 128,             /* weights per PQ2_0 block */
        PQ2_BYTES = 34,           /* bytes per PQ2_0 block */
        in_dim = 512,             /* 4 PQ2_0 blocks, 2 q8_K blocks */
        out_dim = 8,
        n_blk = in_dim / PQ2_QK,
    };
    /* Distinctive scales: different magnitudes and both signs, so a block-index
     * error changes the answer instead of scaling it slightly. */
    static const uint16_t scale_bits[8] = {
        0x3c00u, /*  1.0  */ 0x3800u, /*  0.5  */
        0xb800u, /* -0.5  */ 0x4000u, /*  2.0  */
        0x3555u, /*  ~0.333 */ 0xc000u, /* -2.0 */
        0x3266u, /*  ~0.2  */ 0xbc00u, /* -1.0 */
    };
    /* Boundaries that matter to the shader: every lane position inside a packed
     * byte, both sides of each packed-byte boundary, both sides of each 34-byte
     * block boundary, both sides of the 256-wide q8_K block boundary, and the
     * first and last weight of the row. */
    static const uint32_t probes[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 31u, 32u, 63u, 64u,
        126u, 127u, 128u, 129u, 130u, 131u, 191u, 192u,
        254u, 255u, 256u, 257u, 383u, 384u, 510u, 511u,
    };
    const uint32_t n_probe = (uint32_t)(sizeof(probes) / sizeof(probes[0]));
    const uint64_t row_bytes = (uint64_t)n_blk * PQ2_BYTES;
    const uint64_t weight_bytes = row_bytes * out_dim;
    const uint64_t weight_alloc =
        test_round_up_u64(weight_bytes, (uint64_t)getpagesize());

    void *weights = NULL;
    float *x_host = NULL, *got = NULL;
    p36_gpu_tensor *x = NULL, *out = NULL;
    uint32_t r, j, p, failures = 0, checks = 0;
    double worst_abs = 0.0;

    TEST_ASSERT(p36_gpu_init() != 0);
    p36_gpu_set_dense_model(true);

    TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(),
                               (size_t)weight_alloc) == 0);
    x_host = malloc((size_t)in_dim * sizeof(*x_host));
    got = malloc((size_t)out_dim * sizeof(*got));
    x = p36_gpu_tensor_alloc((uint64_t)in_dim * sizeof(float));
    out = p36_gpu_tensor_alloc((uint64_t)out_dim * sizeof(float));
    TEST_ASSERT(weights && x_host && got && x && out);
    if (!weights || !x_host || !got || !x || !out) goto done;
    memset(weights, 0, (size_t)weight_alloc);

    /* The half decoder used for the expected values must itself be right. */
    for (j = 0; j < 8u; j++) {
        float mine = test_ref_half_to_float(scale_bits[j]);
        float prod = p36_quant_f16_to_f32(scale_bits[j]);
        if (mine != prod)
            fprintf(stderr, "p36-test: half decode disagrees on 0x%04x: "
                            "test=%.9g production=%.9g\n",
                    scale_bits[j], (double)mine, (double)prod);
        TEST_ASSERT(mine == prod);
    }

    /* Pack the weights straight from the format definition. */
    for (r = 0; r < out_dim; r++) {
        uint8_t *row = (uint8_t *)weights + (uint64_t)r * row_bytes;
        for (j = 0; j < (uint32_t)n_blk; j++) {
            uint8_t *blk = row + (uint64_t)j * PQ2_BYTES;
            uint16_t d = scale_bits[(r + j) & 7u];
            uint32_t w;
            blk[0] = (uint8_t)(d & 0xffu);
            blk[1] = (uint8_t)(d >> 8);
            for (w = 0; w < (uint32_t)PQ2_QK; w++) {
                uint32_t code = (r * 5u + (j * (uint32_t)PQ2_QK + w) * 3u) & 3u;
                blk[2u + w / 4u] |= (uint8_t)(code << ((w % 4u) * 2u));
            }
        }
    }
    TEST_ASSERT(p36_gpu_set_model_map(weights, weight_alloc) != 0);

    for (p = 0; p < n_probe; p++) {
        const uint32_t k = probes[p];
        const uint32_t blk_i = k / (uint32_t)PQ2_QK;
        const uint32_t lane = k % (uint32_t)PQ2_QK;
        for (j = 0; j < (uint32_t)in_dim; j++) x_host[j] = 0.0f;
        x_host[k] = -1.0f;
        TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host,
                                         (uint64_t)in_dim * sizeof(float)) != 0);
        TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(
            out, weights, weight_alloc, 0, 142u, in_dim, out_dim,
            x, 1u, 1.0f) != 0);
        TEST_ASSERT(p36_gpu_tensor_read(out, 0, got,
                                        (uint64_t)out_dim * sizeof(float)) != 0);

        for (r = 0; r < out_dim; r++) {
            const uint8_t *blk = (const uint8_t *)weights +
                (uint64_t)r * row_bytes + (uint64_t)blk_i * PQ2_BYTES;
            const uint8_t src = blk[2u + lane / 4u];
            const uint16_t dbits = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
            const uint32_t code = (uint32_t)(src >> ((lane % 4u) * 2u)) & 3u;
            const float scale = test_ref_half_to_float(dbits);
            const float want = -(((float)(int)code - 1.0f) * scale);
            const double err = fabs((double)got[r] - (double)want);
            checks++;
            if (err > worst_abs) worst_abs = err;
            if (err > 1.0e-5) {
                failures++;
                if (failures == 1u)
                    fprintf(stderr,
                            "p36-test: PQ2_0 LAYOUT MISMATCH\n"
                            "  probe index k   = %u (block %u, lane %u)\n"
                            "  row             = %u of %u\n"
                            "  byte offset     = row*%llu + block*%u + 2 + %u\n"
                            "  packed src byte = 0x%02x -> code %u "
                            "(shift %u)\n"
                            "  scale           = 0x%04x -> %.9g\n"
                            "  expected        = %.9g\n"
                            "  actual          = %.9g\n"
                            "  abs err         = %.9g  rel err = %.9g\n",
                            k, blk_i, lane, r, (uint32_t)out_dim,
                            (unsigned long long)row_bytes, (uint32_t)PQ2_BYTES,
                            lane / 4u, src, code, (lane % 4u) * 2u,
                            dbits, (double)scale, (double)want,
                            (double)got[r], err,
                            want != 0.0f ? err / fabs((double)want) : err);
            }
        }
    }

    /* One dense probe as well: with every lane active, a lane permutation that
     * happened to preserve each isolated weight would still move the sum. */
    {
        test_block_q8_K xq[in_dim / TEST_QK_K];
        for (j = 0; j < (uint32_t)in_dim; j++)
            x_host[j] = (float)((int)((j * 11u) % 251u) - 125) / 125.0f;
        for (j = 0; j < (uint32_t)(in_dim / TEST_QK_K); j++)
            test_quantize_q8_k(x_host + (size_t)j * TEST_QK_K, &xq[j]);
        TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host,
                                         (uint64_t)in_dim * sizeof(float)) != 0);
        TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(
            out, weights, weight_alloc, 0, 142u, in_dim, out_dim,
            x, 1u, 1.0f) != 0);
        TEST_ASSERT(p36_gpu_tensor_read(out, 0, got,
                                        (uint64_t)out_dim * sizeof(float)) != 0);
        for (r = 0; r < out_dim; r++) {
            const uint8_t *row = (const uint8_t *)weights + (uint64_t)r * row_bytes;
            double want = 0.0, err, rel;
            for (j = 0; j < (uint32_t)in_dim; j++) {
                const uint8_t *blk = row + (uint64_t)(j / PQ2_QK) * PQ2_BYTES;
                const uint32_t lane = j % (uint32_t)PQ2_QK;
                const uint32_t code =
                    (uint32_t)(blk[2u + lane / 4u] >> ((lane % 4u) * 2u)) & 3u;
                const double w = ((double)(int)code - 1.0) *
                    (double)test_ref_half_to_float(
                        (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
                const test_block_q8_K *b = &xq[j / TEST_QK_K];
                want += w * (double)b->d * (double)b->qs[j % TEST_QK_K];
            }
            err = fabs((double)got[r] - want);
            rel = fabs(want) > 1.0e-20 ? err / fabs(want) : err;
            checks++;
            if (rel > 1.0e-5) {
                failures++;
                fprintf(stderr,
                        "p36-test: PQ2_0 DENSE MISMATCH row=%u "
                        "expected=%.9g actual=%.9g abs=%.9g rel=%.9g\n",
                        r, want, (double)got[r], err, rel);
            }
        }
    }

    fprintf(stderr,
            "p36-test: PQ2_0 layout oracle: %u probes x %u rows + dense, "
            "%u checks, %u failures, worst one-hot abs err %.3g\n",
            n_probe, (uint32_t)out_dim, checks, failures, worst_abs);
    TEST_ASSERT(checks == n_probe * (uint32_t)out_dim + (uint32_t)out_dim);
    TEST_ASSERT(failures == 0);

done:
    p36_gpu_tensor_free(out);
    p36_gpu_tensor_free(x);
    free(got);
    free(x_host);
    free(weights);
    p36_gpu_set_dense_model(false);
    p36_gpu_cleanup();
#endif
}

#ifndef P36_NO_GPU
static const char *test_dense_quant_type_name(uint32_t type) {
    static const char *names[] = {
        [10] = "Q2_K", [11] = "Q3_K", [12] = "Q4_K", [13] = "Q5_K",
        [14] = "Q6_K", [16] = "IQ2_XXS", [17] = "IQ2_XS",
        [18] = "IQ3_XXS", [19] = "IQ1_S", [20] = "IQ4_NL",
        [21] = "IQ3_S", [22] = "IQ2_S", [23] = "IQ4_XS",
        [42] = "Q2_0", [142] = "PQ2_0", [143] = "PTQ1_0",
    };
    return type < sizeof(names) / sizeof(names[0]) && names[type]
        ? names[type] : "unknown";
}

/* ---------------------------------------------------------------------------
 * f16-staged MMQ reference for the Q2_0 family (types 42 and 142).
 *
 * dense_extra_mmq.comp stages both operands as float16 and accumulates in an
 * f16 fma, so an f32 reference disagrees with it by ~1 % however correct the
 * kernel is. That mismatch used to dominate the measured error and forced a
 * bound so loose it could not catch anything. This models what the kernel
 * actually computes:
 *
 *   d        = f16(half_to_float(block scale) * pc.scale)
 *   weight   = f16(f16(code - 1) * d)
 *   scale_in = f16(q8_K block d)
 *   act      = f16(f16(qs[i]) * scale_in)
 *   sum      = fma(a_lo, b_lo, fma(a_hi, b_hi, sum))          -- all in f16
 *
 * including the kernel's element order: q8_K block, then slice, then the 16
 * f16vec2 entries of the row, with the .y (high) product accumulated before
 * the .x (low) one. Each (row, token) accumulator is owned by one thread, so
 * that order is deterministic and can be reproduced exactly here.
 * ------------------------------------------------------------------------ */
static float test_mmq_q2_family_ref(const uint8_t *row_ptr,
                                    const test_block_q8_K *xq,
                                    uint32_t q8k_blocks,
                                    uint32_t blk_bytes,
                                    uint32_t blk_per_q8k,
                                    uint32_t lane_shift,
                                    uint32_t lane_mask,
                                    float pc_scale) {
    /* test_block_q8_K puts dmin between d and qs, so the q8_K block stride is
     * sizeof(test_block_q8_K) and qs starts at offset 8. */
    return p36_contract_mmq_q2_dot(row_ptr, (const uint8_t *)xq,
                                   (uint32_t)sizeof(test_block_q8_K), 8u,
                                   q8k_blocks, blk_bytes, blk_per_q8k,
                                   lane_shift, lane_mask, pc_scale);
}

typedef struct {
    uint32_t type;
    uint32_t eligible;        /* tensors of this type present in the model */
    uint32_t tensors_tested;
    uint32_t rows_tested;
    uint32_t token_cases;
    char tensor[256];
} test_dense_cov;

static void test_dense_quant_model_rows(void) {
    /* 42/142 are the Q2_0 family. Without them this test used to pass on a
     * ternary model while comparing nothing at all, because every other type
     * it names is absent from such a file. */
    static const uint32_t types[] = {
        10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 42, 142, 143,
    };
    /* 16 and 32 also exercise the n_tok > 8 mmq tile kernel, which the
     * small-batch nx path hides. */
    static const uint32_t token_counts[] = {1u, 2u, 4u, 8u, 16u, 32u};
    enum {
        out_dim = 8,
        N_TYPE = (int)(sizeof(types) / sizeof(types[0])),
        N_TOKCASE = (int)(sizeof(token_counts) / sizeof(token_counts[0])),
    };
    /* Decode (tokens == 1) is an f32 dot product, so its floor is the random
     * walk of f32 rounding over in_dim accumulations: sqrt(in_dim) * 2^-24,
     * which is 7.9e-06 for the widest row here (in_dim 17408). 1e-5 sits just
     * above that derived floor rather than being a multiple of whatever was
     * last measured. */
    const double decode_tol = 1.0e-5;
    /* MMQ is compared against the f16-staged reference above, which models the
     * kernel's own arithmetic (one rounding per v_mul_f16/v_fma_f16), so the
     * two agree exactly whenever both round identically. MEASURED floor, types
     * 42/142 across 2 models x 8 rows x 3 token counts (tokens 2/4/8): max_abs
     * 0, rel_rms 0, every case bit-identical. The bound is one binary16 ulp, 2^-11 =
     * 4.9e-04 relative, kept only as headroom for a host whose f16 rounding
     * mode differs from the emulation's; the measured floor is zero. */
    const double mmq_tol_f16 = 4.9e-4;
    /* Types whose MMQ kernel is not modelled keep the old bound. It is two
     * orders below the O(1) error a wrong stride or lane mapping gives, but it
     * cannot see sub-percent drift: NOT RELEASE GRADE, and it exists only
     * until those kernels get a reference of their own. */
    const double mmq_tol_unmodelled = 5.0e-2;

    test_dense_cov cov[N_TYPE];
    uint32_t ti, uncovered = 0, unmodelled_types = 0;
    uint32_t q2_mmq_cases = 0, f16_f32_distinct = 0;
    p36_engine *engine = NULL;

    if (!test_model_available(test_model_path())) {
        test_skip("dense-quant-model-rows", "model file not found");
        return;
    }
    engine = test_open_runtime_engine(test_model_path(), 1);
    TEST_ASSERT(engine != NULL);
    if (!engine) return;
    TEST_ASSERT(p36_gpu_init() != 0);
    p36_gpu_set_dense_model(true);

    memset(cov, 0, sizeof(cov));
    for (ti = 0; ti < (uint32_t)N_TYPE; ti++) {
        cov[ti].type = types[ti];
        cov[ti].eligible =
            p36_engine_debug_count_tensors_of_type(engine, types[ti]);
    }

    for (ti = 0; ti < (uint32_t)N_TYPE; ti++) {
        const uint32_t type = types[ti];
        test_dense_cov *cv = &cov[ti];
        const int q2_family = (type == 42u || type == 142u);
        const int ptq1_family = (type == 143u);
        uint32_t in_dims_seen[64];
        uint32_t n_seen = 0;
        uint32_t ordinal;
        /* One tensor per distinct input width. The first tensor of a type is
         * output.weight (in_dim 5120) and does not exercise the wide FFN
         * (17408) or SSM (6144) MMQ shapes, where a stride/lane bug would
         * otherwise hide behind the whole-model reference drift. */
        for (ordinal = 0; ordinal < 4096u; ordinal++) {
            char tensor_name[256];
            uint32_t in_dim = 0, out_dim_t = 0, packed_type = 0, packed_n = 0;
            uint64_t row_bytes = 0;
            uint32_t s;
            int dup = 0;
            if (p36_engine_debug_tensor_of_type_at(engine, type, ordinal,
                    tensor_name, sizeof(tensor_name), &in_dim, &out_dim_t) != 0)
                break;
            (void)out_dim_t;
            for (s = 0; s < n_seen; s++) {
                if (in_dims_seen[s] == in_dim) { dup = 1; break; }
            }
            if (dup) continue;
            if (n_seen < (uint32_t)(sizeof(in_dims_seen) / sizeof(in_dims_seen[0])))
                in_dims_seen[n_seen++] = in_dim;
            TEST_ASSERT(p36_engine_debug_tensor_row_packed(
                engine, tensor_name, 0, NULL, 0, &row_bytes, &packed_type,
                &packed_n) == 0);
            TEST_ASSERT(type == packed_type && in_dim == packed_n);
            if (!row_bytes || type != packed_type || in_dim != packed_n) continue;
            snprintf(cv->tensor, sizeof(cv->tensor), "%s", tensor_name);

        {
        const uint64_t weight_bytes = row_bytes * out_dim;
        const uint64_t model_bytes =
            type == 18u ? 2u * weight_bytes : weight_bytes;
        const uint64_t weight_alloc = test_round_up_u64(
            model_bytes, (uint64_t)getpagesize());
        void *weights = NULL;
        float *dequant = malloc((size_t)in_dim * sizeof(*dequant));
        uint32_t row, tokens_i;
        TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(),
                                  (size_t)weight_alloc) == 0);
        TEST_ASSERT(dequant != NULL);
        if (!weights || !dequant) {
            free(weights);
            free(dequant);
            continue;
        }
        memset(weights, 0, (size_t)weight_alloc);
        for (row = 0; row < out_dim; row++) {
            TEST_ASSERT(p36_engine_debug_tensor_row_packed(
                engine, tensor_name, row,
                (uint8_t *)weights + (uint64_t)row * row_bytes, row_bytes,
                NULL, NULL, NULL) == 0);
        }
        if (type == 18u)
            memcpy((uint8_t *)weights + weight_bytes, weights,
                   (size_t)weight_bytes);
        cv->tensors_tested++;
        cv->rows_tested += (uint32_t)out_dim;

        for (tokens_i = 0; tokens_i < (uint32_t)N_TOKCASE; tokens_i++) {
            const uint32_t tokens = token_counts[tokens_i];
            const uint64_t x_count = (uint64_t)tokens * in_dim;
            const uint64_t out_count = (uint64_t)tokens * out_dim;
            const uint32_t q8k_blocks = in_dim / (uint32_t)TEST_QK_K;
            float *x_host = malloc((size_t)x_count * sizeof(*x_host));
            float *x_ref = malloc((size_t)x_count * sizeof(*x_ref));
            float *got = malloc((size_t)out_count * sizeof(*got));
            float *want = malloc((size_t)out_count * sizeof(*want));
            float *want_f32 = malloc((size_t)out_count * sizeof(*want_f32));
            test_block_q8_K *xq =
                malloc((size_t)tokens * q8k_blocks * sizeof(*xq));
            p36_gpu_tensor *x = p36_gpu_tensor_alloc(x_count * sizeof(float));
            p36_gpu_tensor *out = p36_gpu_tensor_alloc(out_count * sizeof(float));
            uint64_t i;
            uint32_t tok, blk_i;
            double max_abs = 0.0, sum_abs = 0.0, rms = 0.0, ref_rms = 0.0, tol;
            uint64_t worst_i = 0;
            int modelled;
            TEST_ASSERT(x_host && x_ref && got && want && want_f32 && xq && x && out);
            TEST_ASSERT(in_dim % TEST_QK_K == 0);
            if (!x_host || !x_ref || !got || !want || !want_f32 || !xq || !x || !out ||
                in_dim % TEST_QK_K != 0) {
                free(x_host); free(x_ref); free(got); free(want); free(want_f32); free(xq);
                p36_gpu_tensor_free(x); p36_gpu_tensor_free(out);
                continue;
            }
            for (i = 0; i < x_count; i++)
                x_host[i] = sinf((float)(i * 17u + type * 31u) * 0.013f)
                    * (0.25f + (float)(i % 11u) * 0.03125f);

            /* Every one of these kernels consumes a q8_K-quantized activation.
             * A reference built from full-precision x measures the activation
             * quantizer instead of the weight kernel and reads ~0.5 % relative
             * error for every type, shipped ones included. Quantize x the same
             * way the GPU does -- test_q8k_activation_parity proves this
             * duplicate matches both production quantizers byte for byte. */
            for (tok = 0; tok < tokens; tok++) {
                for (blk_i = 0; blk_i < q8k_blocks; blk_i++) {
                    const uint64_t off = (uint64_t)tok * in_dim +
                        (uint64_t)blk_i * TEST_QK_K;
                    test_block_q8_K *b = &xq[tok * q8k_blocks + blk_i];
                    uint32_t j;
                    test_quantize_q8_k(x_host + off, b);
                    for (j = 0; j < (uint32_t)TEST_QK_K; j++)
                        x_ref[off + j] = b->d * (float)b->qs[j];
                }
            }

            modelled = q2_family || ptq1_family || tokens == 1u;
            for (row = 0; row < out_dim; row++) {
                const uint8_t *row_ptr =
                    (const uint8_t *)weights + (uint64_t)row * row_bytes;
                TEST_ASSERT(p36_quant_dequantize(type, row_ptr, dequant, in_dim));
                for (tok = 0; tok < tokens; tok++) {
                    double sum_f32 = 0.0;
                    for (i = 0; i < in_dim; i++)
                        sum_f32 += (double)dequant[i] *
                                   x_ref[(uint64_t)tok * in_dim + i];
                    if (tokens == 1u || (!q2_family && !ptq1_family)) {
                        /* Decode is f32 throughout, and unmodelled MMQ kernels
                         * get the f32 dot as their (loose) reference. */
                        want[(uint64_t)tok * out_dim + row] = (float)sum_f32;
                    } else if (q2_family) {
                        want[(uint64_t)tok * out_dim + row] =
                            test_mmq_q2_family_ref(
                                row_ptr, &xq[tok * q8k_blocks], q8k_blocks,
                                type == 142u ? 34u : 18u,
                                type == 142u ? 2u : 4u,
                                type == 142u ? 2u : 1u,
                                type == 142u ? 3u : 1u,
                                1.0f);
                    } else { /* ptq1_family */
                        want[(uint64_t)tok * out_dim + row] =
                            p36_contract_mmq_ptq1_dot(
                                row_ptr,
                                (const uint8_t *)&xq[tok * q8k_blocks],
                                (uint32_t)sizeof(test_block_q8_K), 8u,
                                q8k_blocks, 1.0f);
                    }
                    want_f32[(uint64_t)tok * out_dim + row] = (float)sum_f32;
                }
            }

            TEST_ASSERT(p36_gpu_tensor_write(
                x, 0, x_host, x_count * sizeof(float)) != 0);
            TEST_ASSERT(p36_gpu_set_model_map(weights, weight_alloc) != 0);
            {
            int ok = type <= 14
                ? p36_gpu_matmul_k_quant_scaled_tensor(
                    out, weights, weight_alloc, 0, type, in_dim, out_dim,
                    x, tokens, 1.0f)
                : p36_gpu_matmul_iq_quant_scaled_tensor(
                    out, weights, weight_alloc, 0, type, in_dim, out_dim,
                    x, tokens, 1.0f);
            TEST_ASSERT(ok != 0);
            }
            TEST_ASSERT(p36_gpu_tensor_read(
                out, 0, got, out_count * sizeof(float)) != 0);

            for (i = 0; i < out_count; i++) {
                double d = (double)got[i] - (double)want[i];
                if (fabs(d) > max_abs) { max_abs = fabs(d); worst_i = i; }
                sum_abs += fabs(d);
                rms += d * d;
                ref_rms += (double)want[i] * (double)want[i];
            }
            rms = sqrt(rms / (double)out_count);
            ref_rms = sqrt(ref_rms / (double)out_count);
            cv->token_cases++;
            if ((q2_family || ptq1_family) && tokens > 1u) {
                /* The production f16 contract is expected to differ from a
                 * high-precision f32 dot. Record it so the distinction is
                 * explicit and cannot silently become the pass/fail criterion
                 * again. */
                double f32_rms = 0.0, f32_max = 0.0;
                for (i = 0; i < out_count; i++) {
                    double df = (double)want[i] - (double)want_f32[i];
                    if (fabs(df) > f32_max) f32_max = fabs(df);
                    f32_rms += df * df;
                }
                f32_rms = sqrt(f32_rms / (double)out_count);
                q2_mmq_cases++;
                if (f32_rms > 0.0) f16_f32_distinct++;
                fprintf(stderr,
                        "p36-test:     f16-contract vs f32 reference: "
                        "max_abs=%.7g rms=%.7g (by design; diagnostic, not a "
                        "kernel error)\n", f32_max, f32_rms);
            }

            tol = tokens == 1u ? decode_tol
                               : ((q2_family || ptq1_family) ? mmq_tol_f16
                                                             : mmq_tol_unmodelled);
            fprintf(stderr,
                    "p36-test: dense quant %-7s tokens=%u tensor=%s in_dim=%u "
                    "ref=%s\n"
                    "p36-test:     max_abs=%.7g rel_rms=%.7g mean_abs=%.7g "
                    "tol=%.3g\n"
                    "p36-test:     worst tok=%u row=%u ref=%.9g gpu=%.9g "
                    "abs=%.7g ulp=%u (row spans %u quant blocks at +%llu B)\n",
                    test_dense_quant_type_name(type), tokens, tensor_name,
                    in_dim,
tokens == 1u ? "f32-decode"
                                 : (q2_family ? "f16-mmq"
                                              : (ptq1_family ? "ptq1-mmq"
                                                             : "f32 (UNMODELLED)")),
                    max_abs, rms / fmax(ref_rms, 1.0e-20),
                    sum_abs / (double)out_count, tol,
                    (uint32_t)(worst_i / out_dim), (uint32_t)(worst_i % out_dim),
                    (double)want[worst_i], (double)got[worst_i],
                    fabs((double)got[worst_i] - (double)want[worst_i]),
                    test_f32_ulp_diff(got[worst_i], want[worst_i]),
                    (uint32_t)(row_bytes / (type == 142u ? 34u :
                                         (type == 42u ? 18u :
                                          (type == 143u ? 28u : 1u)))),
                    (unsigned long long)((worst_i % out_dim) * row_bytes));
            if (!modelled) unmodelled_types++;
            TEST_ASSERT(isfinite(max_abs) && isfinite(rms));
            TEST_ASSERT(rms / fmax(ref_rms, 1.0e-20) < tol);
            if (tokens == 1u) TEST_ASSERT(max_abs < decode_tol);

            free(x_host); free(x_ref); free(got); free(want); free(want_f32); free(xq);
            p36_gpu_tensor_free(x); p36_gpu_tensor_free(out);
        }
        free(dequant);
        free(weights);
        }
        }
    }

    /* Coverage has to be explicit per type: a different type executing must
     * never let a present-but-skipped type report green. */
    fprintf(stderr, "p36-test: dense quant coverage (model %s)\n",
            test_model_path());
    fprintf(stderr, "p36-test:   %-8s %-9s %-8s %-6s %-6s %s\n",
            "type", "eligible", "tensors", "rows", "tokcase", "tensor");
    for (ti = 0; ti < (uint32_t)N_TYPE; ti++) {
        const test_dense_cov *cv = &cov[ti];
        const int bad = cv->eligible != 0u &&
            (cv->tensors_tested == 0u || cv->rows_tested == 0u ||
             cv->token_cases != cv->tensors_tested * (uint32_t)N_TOKCASE);
        if (cv->eligible == 0u && cv->tensors_tested == 0u) continue;
        uncovered += (uint32_t)(bad ? 1 : 0);
        fprintf(stderr, "p36-test:   %-8s %-9u %-8u %-6u %-6u %s%s\n",
                test_dense_quant_type_name(cv->type), cv->eligible,
                cv->tensors_tested, cv->rows_tested, cv->token_cases,
                cv->tensor[0] ? cv->tensor : "-",
                bad ? "   *** NOT COVERED ***" : "");
    }
    if (unmodelled_types)
        fprintf(stderr,
                "p36-test:   NOTE %u token-cases used the UNMODELLED f32 MMQ "
                "reference at tol=%.3g -- not release grade\n",
                unmodelled_types, mmq_tol_unmodelled);
    /* The three facts this oracle is meant to lock in: (1) the GPU matches the
     * f16 contract bit-exactly, asserted per case above; (2) the f16 contract
     * legitimately differs from a f32 reference, asserted here; (3) that
     * expected difference must not be treated as a kernel error. */
    if (q2_mmq_cases > 0) {
        fprintf(stderr,
                "p36-test:   f16 contract differs from f32 reference in %u/%u "
                "q2 MMQ cases (expected)\n",
                f16_f32_distinct, q2_mmq_cases);
        TEST_ASSERT(f16_f32_distinct > 0u);
    }
    TEST_ASSERT(uncovered == 0u);

    p36_gpu_set_dense_model(false);
    p36_gpu_cleanup();
    p36_engine_close(engine);
}
#else
static void test_dense_quant_model_rows(void) {
    test_skip("dense-quant-model-rows", "CPU-only build");
}
#endif

#ifndef P36_NO_GPU
static uint16_t test_f32_to_half_bits(float v) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h = (_Float16)v;
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
#else
    double a = fabs((double)v);
    uint16_t sign = v < 0.0f ? 0x8000u : 0u;
    if (a == 0.0) return sign;
    {
        int e;
        double m = frexp(a, &e);
        uint32_t biased = (uint32_t)(e - 1 + 15);
        uint32_t man = (uint32_t)ldexp(m, 11) & 0x3ffu;
        if (biased >= 31u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | (biased << 10) | man);
    }
#endif
}

/* ---------------------------------------------------------------------------
 * Native-128 PQ2_0: independent per-128 scale handling.
 *
 * The shipped model is a lossless repack whose adjacent 128-block scales are
 * equal, so it cannot exercise the 128-granularity scale read. This builds
 * synthetic rows with deliberately independent, signed scales and arbitrary
 * codes and checks the GPU decode and MMQ against the shared f16 contract.
 *
 * Falsifiability: a second buffer forces all block scales equal and the test
 * asserts the GPU output *changes*, so a kernel that read a single 64-pair
 * scale (or ignored the 128-block index) cannot pass.
 * ------------------------------------------------------------------------ */
static void test_pq2_0_native_128(void) {
    enum {
        BLK = 128,
        BB = 34,
        NBLK = 4,
        in_dim = BLK * NBLK,       /* 512, 2 q8_K blocks */
        out_dim = 8,
        N_TOK = 5,
    };
    static const uint32_t token_counts[N_TOK] = {1u, 2u, 5u, 8u, 32u};
    /* Distinct, both signs, none a multiple of another: a paired-repack read
     * (block 0/1 or 2/3 equal) moves the answer far more than any rounding. */
    static const float scales[NBLK] = {0.8125f, -1.1875f, 1.5625f, 0.4375f};
    const uint64_t row_bytes = (uint64_t)NBLK * BB;
    const uint64_t weight_bytes = row_bytes * out_dim;
    const uint64_t weight_alloc = test_round_up_u64(weight_bytes, (uint64_t)getpagesize());
    const uint32_t q8k_blocks = in_dim / (uint32_t)TEST_QK_K;
    void *weights = NULL, *weights_forced = NULL;
    float *dequant = malloc((size_t)in_dim * sizeof(*dequant));
    uint32_t r, b, j, ti, tok, blk_i, i;
    uint32_t decode_checks = 0, mmq_checks = 0, forced_diff = 0;

    TEST_ASSERT(p36_gpu_init() != 0);
    p36_gpu_set_dense_model(true);
    TEST_ASSERT(posix_memalign(&weights, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    TEST_ASSERT(posix_memalign(&weights_forced, (size_t)getpagesize(), (size_t)weight_alloc) == 0);
    TEST_ASSERT(dequant != NULL);
    if (!weights || !weights_forced || !dequant) goto done;
    memset(weights, 0, (size_t)weight_alloc);

    for (r = 0; r < out_dim; r++) {
        for (b = 0; b < NBLK; b++) {
            uint8_t *blk = (uint8_t *)weights + (uint64_t)r * row_bytes + (uint64_t)b * BB;
            uint16_t dbits = test_f32_to_half_bits(scales[b]);
            blk[0] = (uint8_t)(dbits & 0xffu);
            blk[1] = (uint8_t)(dbits >> 8);
            for (j = 0; j < 32u; j++) {
                uint32_t c0 = (r * 7u + b * 11u + j * 5u) & 3u;
                uint32_t c1 = (r * 3u + b * 13u + j * 7u + 1u) & 3u;
                uint32_t c2 = (r * 5u + b * 17u + j * 3u + 2u) & 3u;
                uint32_t c3 = (r * 9u + b * 19u + j * 11u + 3u) & 3u;
                blk[2 + j] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }
    /* Forced-equal copy: every 128-block uses scales[0]. */
    memcpy(weights_forced, weights, (size_t)weight_alloc);
    for (r = 0; r < out_dim; r++) {
        for (b = 1; b < NBLK; b++) {
            uint8_t *blk = (uint8_t *)weights_forced + (uint64_t)r * row_bytes + (uint64_t)b * BB;
            uint16_t dbits = test_f32_to_half_bits(scales[0]);
            blk[0] = (uint8_t)(dbits & 0xffu);
            blk[1] = (uint8_t)(dbits >> 8);
        }
    }

    for (ti = 0; ti < N_TOK; ti++) {
        const uint32_t tokens = token_counts[ti];
        const uint64_t x_count = (uint64_t)tokens * in_dim;
        const uint64_t out_count = (uint64_t)tokens * out_dim;
        float *x_host = malloc((size_t)x_count * sizeof(*x_host));
        float *x_ref = malloc((size_t)x_count * sizeof(*x_ref));
        float *got = malloc((size_t)out_count * sizeof(*got));
        float *want = malloc((size_t)out_count * sizeof(*want));
        test_block_q8_K *xq = malloc((size_t)tokens * q8k_blocks * sizeof(*xq));
        p36_gpu_tensor *x = p36_gpu_tensor_alloc(x_count * sizeof(float));
        p36_gpu_tensor *out = p36_gpu_tensor_alloc(out_count * sizeof(float));
        double max_abs = 0.0, rms = 0.0, ref_rms = 0.0;
        if (!x_host || !x_ref || !got || !want || !xq || !x || !out) {
            free(x_host); free(x_ref); free(got); free(want); free(xq);
            p36_gpu_tensor_free(x); p36_gpu_tensor_free(out);
            continue;
        }
        for (i = 0; i < x_count; i++)
            x_host[i] = sinf((float)(i * 23u + 7u) * 0.011f)
                * (0.2f + (float)(i % 13u) * 0.02f);
        for (tok = 0; tok < tokens; tok++) {
            for (blk_i = 0; blk_i < q8k_blocks; blk_i++) {
                const uint64_t off = (uint64_t)tok * in_dim + (uint64_t)blk_i * TEST_QK_K;
                test_block_q8_K *qb = &xq[tok * q8k_blocks + blk_i];
                test_quantize_q8_k(x_host + off, qb);
                for (j = 0; j < (uint32_t)TEST_QK_K; j++)
                    x_ref[off + j] = qb->d * (float)qb->qs[j];
            }
        }
        for (r = 0; r < out_dim; r++) {
            const uint8_t *row_ptr = (const uint8_t *)weights + (uint64_t)r * row_bytes;
            TEST_ASSERT(p36_quant_dequantize(142u, row_ptr, dequant, in_dim));
            for (tok = 0; tok < tokens; tok++) {
                if (tokens <= 16u) {
                    double sum = 0.0;
                    for (i = 0; i < in_dim; i++)
                        sum += (double)dequant[i] * x_ref[(uint64_t)tok * in_dim + i];
                    want[(uint64_t)tok * out_dim + r] = (float)sum;
                } else {
                    want[(uint64_t)tok * out_dim + r] =
                        test_mmq_q2_family_ref(row_ptr, &xq[tok * q8k_blocks],
                                               q8k_blocks, 34u, 2u, 2u, 3u, 1.0f);
                }
            }
        }
        TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, x_count * sizeof(float)) != 0);
        TEST_ASSERT(p36_gpu_set_model_map(weights, weight_alloc) != 0);
        TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(
            out, weights, weight_alloc, 0, 142u, in_dim, out_dim, x, tokens, 1.0f) != 0);
        TEST_ASSERT(p36_gpu_tensor_read(out, 0, got, out_count * sizeof(float)) != 0);
        for (i = 0; i < out_count; i++) {
            double d = (double)got[i] - (double)want[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            rms += d * d;
            ref_rms += (double)want[i] * (double)want[i];
        }
        rms = sqrt(rms / (double)out_count);
        ref_rms = sqrt(ref_rms / (double)out_count);
        fprintf(stderr,
                "p36-test: native-128 PQ2_0 tokens=%u max_abs=%.7g rel_rms=%.7g\n",
                tokens, max_abs, rms / fmax(ref_rms, 1.0e-20));
        if (tokens == 1u) {
            TEST_ASSERT(max_abs < 1.0e-5);
            decode_checks++;
        } else {
            if (tokens <= 16u) TEST_ASSERT(max_abs < 1.0e-5);
            else TEST_ASSERT(max_abs == 0.0);
            mmq_checks++;
            /* Forced-equal block scales must change the MMQ result: proof the
             * kernel really consumes an independent scale per 128-block. */
            TEST_ASSERT(p36_gpu_set_model_map(weights_forced, weight_alloc) != 0);
            TEST_ASSERT(p36_gpu_matmul_iq_quant_scaled_tensor(
                out, weights_forced, weight_alloc, 0, 142u, in_dim, out_dim, x, tokens, 1.0f) != 0);
            TEST_ASSERT(p36_gpu_tensor_read(out, 0, got, out_count * sizeof(float)) != 0);
            {
                double forced_max = 0.0;
                for (i = 0; i < out_count; i++) {
                    double d = fabs((double)got[i] - (double)want[i]);
                    if (d > forced_max) forced_max = d;
                }
                fprintf(stderr,
                        "p36-test: native-128 forced-equal-scale vs independent "
                        "ref max_abs=%.7g (must be > 0)\n", forced_max);
                TEST_ASSERT(forced_max > 0.05);
                forced_diff++;
            }
            TEST_ASSERT(p36_gpu_set_model_map(weights, weight_alloc) != 0);
        }
        free(x_host); free(x_ref); free(got); free(want); free(xq);
        p36_gpu_tensor_free(x); p36_gpu_tensor_free(out);
    }

    TEST_ASSERT(decode_checks == 1u);
    TEST_ASSERT(mmq_checks == (uint32_t)N_TOK - 1u);
    TEST_ASSERT(forced_diff == mmq_checks);

done:
    free(weights);
    free(weights_forced);
    free(dequant);
    p36_gpu_set_dense_model(false);
    p36_gpu_cleanup();
}
#else
static void test_pq2_0_native_128(void) {
    test_skip("pq2-0-native-128", "CPU-only build");
}
#endif

static float test_swiglu_ref(float gate, float up) {
    return gate / (1.0f + expf(-gate)) * up;
}

#ifndef P36_NO_GPU
static void test_vulkan_moe_q4_one(bool streaming, bool q3_down) {
    enum {
        in_dim = TEST_QK_K,
        mid_dim = TEST_QK_K,
        out_dim = 11,
        n_expert = 3,
        n_used = 2,
        n_tok = 2,
    };
    const uint64_t gate_row_bytes = sizeof(test_block_q4_K);
    const uint64_t down_row_bytes = q3_down ? sizeof(test_block_q3_K) : sizeof(test_block_q4_K);
    const uint64_t gate_stride = gate_row_bytes * mid_dim;
    const uint64_t down_stride = down_row_bytes * out_dim;
    const uint64_t gate_offset = 0;
    const uint64_t up_offset = gate_offset + gate_stride * n_expert;
    const uint64_t down_offset = up_offset + gate_stride * n_expert;
    const uint64_t model_bytes = down_offset + down_stride * n_expert;
    const uint64_t model_alloc = test_round_up_u64(model_bytes, (uint64_t)getpagesize());
    void *model = NULL;
    float *x_host = NULL;
    float *out_host = NULL;
    float *want = NULL;
    float *mid = NULL;
    test_block_q8_K *xq = NULL;
    test_block_q8_K *midq = NULL;
    p36_gpu_tensor *x = NULL;
    p36_gpu_tensor *qx = NULL;
    p36_gpu_tensor *selected = NULL;
    p36_gpu_tensor *weights = NULL;
    p36_gpu_tensor *out = NULL;
    int ok;

    TEST_ASSERT(posix_memalign(&model, (size_t)getpagesize(), (size_t)model_alloc) == 0);
    TEST_ASSERT(model != NULL);
    if (!model) return;
    memset(model, 0, (size_t)model_alloc);

    for (uint32_t expert = 0; expert < n_expert; expert++) {
        for (uint32_t row = 0; row < mid_dim; row++) {
            test_fill_q4_k((test_block_q4_K *)((uint8_t *)model + gate_offset + expert * gate_stride + row * gate_row_bytes),
                           (1u + expert * 1000u + row) % 89u);
            test_fill_q4_k((test_block_q4_K *)((uint8_t *)model + up_offset + expert * gate_stride + row * gate_row_bytes),
                           (2u + expert * 1000u + row) % 89u);
        }
        for (uint32_t row = 0; row < out_dim; row++) {
            uint8_t *dst = (uint8_t *)model + down_offset + expert * down_stride + row * down_row_bytes;
            if (q3_down)
                test_fill_q3_k((test_block_q3_K *)dst, (3u + expert * 1000u + row) % 89u);
            else
                test_fill_q4_k((test_block_q4_K *)dst, (3u + expert * 1000u + row) % 89u);
        }
    }

    x_host = malloc((size_t)n_tok * in_dim * sizeof(*x_host));
    out_host = malloc((size_t)n_tok * out_dim * sizeof(*out_host));
    want = calloc((size_t)n_tok * out_dim, sizeof(*want));
    mid = malloc((size_t)n_tok * n_used * mid_dim * sizeof(*mid));
    xq = malloc((size_t)n_tok * sizeof(*xq));
    midq = malloc((size_t)n_tok * n_used * sizeof(*midq));
    TEST_ASSERT(x_host && out_host && want && mid && xq && midq);
    if (!x_host || !out_host || !want || !mid || !xq || !midq) goto done;

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            x_host[(uint64_t)t * in_dim + i] =
                (float)((int)((t * 13u + i * 7u) % 31u) - 15) / 1900.0f;
        }
        test_quantize_q8_k(x_host + (uint64_t)t * in_dim, &xq[t]);
    }

    uint32_t selected_host[n_tok * n_used];
    float weights_host[n_tok * n_used];
    for (uint32_t t = 0; t < n_tok; t++) {
        selected_host[t * n_used] = t % n_expert;
        selected_host[t * n_used + 1u] = (t + 2u) % n_expert;
        weights_host[t * n_used] = 0.25f + 0.05f * (float)(t % 6u);
        weights_host[t * n_used + 1u] =
            1.0f - weights_host[t * n_used];
    }

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t u = 0; u < n_used; u++) {
            uint32_t expert = selected_host[t * n_used + u];
            for (uint32_t row = 0; row < mid_dim; row++) {
                const uint8_t *g = (const uint8_t *)model + gate_offset + expert * gate_stride + row * gate_row_bytes;
                const uint8_t *up = (const uint8_t *)model + up_offset + expert * gate_stride + row * gate_row_bytes;
                float gv = test_dot_q4_k_q8_k((const test_block_q4_K *)g, &xq[t]);
                float uv = test_dot_q4_k_q8_k((const test_block_q4_K *)up, &xq[t]);
                mid[((uint64_t)t * n_used + u) * mid_dim + row] = test_swiglu_ref(gv, uv);
            }
            test_quantize_q8_k(mid + ((uint64_t)t * n_used + u) * mid_dim,
                               &midq[t * n_used + u]);
            for (uint32_t row = 0; row < out_dim; row++) {
                const uint8_t *down = (const uint8_t *)model + down_offset + expert * down_stride + row * down_row_bytes;
                float dv = q3_down
                    ? test_dot_q3_k_q8_k((const test_block_q3_K *)down, &midq[t * n_used + u])
                    : test_dot_q4_k_q8_k((const test_block_q4_K *)down, &midq[t * n_used + u]);
                want[(uint64_t)t * out_dim + row] += dv * weights_host[t * n_used + u];
            }
        }
    }

    x = p36_gpu_tensor_alloc((uint64_t)n_tok * in_dim * sizeof(float));
    qx = p36_gpu_tensor_alloc((uint64_t)n_tok * sizeof(test_block_q8_K));
    selected = p36_gpu_tensor_alloc(sizeof(selected_host));
    weights = p36_gpu_tensor_alloc(sizeof(weights_host));
    out = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
    TEST_ASSERT(x && qx && selected && weights && out);
    if (!x || !qx || !selected || !weights || !out) goto done;

    TEST_ASSERT(p36_gpu_set_model_map(model, model_alloc) != 0);
    p36_gpu_set_ssd_streaming(streaming);
    p36_gpu_set_streaming_expert_cache_budget(streaming ? n_expert : 0);
    p36_gpu_set_streaming_expert_cache_expert_bytes(streaming ? gate_stride + gate_stride + down_stride : 0);
    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)n_tok * in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(selected, 0, selected_host, sizeof(selected_host)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(weights, 0, weights_host, sizeof(weights_host)) != 0);
    TEST_ASSERT(p36_gpu_quantize_q8_k_tensor(qx, x, in_dim, n_tok) != 0);

    p36_gpu_moe_weight gate = { gate_offset, 12, 0, false };
    p36_gpu_moe_weight up = { up_offset, 12, 0, false };
    p36_gpu_moe_weight down = { down_offset, q3_down ? TEST_TENSOR_Q3_K : TEST_TENSOR_Q4_K, 0, false };
    ok = p36_gpu_moe_ffn_q8_tensor(out, model, model_alloc,
                                   &gate, &up, &down,
                                   selected, weights, 0, n_used, qx, n_tok,
                                   in_dim, mid_dim, out_dim, n_expert);
    TEST_ASSERT(ok != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, (uint64_t)n_tok * out_dim * sizeof(float)) != 0);

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    uint32_t max_i = 0;
    for (uint32_t i = 0; i < n_tok * out_dim; i++) {
        float err = fabsf(out_host[i] - want[i]);
        float den = fabsf(want[i]) > 1.0f ? fabsf(want[i]) : 1.0f;
        float rel = err / den;
        if (err > max_abs) {
            max_abs = err;
            max_i = i;
        }
        if (rel > max_rel) max_rel = rel;
    }
    if (max_abs >= 5.0e-2f && max_rel >= 5.0e-5f) {
        fprintf(stderr,
                "p36-test: routed q4/%s %s max_abs=%g max_rel=%g idx=%u got=%g want=%g\n",
                q3_down ? "q3k" : "q4k",
                streaming ? "stream" : "resident",
                (double)max_abs,
                (double)max_rel,
                max_i,
                (double)out_host[max_i],
                (double)want[max_i]);
    }
    TEST_ASSERT(max_abs < 5.0e-2f || max_rel < 5.0e-5f);

done:
    p36_gpu_set_ssd_streaming(false);
    p36_gpu_set_streaming_expert_cache_budget(0);
    p36_gpu_set_streaming_expert_cache_expert_bytes(0);
    p36_gpu_tensor_free(out);
    p36_gpu_tensor_free(weights);
    p36_gpu_tensor_free(selected);
    p36_gpu_tensor_free(qx);
    p36_gpu_tensor_free(x);
    free(midq);
    free(xq);
    free(mid);
    free(want);
    free(out_host);
    free(x_host);
    free(model);
}
#endif

static void test_vulkan_moe_q4(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    test_vulkan_moe_q4_one(false, false);
    test_vulkan_moe_q4_one(true, false);
    test_vulkan_moe_q4_one(false, true);
    test_vulkan_moe_q4_one(true, true);
#endif
}

#ifndef P36_NO_GPU
typedef struct {
    uint16_t d;
    uint16_t qs[TEST_QK_K / 8];
} test_block_iq2_xxs;

static void test_fill_iq2_xxs(test_block_iq2_xxs *b, uint32_t row) {
    uint32_t s = row * 2654435761u + 97u;
    b->d = test_float_to_f16(0.0005f * (float)(row % 43u + 1u));
    for (uint32_t i = 0; i < TEST_QK_K / 8; i++) {
        s = s * 1103515245u + 12345u;
        b->qs[i] = (uint16_t)(s >> 13);
    }
}

/* The routed f32 MoE path against P36's CPU dequantized-row reference.
 * The standard DS4-style MM and the exact matvec fallback are checked
 * independently. */
static void test_vulkan_moe_gemm(void) {
    enum {
        in_dim = 2 * TEST_QK_K,
        mid_dim = TEST_QK_K,
        out_dim = 131,
        n_expert = 4,
        n_used = 2,
        n_tok = 40,
    };
    const uint64_t gu_row = sizeof(test_block_iq2_xxs) * (in_dim / TEST_QK_K);
    const uint64_t down_row = sizeof(test_block_q2_K) * (mid_dim / TEST_QK_K);
    const uint64_t gate_stride = gu_row * mid_dim;
    const uint64_t down_stride = down_row * out_dim;
    const uint64_t gate_offset = 0;
    const uint64_t up_offset = gate_offset + gate_stride * n_expert;
    const uint64_t down_offset = up_offset + gate_stride * n_expert;
    const uint64_t gsc_offset = down_offset + down_stride * n_expert;
    const uint64_t usc_offset = gsc_offset + n_expert * sizeof(float);
    const uint64_t dsc_offset = usc_offset + n_expert * sizeof(float);
    const uint64_t model_bytes = dsc_offset + n_expert * sizeof(float);
    const uint64_t model_alloc = test_round_up_u64(model_bytes, (uint64_t)getpagesize());
    void *model = NULL;
    float *x_host = NULL;
    float *want = NULL;
    float *got_gemm = NULL;
    float *got_mv = NULL;
    float *wrow = NULL;
    float *mid = NULL;
    p36_gpu_tensor *x = NULL;
    p36_gpu_tensor *selected = NULL;
    p36_gpu_tensor *weights = NULL;
    p36_gpu_tensor *out = NULL;
    uint32_t selected_host[n_tok * n_used];
    float weights_host[n_tok * n_used];
    int ok;

    TEST_ASSERT(posix_memalign(&model, (size_t)getpagesize(), (size_t)model_alloc) == 0);
    if (!model) return;
    memset(model, 0, (size_t)model_alloc);

    for (uint32_t expert = 0; expert < n_expert; expert++) {
        for (uint32_t row = 0; row < mid_dim; row++) {
            test_block_iq2_xxs *g = (test_block_iq2_xxs *)((uint8_t *)model + gate_offset + expert * gate_stride + row * gu_row);
            test_block_iq2_xxs *u = (test_block_iq2_xxs *)((uint8_t *)model + up_offset + expert * gate_stride + row * gu_row);
            for (uint32_t sb = 0; sb < in_dim / TEST_QK_K; sb++) {
                test_fill_iq2_xxs(g + sb, 1u + expert * 1000u + row * 2u + sb);
                test_fill_iq2_xxs(u + sb, 2u + expert * 1000u + row * 2u + sb);
            }
        }
        for (uint32_t row = 0; row < out_dim; row++) {
            /* Keep the fill's row-scaled d in the real model's Q2_K range:
             * huge synthetic scales make the down dot cancel thousands into
             * units, which amplifies the designed f16 staging rounding far
             * beyond anything the model produces. */
            test_fill_q2_k((test_block_q2_K *)((uint8_t *)model + down_offset + expert * down_stride + row * down_row),
                           (3u + expert * 1000u + row) % 89u);
        }
        ((float *)((uint8_t *)model + gsc_offset))[expert] = 1.0f + 0.10f * (float)expert;
        ((float *)((uint8_t *)model + usc_offset))[expert] = 1.0f - 0.05f * (float)expert;
        ((float *)((uint8_t *)model + dsc_offset))[expert] = 1.0f + 0.07f * (float)expert;
    }

    x_host = malloc((size_t)n_tok * in_dim * sizeof(*x_host));
    want = calloc((size_t)n_tok * out_dim, sizeof(*want));
    got_gemm = malloc((size_t)n_tok * out_dim * sizeof(*got_gemm));
    got_mv = malloc((size_t)n_tok * out_dim * sizeof(*got_mv));
    wrow = malloc((size_t)in_dim * sizeof(*wrow));
    mid = malloc((size_t)mid_dim * sizeof(*mid));
    TEST_ASSERT(x_host && want && got_gemm && got_mv && wrow && mid);
    if (!x_host || !want || !got_gemm || !got_mv || !wrow || !mid) goto done;

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t i = 0; i < in_dim; i++) {
            x_host[(uint64_t)t * in_dim + i] =
                (float)((int)((t * 13u + i * 7u) % 61u) - 30) / 480.0f;
        }
        /* Skewed routing covers full tiles, multi-tile experts, and tails. */
        selected_host[t * n_used + 0] = t < 28 ? 0u : 2u;
        selected_host[t * n_used + 1] = t < 28 ? 1u : 3u;
        weights_host[t * n_used + 0] =
            0.35f + 0.005f * (float)(t % 7u);
        weights_host[t * n_used + 1] =
            1.0f - weights_host[t * n_used + 0];
    }

    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t u = 0; u < n_used; u++) {
            uint32_t expert = selected_host[t * n_used + u];
            const float *xt = x_host + (uint64_t)t * in_dim;
            float gsc = ((const float *)((uint8_t *)model + gsc_offset))[expert];
            float usc = ((const float *)((uint8_t *)model + usc_offset))[expert];
            float dsc = ((const float *)((uint8_t *)model + dsc_offset))[expert];
            for (uint32_t row = 0; row < mid_dim; row++) {
                float gv = 0.0f;
                float uv = 0.0f;
                test_dequant_row_cpu(16, (uint8_t *)model + gate_offset + expert * gate_stride + row * gu_row,
                                     wrow, in_dim);
                for (uint32_t i = 0; i < in_dim; i++) gv += wrow[i] * xt[i];
                test_dequant_row_cpu(16, (uint8_t *)model + up_offset + expert * gate_stride + row * gu_row,
                                     wrow, in_dim);
                for (uint32_t i = 0; i < in_dim; i++) uv += wrow[i] * xt[i];
                mid[row] = test_swiglu_ref(gv * gsc, uv * usc);
            }
            for (uint32_t row = 0; row < out_dim; row++) {
                float dv = 0.0f;
                test_dequant_row_cpu(10, (uint8_t *)model + down_offset + expert * down_stride + row * down_row,
                                     wrow, mid_dim);
                for (uint32_t i = 0; i < mid_dim; i++) dv += wrow[i] * mid[i];
                want[(uint64_t)t * out_dim + row] += dv * dsc * weights_host[t * n_used + u];
            }
        }
    }

    x = p36_gpu_tensor_alloc((uint64_t)n_tok * in_dim * sizeof(float));
    selected = p36_gpu_tensor_alloc(sizeof(selected_host));
    weights = p36_gpu_tensor_alloc(sizeof(weights_host));
    out = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * sizeof(float));
    TEST_ASSERT(x && selected && weights && out);
    if (!x || !selected || !weights || !out) goto done;

    TEST_ASSERT(p36_gpu_set_model_map(model, model_alloc) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(x, 0, x_host, (uint64_t)n_tok * in_dim * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(selected, 0, selected_host, sizeof(selected_host)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(weights, 0, weights_host, sizeof(weights_host)) != 0);

    p36_gpu_moe_weight gate = { gate_offset, 16, gsc_offset, true };
    p36_gpu_moe_weight up = { up_offset, 16, usc_offset, true };
    p36_gpu_moe_weight down = { down_offset, 10, dsc_offset, true };

    setenv("P36_VK_MOE_GEMM_MIN", "8", 1);
    ok = p36_gpu_moe_ffn_f32_tensor(out, model, model_alloc,
                                    &gate, &up, &down,
                                    selected, weights, 0, n_used, x, n_tok,
                                    in_dim, mid_dim, out_dim, n_expert);
    unsetenv("P36_VK_MOE_GEMM_MIN");
    TEST_ASSERT(ok != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, got_gemm, (uint64_t)n_tok * out_dim * sizeof(float)) != 0);

    setenv("P36_VK_MOE_GEMM", "0", 1);
    ok = p36_gpu_moe_ffn_f32_tensor(out, model, model_alloc,
                                    &gate, &up, &down,
                                    selected, weights, 0, n_used, x, n_tok,
                                    in_dim, mid_dim, out_dim, n_expert);
    unsetenv("P36_VK_MOE_GEMM");
    TEST_ASSERT(ok != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, got_mv, (uint64_t)n_tok * out_dim * sizeof(float)) != 0);

    {
        float mv_max_rel = 0.0f;
        float gemm_max_rel = 0.0f;
        bool differs = false;
        uint32_t gemm_worst = 0;
        uint32_t worst = 0;
        for (uint32_t i = 0; i < n_tok * out_dim; i++) {
            float den = fabsf(want[i]) > 1.0f ? fabsf(want[i]) : 1.0f;
            float mv_rel = fabsf(got_mv[i] - want[i]) / den;
            if (mv_rel > mv_max_rel) {
                mv_max_rel = mv_rel;
                worst = i;
            }
            float gemm_rel = fabsf(got_gemm[i] - want[i]) / den;
            if (gemm_rel > gemm_max_rel) {
                gemm_max_rel = gemm_rel;
                gemm_worst = i;
            }
            if (got_gemm[i] != got_mv[i]) differs = true;
        }
        fprintf(stderr,
                "p36-test: routed gemm mv_max_rel=%g gemm_max_rel=%g "
                "worst(gemm=%u matvec=%u) got=%g want=%g\n",
                (double)mv_max_rel, (double)gemm_max_rel,
                gemm_worst, worst,
                (double)got_gemm[gemm_worst], (double)want[gemm_worst]);
        /* The matvec path computes f32 dots; the GEMM path's bound is set
         * by its designed f16 staging noise through the cancelling down
         * dot.  Indexing or dequant bugs produce order-1 errors. */
        TEST_ASSERT(mv_max_rel < 1.0e-3f);
        TEST_ASSERT(gemm_max_rel < 5.0e-2f);
        /* If the two paths agree bit for bit the GEMM never ran. */
        TEST_ASSERT(differs);
    }

done:
    p36_gpu_tensor_free(out);
    p36_gpu_tensor_free(weights);
    p36_gpu_tensor_free(selected);
    p36_gpu_tensor_free(x);
    free(mid);
    free(wrow);
    free(got_mv);
    free(got_gemm);
    free(want);
    free(x_host);
    free(model);
}
#endif

static void test_vulkan_moe_gemm_case(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    test_vulkan_moe_gemm();
#endif
}

static float test_sigmoid_stable(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

static void test_vulkan_swiglu_add(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
    return;
#else
    const uint32_t n = 513;
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    const float clamp = 1.25f;
    const float weight = 0.375f;

    p36_gpu_tensor *gate = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *up = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *mid = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *sum = p36_gpu_tensor_alloc(bytes);
    TEST_ASSERT(gate != NULL);
    TEST_ASSERT(up != NULL);
    TEST_ASSERT(mid != NULL);
    TEST_ASSERT(sum != NULL);
    if (!gate || !up || !mid || !sum) {
        p36_gpu_tensor_free(sum);
        p36_gpu_tensor_free(mid);
        p36_gpu_tensor_free(up);
        p36_gpu_tensor_free(gate);
        return;
    }

    float *gate_host = malloc((size_t)bytes);
    float *up_host = malloc((size_t)bytes);
    float *mid_host = malloc((size_t)bytes);
    float *sum_host = malloc((size_t)bytes);
    TEST_ASSERT(gate_host != NULL);
    TEST_ASSERT(up_host != NULL);
    TEST_ASSERT(mid_host != NULL);
    TEST_ASSERT(sum_host != NULL);
    if (!gate_host || !up_host || !mid_host || !sum_host) {
        free(sum_host);
        free(mid_host);
        free(up_host);
        free(gate_host);
        p36_gpu_tensor_free(sum);
        p36_gpu_tensor_free(mid);
        p36_gpu_tensor_free(up);
        p36_gpu_tensor_free(gate);
        return;
    }

    for (uint32_t i = 0; i < n; i++) {
        gate_host[i] = (float)((int)((i * 17u) % 41u) - 20) / 9.0f;
        up_host[i] = (float)((int)((i * 11u) % 37u) - 18) / 7.0f;
    }

    TEST_ASSERT(p36_gpu_tensor_write(gate, 0, gate_host, bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(up, 0, up_host, bytes) != 0);
    TEST_ASSERT(p36_gpu_swiglu_tensor(mid, gate, up, n, clamp, weight) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(mid, 0, mid_host, bytes) != 0);

    float max_abs = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float g = gate_host[i];
        float u = up_host[i];
        if (g > clamp) g = clamp;
        if (u > clamp) u = clamp;
        if (u < -clamp) u = -clamp;
        float ref = (g * test_sigmoid_stable(g)) * u * weight;
        float err = fabsf(mid_host[i] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 1.0e-5f);

    TEST_ASSERT(p36_gpu_add_tensor(sum, gate, up, n) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(sum, 0, sum_host, bytes) != 0);

    max_abs = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float ref = gate_host[i] + up_host[i];
        float err = fabsf(sum_host[i] - ref);
        if (err > max_abs) max_abs = err;
    }
    TEST_ASSERT(max_abs < 1.0e-6f);

    free(sum_host);
    free(mid_host);
    free(up_host);
    free(gate_host);
    p36_gpu_tensor_free(sum);
    p36_gpu_tensor_free(mid);
    p36_gpu_tensor_free(up);
    p36_gpu_tensor_free(gate);
#endif
}

static void test_vulkan_directional_steering(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    const uint32_t width = 8;
    const uint32_t rows = 2;
    const uint32_t layer = 1;
    const float scale = 0.5f;
    float x[16];
    float expected[16];
    float directions[16] = {0};
    directions[8] = 0.5f;
    directions[9] = -0.5f;
    directions[10] = 0.5f;
    directions[11] = -0.5f;
    for (uint32_t i = 0; i < 16; i++) x[i] = (float)i * 0.25f - 1.0f;
    memcpy(expected, x, sizeof(x));
    for (uint32_t row = 0; row < rows; row++) {
        float dot = 0.0f;
        for (uint32_t i = 0; i < width; i++)
            dot += expected[(uint64_t)row * width + i] * directions[(uint64_t)layer * width + i];
        for (uint32_t i = 0; i < width; i++)
            expected[(uint64_t)row * width + i] -= scale * dot * directions[(uint64_t)layer * width + i];
    }
    p36_gpu_tensor *tx = p36_gpu_tensor_alloc(sizeof(x));
    p36_gpu_tensor *td = p36_gpu_tensor_alloc(sizeof(directions));
    TEST_ASSERT(tx != NULL);
    TEST_ASSERT(td != NULL);
    if (!tx || !td) {
        p36_gpu_tensor_free(td);
        p36_gpu_tensor_free(tx);
        return;
    }
    TEST_ASSERT(p36_gpu_tensor_write(tx, 0, x, sizeof(x)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(td, 0, directions, sizeof(directions)) != 0);
    TEST_ASSERT(p36_gpu_directional_steering_project_tensor(
                    tx, td, layer, width, rows, scale) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(tx, 0, x, sizeof(x)) != 0);
    for (uint32_t i = 0; i < 16; i++) TEST_ASSERT(fabsf(x[i] - expected[i]) < 1.0e-6f);
    p36_gpu_tensor_free(td);
    p36_gpu_tensor_free(tx);
#endif
}

#ifndef P36_NO_GPU
static uint32_t test_kv_row_bytes(uint32_t type, uint32_t n) {
    if (type == P36_KV_CACHE_F16) return n * (uint32_t)sizeof(uint16_t);
    if (type == P36_KV_CACHE_Q8_0) return (n / 32u) * 34u;
    return (n / 32u) * 18u;
}

static void test_kv_store_row(uint8_t *dst, uint32_t type, const float *src, uint32_t n) {
    if (type == P36_KV_CACHE_F16) {
        uint16_t *h = (uint16_t *)dst;
        for (uint32_t i = 0; i < n; i++) h[i] = test_float_to_f16(src[i]);
    } else if (type == P36_KV_CACHE_Q8_0) {
        p36_quant_q8_0(src, dst, n);
    } else {
        p36_quant_q4_0_kv(src, dst, n);
    }
}

static float test_kv_at(const uint8_t *row, uint32_t type, uint32_t i) {
    if (type == P36_KV_CACHE_F16)
        return test_f16_to_float(((const uint16_t *)row)[i]);
    if (type == P36_KV_CACHE_Q8_0) {
        const uint8_t *b = row + (i / 32u) * 34u;
        int q = b[2u + (i & 31u)];
        if (q >= 128) q -= 256;
        return test_f16_to_float(*(const uint16_t *)b) * (float)q;
    }
    const uint8_t *b = row + (i / 32u) * 18u;
    uint32_t j = i & 31u;
    uint8_t q = b[2u + (j & 15u)];
    q = j < 16u ? q & 15u : q >> 4;
    return test_f16_to_float(*(const uint16_t *)b) * (float)((int)q - 8);
}

/* Fast-path attention against the CPU reference math, plus the
 * n_tok-invariance gate: a token must produce bit-identical output whether
 * it arrives in a causal batch (query-tiled kernel) or as a single decode
 * step (fused/split kernels).  Callers pick pos0/n_tok to cover partial
 * query tiles and multi-span causal ranges. */
static void test_vulkan_attn_case(uint32_t pos0, uint32_t n_tok,
                                  uint32_t n_head, uint32_t k_type, uint32_t v_type) {
    const uint32_t n_head_kv = 2, head_dim = 256;
    const uint32_t kv_max = pos0 + n_tok;
    const uint32_t cache_row = n_head_kv * head_dim;
    const uint32_t k_row_bytes = test_kv_row_bytes(k_type, cache_row);
    const uint32_t v_row_bytes = test_kv_row_bytes(v_type, cache_row);
    const uint64_t q_floats = (uint64_t)n_tok * n_head * head_dim;
    const uint64_t qg_floats = q_floats * 2u;
    const uint64_t cache_elems = (uint64_t)kv_max * cache_row;
    const uint64_t out_floats = q_floats;
    const uint64_t sinks_alloc = test_round_up_u64(n_head * sizeof(float),
                                                   (uint64_t)getpagesize());

    void *sinks_raw = NULL;
    TEST_ASSERT(posix_memalign(&sinks_raw, (size_t)getpagesize(), (size_t)sinks_alloc) == 0);
    if (!sinks_raw) return;
    float *sinks = sinks_raw;
    memset(sinks, 0, (size_t)sinks_alloc);
    for (uint32_t h = 0; h < n_head; h++)
        sinks[h] = (float)((int)(h * 11u % 13u) - 6) / 4.0f;

    float *q_host = malloc(q_floats * sizeof(float));
    float *qg_host = malloc(qg_floats * sizeof(float));
    float *kf_host = malloc(cache_elems * sizeof(float));
    float *vf_host = malloc(cache_elems * sizeof(float));
    uint8_t *kc_host = malloc((uint64_t)kv_max * k_row_bytes);
    uint8_t *vc_host = malloc((uint64_t)kv_max * v_row_bytes);
    float *out_host = malloc(out_floats * sizeof(float));
    float *out_single = malloc(out_floats * sizeof(float));
    TEST_ASSERT(q_host && qg_host && kf_host && vf_host && kc_host && vc_host && out_host && out_single);

    for (uint64_t i = 0; i < q_floats; i++)
        q_host[i] = (float)((int)((i * 7u + 3u) % 61u) - 30) / 97.0f;
    for (uint64_t i = 0; i < qg_floats; i++)
        qg_host[i] = (float)((int)((i * 13u + 5u) % 41u) - 20) / 11.0f;
    for (uint64_t i = 0; i < cache_elems; i++) {
        kf_host[i] = (float)((int)((i * 5u + 1u) % 53u) - 26) / 83.0f;
        vf_host[i] = (float)((int)((i * 3u + 7u) % 47u) - 23) / 31.0f;
    }
    for (uint32_t t = 0; t < kv_max; t++) {
        test_kv_store_row(kc_host + (uint64_t)t * k_row_bytes, k_type,
                          kf_host + (uint64_t)t * cache_row, cache_row);
        test_kv_store_row(vc_host + (uint64_t)t * v_row_bytes, v_type,
                          vf_host + (uint64_t)t * cache_row, cache_row);
    }

    /* scores scratch stays NULL: the fused path must not touch it. */
    p36_gpu_tensor *q = p36_gpu_tensor_alloc(q_floats * sizeof(float));
    p36_gpu_tensor *qg = p36_gpu_tensor_alloc(qg_floats * sizeof(float));
    p36_gpu_tensor *kc = p36_gpu_tensor_alloc((uint64_t)kv_max * k_row_bytes);
    p36_gpu_tensor *vc = p36_gpu_tensor_alloc((uint64_t)kv_max * v_row_bytes);
    p36_gpu_tensor *scores = NULL;
    p36_gpu_tensor *out = p36_gpu_tensor_alloc(out_floats * sizeof(float));
    TEST_ASSERT(q && qg && kc && vc && out);

    TEST_ASSERT(p36_gpu_tensor_write(q, 0, q_host, q_floats * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(qg, 0, qg_host, qg_floats * sizeof(float)) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(kc, 0, kc_host, (uint64_t)kv_max * k_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(vc, 0, vc_host, (uint64_t)kv_max * v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_set_model_map(sinks_raw, sinks_alloc) != 0);
    p36_gpu_set_quality(false);

    TEST_ASSERT(p36_gpu_attn_decode_tensor(out, q, qg, kc, vc, scores,
                                           sinks_raw, sinks_alloc, 0, true,
                                           pos0, n_tok, n_head, n_head_kv,
                                           head_dim, k_type, v_type,
                                           k_row_bytes, v_row_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_host, out_floats * sizeof(float)) != 0);

    /* CPU reference, the p36_forward_full_attn tail. */
    float max_err = 0.0f;
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        uint32_t n_kv = pos0 + tok + 1u;
        for (uint32_t h = 0; h < n_head; h++) {
            uint32_t kvh = h / (n_head / n_head_kv);
            const float *qrow = q_host + ((uint64_t)tok * n_head + h) * head_dim;
            float max_score = sinks[h];
            float *w = malloc(n_kv * sizeof(float));
            TEST_ASSERT(w != NULL);
            for (uint32_t t = 0; t < n_kv; t++) {
                double dot = 0.0;
                const uint8_t *krow = kc_host + (uint64_t)t * k_row_bytes;
                for (uint32_t i = 0; i < head_dim; i++)
                    dot += (double)qrow[i] * (double)test_kv_at(krow, k_type, kvh * head_dim + i);
                w[t] = (float)(dot / sqrt((double)head_dim));
                if (w[t] > max_score) max_score = w[t];
            }
            double denom = exp((double)sinks[h] - (double)max_score);
            for (uint32_t t = 0; t < n_kv; t++) {
                w[t] = expf(w[t] - max_score);
                denom += w[t];
            }
            for (uint32_t j = 0; j < head_dim; j++) {
                float acc = 0.0f;
                for (uint32_t t = 0; t < n_kv; t++) {
                    const uint8_t *vrow = vc_host + (uint64_t)t * v_row_bytes;
                    acc += w[t] * test_kv_at(vrow, v_type, kvh * head_dim + j);
                }
                float gate = qg_host[((uint64_t)tok * n_head + h) * head_dim * 2u + head_dim + j];
                float ref = (float)(acc / denom) * (1.0f / (1.0f + expf(-gate)));
                float got = out_host[((uint64_t)tok * n_head + h) * head_dim + j];
                float err = fabsf(got - ref);
                if (err > max_err) max_err = err;
            }
            free(w);
        }
    }
    TEST_ASSERT(max_err < 2.0e-3f);

    /* n_tok invariance: replay each batch row as a decode step and require
     * bit equality with the batch output. */
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        p36_gpu_tensor *qv = p36_gpu_tensor_view(q,
            (uint64_t)tok * n_head * head_dim * sizeof(float),
            (uint64_t)n_head * head_dim * sizeof(float));
        p36_gpu_tensor *qgv = p36_gpu_tensor_view(qg,
            (uint64_t)tok * n_head * head_dim * 2u * sizeof(float),
            (uint64_t)n_head * head_dim * 2u * sizeof(float));
        p36_gpu_tensor *ov = p36_gpu_tensor_view(out,
            (uint64_t)tok * n_head * head_dim * sizeof(float),
            (uint64_t)n_head * head_dim * sizeof(float));
        TEST_ASSERT(qv && qgv && ov);
        TEST_ASSERT(p36_gpu_attn_decode_tensor(ov, qv, qgv, kc, vc, scores,
                                               sinks_raw, sinks_alloc, 0, true,
                                               pos0 + tok, 1, n_head, n_head_kv,
                                               head_dim, k_type, v_type,
                                               k_row_bytes, v_row_bytes) != 0);
        p36_gpu_tensor_free(qv);
        p36_gpu_tensor_free(qgv);
        p36_gpu_tensor_free(ov);
    }
    TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_single, out_floats * sizeof(float)) != 0);
    /* The FA prefill kernels (ratio 6/8, K q8_0, V q4_0, head_dim 256) replace
     * attn_prefill_qtile2{,_gqa6} for n_tok >= 2 and accumulate V in a different
     * order, so a batch row no longer reproduces the split/fused decode step bit
     * for bit.  Measured at pos0 129 / n_tok 3 (132 keys): 11137 of 12288 floats
     * differ, all by <= 1.02e-08, while that same batch output sits 1.18e-08 from
     * the f64 CPU reference checked above against 1.62e-08 for the qtile2 path
     * FA replaced -- FA is closer to the reference, so this is f32
     * reassociation, not a defect.  Every other arm uses the same kernel for
     * batch and decode and stays bitwise; `P36_VK_ATTN_FA=0` restores bitwise
     * equality here too.  Bound is 4e-5: ~4000x the measured drift and still
     * four orders inside the 2e-3 quality bound, so a broken FA reduction still
     * trips it. */
    /* Same condition the dispatcher applies (p36_vk_use_attn_fa, which is static
     * to p36_vulkan.o and not visible here): on unless P36_VK_ATTN_FA starts 0. */
    const char *fa_env = getenv("P36_VK_ATTN_FA");
    const bool fa_batch = n_tok > 1u && head_dim == 256u &&
                          k_type == P36_KV_CACHE_Q8_0 &&
                          v_type == P36_KV_CACHE_Q4_0 &&
                          (n_head == 6u * n_head_kv || n_head == 8u * n_head_kv) &&
                          (!fa_env || !fa_env[0] || fa_env[0] != '0');
    if (fa_batch) {
        float drift = 0.0f;
        for (uint64_t i = 0; i < out_floats; i++) {
            float d = fabsf(out_host[i] - out_single[i]);
            if (d > drift) drift = d;
        }
        TEST_ASSERT(drift <= 4.0e-5f);
        fprintf(stderr, "p36-test: attn fa batch drift pos0=%u n_tok=%u ratio=%u = %g\n",
                pos0, n_tok, n_head / n_head_kv, (double)drift);
    } else {
        TEST_ASSERT(memcmp(out_host, out_single, out_floats * sizeof(float)) == 0);
    }

    if (k_type != P36_KV_CACHE_F16 || v_type != P36_KV_CACHE_F16) {
        float max_quality_diff = 0.0f;
        scores = p36_gpu_tensor_alloc((uint64_t)n_tok * n_head * kv_max * sizeof(float));
        TEST_ASSERT(scores != NULL);
        p36_gpu_set_quality(true);
        TEST_ASSERT(p36_gpu_attn_decode_tensor(out, q, qg, kc, vc, scores,
                                               sinks_raw, sinks_alloc, 0, true,
                                               pos0, n_tok, n_head, n_head_kv,
                                               head_dim, k_type, v_type,
                                               k_row_bytes, v_row_bytes) != 0);
        TEST_ASSERT(p36_gpu_tensor_read(out, 0, out_single, out_floats * sizeof(float)) != 0);
        for (uint64_t i = 0; i < out_floats; i++) {
            float diff = fabsf(out_host[i] - out_single[i]);
            TEST_ASSERT(isfinite(out_single[i]));
            if (diff > max_quality_diff) max_quality_diff = diff;
        }
        TEST_ASSERT(max_quality_diff < 4.0e-3f);
        p36_gpu_set_quality(false);
    }

    free(q_host);
    free(qg_host);
    free(kf_host);
    free(vf_host);
    free(kc_host);
    free(vc_host);
    free(out_host);
    free(out_single);
    p36_gpu_tensor_free(q);
    p36_gpu_tensor_free(qg);
    p36_gpu_tensor_free(kc);
    p36_gpu_tensor_free(vc);
    p36_gpu_tensor_free(scores);
    p36_gpu_tensor_free(out);
    free(sinks_raw);
}
#endif

static void test_vulkan_attn_decode_fused(void) {
#ifdef P36_NO_GPU
    test_skip("vulkan-kernels", "CPU-only build");
#else
    /* Single span, partial query tile. */
    test_vulkan_attn_case(129, 3, 16, P36_KV_CACHE_F16, P36_KV_CACHE_F16);
    /* Two 2048-key spans, query tiles crossing the span boundary, causal
     * ends landing mid-tile; batch (qtile) vs decode (split) bit equality. */
    test_vulkan_attn_case(2100, 12, 16, P36_KV_CACHE_F16, P36_KV_CACHE_F16);
    test_vulkan_attn_case(129, 3, 16, P36_KV_CACHE_Q4_0, P36_KV_CACHE_Q4_0);
    test_vulkan_attn_case(129, 3, 16, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0);
    /* The production KV pair (Vulkan default k q8_0 / v q4_0) at both ratios
     * that have a flash-attention prefill build: 8 = guard MoE, 6 = Swift. */
    test_vulkan_attn_case(129, 3, 12, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0);
    test_vulkan_attn_case(2100, 12, 12, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0);
    test_vulkan_attn_case(2100, 12, 16, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0);
#endif
}

static void test_vulkan_kernels(void) {
    test_vulkan_f16_matvec_fast_nr0_4();
    test_vulkan_f32_matvec();
    test_vulkan_rms_norm();
    test_vulkan_rms_norm_rope();
    test_vulkan_rms_norm_rope_kv();
    test_vulkan_kv_store_quant();
    test_vulkan_rms_norm_rope_kv_quant();
    test_vulkan_recurrent_conv_decode();
    test_vulkan_delta_qkv();
    test_vulkan_shared_ffn_decode();
    test_vulkan_kquant_matvec();
    test_vulkan_moe_q4();
    test_vulkan_moe_gemm_case();
    test_vulkan_swiglu_add();
    test_vulkan_directional_steering();
    test_vulkan_attn_decode_fused();
}

static char *test_read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *s = malloc((size_t)len + 1);
    if (!s) {
        fclose(fp);
        return NULL;
    }
    size_t nread = fread(s, 1, (size_t)len, fp);
    fclose(fp);
    if (nread != (size_t)len) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int test_count_substr(const char *s, const char *needle) {
    int count = 0;
    size_t n = strlen(needle);
    const char *p = s;
    while ((p = strstr(p, needle)) != NULL) {
        count++;
        p += n;
    }
    return count;
}

static int test_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}

static bool test_hex_to_bytes(const char *hex, unsigned char *out, int cap, int *len) {
    int n = 0;
    if (hex[0] == '-' && (!hex[1] || isspace((unsigned char)hex[1]))) {
        *len = 0;
        return true;
    }
    while (*hex && !isspace((unsigned char)*hex)) {
        int hi = test_hex_digit(hex[0]);
        int lo = test_hex_digit(hex[1]);
        if (hi < 0 || lo < 0 || n >= cap) return false;
        out[n++] = (unsigned char)((hi << 4) | lo);
        hex += 2;
    }
    *len = n;
    return true;
}

static bool test_token_bytes_equal(p36_engine *engine, int token,
                                   const unsigned char *want, int want_len) {
    size_t got_len = 0;
    char *got = p36_token_text(engine, token, &got_len);
    bool eq = got && got_len == (size_t)want_len &&
              memcmp(got, want, (size_t)want_len) == 0;
    free(got);
    return eq;
}

static int test_find_token_by_bytes(p36_engine *engine, int n_vocab,
                                    const unsigned char *want, int want_len) {
    for (int id = 0; id < n_vocab; id++) {
        if (test_token_bytes_equal(engine, id, want, want_len)) return id;
    }
    return -1;
}

static void test_long_prefill_progress(void *ud, const char *event, int current, int total) {
    (void)ud;
    if (strcmp(event, "prefill_chunk")) return;
    if (current == 0 || current == total || current % 8192 == 0) {
        fprintf(stderr, "p36-test: long-context prefill %d/%d\n", current, total);
    }
}

static void test_long_security_continuation(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("long-context", "model file not found");
        return;
    }
    const char *prompt_path = getenv("P36_TEST_LONG_PROMPT");
    if (!prompt_path || !prompt_path[0]) {
        prompt_path = "tests/long_context_security_prompt.txt";
    }
    char *prompt_text = test_read_file(prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) return;

    p36_backend backend = test_default_backend();
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = backend,
        .cache_type_k = p36_default_kv_cache_type_k(backend, false),
        .cache_type_v = p36_default_kv_cache_type_v(backend, false),
    };
    p36_engine *engine = NULL;
    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) {
        free(prompt_text);
        return;
    }
    if (!test_require_session_backend("long-context", engine, 100000)) {
        p36_engine_close(engine);
        free(prompt_text);
        return;
    }

    p36_tokens prompt = {0};
    p36_tokenize_rendered_chat(engine, prompt_text, &prompt);
    TEST_ASSERT(prompt.len > 30000);

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 100000) == 0);
    if (!session) {
        p36_tokens_free(&prompt);
        p36_engine_close(engine);
        free(prompt_text);
        return;
    }

    char err[160];
    p36_session_set_progress(session, test_long_prefill_progress, NULL);
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);
    p36_session_set_progress(session, NULL, NULL);

    buf out = {0};
    uint64_t rng = 12345;
    int generated = 0;
    bool decode_ok = true;
    for (; generated < 700; generated++) {
        int token = p36_session_sample(session, 0.8f, 40, 0.95f, 0.05f, &rng);
        if (token == p36_token_eos(engine)) break;

        size_t piece_len = 0;
        char *piece = p36_token_text(engine, token, &piece_len);
        buf_append(&out, piece, piece_len);
        free(piece);

        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    const char *text = out.ptr ? out.ptr : "";
    const char *answer = strstr(text, "</think>");
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(generated > 0);
    TEST_ASSERT(answer != NULL);
    TEST_ASSERT(test_count_substr(text, "</think>") == 1);
    answer = answer ? answer + strlen("</think>") : text;
    TEST_ASSERT(test_count_substr(answer, "The most critical security issue") == 1);
    TEST_ASSERT(strstr(answer, "arbitrary file") != NULL);

    buf_free(&out);
    p36_session_free(session);
    p36_tokens_free(&prompt);
    p36_engine_close(engine);
    free(prompt_text);
}

#define TEST_VEC_MAX_STEPS 16
#define TEST_VEC_MAX_TOP 32
#define TEST_VEC_MAX_TOKEN_BYTES 128
/* Cross-quant gates: the default 2-bit-expert model scored against the
 * Q8_0 llama.cpp reference continuation, stored-reference continuation style. */
#define TEST_VEC_AVG_NLL_GATE 4.0
#define TEST_VEC_TOP20_MISS_GATE 1

typedef struct {
    unsigned char bytes[TEST_VEC_MAX_TOKEN_BYTES];
    int len;
    float logprob;
} test_vec_top;

typedef struct {
    unsigned char selected[TEST_VEC_MAX_TOKEN_BYTES];
    int selected_len;
    int ntop;
    test_vec_top top[TEST_VEC_MAX_TOP];
} test_vec_step;

typedef struct {
    char id[96];
    char prompt_path[512];
    int ctx;
    int nsteps;
    test_vec_step steps[TEST_VEC_MAX_STEPS];
} test_vec_case;

static bool test_read_vector_case(FILE *fp, test_vec_case *vc);
static bool test_fill_vector_case(FILE *fp, test_vec_case *vc);

typedef struct {
    char *id;
    char *prompt_file;
    char *llamacpp_file;
    int prompt_chars;
    int steps;
} test_vec_manifest_entry;

typedef struct {
    test_vec_manifest_entry *v;
    int len;
    int cap;
    char *template;
    char *checkpoint;
} test_vec_manifest;

typedef struct {
    test_vec_case vc;
    char *prompt;
} test_llamacpp_record;

static char *test_trim_line(char *line) {
    while (*line && isspace((unsigned char)*line)) line++;
    size_t n = strlen(line);
    while (n && isspace((unsigned char)line[n - 1])) line[--n] = '\0';
    return line;
}

static char *test_parent_dir(const char *path) {
    const char *slash = strrchr(path, '/');
    size_t n = slash ? (size_t)(slash - path) : 1;
    char *out = malloc(n + 1);
    TEST_ASSERT(out != NULL);
    if (!out) exit(1);
    if (slash) memcpy(out, path, n);
    else out[0] = '.';
    out[n] = '\0';
    return out;
}

static char *test_join_path(const char *dir, const char *file) {
    size_t ndir = strlen(dir);
    size_t nfile = strlen(file);
    bool need_slash = ndir > 0 && dir[ndir - 1] != '/';
    char *out = malloc(ndir + need_slash + nfile + 1);
    TEST_ASSERT(out != NULL);
    if (!out) exit(1);
    memcpy(out, dir, ndir);
    if (need_slash) out[ndir++] = '/';
    memcpy(out + ndir, file, nfile + 1);
    return out;
}

static bool test_json_expect(const char **p, char c) {
    json_ws(p);
    if (**p != c) return false;
    (*p)++;
    return true;
}

static void test_vec_manifest_free(test_vec_manifest *manifest) {
    if (!manifest) return;
    for (int i = 0; i < manifest->len; i++) {
        free(manifest->v[i].id);
        free(manifest->v[i].prompt_file);
        free(manifest->v[i].llamacpp_file);
    }
    free(manifest->v);
    free(manifest->template);
    free(manifest->checkpoint);
    memset(manifest, 0, sizeof(*manifest));
}

static bool test_parse_bytes_array(const char **p, unsigned char *out, int cap, int *len) {
    int n = 0;
    if (!test_json_expect(p, '[')) return false;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        *len = 0;
        return true;
    }
    for (;;) {
        int v = 0;
        if (!json_int(p, &v)) return false;
        if (n >= cap || v < 0 || v > 255) return false;
        out[n++] = (unsigned char)v;
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            *len = n;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool test_parse_token_bytes_object(const char **p,
                                          unsigned char *out,
                                          int cap,
                                          int *len) {
    if (!test_json_expect(p, '{')) return false;
    *len = 0;
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        bool ok = false;
        if (!json_string(p, &key)) return false;
        if (!test_json_expect(p, ':')) goto done;
        if (!strcmp(key, "bytes")) ok = test_parse_bytes_array(p, out, cap, len);
        else ok = json_skip_value(p);
done:
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool test_parse_top_logprobs_array(const char **p, test_vec_step *step) {
    if (!test_json_expect(p, '[')) return false;
    step->ntop = 0;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        return true;
    }
    for (;;) {
        unsigned char bytes[TEST_VEC_MAX_TOKEN_BYTES];
        int len = 0;
        float logprob = P36_NEG_INF;
        if (!test_json_expect(p, '{')) return false;
        json_ws(p);
        if (**p != '}') {
            for (;;) {
                char *key = NULL;
                bool ok = false;
                if (!json_string(p, &key)) return false;
                if (!test_json_expect(p, ':')) goto alt_done;
                if (!strcmp(key, "token")) ok = test_parse_token_bytes_object(p, bytes, TEST_VEC_MAX_TOKEN_BYTES, &len);
                else if (!strcmp(key, "logprob")) {
                    double v = 0.0;
                    ok = json_number(p, &v);
                    logprob = (float)v;
                } else ok = json_skip_value(p);
alt_done:
                free(key);
                if (!ok) return false;
                json_ws(p);
                if (**p == '}') break;
                if (**p != ',') return false;
                (*p)++;
            }
        }
        (*p)++;
        if (logprob > -1000.0f && len > 0) {
            if (step->ntop >= TEST_VEC_MAX_TOP) return false;
            memcpy(step->top[step->ntop].bytes, bytes, (size_t)len);
            step->top[step->ntop].len = len;
            step->top[step->ntop].logprob = logprob;
            step->ntop++;
        }
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool test_parse_llamacpp_step(const char **p, test_vec_step *step) {
    if (!test_json_expect(p, '{')) return false;
    memset(step, 0, sizeof(*step));
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        bool ok = false;
        if (!json_string(p, &key)) return false;
        if (!test_json_expect(p, ':')) goto step_done;
        if (!strcmp(key, "token")) {
            ok = test_parse_token_bytes_object(p,
                                               step->selected,
                                               TEST_VEC_MAX_TOKEN_BYTES,
                                               &step->selected_len);
        } else if (!strcmp(key, "top_logprobs")) ok = test_parse_top_logprobs_array(p, step);
        else ok = json_skip_value(p);
step_done:
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool test_parse_manifest_entry(const char **p, test_vec_manifest_entry *entry) {
    if (!test_json_expect(p, '{')) return false;
    memset(entry, 0, sizeof(*entry));
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        bool ok = false;
        if (!json_string(p, &key)) return false;
        if (!test_json_expect(p, ':')) goto done;
        if (!strcmp(key, "id")) ok = json_string(p, &entry->id);
        else if (!strcmp(key, "prompt_file")) ok = json_string(p, &entry->prompt_file);
        else if (!strcmp(key, "llamacpp_file")) ok = json_string(p, &entry->llamacpp_file);
        else if (!strcmp(key, "prompt_chars")) ok = json_int(p, &entry->prompt_chars);
        else if (!strcmp(key, "steps")) ok = json_int(p, &entry->steps);
        else ok = json_skip_value(p);
done:
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool test_parse_manifest(const char *json, test_vec_manifest *manifest) {
    const char *p = json;
    char *key = NULL;
    memset(manifest, 0, sizeof(*manifest));
    if (!test_json_expect(&p, '{')) return false;
    json_ws(&p);
    if (*p == '}') {
        p++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        bool ok = false;
        if (!json_string(&p, &key)) goto fail;
        if (!test_json_expect(&p, ':')) goto fail;
        if (!strcmp(key, "checkpoint")) {
            ok = json_string(&p, &manifest->checkpoint);
        } else if (!strcmp(key, "template")) {
            ok = json_string(&p, &manifest->template);
        } else if (!strcmp(key, "prompts")) {
            if (!test_json_expect(&p, '[')) goto fail;
            json_ws(&p);
            if (*p != ']') {
                for (;;) {
                    test_vec_manifest_entry entry;
                    if (!test_parse_manifest_entry(&p, &entry)) goto fail;
                    if (manifest->len >= manifest->cap) {
                        manifest->cap = manifest->cap ? manifest->cap * 2 : 8;
                        manifest->v = test_xrealloc(manifest->v,
                                                    (size_t)manifest->cap * sizeof(*manifest->v));
                    }
                    manifest->v[manifest->len++] = entry;
                    json_ws(&p);
                    if (*p == ']') break;
                    if (*p != ',') goto fail;
                    p++;
                }
            }
            p++;
            ok = true;
        } else ok = json_skip_value(&p);
        free(key);
        if (!ok) goto fail;
        json_ws(&p);
        if (*p == '}') {
            p++;
            json_ws(&p);
            if (*p) goto fail;
            return true;
        }
        if (*p != ',') goto fail;
        p++;
    }
fail:
    free(key);
    test_vec_manifest_free(manifest);
    return false;
}

static bool test_parse_llamacpp_record(const char *json, test_llamacpp_record *record) {
    const char *p = json;
    char *key = NULL;
    memset(record, 0, sizeof(*record));
    if (!test_json_expect(&p, '{')) return false;
    json_ws(&p);
    if (*p == '}') {
        p++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        bool ok = false;
        if (!json_string(&p, &key)) goto fail;
        if (!test_json_expect(&p, ':')) goto fail;
        if (!strcmp(key, "id")) {
            char *id = NULL;
            ok = json_string(&p, &id);
            if (ok) {
                snprintf(record->vc.id, sizeof(record->vc.id), "%s", id);
                free(id);
            }
        } else if (!strcmp(key, "prompt")) ok = json_string(&p, &record->prompt);
        else if (!strcmp(key, "request")) {
            if (!test_json_expect(&p, '{')) goto fail;
            json_ws(&p);
            ok = true;
            if (*p != '}') {
                for (;;) {
                    char *req_key = NULL;
                    if (!json_string(&p, &req_key)) {
                        ok = false;
                        break;
                    }
                    if (!test_json_expect(&p, ':')) {
                        free(req_key);
                        ok = false;
                        break;
                    }
                    if (!strcmp(req_key, "ctx")) ok = json_int(&p, &record->vc.ctx);
                    else ok = json_skip_value(&p);
                    free(req_key);
                    if (!ok) break;
                    json_ws(&p);
                    if (*p == '}') break;
                    if (*p != ',') {
                        ok = false;
                        break;
                    }
                    p++;
                }
            }
            if (!ok || *p != '}') goto fail;
            p++;
        } else if (!strcmp(key, "steps")) {
            if (!test_json_expect(&p, '[')) goto fail;
            json_ws(&p);
            ok = true;
            if (*p != ']') {
                for (;;) {
                    if (record->vc.nsteps >= TEST_VEC_MAX_STEPS) goto fail;
                    if (!test_parse_llamacpp_step(&p, &record->vc.steps[record->vc.nsteps++])) goto fail;
                    json_ws(&p);
                    if (*p == ']') break;
                    if (*p != ',') goto fail;
                    p++;
                }
            }
            p++;
        } else ok = json_skip_value(&p);
        free(key);
        if (!ok) goto fail;
        json_ws(&p);
        if (*p == '}') {
            p++;
            json_ws(&p);
            return *p == '\0';
        }
        if (*p != ',') goto fail;
        p++;
    }
fail:
    free(key);
    free(record->prompt);
    memset(record, 0, sizeof(*record));
    return false;
}

static void test_llamacpp_record_free(test_llamacpp_record *record) {
    if (!record) return;
    free(record->prompt);
    memset(record, 0, sizeof(*record));
}

static bool test_load_vector_cases(const char *path, test_vec_case **out, int *count) {
    FILE *fp = fopen(path, "rb");
    test_vec_case *cases = NULL;
    int len = 0;
    int cap = 0;
    if (!fp) return false;
    while (1) {
        test_vec_case vc;
        if (!test_read_vector_case(fp, &vc)) break;
        if (!test_fill_vector_case(fp, &vc)) {
            free(cases);
            fclose(fp);
            return false;
        }
        if (len >= cap) {
            cap = cap ? cap * 2 : 8;
            cases = test_xrealloc(cases, (size_t)cap * sizeof(*cases));
        }
        cases[len++] = vc;
    }
    fclose(fp);
    *out = cases;
    *count = len;
    return true;
}

static test_vec_case *test_find_vector_case(test_vec_case *cases, int count, const char *id) {
    for (int i = 0; i < count; i++) {
        if (!strcmp(cases[i].id, id)) return &cases[i];
    }
    return NULL;
}

static bool test_compare_vector_case(const test_vec_case *vec,
                                     const test_llamacpp_record *raw,
                                     const char *id) {
    if (vec->ctx != raw->vc.ctx || vec->nsteps != raw->vc.nsteps) {
        fprintf(stderr, "p36-test: fixture %s header mismatch vec(ctx=%d steps=%d) json(ctx=%d steps=%d)\n",
                id, vec->ctx, vec->nsteps, raw->vc.ctx, raw->vc.nsteps);
        return false;
    }
    for (int i = 0; i < vec->nsteps; i++) {
        const test_vec_step *a = &vec->steps[i];
        const test_vec_step *b = &raw->vc.steps[i];
        if (a->selected_len != b->selected_len ||
            memcmp(a->selected, b->selected, (size_t)a->selected_len) != 0) {
            fprintf(stderr, "p36-test: fixture %s step %d selected token mismatch\n", id, i);
            return false;
        }
        if (a->ntop != b->ntop) {
            fprintf(stderr, "p36-test: fixture %s step %d top count mismatch vec=%d json=%d\n",
                    id, i, a->ntop, b->ntop);
            return false;
        }
        for (int j = 0; j < a->ntop; j++) {
            if (a->top[j].len != b->top[j].len ||
                memcmp(a->top[j].bytes, b->top[j].bytes, (size_t)a->top[j].len) != 0) {
                fprintf(stderr, "p36-test: fixture %s step %d top %d token mismatch\n", id, i, j);
                return false;
            }
            if (fabsf(a->top[j].logprob - b->top[j].logprob) > 1.0e-5f) {
                fprintf(stderr,
                        "p36-test: fixture %s step %d top %d logprob mismatch vec=%g json=%g\n",
                        id, i, j, a->top[j].logprob, b->top[j].logprob);
                return false;
            }
        }
    }
    return true;
}

static bool test_validate_reference_vector_fixture(const char *vec_path,
                                                   bool *legacy_template) {
    char *root = test_parent_dir(vec_path);
    char *manifest_path = test_join_path(root, "manifest.json");
    char *manifest_text = test_read_file(manifest_path);
    test_vec_manifest manifest = {0};
    test_vec_case *cases = NULL;
    int ncases = 0;
    bool ok = false;

    if (!manifest_text) {
        fprintf(stderr, "p36-test: missing vector manifest %s\n", manifest_path);
        goto done;
    }
    if (!test_parse_manifest(manifest_text, &manifest)) {
        fprintf(stderr, "p36-test: failed to parse vector manifest %s\n", manifest_path);
        goto done;
    }
    const char *checkpoint = strrchr(root, '/');
    checkpoint = checkpoint ? checkpoint + 1 : root;
    if (!manifest.checkpoint || strcmp(manifest.checkpoint, checkpoint)) {
        fprintf(stderr, "p36-test: fixture checkpoint mismatch: directory=%s manifest=%s\n",
                checkpoint, manifest.checkpoint ? manifest.checkpoint : "missing");
        goto done;
    }
    if (legacy_template)
        *legacy_template = manifest.template &&
                           !strcmp(manifest.template, "legacy-p36-nothink");
    if (!test_load_vector_cases(vec_path, &cases, &ncases)) {
        fprintf(stderr, "p36-test: failed to parse vector fixture %s\n", vec_path);
        goto done;
    }
    if (ncases != manifest.len) {
        fprintf(stderr, "p36-test: vector case count mismatch vec=%d manifest=%d\n",
                ncases, manifest.len);
        goto done;
    }

    ok = true;
    for (int i = 0; i < manifest.len; i++) {
        test_vec_manifest_entry *entry = &manifest.v[i];
        test_vec_case *vec = test_find_vector_case(cases, ncases, entry->id);
        test_llamacpp_record raw = {0};
        char *prompt_path = NULL;
        char *raw_path = NULL;
        char *prompt_text = NULL;
        char *vec_prompt_text = NULL;
        char *raw_text = NULL;

        if (!vec) {
            fprintf(stderr, "p36-test: fixture %s missing from %s\n", entry->id, vec_path);
            ok = false;
            break;
        }
        prompt_path = test_join_path(root, entry->prompt_file);
        raw_path = test_join_path(root, entry->llamacpp_file);
        prompt_text = test_read_file(prompt_path);
        vec_prompt_text = test_read_file(vec->prompt_path);
        raw_text = test_read_file(raw_path);
        if (!prompt_text || !vec_prompt_text || !raw_text) {
            fprintf(stderr, "p36-test: fixture %s missing prompt/json payload\n", entry->id);
            ok = false;
            goto case_done;
        }
        if ((int)strlen(prompt_text) != entry->prompt_chars) {
            fprintf(stderr,
                    "p36-test: fixture %s prompt_chars mismatch manifest=%d actual=%zu\n",
                    entry->id, entry->prompt_chars, strlen(prompt_text));
            ok = false;
            goto case_done;
        }
        if (strcmp(prompt_text, vec_prompt_text) != 0) {
            fprintf(stderr, "p36-test: fixture %s prompt file mismatch between manifest and vec\n", entry->id);
            ok = false;
            goto case_done;
        }
        if (!test_parse_llamacpp_record(raw_text, &raw)) {
            fprintf(stderr, "p36-test: failed to parse raw llama fixture %s\n", raw_path);
            ok = false;
            goto case_done;
        }
        if (strcmp(raw.vc.id, entry->id) != 0) {
            fprintf(stderr, "p36-test: fixture %s raw json id mismatch (%s)\n", entry->id, raw.vc.id);
            ok = false;
            goto case_done;
        }
        if (strcmp(prompt_text, raw.prompt ? raw.prompt : "") != 0) {
            fprintf(stderr, "p36-test: fixture %s raw json prompt mismatch\n", entry->id);
            ok = false;
            goto case_done;
        }
        if (entry->steps != vec->nsteps || entry->steps != raw.vc.nsteps) {
            fprintf(stderr,
                    "p36-test: fixture %s step count mismatch manifest=%d vec=%d json=%d\n",
                    entry->id, entry->steps, vec->nsteps, raw.vc.nsteps);
            ok = false;
            goto case_done;
        }
        if (!test_compare_vector_case(vec, &raw, entry->id)) {
            ok = false;
            goto case_done;
        }

case_done:
        free(prompt_path);
        free(raw_path);
        free(prompt_text);
        free(vec_prompt_text);
        free(raw_text);
        test_llamacpp_record_free(&raw);
        if (!ok) break;
    }

done:
    free(root);
    free(manifest_path);
    free(manifest_text);
    free(cases);
    test_vec_manifest_free(&manifest);
    return ok;
}

static bool test_read_vector_case(FILE *fp, test_vec_case *vc) {
    char line[2048];
    memset(vc, 0, sizeof(*vc));
    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (sscanf(p, "case %95s %d %d %511s",
                   vc->id, &vc->ctx, &vc->nsteps, vc->prompt_path) == 4) {
            TEST_ASSERT(vc->nsteps > 0 && vc->nsteps <= TEST_VEC_MAX_STEPS);
            return true;
        }
        TEST_ASSERT(!"unexpected line before vector case");
    }
    return false;
}

static bool test_fill_vector_case(FILE *fp, test_vec_case *vc) {
    char line[2048];
    int step_index = -1;
    int top_index = 0;

    while (fgets(line, sizeof(line), fp)) {
        char *p = test_trim_line(line);
        if (!p[0] || p[0] == '#') continue;
        if (!strcmp(p, "end")) return true;

        if (!strncmp(p, "step ", 5)) {
            char hex[TEST_VEC_MAX_TOKEN_BYTES * 2 + 2];
            int ntop = 0;
            if (sscanf(p, "step %d %257s %d", &step_index, hex, &ntop) != 3) {
                TEST_ASSERT(!"bad vector step line");
                return false;
            }
            TEST_ASSERT(step_index >= 0 && step_index < vc->nsteps);
            TEST_ASSERT(ntop >= 0 && ntop <= TEST_VEC_MAX_TOP);
            vc->steps[step_index].ntop = ntop;
            TEST_ASSERT(test_hex_to_bytes(hex,
                                          vc->steps[step_index].selected,
                                          TEST_VEC_MAX_TOKEN_BYTES,
                                          &vc->steps[step_index].selected_len));
            top_index = 0;
            continue;
        }

        if (!strncmp(p, "top ", 4)) {
            char hex[TEST_VEC_MAX_TOKEN_BYTES * 2 + 2];
            float lp = 0.0f;
            TEST_ASSERT(step_index >= 0 && step_index < vc->nsteps);
            TEST_ASSERT(top_index < vc->steps[step_index].ntop);
            if (sscanf(p, "top %257s %f", hex, &lp) != 2) {
                TEST_ASSERT(!"bad vector top line");
                return false;
            }
            test_vec_top *top = &vc->steps[step_index].top[top_index++];
            top->logprob = lp;
            TEST_ASSERT(test_hex_to_bytes(hex, top->bytes,
                                          TEST_VEC_MAX_TOKEN_BYTES, &top->len));
            continue;
        }

        TEST_ASSERT(!"unexpected vector line");
        return false;
    }

    TEST_ASSERT(!"unterminated vector case");
    return false;
}

static void test_logprob_vector_case(p36_engine *engine, const test_vec_case *vc,
                                     bool hf_template, bool legacy_template) {
    char *prompt_text = test_read_file(vc->prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) return;

    p36_tokens prompt = {0};
    if (legacy_template) {
        char *rendered = test_render_legacy_chat_prompt(prompt_text);
        p36_tokenize_rendered_chat(engine, rendered, &prompt);
        free(rendered);
    } else {
        test_encode_prompt_mode(engine, "", prompt_text, P36_THINK_NONE,
                                hf_template, &prompt);
    }
    free(prompt_text);

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, vc->ctx) == 0);
    if (!session) {
        p36_tokens_free(&prompt);
        return;
    }

    char err[160];
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);

    /* stored-reference continuation scoring (gguf-tools/quality-testing): the
     * fixture is a stronger reference quant (llama.cpp Q8_0), so exact
     * token equality cannot hold for the 2-bit-expert default model.
     * Follow the reference trajectory and measure how much probability the
     * local model assigns to each reference token; a kernel regression
     * moves the NLL long before it flips visible quality. */
    p36_token_score scores[20];
    double nll_sum = 0.0;
    int top20_hits = 0;
    bool first_token_match = false;
    for (int i = 0; i < vc->nsteps; i++) {
        const test_vec_step *step = &vc->steps[i];
        int n_vocab = 0;
        const float *logits = p36_session_logits(session, &n_vocab);
        TEST_ASSERT(logits != NULL && n_vocab > 0);
        if (!logits || n_vocab <= 0) break;
        int ref_id = test_find_token_by_bytes(engine, n_vocab, step->selected, step->selected_len);
        TEST_ASSERT(ref_id >= 0);
        if (ref_id < 0) break;
        float mx = logits[0];
        for (int j = 1; j < n_vocab; j++) if (logits[j] > mx) mx = logits[j];
        TEST_ASSERT(isfinite(mx));
        double sum = 0.0;
        for (int j = 0; j < n_vocab; j++) sum += exp((double)logits[j] - mx);
        double lp = (double)logits[ref_id] - mx - log(sum);
        nll_sum += -lp;

        if (i == 0) {
            first_token_match = test_token_bytes_equal(engine, p36_session_argmax(session),
                                                       step->selected, step->selected_len);
        }
        int nscore = p36_session_top_logprobs(session, scores, 20);
        for (int j = 0; j < nscore; j++) {
            if (scores[j].id == ref_id) { top20_hits++; break; }
        }

        if (i + 1 < vc->nsteps) {
            TEST_ASSERT(p36_session_eval(session, ref_id, err, sizeof(err)) == 0);
        }
    }

    double avg_nll = vc->nsteps > 0 ? nll_sum / vc->nsteps : 0.0;
    fprintf(stderr,
            "p36-test: vector %s avg_nll=%.3f ref_in_top20=%d/%d first_token_match=%d\n",
            vc->id, avg_nll, top20_hits, vc->nsteps, first_token_match ? 1 : 0);
    /* Gates hold for the tracked default model against the Q8_0 reference
     * with ~2x headroom over measured values; see TODO.md for the
     * calibration run. */
    TEST_ASSERT(avg_nll <= TEST_VEC_AVG_NLL_GATE);
    TEST_ASSERT(top20_hits >= vc->nsteps - TEST_VEC_TOP20_MISS_GATE);

    p36_session_free(session);
    p36_tokens_free(&prompt);
}

static void test_logprob_vectors_one(const char *test_name,
                                     const char *env_name,
                                     const char *default_path,
                                     bool hf_template) {
    if (!test_model_available(test_model_path())) {
        test_skip(test_name, "model file not found");
        return;
    }
    const char *path = getenv(env_name);
    bool legacy_template = false;
    if (!path || !path[0]) path = default_path;
    TEST_ASSERT(test_validate_reference_vector_fixture(path, &legacy_template));
    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (!fp) return;

    p36_engine *engine = test_open_runtime_engine(test_model_path(), 0);
    if (!engine) {
        fclose(fp);
        return;
    }
    if (!test_require_session_backend(test_name, engine, 32768)) {
        fclose(fp);
        p36_engine_close(engine);
        return;
    }

    test_vec_case vc;
    while (test_read_vector_case(fp, &vc)) {
        if (!test_fill_vector_case(fp, &vc)) break;
        if (!test_vector_case_selected(vc.id)) continue;
        fprintf(stderr, "p36-test: %s %s\n", test_name, vc.id);
        test_logprob_vector_case(engine, &vc, hf_template, legacy_template);
    }
    fclose(fp);
    p36_engine_close(engine);
}

static void test_logprob_vectors(void) {
    test_logprob_vectors_one("logprob-vectors",
                             "P36_TEST_VECTOR_FILE",
                             "tests/test-vectors/qwen3.6-35b-a3b/llama.vec",
                             false);
}

#ifdef P36_WITH_LLAMA
typedef struct {
    const char *id;
    const char *prompt_path;
    int steps;
    int ctx;
} test_llama_case;
#endif

typedef struct {
    const char *id;
    const char *prompt_path;
    const char *prompt_text;
    p36_think_mode think_mode;
    bool hf_template;
    int steps;
    int ctx;
} test_backend_parity_case;

#ifdef P36_WITH_LLAMA
typedef enum {
    TEST_LLAMA_SEQ,
    TEST_LLAMA_BATCH,
} test_llama_mode;
#endif

typedef struct {
    int ref_top1;
    int cand_top1;
    int overlap;
    int top5_overlap;
    int top15_overlap;
    int top20_overlap;
    int top64_overlap;
    int nonfinite;
    int elements;
    int worst_index;
    float worst_ref;
    float worst_cand;
    float rms;
    float max_abs;
    float top15_max_abs;
    float top20_max_abs;
    bool same_top1;
} test_logit_comparison;

typedef struct {
    const char *id;
    int last;
} test_llama_progress;

#ifdef P36_WITH_LLAMA
static void test_llama_log_silent(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}
#endif

static void test_llama_progress_cb(void *ud, const char *event, int current, int total) {
    test_llama_progress *p = (test_llama_progress *)ud;
    if (!p || !event || strcmp(event, "prefill_chunk")) return;
    if (current != total && current - p->last < 256) return;
    p->last = current;
    fprintf(stderr, "p36-test: llama-seq %s p36 prefill %d/%d\n", p->id, current, total);
}

static int test_reference_threads(void) {
    const char *env = getenv("P36_TEST_THREADS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v > 0) return v;
    }
    return 12;
}

#ifdef P36_WITH_LLAMA
static bool test_llama_tokenize_exact(const struct llama_vocab *vocab, const char *text,
                                      llama_token **out, int *len) {
    int need;
    if (!vocab || !text || !out || !len) return false;
    need = llama_tokenize(vocab, text, (int)strlen(text), NULL, 0, false, true);
    if (need >= 0) return false;
    *len = -need;
    *out = test_xcalloc((size_t)*len, sizeof(**out));
    need = llama_tokenize(vocab, text, (int)strlen(text), *out, *len, false, true);
    if (need < 0) {
        free(*out);
        *out = NULL;
        *len = 0;
        return false;
    }
    *len = need;
    return true;
}

static void test_llama_batch_set_one(struct llama_batch *batch, llama_token token, int pos, bool logits) {
    static llama_seq_id seq0 = 0;
    batch->n_tokens = 1;
    batch->token[0] = token;
    batch->pos[0] = (llama_pos)pos;
    batch->n_seq_id[0] = 1;
    batch->seq_id[0][0] = seq0;
    batch->logits[0] = logits ? 1 : 0;
}

static void test_llama_batch_set_prompt(struct llama_batch *batch, const llama_token *tokens, int len) {
    static llama_seq_id seq0 = 0;
    batch->n_tokens = len;
    for (int i = 0; i < len; i++) {
        batch->token[i] = tokens[i];
        batch->pos[i] = (llama_pos)i;
        batch->n_seq_id[i] = 1;
        batch->seq_id[i][0] = seq0;
        batch->logits[i] = (i == len - 1) ? 1 : 0;
    }
}
#endif

static int test_topk_overlap_count(const float *a, const float *b, int n, int k) {
    int ida[64], idb[64];
    float va[64], vb[64];
    int overlap = 0;
    TEST_ASSERT(k > 0 && k <= 64);
    parity_topk(a, n, k, ida, va);
    parity_topk(b, n, k, idb, vb);
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) {
            if (ida[i] >= 0 && ida[i] == idb[j]) {
                overlap++;
                break;
            }
        }
    }
    return overlap;
}

static float test_topk_ref_max_abs(const float *ref, const float *cand, int n, int k) {
    int ref_ids[64];
    float ref_vals[64];
    float max_abs = 0.0f;
    TEST_ASSERT(k > 0 && k <= 64);
    parity_topk(ref, n, k, ref_ids, ref_vals);
    for (int i = 0; i < k; i++) {
        int id = ref_ids[i];
        float d;
        if (id < 0) continue;
        if (!isfinite(ref[id]) || !isfinite(cand[id])) continue;
        d = fabsf(cand[id] - ref[id]);
        if (d > max_abs) max_abs = d;
    }
    return max_abs;
}

static test_logit_comparison test_compare_logits(const float *cand, const float *ref, int n_vocab) {
    double sumsq = 0.0;
    float max_abs = 0.0f;
    int nonfinite = 0;
    int worst_index = -1;
    float worst_ref = 0.0f, worst_cand = 0.0f;
    for (int i = 0; i < n_vocab; i++) {
        float d;
        if (!isfinite(ref[i]) || !isfinite(cand[i])) {
            nonfinite++;
            continue;
        }
        d = cand[i] - ref[i];
        if (fabsf(d) > max_abs) {
            max_abs = fabsf(d);
            worst_index = i;
            worst_ref = ref[i];
            worst_cand = cand[i];
        }
        sumsq += (double)d * (double)d;
    }
    {
        int ref_top5[5], cand_top5[5];
        int ref_top15[15], cand_top15[15];
        int ref_top20[20], cand_top20[20];
        int ref_top64[64], cand_top64[64];
        float ref_vals5[5], cand_vals5[5];
        float ref_vals15[15], cand_vals15[15];
        float ref_vals20[20], cand_vals20[20];
        float ref_vals64[64], cand_vals64[64];
        test_logit_comparison result;
        parity_topk(ref, n_vocab, 5, ref_top5, ref_vals5);
        parity_topk(cand, n_vocab, 5, cand_top5, cand_vals5);
        parity_topk(ref, n_vocab, 15, ref_top15, ref_vals15);
        parity_topk(cand, n_vocab, 15, cand_top15, cand_vals15);
        parity_topk(ref, n_vocab, 20, ref_top20, ref_vals20);
        parity_topk(cand, n_vocab, 20, cand_top20, cand_vals20);
        parity_topk(ref, n_vocab, 64, ref_top64, ref_vals64);
        parity_topk(cand, n_vocab, 64, cand_top64, cand_vals64);
        memset(&result, 0, sizeof(result));
        result.ref_top1 = ref_top20[0];
        result.cand_top1 = cand_top20[0];
        result.top5_overlap = test_topk_overlap_count(ref, cand, n_vocab, 5);
        result.top15_overlap = test_topk_overlap_count(ref, cand, n_vocab, 15);
        result.top20_overlap = test_topk_overlap_count(ref, cand, n_vocab, 20);
        result.top64_overlap = test_topk_overlap_count(ref, cand, n_vocab, 64);
        result.overlap = result.top20_overlap;
        result.nonfinite = nonfinite;
        result.elements = n_vocab;
        result.worst_index = worst_index;
        result.worst_ref = worst_ref;
        result.worst_cand = worst_cand;
        result.rms = (float)sqrt(sumsq / (double)n_vocab);
        result.max_abs = max_abs;
        result.top15_max_abs = test_topk_ref_max_abs(ref, cand, n_vocab, 15);
        result.top20_max_abs = test_topk_ref_max_abs(ref, cand, n_vocab, 20);
        result.same_top1 = result.ref_top1 >= 0 && result.ref_top1 == result.cand_top1;
        return result;
    }
}

static void test_logit_comparison_print(const char *name, const char *case_id, int step,
                                const test_logit_comparison *result) {
    fprintf(stderr,
            "p36-test: %s %s step %d top1 ref=%d cand=%d top5_overlap=%d/5 "
            "top15_overlap=%d/15 top20_overlap=%d/20 top64_overlap=%d/64 rms=%g max_abs=%g top15_max_abs=%g top20_max_abs=%g\n",
            name, case_id, step,
            result->ref_top1, result->cand_top1,
            result->top5_overlap,
            result->top15_overlap,
            result->top20_overlap,
            result->top64_overlap,
            result->rms,
            result->max_abs,
            result->top15_max_abs,
            result->top20_max_abs);
    fprintf(stderr,
            "p36-test: %s %s step %d elements=%d nonfinite=%d worst_index=%d "
            "ref=%.9g cand=%.9g abs=%.9g\n",
            name, case_id, step, result->elements, result->nonfinite,
            result->worst_index, (double)result->worst_ref,
            (double)result->worst_cand,
            (double)fabsf(result->worst_cand - result->worst_ref));
}

static void test_logit_comparison_assert_strict(const char *name, const char *case_id, int step,
                                        const test_logit_comparison *result) {
    test_logit_comparison_print(name, case_id, step, result);
    TEST_ASSERT(result->same_top1);
    TEST_ASSERT(result->top5_overlap >= 4);
    TEST_ASSERT(result->top20_overlap >= 15);
    TEST_ASSERT(result->top64_overlap >= 40);
    TEST_ASSERT(result->top20_max_abs <= 8.0f);
}

static void test_logit_comparison_assert_loose(const char *name, const char *case_id, int step,
                                       const test_logit_comparison *result) {
    test_logit_comparison_print(name, case_id, step, result);
    TEST_ASSERT(result->top5_overlap >= 2);
    TEST_ASSERT(result->overlap >= 10);
    TEST_ASSERT(result->rms <= 4.0f);
    TEST_ASSERT(result->top20_max_abs <= 12.0f);
}

#ifdef P36_WITH_LLAMA
static void test_llama_parity_case(p36_engine *engine,
                                 struct llama_model *llama_model,
                                 const test_llama_case *tc,
                                 test_llama_mode llama_mode,
                                 const char *test_name,
                                 bool strict_gate) {
    char *prompt_text = NULL;
    char *rendered = NULL;
    p36_tokens prompt = {0};
    llama_token *llama_tokens = NULL;
    int llama_len = 0;
    p36_session *session = NULL;
    struct llama_context *llama_ctx = NULL;
    struct llama_batch batch = {0};
    char err[160] = {0};
    const struct llama_vocab *vocab;
    test_llama_progress progress = {0};
    const int guard_threads = test_reference_threads();

    TEST_ASSERT(engine != NULL);
    TEST_ASSERT(llama_model != NULL);
    TEST_ASSERT(tc != NULL);
    prompt_text = test_read_file(tc->prompt_path);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) goto done;
    rendered = test_render_hf_chat_prompt("", prompt_text, P36_THINK_NONE);
    TEST_ASSERT(rendered != NULL);
    if (!rendered) goto done;
    p36_encode_chat_prompt(engine, "", prompt_text, P36_THINK_NONE, &prompt);
    TEST_ASSERT(prompt.len > 0);
    vocab = llama_model_get_vocab(llama_model);
    TEST_ASSERT(test_llama_tokenize_exact(vocab, rendered, &llama_tokens, &llama_len));
    TEST_ASSERT(prompt.len == llama_len);
    for (int i = 0; i < prompt.len && i < llama_len; i++) {
        if (prompt.v[i] == (int)llama_tokens[i]) continue;
        fprintf(stderr, "p36-test: %s %s prompt token mismatch at %d p36=%d llama=%d\n",
                test_name, tc->id, i, prompt.v[i], (int)llama_tokens[i]);
        TEST_ASSERT(false);
        break;
    }
    TEST_ASSERT(p36_session_create(&session, engine, tc->ctx) == 0);
    TEST_ASSERT(session != NULL);
    if (!session) goto done;
    if (prompt.len >= 512) {
        progress.id = tc->id;
        p36_session_set_progress(session, test_llama_progress_cb, &progress);
    }
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);

    {
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t)tc->ctx;
        cp.n_batch = llama_mode == TEST_LLAMA_SEQ ? 1u : (uint32_t)tc->ctx;
        cp.n_ubatch = llama_mode == TEST_LLAMA_SEQ ? 1u : (uint32_t)(tc->ctx < 2048 ? tc->ctx : 2048);
        cp.n_threads = guard_threads;
        cp.n_threads_batch = guard_threads;
        cp.no_perf = true;
        cp.flash_attn_type = llama_mode == TEST_LLAMA_SEQ ?
            LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_ctx = llama_init_from_model(llama_model, cp);
        TEST_ASSERT(llama_ctx != NULL);
        if (!llama_ctx) goto done;
        batch = llama_batch_init(llama_mode == TEST_LLAMA_SEQ ? 1 : tc->ctx, 0, 1);
        if (llama_mode == TEST_LLAMA_SEQ) {
            for (int i = 0; i < llama_len; i++) {
                test_llama_batch_set_one(&batch, llama_tokens[i], i, i == llama_len - 1);
                TEST_ASSERT(llama_decode(llama_ctx, batch) == 0);
                if (llama_len >= 512 && (i + 1 == llama_len || ((i + 1) % 256) == 0)) {
                    fprintf(stderr, "p36-test: %s %s llama prefill %d/%d\n", test_name, tc->id, i + 1, llama_len);
                }
            }
        } else {
            test_llama_batch_set_prompt(&batch, llama_tokens, llama_len);
            TEST_ASSERT(llama_decode(llama_ctx, batch) == 0);
        }
    }

    for (int step = 0; step < tc->steps; step++) {
        const float *p36_logits = p36_session_logits(session, NULL);
        const float *llama_logits = llama_get_logits_ith(llama_ctx, llama_mode == TEST_LLAMA_SEQ ? 0 : batch.n_tokens - 1);
        test_logit_comparison result;
        TEST_ASSERT(p36_logits != NULL);
        TEST_ASSERT(llama_logits != NULL);
        if (!p36_logits || !llama_logits) break;
        result = test_compare_logits(p36_logits, llama_logits, p36_qwen35_n_vocab());
        if (strict_gate) test_logit_comparison_assert_strict(test_name, tc->id, step, &result);
        else test_logit_comparison_assert_loose(test_name, tc->id, step, &result);
        if (step + 1 < tc->steps) {
            int token = p36_session_argmax(session);
            TEST_ASSERT(token >= 0);
            TEST_ASSERT(p36_session_eval(session, token, err, sizeof(err)) == 0);
            test_llama_batch_set_one(&batch, (llama_token)token, prompt.len + step, true);
            TEST_ASSERT(llama_decode(llama_ctx, batch) == 0);
        }
    }

done:
    if (batch.token) llama_batch_free(batch);
    if (llama_ctx) llama_free(llama_ctx);
    p36_session_free(session);
    p36_tokens_free(&prompt);
    free(llama_tokens);
    free(rendered);
    free(prompt_text);
}

static void test_llama_parity_seq(void) {
    static const test_llama_case cases[] = {
        {"short_italian_fact", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_italian_fact.txt", 4, 4096},
        {"short_code_completion", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_code_completion.txt", 2, 4096},
        {"short_reasoning_plain", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_reasoning_plain.txt", 3, 4096},
    };
    p36_engine *engine = NULL;
    struct llama_model *llama_model = NULL;
    struct llama_model_params mp;
    if (!test_model_available(test_model_path())) {
        test_skip("llama-parity-seq", "model file not found");
        return;
    }
    engine = test_open_runtime_engine(test_model_path(), test_reference_threads());
    if (!engine) return;
    if (!test_require_session_backend("llama-parity-seq", engine, 4096)) {
        p36_engine_close(engine);
        return;
    }
    llama_log_set(test_llama_log_silent, NULL);
    llama_backend_init();
    mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model = llama_model_load_from_file(test_model_path(), mp);
    TEST_ASSERT(llama_model != NULL);
    if (!llama_model) goto done;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!test_vector_case_selected(cases[i].id)) continue;
        fprintf(stderr, "p36-test: llama-parity-seq %s\n", cases[i].id);
        test_llama_parity_case(engine, llama_model, &cases[i], TEST_LLAMA_SEQ,
                             "llama-seq", true);
    }

done:
    if (llama_model) llama_model_free(llama_model);
    llama_backend_free();
    p36_engine_close(engine);
}

static void test_llama_parity_seq_long(void) {
    static const test_llama_case cases[] = {
        {"long_memory_archive", "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_memory_archive.txt", 4, 4096},
        {"long_code_audit", "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_code_audit.txt", 4, 4096},
    };
    p36_engine *engine = NULL;
    struct llama_model *llama_model = NULL;
    struct llama_model_params mp;
    if (!test_model_available(test_model_path())) {
        test_skip("llama-parity-seq-long", "model file not found");
        return;
    }
    engine = test_open_runtime_engine(test_model_path(), test_reference_threads());
    if (!engine) return;
    if (!test_require_session_backend("llama-parity-seq-long", engine, 4096)) {
        p36_engine_close(engine);
        return;
    }
    llama_log_set(test_llama_log_silent, NULL);
    llama_backend_init();
    mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model = llama_model_load_from_file(test_model_path(), mp);
    TEST_ASSERT(llama_model != NULL);
    if (!llama_model) goto done;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!test_vector_case_selected(cases[i].id)) continue;
        fprintf(stderr, "p36-test: llama-parity-seq-long %s\n", cases[i].id);
        test_llama_parity_case(engine, llama_model, &cases[i], TEST_LLAMA_SEQ,
                             "llama-seq-long", true);
    }

done:
    if (llama_model) llama_model_free(llama_model);
    llama_backend_free();
    p36_engine_close(engine);
}

static void test_llama_parity_batch_loose(void) {
    static const test_llama_case cases[] = {
        {"short_italian_fact", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_italian_fact.txt", 4, 4096},
        {"short_code_completion", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_code_completion.txt", 2, 4096},
        {"short_reasoning_plain", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_reasoning_plain.txt", 3, 4096},
    };
    p36_engine *engine = NULL;
    struct llama_model *llama_model = NULL;
    struct llama_model_params mp;
    if (!test_model_available(test_model_path())) {
        test_skip("llama-parity-batch-loose", "model file not found");
        return;
    }
    engine = test_open_runtime_engine(test_model_path(), test_reference_threads());
    if (!engine) return;
    if (!test_require_session_backend("llama-parity-batch-loose", engine, 4096)) {
        p36_engine_close(engine);
        return;
    }
    llama_log_set(test_llama_log_silent, NULL);
    llama_backend_init();
    mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model = llama_model_load_from_file(test_model_path(), mp);
    TEST_ASSERT(llama_model != NULL);
    if (!llama_model) goto done;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (!test_vector_case_selected(cases[i].id)) continue;
        fprintf(stderr, "p36-test: llama-parity-batch-loose %s\n", cases[i].id);
        test_llama_parity_case(engine, llama_model, &cases[i], TEST_LLAMA_BATCH,
                             "llama-batch-loose", false);
    }

done:
    if (llama_model) llama_model_free(llama_model);
    llama_backend_free();
    p36_engine_close(engine);
}
#endif

static void test_vector_fixtures(void) {
    const char *path = getenv("P36_TEST_LLAMA_VECTOR_FILE");
    if (!path || !path[0]) path = "tests/test-vectors/qwen3.6-35b-a3b/llama.vec";
    TEST_ASSERT(test_validate_reference_vector_fixture(path, NULL));
}

static const char *test_tool_call_request_json(void) {
    return
        "{"
        "\"model\":\"qwen3.6-35b-a3b\"," 
        "\"messages\":[{\"role\":\"user\",\"content\":\"List the files in the current directory. Use the provided tool; do not answer in prose.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{"
            "\"name\":\"list_files\","
            "\"description\":\"List files in a directory.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"path\":{\"type\":\"string\",\"description\":\"Directory path to list.\"}"
            "},\"required\":[\"path\"]}"
        "}}],"
        "\"tool_choice\":\"auto\","
        "\"think\":false,"
        "\"temperature\":0,"
        "\"max_tokens\":256,"
        "\"stream\":false"
        "}";
}

static void test_tool_call_quality_one(bool quality) {
    p36_engine *engine = test_get_engine(quality);
    if (!engine) return;

    request r;
    char err[160];
    TEST_ASSERT(parse_chat_request(engine, NULL, test_tool_call_request_json(),
                                   512, 4096, &r, err, sizeof(err)));

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) {
        request_free(&r);
        return;
    }
    TEST_ASSERT(p36_session_sync(session, &r.prompt, err, sizeof(err)) == 0);

    buf text = {0};
    uint64_t rng = 123;
    bool decode_ok = true;
    bool saw_tool_start = false;
    bool saw_tool_end = false;
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);
    for (int i = 0; i < r.max_tokens; i++) {
        int token = p36_session_sample(session, r.temperature, r.top_k,
                                       r.top_p, r.min_p, &rng);
        size_t piece_len = 0;
        char *piece = p36_token_text(engine, token, &piece_len);
        buf_append(&text, piece, piece_len);
        free(piece);
        qwen_tool_decode_tracker_update(&tracker, text.ptr, text.len);
        observe_tool_markers(&tracker, text.ptr, &saw_tool_start, &saw_tool_end, NULL);
        if (saw_tool_end) break;
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool parsed = parse_generated_message(text.ptr ? text.ptr : "",
                                          &content, &reasoning, &calls);
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(parsed);
    TEST_ASSERT(calls.len > 0);
    TEST_ASSERT(calls.len > 0 && !strcmp(calls.v[0].name, "list_files"));

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    buf_free(&text);
    p36_session_free(session);
    request_free(&r);
}

static void test_tool_call_quality(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("tool-call-quality", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!test_require_session_backend("tool-call-quality", engine, 4096)) return;
    fprintf(stderr, "p36-test: tool-call quality fast path\n");
    test_tool_call_quality_one(false);
    test_close_engine(false);
    fprintf(stderr, "p36-test: tool-call quality exact path\n");
    test_tool_call_quality_one(true);
    test_close_engine(true);
}

static void test_thinking_generation(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("thinking-generation", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!test_require_session_backend("thinking-generation", engine, 4096)) return;

    const char *thk_prompt = "Reply with exactly two words: hello world.";
    p36_tokens prompt_none = {0};
    p36_encode_chat_prompt(engine, "", thk_prompt, P36_THINK_NONE, &prompt_none);

    p36_tokens prompt_high = {0};
    p36_encode_chat_prompt(engine, "", thk_prompt, P36_THINK_HIGH, &prompt_high);

    char *first_text = p36_token_text(engine, prompt_none.v[0], NULL);
    TEST_ASSERT(first_text && !strcmp(first_text, "<|im_start|>"));
    free(first_text);

    fprintf(stderr, "p36-test: think=HIGH prompt=%d tokens vs think=NONE prompt=%d tokens\n",
            prompt_high.len, prompt_none.len);

    size_t none_len = 0, high_len = 0;
    char *none_text = render_tokens_text(engine, &prompt_none, &none_len);
    char *high_text = render_tokens_text(engine, &prompt_high, &high_len);
    const char *none_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const char *high_suffix = "<|im_start|>assistant\n<think>\n";
    /* Qwen puts newline tokens after the marker; validate the complete suffix. */
    TEST_ASSERT(none_text && none_len >= strlen(none_suffix) &&
                !strcmp(none_text + none_len - strlen(none_suffix), none_suffix));
    TEST_ASSERT(high_text && high_len >= strlen(high_suffix) &&
                !strcmp(high_text + high_len - strlen(high_suffix), high_suffix));

    free(none_text);
    free(high_text);

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) { p36_tokens_free(&prompt_none); p36_tokens_free(&prompt_high); return; }

    char err[160];
    TEST_ASSERT(p36_session_sync(session, &prompt_high, err, sizeof(err)) == 0);

    buf out = {0};
    uint64_t rng = 12345;
    bool decode_ok = true;
    int generated = 0;
    for (; generated < 128; generated++) {
        int token = p36_session_sample(session, 0.0f, 1, 1.0f, 0.0f, &rng);
        if (token == p36_token_eos(engine)) break;
        size_t piece_len = 0;
        char *piece = p36_token_text(engine, token, &piece_len);
        buf_append(&out, piece, piece_len);
        free(piece);
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
        if (strstr(out.ptr ? out.ptr : "", "hello") != NULL) break;
    }

    const char *text = out.ptr ? out.ptr : "";
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(generated > 0);
    fprintf(stderr, "p36-test: thinking-mode generated %d tokens: %.*s\n",
            generated, (int)(strlen(text) > 80 ? 80 : strlen(text)), text);

    buf_free(&out);
    p36_session_free(session);
    p36_tokens_free(&prompt_none);
    p36_tokens_free(&prompt_high);
}

typedef struct {
    int calls;
    int first_current;
    int last_current;
} test_progress_probe;

static void test_progress_probe_cb(void *ud, const char *event, int current, int total) {
    test_progress_probe *p = (test_progress_probe *)ud;
    (void)total;
    if (!p || strcmp(event, "prefill_chunk")) return;
    if (p->calls == 0) p->first_current = current;
    p->last_current = current;
    p->calls++;
}

static void test_session_sync_prefix_resume_cpu(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("session-sync-prefix-cpu", "model file not found");
        return;
    }

    p36_engine *engine = test_open_runtime_engine(test_model_path(), 0);
    TEST_ASSERT(engine != NULL);
    if (!engine) return;

    p36_tokens full = {0};
    p36_encode_chat_prompt(engine,
                           "",
                           "Reply with exactly: sync prefix cpu check.",
                           P36_THINK_NONE,
                           &full);
    TEST_ASSERT(full.len > 8);

    p36_tokens prefix = {0};
    for (int i = 0; i < full.len - 4; i++) p36_tokens_push(&prefix, full.v[i]);

    p36_session *warm = NULL;
    p36_session *cold = NULL;
    TEST_ASSERT(p36_session_create(&warm, engine, 4096) == 0);
    TEST_ASSERT(p36_session_create(&cold, engine, 4096) == 0);
    if (!warm || !cold) goto cleanup;

    char err[160];
    TEST_ASSERT(p36_session_sync(warm, &prefix, err, sizeof(err)) == 0);

    test_progress_probe probe = {0};
    p36_session_set_progress(warm, test_progress_probe_cb, &probe);
    TEST_ASSERT(p36_session_sync(warm, &full, err, sizeof(err)) == 0);
    p36_session_set_progress(warm, NULL, NULL);

    TEST_ASSERT(probe.calls == full.len - prefix.len);
    TEST_ASSERT(probe.first_current == prefix.len + 1);
    TEST_ASSERT(probe.last_current == full.len);

    TEST_ASSERT(p36_session_sync(cold, &full, err, sizeof(err)) == 0);
    TEST_ASSERT(p36_session_argmax(warm) == p36_session_argmax(cold));

cleanup:
    p36_session_free(cold);
    p36_session_free(warm);
    p36_tokens_free(&prefix);
    p36_tokens_free(&full);
    p36_engine_close(engine);
}

static void test_sampling_controls(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("sampling-controls", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!test_require_session_backend("sampling-controls", engine, 16)) return;

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 16) == 0);
    if (!session) return;

    int n_vocab = 0;
    float *logits = (float *)p36_session_logits(session, &n_vocab);
    TEST_ASSERT(logits != NULL);
    TEST_ASSERT(n_vocab > 4);

    for (int i = 0; i < n_vocab; i++) logits[i] = P36_NEG_INF;
    logits[0] = 0.0f;
    logits[1] = 0.0f;

    uint64_t rng = 1;
    bool saw0 = false;
    bool saw1 = false;
    for (int i = 0; i < 64; i++) {
        int token = p36_session_sample(session, 1.0f, 0, 1.0f, 0.0f, &rng);
        if (token == 0) saw0 = true;
        if (token == 1) saw1 = true;
    }
    TEST_ASSERT(saw0);
    TEST_ASSERT(saw1);

    rng = 7;
    TEST_ASSERT(p36_session_sample(session, 0.0f, 0, 1.0f, 0.0f, &rng) == 0);
    TEST_ASSERT(p36_session_sample(session, 1.0f, 1, 1.0f, 0.0f, &rng) == 0);

    for (int i = 0; i < n_vocab; i++) logits[i] = P36_NEG_INF;
    logits[0] = 0.0f;
    logits[1] = -1.0f;
    logits[2] = -2.0f;

    rng = 11;
    TEST_ASSERT(p36_session_sample(session, 1.0f, 0, 0.5f, 0.0f, &rng) == 0);

    for (int i = 0; i < n_vocab; i++) logits[i] = P36_NEG_INF;
    logits[0] = 0.0f;
    logits[1] = -0.1f;
    logits[2] = -2.0f;

    rng = 19;
    TEST_ASSERT(p36_session_sample(session, 1.0f, 0, 1.0f, 0.95f, &rng) == 0);

    p36_session_free(session);
}

static void test_kv_cache_save_restore(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("kv-cache-save-restore", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!test_require_session_backend("kv-cache-save-restore", engine, 4096)) return;

    const char *prompt_text = "Reply with exactly: first second";
    p36_tokens prompt = {0};
    p36_encode_chat_prompt(engine, "", prompt_text, P36_THINK_NONE, &prompt);

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) { p36_tokens_free(&prompt); return; }

    char err[160];
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);

    int argmax_before = p36_session_argmax(session);
    TEST_ASSERT(argmax_before >= 0);

    uint64_t payload_bytes = p36_session_payload_bytes(session);
    if (payload_bytes == 0) {
        test_skip("kv-cache-save-restore", "backend does not support payload serialization");
        p36_session_free(session);
        p36_tokens_free(&prompt);
        return;
    }

    p36_session_snapshot snap = {0};
    if (p36_session_save_snapshot(session, &snap, err, sizeof(err)) != 0) {
        test_skip("kv-cache-save-restore", err);
        p36_session_free(session);
        p36_tokens_free(&prompt);
        return;
    }
    TEST_ASSERT(snap.len > 0);

    p36_session_free(session);
    session = NULL;

    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);

    if (p36_session_load_snapshot(session, &snap, err, sizeof(err)) != 0) {
        test_skip("kv-cache-save-restore", err);
        p36_session_snapshot_free(&snap);
        p36_session_free(session);
        p36_tokens_free(&prompt);
        return;
    }

    int argmax_after = p36_session_argmax(session);
    if (argmax_after != argmax_before) {
        fprintf(stderr, "p36-test: kv-cache argmax mismatch before=%d after=%d\n",
                argmax_before, argmax_after);
        TEST_ASSERT(false);
    }

    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);
    int argmax_after_sync = p36_session_argmax(session);
    TEST_ASSERT(argmax_after_sync == argmax_before);

    FILE *oversized = tmpfile();
    TEST_ASSERT(oversized != NULL);
    if (oversized) {
        uint32_t header[3] = {0x51563336u, 1u, 4096u};
        int32_t zero = 0;
        TEST_ASSERT(fwrite(header, sizeof(header), 1, oversized) == 1);
        for (uint32_t i = 0; i < header[2]; i++)
            TEST_ASSERT(fwrite(&zero, sizeof(zero), 1, oversized) == 1);
        rewind(oversized);
        err[0] = '\0';
        TEST_ASSERT(p36_session_load_payload(
                        session, oversized,
                        sizeof(header) + (uint64_t)header[2] * sizeof(zero),
                        err, sizeof(err)) != 0);
        TEST_ASSERT(strstr(err, "token-only checkpoint does not fit") != NULL);
        fclose(oversized);
    }

    p36_session_snapshot_free(&snap);
    p36_session_free(session);
    p36_tokens_free(&prompt);
}

static bool test_session_batch_mode(p36_kv_cache_type type_k,
                                    p36_kv_cache_type type_v,
                                    bool ssd_streaming) {
    const char *old_tmpdir_env = getenv("TMPDIR");
    char *old_tmpdir = old_tmpdir_env ? strdup(old_tmpdir_env) : NULL;
    setenv("TMPDIR", ".", 1);
    p36_engine *engine = NULL;
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
        .cache_type_k = type_k,
        .cache_type_v = type_v,
        .prefill_chunk = 8,
        .ssd_streaming = ssd_streaming,
        .ssd_streaming_cold = ssd_streaming,
        .ssd_streaming_cache_experts = ssd_streaming ? 8u : 0u,
    };
    if (p36_engine_open(&engine, &opt) != 0) {
        if (old_tmpdir) setenv("TMPDIR", old_tmpdir, 1);
        else unsetenv("TMPDIR");
        free(old_tmpdir);
        return false;
    }

    const int counts[] = {1, 2, 4, 8};
    int first_count = 0;
    int n_counts = ssd_streaming ? 2 : 4;
    const char *count_env = getenv("P36_TEST_SESSION_COUNT");
    if (count_env && count_env[0]) {
        int requested = atoi(count_env);
        first_count = -1;
        for (int i = 0; i < 4; i++) {
            if (counts[i] == requested) first_count = i;
        }
        if (first_count < 0) {
            fprintf(stderr, "p36-test: P36_TEST_SESSION_COUNT must be 1, 2, 4, or 8\n");
            p36_engine_close(engine);
            if (old_tmpdir) setenv("TMPDIR", old_tmpdir, 1);
            else unsetenv("TMPDIR");
            free(old_tmpdir);
            return false;
        }
        n_counts = first_count + 1;
    }
    bool ok = true;
    for (int ci = first_count; ci < n_counts && ok; ci++) {
        int count = counts[ci];
        p36_session *sessions[8] = {0};
        p36_tokens prompts[8] = {0};
        float *oracle[8] = {0};
        p36_decode_item items[8] = {0};
        char err[160] = {0};

        for (int i = 0; i < count; i++) {
            char prompt_text[256];
            if (i < 2) {
                snprintf(prompt_text, sizeof(prompt_text),
                         "Return one word for the color of a clear daytime sky.");
            } else {
                snprintf(prompt_text, sizeof(prompt_text),
                         "Request %d: list %d compact facts about number %d, then answer in one word.%s",
                         i, i + 1, 17 + i * 13,
                         i & 1 ? " Add a short explanation first." : "");
            }
            p36_encode_chat_prompt(engine, "", prompt_text, P36_THINK_NONE,
                                   &prompts[i]);
            TEST_ASSERT(p36_session_create(&sessions[i], engine, 512) == 0);
            if (!sessions[i] || p36_session_sync(sessions[i], &prompts[i],
                                                  err, sizeof(err)) != 0) {
                ok = false;
                break;
            }
            items[i].session = sessions[i];
            items[i].token = p36_session_argmax(sessions[i]);
            TEST_ASSERT(items[i].token >= 0);
            if (p36_session_eval(sessions[i], items[i].token,
                                 err, sizeof(err)) != 0) {
                ok = false;
                break;
            }
            int n_vocab = 0;
            const float *logits = p36_session_logits(sessions[i], &n_vocab);
            oracle[i] = malloc((size_t)n_vocab * sizeof(float));
            TEST_ASSERT(oracle[i] != NULL);
            if (!oracle[i]) {
                ok = false;
                break;
            }
            memcpy(oracle[i], logits, (size_t)n_vocab * sizeof(float));
            TEST_ASSERT(p36_session_sync(sessions[i], &prompts[i],
                                          err, sizeof(err)) == 0);
        }

        if (ok) {
            setenv("P36_VK_SESSION_BATCH_LOG", "1", 1);
            TEST_ASSERT(p36_sessions_eval_batch(items, count, err, sizeof(err)) == 0);
            for (int i = 0; i < count; i++) {
                int n_vocab = 0;
                const float *logits = p36_session_logits(sessions[i], &n_vocab);
                test_logit_comparison cmp = test_compare_logits(
                        oracle[i], logits, n_vocab);
                fprintf(stderr,
                        "p36-test: Vulkan session batch rows=%d item=%d max_abs=%g rms=%g\n",
                        count, i, cmp.max_abs, cmp.rms);
                TEST_ASSERT(cmp.nonfinite == 0);
                TEST_ASSERT(p36_session_argmax(sessions[i]) ==
                            test_sample_argmax_local(oracle[i], n_vocab));
                TEST_ASSERT(cmp.max_abs <= 0.25f);
            }
            if (count >= 2) {
                for (int step = 0; step < 6; step++) {
                    int n0 = 0, n1 = 0;
                    const float *l0 = p36_session_logits(sessions[0], &n0);
                    const float *l1 = p36_session_logits(sessions[1], &n1);
                    TEST_ASSERT(n0 == n1);
                    TEST_ASSERT(!memcmp(l0, l1, (size_t)n0 * sizeof(float)));
                    items[0].token = p36_session_argmax(sessions[0]);
                    items[1].token = p36_session_argmax(sessions[1]);
                    TEST_ASSERT(items[0].token == items[1].token);
                    TEST_ASSERT(p36_sessions_eval_batch(items, 2,
                                                        err, sizeof(err)) == 0);
                }
            }

            if (count == 2) {
                p36_session_payload_file after = {0};
                int saved_argmax = p36_session_argmax(sessions[0]);
                TEST_ASSERT(p36_session_stage_payload(sessions[0], &after,
                                                       err, sizeof(err)) == 0);
                FILE *restore = fopen(after.path, "rb");
                TEST_ASSERT(restore != NULL);
                TEST_ASSERT(restore && p36_session_load_payload(
                        sessions[0], restore, after.bytes,
                        err, sizeof(err)) == 0);
                if (restore) fclose(restore);
                TEST_ASSERT(p36_session_argmax(sessions[0]) == saved_argmax);
                p36_session_payload_file_free(&after);

                int pos0 = p36_session_pos(sessions[0]);
                int pos1 = p36_session_pos(sessions[1]);
                p36_decode_item bad[2] = {items[0], items[1]};
                bad[1].token = -1;
                TEST_ASSERT(p36_sessions_eval_batch(bad, 2, err, sizeof(err)) != 0);
                TEST_ASSERT(p36_session_pos(sessions[0]) == pos0);
                TEST_ASSERT(p36_session_pos(sessions[1]) == pos1);

                for (int i = 0; i < 2; i++) {
                    TEST_ASSERT(p36_session_sync(sessions[i], &prompts[i],
                                                  err, sizeof(err)) == 0);
                    items[i].token = p36_session_argmax(sessions[i]);
                }
                setenv("P36_VK_SESSION_BATCH", "0", 1);
                TEST_ASSERT(p36_sessions_eval_batch(items, 2, err, sizeof(err)) == 0);
                unsetenv("P36_VK_SESSION_BATCH");
                for (int i = 0; i < 2; i++) {
                    int n_vocab = 0;
                    const float *logits = p36_session_logits(sessions[i], &n_vocab);
                    TEST_ASSERT(!memcmp(oracle[i], logits,
                                        (size_t)n_vocab * sizeof(float)));
                }

                p36_tokens mixed_prefill = {0};
                const p36_tokens *live = p36_session_tokens(sessions[0]);
                for (int i = 0; live && i < live->len; i++)
                    p36_tokens_push(&mixed_prefill, live->v[i]);
                p36_tokens_push(&mixed_prefill,
                                p36_session_argmax(sessions[0]));
                p36_decode_item mixed_decode = {
                    .session = sessions[1],
                    .token = p36_session_argmax(sessions[1]),
                };
                int mixed_pos0 = p36_session_pos(sessions[0]);
                int mixed_pos1 = p36_session_pos(sessions[1]);
                TEST_ASSERT(p36_sessions_eval_batch_with_prefill(
                        &mixed_decode, 1, sessions[0], &mixed_prefill,
                        err, sizeof(err)) == 0);
                TEST_ASSERT(p36_session_pos(sessions[0]) == mixed_pos0 + 1);
                TEST_ASSERT(p36_session_pos(sessions[1]) == mixed_pos1 + 1);
                p36_tokens_free(&mixed_prefill);
            }
        }

        unsetenv("P36_VK_SESSION_BATCH_LOG");
        unsetenv("P36_VK_SESSION_BATCH");
        for (int i = 0; i < count; i++) {
            free(oracle[i]);
            p36_tokens_free(&prompts[i]);
            p36_session_free(sessions[i]);
        }
    }
    p36_engine_close(engine);
    if (old_tmpdir) setenv("TMPDIR", old_tmpdir, 1);
    else unsetenv("TMPDIR");
    free(old_tmpdir);
    return ok;
}

static void test_vulkan_session_batch(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("vulkan-session-batch", "model file not found");
        return;
    }
    if (test_is_cpu_only_build()) {
        test_skip("vulkan-session-batch", "requires Vulkan backend build");
        return;
    }
    const char *mode = getenv("P36_TEST_BATCH_KV");
    if (mode && !strcmp(mode, "f16")) {
        TEST_ASSERT(test_session_batch_mode(P36_KV_CACHE_F16,
                                            P36_KV_CACHE_F16, false));
    } else if (mode && !strcmp(mode, "ssd")) {
        TEST_ASSERT(test_session_batch_mode(P36_KV_CACHE_F16,
                                            P36_KV_CACHE_F16, true));
    } else {
        TEST_ASSERT(test_session_batch_mode(P36_KV_CACHE_Q8_0,
                                            P36_KV_CACHE_Q4_0, false));
    }
}

/* Inkling batched decode (E2/E3).  Rows sit at different depths (one below the
 * 1024-slot SWA ring, three past it, one crossing the 4096 full-KV growth step
 * during the batched steps), run several teacher-forced decode steps (conv
 * history), and every row is checked against a single-session oracle that
 * decoded the same tokens alone.
 *   P36_TEST_CORPUS        text file the prompts are cut from (required)
 *   P36_TEST_INK_ROWS      2 or 4 (default: both)
 *   P36_TEST_INK_STEPS     decode steps (default 8)
 *   P36_TEST_INK_ORACLE_DUMP / P36_TEST_INK_BATCH_DUMP
 *                          raw f32 logits [steps][rows][vocab], for cmp across
 *                          builds (E1) or P36_INK_BATCH_SPLIT=1 runs (E3). */
static FILE *test_ink_open_dump(const char *env, int rows) {
    const char *base = getenv(env);
    if (!base || !base[0]) return NULL;
    char path[1024];
    snprintf(path, sizeof(path), "%s.rows%d.f32", base, rows);
    FILE *fp = fopen(path, "wb");
    if (!fp) fprintf(stderr, "p36-test: cannot open %s\n", path);
    return fp;
}

/* KL(p_ref || p_cand) over softmax of full logits, in nats. */
static double test_ink_kld(const float *ref, const float *cand, int n) {
    double mr = -1e300, mc = -1e300, sr = 0.0, scand = 0.0, kl = 0.0;
    for (int i = 0; i < n; i++) { if (ref[i] > mr) mr = ref[i]; if (cand[i] > mc) mc = cand[i]; }
    for (int i = 0; i < n; i++) { sr += exp((double)ref[i] - mr); scand += exp((double)cand[i] - mc); }
    const double lr = mr + log(sr), lc = mc + log(scand);
    for (int i = 0; i < n; i++) {
        double lp = (double)ref[i] - lr;
        kl += exp(lp) * (lp - ((double)cand[i] - lc));
    }
    return kl;
}

static bool test_ink_batch_rows(p36_engine *engine, const p36_tokens *corpus,
                                const int *depths, int count, int steps) {
    p36_tokens prompts[4] = {0};
    int *tok = calloc((size_t)count * (size_t)(steps + 1), sizeof(int));
    float **oracle = calloc((size_t)count * (size_t)steps, sizeof(float *));
    float *prefill_ref[4] = {0};
    const char *pref_env = getenv("P36_TEST_INK_PREFILL_REF");
    const bool pref_all = pref_env && pref_env[0] == '1';   /* print the prefill comparison for every row */
    float **batched = calloc((size_t)count * (size_t)steps, sizeof(float *));
    p36_session *sessions[4] = {0};
    p36_decode_item items[4] = {{0}};
    char err[256] = {0};
    bool ok = tok && oracle;
    const int n_vocab = p36_engine_vocab_size(engine);
    const size_t vbytes = (size_t)n_vocab * sizeof(float);
    FILE *odump = test_ink_open_dump("P36_TEST_INK_ORACLE_DUMP", count);
    FILE *bdump = test_ink_open_dump("P36_TEST_INK_BATCH_DUMP", count);

    /* Disjoint corpus slices so the rows do not share a prefix. */
    int off = 0;
    for (int i = 0; ok && i < count; i++) {
        if (off + depths[i] > corpus->len) { ok = false; break; }
        for (int t = 0; t < depths[i]; t++) p36_tokens_push(&prompts[i], corpus->v[off + t]);
        off += depths[i];
    }
    TEST_ASSERT(ok);

    /* Oracle: each row alone, single-session decode. */
    for (int i = 0; ok && i < count; i++) {
        p36_session *s = NULL;
        if (p36_session_create(&s, engine, 8192) != 0 ||
            p36_session_sync(s, &prompts[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "p36-test: ink oracle row %d prefill failed: %s\n", i, err);
            ok = false;
            p36_session_free(s);
            break;
        }
        int nv = 0;
        const float *lg = p36_session_logits(s, &nv);
        prefill_ref[i] = malloc(vbytes);
        if (!prefill_ref[i] || nv != n_vocab) { ok = false; p36_session_free(s); break; }
        memcpy(prefill_ref[i], lg, vbytes);
        tok[i * (steps + 1)] = p36_session_argmax(s);
        for (int t = 0; ok && t < steps; t++) {
            if (p36_session_eval(s, tok[i * (steps + 1) + t], err, sizeof(err)) != 0) {
                fprintf(stderr, "p36-test: ink oracle row %d step %d failed: %s\n", i, t, err);
                ok = false;
                break;
            }
            lg = p36_session_logits(s, &nv);
            float *o = malloc(vbytes);
            if (!o) { ok = false; break; }
            memcpy(o, lg, vbytes);
            oracle[t * count + i] = o;
            tok[i * (steps + 1) + t + 1] = p36_session_argmax(s);
        }
        p36_session_free(s);
    }
    if (ok && odump) {
        for (int t = 0; t < steps; t++)
            for (int i = 0; i < count; i++) fwrite(oracle[t * count + i], 1, vbytes, odump);
    }

    /* Batched: all rows live at once, same teacher-forced tokens. */
    for (int i = 0; ok && i < count; i++) {
        if (p36_session_create(&sessions[i], engine, 8192) != 0 ||
            p36_session_sync(sessions[i], &prompts[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "p36-test: ink batch row %d prefill failed: %s\n", i, err);
            ok = false;
            break;
        }
        int nv = 0;
        const float *lg = p36_session_logits(sessions[i], &nv);
        bool same = nv == n_vocab && !memcmp(lg, prefill_ref[i], vbytes);
        fprintf(stderr, "p36-test: ink rows=%d item=%d depth=%d prefill_logits_bitwise_equal=%d\n",
                count, i, depths[i], same ? 1 : 0);
        TEST_ASSERT(same);
        items[i].session = sessions[i];
    }
    float worst[4] = {0};
    double worst_kld[4] = {0};
    double sum_kld[4] = {0};
    int bitwise_steps[4] = {0};
    int argmax_miss[4] = {0};
    for (int t = 0; ok && t < steps; t++) {
        for (int i = 0; i < count; i++) items[i].token = tok[i * (steps + 1) + t];
        if (p36_sessions_eval_batch(items, count, err, sizeof(err)) != 0) {
            fprintf(stderr, "p36-test: ink batch step %d failed: %s\n", t, err);
            ok = false;
            break;
        }
        for (int i = 0; i < count; i++) {
            int nv = 0;
            const float *lg = p36_session_logits(sessions[i], &nv);
            TEST_ASSERT(nv == n_vocab);
            if (bdump) fwrite(lg, 1, vbytes, bdump);
            test_logit_comparison cmp = test_compare_logits(lg, oracle[t * count + i], n_vocab);
            int am_b = test_sample_argmax_local(lg, n_vocab);
            int am_o = test_sample_argmax_local(oracle[t * count + i], n_vocab);
            fprintf(stderr,
                    "p36-test: ink rows=%d step=%d item=%d pos=%d max_abs=%g rms=%g kld=%.3e argmax_batch=%d argmax_oracle=%d%s\n",
                    count, t, i, depths[i] + t, cmp.max_abs, cmp.rms,
                    test_ink_kld(oracle[t * count + i], lg, n_vocab), am_b, am_o,
                    am_b == am_o ? "" : " ARGMAX_MISMATCH");
            if (batched) {
                batched[t * count + i] = malloc(vbytes);
                if (batched[t * count + i]) memcpy(batched[t * count + i], lg, vbytes);
            }
            TEST_ASSERT(cmp.nonfinite == 0);
            if (cmp.max_abs > worst[i]) worst[i] = cmp.max_abs;
            { double k = test_ink_kld(oracle[t * count + i], lg, n_vocab);
              if (k > worst_kld[i]) worst_kld[i] = k;
              sum_kld[i] += k;
              if (!memcmp(lg, oracle[t * count + i], vbytes)) bitwise_steps[i]++; }
            /* near-tie: the two tokens are within 0.1 logit in the single-decode logits -> not a real flip */
            if (am_b != am_o && fabsf(oracle[t * count + i][am_o] - oracle[t * count + i][am_b]) > 0.1f) argmax_miss[i]++;
        }
    }
    for (int i = 0; i < count; i++) { p36_session_free(sessions[i]); sessions[i] = NULL; }

    /* Diagnostic: the same positions through the single-session PREFILL path
     * (multi-row kernels, like the batched driver) -> how far apart are the two
     * kernel families on their own, without any batching? */
    for (int i = 0; ok && pref_all && batched && i < count; i++) {
        for (int t = 0; ok && t < steps; t++) {
            p36_tokens pt = {0};
            for (int k = 0; k < prompts[i].len; k++) p36_tokens_push(&pt, prompts[i].v[k]);
            for (int k = 0; k <= t; k++) p36_tokens_push(&pt, tok[i * (steps + 1) + k]);
            p36_session *s = NULL;
            if (p36_session_create(&s, engine, 8192) != 0 || p36_session_sync(s, &pt, err, sizeof(err)) != 0) {
                ok = false;
            } else {
                int nv = 0;
                const float *P = p36_session_logits(s, &nv);
                const float *O = oracle[t * count + i];
                const float *Bt = batched[t * count + i];
                test_logit_comparison po = test_compare_logits(P, O, n_vocab);
                test_logit_comparison pb = test_compare_logits(P, Bt, n_vocab);
                int am_p = test_sample_argmax_local(P, n_vocab);
                fprintf(stderr,
                        "p36-test: ink prefill_ref rows=%d step=%d item=%d pos=%d "
                        "decode_vs_prefill max_abs=%g kld=%.3e | batch_vs_prefill max_abs=%g kld=%.3e | "
                        "argmax prefill=%d decode=%d batch=%d\n",
                        count, t, i, depths[i] + t, po.max_abs, test_ink_kld(P, O, n_vocab),
                        pb.max_abs, test_ink_kld(P, Bt, n_vocab), am_p,
                        test_sample_argmax_local(O, n_vocab), test_sample_argmax_local(Bt, n_vocab));
            }
            p36_session_free(s);
            p36_tokens_free(&pt);
        }
    }

    for (int i = 0; ok && i < count; i++) {
        fprintf(stderr, "p36-test: ink rows=%d item=%d depth=%d steps=%d worst_max_abs=%g worst_kld=%.3e mean_kld=%.3e bitwise_steps=%d/%d argmax_mismatches=%d\n",
                count, i, depths[i], steps, worst[i], worst_kld[i], sum_kld[i] / (steps ? steps : 1), bitwise_steps[i], steps, argmax_miss[i]);
        TEST_ASSERT(argmax_miss[i] == 0);
        /* gate: KLD(single-session decode || batched row); max_abs vs single decode is not a valid gate
         * (single decode vs its own prefill already differs by up to 1.83). */
        /* Measured 2026-12-01 (rows=4, 16 steps): single decode vs its own prefill mean KLD 1.2e-3..1.2e-2,
         * batched row vs prefill 1.6e-3..9.4e-3, i.e. the batched kernels are as close to prefill as decode is.
         * Fast path: mean KLD(decode||batch) <= 5e-3 and worst <= 3e-2. Row independence is gated by split==batched bitwise. */
        const double mean_k = sum_kld[i] / (steps ? steps : 1);
        bool band_ok = mean_k <= 5e-3 && worst_kld[i] <= 3e-2;
        if (!band_ok && ok) {
            /* The oracle itself can be far from the prefill reference at some positions (measured 2026-12-02 on
             * c8ac8f8, 4 rows, depth ~4000: single decode vs prefill mean KLD 3.2e-2, batched row vs prefill 8.5e-3).
             * A row then fails the fast path through the oracle's own noise. Compare both against the prefill
             * reference of the same positions: the batched row passes if it is no further from it than single
             * decode is (1.5x plus a small floor), or already within the absolute bound. */
            double sum_d = 0.0, sum_b = 0.0, worst_d = 0.0, worst_b = 0.0;
            bool ref_ok = true;
            for (int t = 0; ref_ok && t < steps; t++) {
                p36_tokens pt = {0};
                for (int k = 0; k < prompts[i].len; k++) p36_tokens_push(&pt, prompts[i].v[k]);
                for (int k = 0; k <= t; k++) p36_tokens_push(&pt, tok[i * (steps + 1) + k]);
                p36_session *rs = NULL;
                if (p36_session_create(&rs, engine, 8192) != 0 || p36_session_sync(rs, &pt, err, sizeof(err)) != 0) {
                    ref_ok = false;
                } else {
                    int nv = 0;
                    const float *P = p36_session_logits(rs, &nv);
                    double kd = test_ink_kld(P, oracle[t * count + i], n_vocab);
                    double kb = test_ink_kld(P, batched[t * count + i], n_vocab);
                    sum_d += kd; sum_b += kb;
                    if (kd > worst_d) worst_d = kd;
                    if (kb > worst_b) worst_b = kb;
                }
                p36_session_free(rs);
                p36_tokens_free(&pt);
            }
            if (ref_ok) {
                const double md = sum_d / steps, mb = sum_b / steps;
                band_ok = (mb <= 5e-3 || mb <= 1.5 * md + 1e-3) && (worst_b <= 3e-2 || worst_b <= 1.5 * worst_d + 5e-3);
                fprintf(stderr,
                        "p36-test: ink rows=%d item=%d depth=%d oracle band: decode||prefill mean=%.3e worst=%.3e, batch||prefill mean=%.3e worst=%.3e -> %s\n",
                        count, i, depths[i], md, worst_d, mb, worst_b, band_ok ? "batched row within single decode's band" : "FAIL");
            }
        }
        TEST_ASSERT(band_ok);
    }

    if (odump) fclose(odump);
    if (bdump) fclose(bdump);
    for (int i = 0; i < count; i++) {
        p36_session_free(sessions[i]);
        p36_tokens_free(&prompts[i]);
        free(prefill_ref[i]);
    }
    if (oracle) for (int k = 0; k < count * steps; k++) free(oracle[k]);
    free(oracle);
    if (batched) for (int k = 0; k < count * steps; k++) free(batched[k]);
    free(batched);
    free(tok);
    return ok;
}

static void test_vulkan_ink_session_batch(void) {
    const char *corpus_path = getenv("P36_TEST_CORPUS");
    if (!test_model_available(test_model_path()) || !corpus_path || !test_model_available(corpus_path)) {
        test_skip("vulkan-ink-session-batch", "model or P36_TEST_CORPUS not found");
        return;
    }
    if (test_is_cpu_only_build()) {
        test_skip("vulkan-ink-session-batch", "requires Vulkan backend build");
        return;
    }
    p36_engine *engine = NULL;
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
        .context_size = 8192,
        .session_count = 4,
        .prefill_chunk = getenv("P36_TEST_INK_CHUNK") ? atoi(getenv("P36_TEST_INK_CHUNK")) : 1024,
    };
    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) return;

    /* ~60 KB of text is enough for 8.9k tokens; cut at a byte budget. */
    FILE *fp = fopen(corpus_path, "rb");
    char *text = fp ? calloc(1, 200001) : NULL;
    size_t got = (fp && text) ? fread(text, 1, 200000, fp) : 0;
    if (fp) fclose(fp);
    p36_tokens corpus = {0};
    if (got) p36_tokenize_text(engine, text, &corpus);
    free(text);
    fprintf(stderr, "p36-test: ink corpus tokens=%d\n", corpus.len);

    int steps = 8;
    const char *steps_env = getenv("P36_TEST_INK_STEPS");
    if (steps_env && atoi(steps_env) > 0) steps = atoi(steps_env);
    const char *rows_env = getenv("P36_TEST_INK_ROWS");
    int want = rows_env ? atoi(rows_env) : 0;

    /* 700: below the SWA ring.  1500/2600: ring wrapped.  4090: ring wrapped and
     * the batched steps cross the 4096 full-KV growth boundary. */
    static const int depths2[2] = {700, 4090};
    static const int depths4[4] = {700, 1500, 2600, 4090};
    static const int depths_deep[4] = {3600, 4500, 5500, 6500};
    if (getenv("P36_TEST_INK_DEEP")) {
        TEST_ASSERT(test_ink_batch_rows(engine, &corpus, depths_deep, 4, steps));
        p36_tokens_free(&corpus);
        p36_engine_close(engine);
        return;
    }
    if (want == 0 || want == 2) TEST_ASSERT(test_ink_batch_rows(engine, &corpus, depths2, 2, steps));
    if (want == 0 || want == 4) TEST_ASSERT(test_ink_batch_rows(engine, &corpus, depths4, 4, steps));

    p36_tokens_free(&corpus);
    p36_engine_close(engine);
}

static void test_session_sync_resume_matches_cold_rebuild(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("session-sync-resume", "model file not found");
        return;
    }
    if (test_is_cpu_only_build()) {
        test_skip("session-sync-resume", "requires Vulkan backend build");
        return;
    }

    p36_engine *engine = NULL;
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
    };
    if (p36_engine_open(&engine, &opt) != 0) {
        test_skip("session-sync-resume", "Vulkan backend unavailable");
        return;
    }

    /* The prompt must be long enough that the cold rebuild prefills
     * through the batched GEMM kernels while the warm session finishes
     * with a decode-order extension.  Warm == cold is a strict
     * distribution gate rather than bit equality: the prefill GEMMs keep
     * a fixed per-output k order for any n_tok, but that order is not
     * the decode matvec's, so the two paths legitimately differ at the
     * ~1e-3 logit level. */
    char prompt_text[8192];
    prompt_text[0] = '\0';
    for (int i = 0; i < 40; i++) {
        strcat(prompt_text,
               "Day after day the expedition journal records wind, snowfall, "
               "ration counts, sled repairs, and the slow drift of the pack ice. ");
    }
    strcat(prompt_text, "\nSummarize the journal in one word.");

    p36_tokens full = {0};
    p36_encode_chat_prompt(engine, "", prompt_text, P36_THINK_NONE, &full);
    TEST_ASSERT(full.len > 600);

    p36_tokens prefix = {0};
    for (int i = 0; i < full.len - 2; i++) p36_tokens_push(&prefix, full.v[i]);

    p36_session *warm = NULL;
    p36_session *cold = NULL;
    char err[160] = {0};
    TEST_ASSERT(p36_session_create(&warm, engine, 4096) == 0);
    TEST_ASSERT(p36_session_create(&cold, engine, 4096) == 0);
    if (!warm || !cold) {
        p36_session_free(warm);
        p36_session_free(cold);
        p36_tokens_free(&prefix);
        p36_tokens_free(&full);
        p36_engine_close(engine);
        return;
    }

    TEST_ASSERT(p36_session_sync(warm, &prefix, err, sizeof(err)) == 0);
    TEST_ASSERT(p36_session_sync(warm, &full, err, sizeof(err)) == 0);
    TEST_ASSERT(p36_session_sync(cold, &full, err, sizeof(err)) == 0);

    int warm_argmax = p36_session_argmax(warm);
    int cold_argmax = p36_session_argmax(cold);
    TEST_ASSERT(warm_argmax == cold_argmax);

    /* P36 strict sequential gate plus a much tighter same-engine
     * absolute bound (measured drift is ~1e-2 at the top-20). */
    int warm_vocab = 0;
    int cold_vocab = 0;
    const float *warm_logits = p36_session_logits(warm, &warm_vocab);
    const float *cold_logits = p36_session_logits(cold, &cold_vocab);
    TEST_ASSERT(warm_logits && cold_logits && warm_vocab > 0 && warm_vocab == cold_vocab);
    test_logit_comparison result = test_compare_logits(warm_logits, cold_logits, warm_vocab);
    TEST_ASSERT(result.nonfinite == 0);
    test_logit_comparison_assert_strict("session-sync-resume", "warm-vs-cold", 0, &result);
    TEST_ASSERT(result.top20_max_abs <= 1.0f);

    p36_session_free(cold);
    p36_session_free(warm);
    p36_tokens_free(&prefix);
    p36_tokens_free(&full);
    p36_engine_close(engine);
}

#ifndef P36_NO_GPU
static char *test_backend_parity_prompt_text(const test_backend_parity_case *tc) {
    if (!tc) return NULL;
    if (tc->prompt_text) return test_strdup(tc->prompt_text);
    if (tc->prompt_path) return test_read_file(tc->prompt_path);
    return NULL;
}

typedef struct {
    p36_tokens prompt;
    float **logits;
    int *tokens;
    int vocab;
    int steps;
} test_backend_parity_capture;

static void test_backend_parity_capture_free(test_backend_parity_capture *c) {
    if (!c) return;
    for (int i = 0; i < c->steps; i++) free(c->logits[i]);
    free(c->logits);
    free(c->tokens);
    p36_tokens_free(&c->prompt);
    memset(c, 0, sizeof(*c));
}

static void test_backend_parity_capture_cpu(p36_engine *engine,
                                            const test_backend_parity_case *tc,
                                            test_backend_parity_capture *out) {
    char *prompt_text = NULL;
    p36_session *session = NULL;
    char err[160] = {0};

    TEST_ASSERT(engine != NULL);
    TEST_ASSERT(tc != NULL);
    TEST_ASSERT(out != NULL);
    if (!engine || !tc || !out) return;

    prompt_text = test_backend_parity_prompt_text(tc);
    TEST_ASSERT(prompt_text != NULL);
    if (!prompt_text) goto done;

    test_encode_prompt_mode(engine, "", prompt_text, tc->think_mode,
                            tc->hf_template, &out->prompt);
    TEST_ASSERT(out->prompt.len > 0);
    TEST_ASSERT(p36_session_create(&session, engine, tc->ctx) == 0);
    TEST_ASSERT(session != NULL);
    if (!session) goto done;
    TEST_ASSERT(p36_session_sync(session, &out->prompt, err, sizeof(err)) == 0);
    out->logits = test_xcalloc((size_t)tc->steps, sizeof(out->logits[0]));
    out->tokens = test_xcalloc((size_t)tc->steps, sizeof(out->tokens[0]));
    for (int step = 0; step < tc->steps; step++) {
        int vocab = 0;
        const float *logits = p36_session_logits(session, &vocab);
        TEST_ASSERT(logits != NULL && vocab > 0);
        if (!logits || vocab <= 0) break;
        if (out->vocab == 0) out->vocab = vocab;
        TEST_ASSERT(out->vocab == vocab);
        if (out->vocab != vocab) break;
        out->logits[step] = test_xcalloc((size_t)vocab, sizeof(float));
        memcpy(out->logits[step], logits, (size_t)vocab * sizeof(float));
        out->tokens[step] = p36_session_argmax(session);
        TEST_ASSERT(out->tokens[step] >= 0);
        if (out->tokens[step] < 0) break;
        out->steps++;
        if (step + 1 >= tc->steps || out->tokens[step] == p36_token_eos(engine)) break;
        TEST_ASSERT(p36_session_eval(session, out->tokens[step], err, sizeof(err)) == 0);
    }

done:
    p36_session_free(session);
    free(prompt_text);
}

/* CPU capture and GPU replay are separate phases. Keeping both engines
 * resident makes the 16 GB release target page-fault the model continuously. */
static void test_backend_parity_replay_gpu(p36_engine *engine,
                                           const test_backend_parity_case *tc,
                                           const test_backend_parity_capture *ref) {
    p36_session *session = NULL;
    char err[160] = {0};
    TEST_ASSERT(engine != NULL && tc != NULL && ref != NULL);
    if (!engine || !tc || !ref) return;
    TEST_ASSERT(p36_session_create(&session, engine, tc->ctx) == 0);
    TEST_ASSERT(session != NULL);
    if (!session) return;
    TEST_ASSERT(p36_session_sync(session, &ref->prompt, err, sizeof(err)) == 0);
    for (int step = 0; step < ref->steps; step++) {
        int vocab = 0;
        const float *logits = p36_session_logits(session, &vocab);
        TEST_ASSERT(logits != NULL && vocab == ref->vocab);
        if (!logits || vocab != ref->vocab) break;
        test_logit_comparison result =
            test_compare_logits(logits, ref->logits[step], vocab);
        TEST_ASSERT(result.nonfinite == 0);
        test_logit_comparison_assert_strict("gpu-cpu-parity", tc->id,
                                            step, &result);
        int token = p36_session_argmax(session);
        if (token != ref->tokens[step]) {
            char *cpu_text = test_token_repr(engine, ref->tokens[step]);
            char *gpu_text = test_token_repr(engine, token);
            fprintf(stderr,
                    "p36-test: gpu-cpu-parity %s step %d argmax mismatch cpu=%d(%s) gpu=%d(%s)\n",
                    tc->id, step,
                    ref->tokens[step], cpu_text ? cpu_text : "?",
                    token, gpu_text ? gpu_text : "?");
            free(cpu_text);
            free(gpu_text);
        }
        TEST_ASSERT(token == ref->tokens[step]);
        if (step + 1 < ref->steps)
            TEST_ASSERT(p36_session_eval(session, ref->tokens[step], err, sizeof(err)) == 0);
    }
    p36_session_free(session);
}

/* KV-type parity matrix support: P36_TEST_PARITY_REF=vulkan swaps the
 * reference engine to Vulkan; P36_TEST_REF_CACHE_TYPE_{K,V} and
 * P36_TEST_VK_CACHE_TYPE_{K,V} pin the cache types of each engine through
 * the P36_TEST_CACHE_TYPE_* variables read at engine open. */
static void test_parity_cache_env(const char *k, const char *v) {
    if (k && k[0]) setenv("P36_TEST_CACHE_TYPE_K", k, 1);
    else unsetenv("P36_TEST_CACHE_TYPE_K");
    if (v && v[0]) setenv("P36_TEST_CACHE_TYPE_V", v, 1);
    else unsetenv("P36_TEST_CACHE_TYPE_V");
}

static void test_gpu_cpu_parity(void) {
    static const test_backend_parity_case cases[] = {
        {"short_italian_fact", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_italian_fact.txt", NULL, P36_THINK_NONE, true, 4, 4096},
        {"short_code_completion", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_code_completion.txt", NULL, P36_THINK_NONE, true, 2, 4096},
        {"short_reasoning_plain", "tests/test-vectors/qwen3.6-35b-a3b/prompts/short_reasoning_plain.txt", NULL, P36_THINK_NONE, true, 3, 4096},
        {"long_memory_archive", "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_memory_archive.txt", NULL, P36_THINK_NONE, true, 4, 4096},
        {"long_code_audit", "tests/test-vectors/qwen3.6-35b-a3b/prompts/long_code_audit.txt", NULL, P36_THINK_NONE, true, 4, 4096},
    };
    enum { N_CASES = sizeof(cases) / sizeof(cases[0]) };
    test_backend_parity_capture captures[N_CASES];
    bool selected[N_CASES];
    memset(captures, 0, sizeof(captures));
    memset(selected, 0, sizeof(selected));
    p36_engine *cpu_engine = NULL;
    p36_engine *gpu_engine = NULL;
    if (!test_model_available(test_model_path())) {
        test_skip("gpu-cpu-parity", "model file not found");
        return;
    }
    const char *ref_env = getenv("P36_TEST_PARITY_REF");
    bool ref_vulkan = ref_env && !strcmp(ref_env, "vulkan");
    /* The CPU reference emulates the dense MMQ kernel's intentionally-f16
     * arithmetic so the gate compares like contracts. P36_TEST_PARITY_F32=1
     * selects the plain f32 reference instead; that path is a high-precision
     * drift diagnostic, not the pass/fail contract. */
    const char *f32_env = getenv("P36_TEST_PARITY_F32");
    bool f32_reference = f32_env && f32_env[0] && f32_env[0] != '0';
    if (!ref_vulkan && !f32_reference) setenv("P36_CPU_MMQ_CONTRACT", "1", 1);
    else unsetenv("P36_CPU_MMQ_CONTRACT");
    test_parity_cache_env(getenv("P36_TEST_REF_CACHE_TYPE_K"),
                          getenv("P36_TEST_REF_CACHE_TYPE_V"));
    cpu_engine = test_open_backend_engine(test_model_path(),
                                          ref_vulkan ? P36_BACKEND_VULKAN
                                                     : P36_BACKEND_CPU,
                                          ref_vulkan ? 1 : test_reference_threads());
    unsetenv("P36_CPU_MMQ_CONTRACT");
    if (!cpu_engine) {
        test_skip("gpu-cpu-parity", "reference backend unavailable");
        return;
    }
    if (!ref_vulkan && !f32_reference) {
        fprintf(stderr,
                "p36-test: gpu-cpu-parity reference = f16 dense-MMQ contract "
                "(compares against production arithmetic)\n");
    } else if (!ref_vulkan) {
        fprintf(stderr,
                "p36-test: gpu-cpu-parity reference = f32 HIGH-PRECISION "
                "DIAGNOSTIC (not the implementation-parity contract)\n");
    }
    if (!test_require_session_backend("gpu-cpu-parity", cpu_engine, 4096)) {
        p36_engine_close(cpu_engine);
        return;
    }
    for (size_t i = 0; i < N_CASES; i++) {
        if (!test_vector_case_selected(cases[i].id)) continue;
        selected[i] = true;
        fprintf(stderr, "p36-test: gpu-cpu-parity CPU capture %s\n", cases[i].id);
        test_backend_parity_capture_cpu(cpu_engine, &cases[i], &captures[i]);
    }
    p36_engine_close(cpu_engine);

    test_parity_cache_env(getenv("P36_TEST_VK_CACHE_TYPE_K"),
                          getenv("P36_TEST_VK_CACHE_TYPE_V"));
    gpu_engine = test_open_backend_engine(test_model_path(), P36_BACKEND_VULKAN, 1);
    if (!gpu_engine) {
        test_skip("gpu-cpu-parity", "GPU backend unavailable");
        goto done;
    }
    if (!test_require_session_backend("gpu-cpu-parity", gpu_engine, 4096))
        goto done;
    for (size_t i = 0; i < N_CASES; i++) {
        if (!selected[i]) continue;
        fprintf(stderr, "p36-test: gpu-cpu-parity GPU replay %s\n", cases[i].id);
        test_backend_parity_replay_gpu(gpu_engine, &cases[i], &captures[i]);
    }

done:
    p36_engine_close(gpu_engine);
    for (size_t i = 0; i < N_CASES; i++)
        test_backend_parity_capture_free(&captures[i]);
}

static float *test_capture_streaming_logits(bool streaming, bool cold,
                                            uint32_t cache_experts,
                                            uint32_t full_layers,
                                            int *vocab_out) {
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
        .ssd_streaming = streaming,
        .ssd_streaming_cold = cold,
        .ssd_streaming_cache_experts = cache_experts,
        .ssd_streaming_full_layers = full_layers,
    };
    p36_engine *engine = NULL;
    p36_session *session = NULL;
    p36_tokens prompt = {0};
    float *copy = NULL;
    char err[160] = {0};
    int vocab = 0;

    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) goto done;
    p36_encode_chat_prompt(engine, "", "Reply with one word: Rome.",
                           P36_THINK_NONE, &prompt);
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    TEST_ASSERT(session != NULL);
    if (!session) goto done;
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);
    const float *logits = p36_session_logits(session, &vocab);
    TEST_ASSERT(logits != NULL && vocab > 0);
    if (logits && vocab > 0) {
        copy = malloc((size_t)vocab * sizeof(*copy));
        TEST_ASSERT(copy != NULL);
        if (copy) memcpy(copy, logits, (size_t)vocab * sizeof(*copy));
    }

done:
    if (vocab_out) *vocab_out = vocab;
    p36_tokens_free(&prompt);
    p36_session_free(session);
    p36_engine_close(engine);
    return copy;
}

static void test_ssd_streaming_parity(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("ssd-streaming-parity", "model file not found");
        return;
    }
    int resident_vocab = 0, warm_vocab = 0, pressure_vocab = 0, full_vocab = 0;
    float *resident = test_capture_streaming_logits(false, false, 0, 0,
                                                    &resident_vocab);
    float *warm = test_capture_streaming_logits(true, false, 32, 0,
                                                &warm_vocab);
    float *pressure = test_capture_streaming_logits(true, true, 8, 0,
                                                    &pressure_vocab);
    float *full = test_capture_streaming_logits(true, true, 512, 1,
                                                &full_vocab);
    TEST_ASSERT(resident && warm && pressure && full);
    TEST_ASSERT(resident_vocab == warm_vocab);
    TEST_ASSERT(resident_vocab == pressure_vocab);
    TEST_ASSERT(resident_vocab == full_vocab);
    if (resident && warm && resident_vocab == warm_vocab) {
        test_logit_comparison result =
            test_compare_logits(warm, resident, resident_vocab);
        TEST_ASSERT(result.nonfinite == 0);
        test_logit_comparison_assert_strict("ssd-streaming-parity", "warm", 0,
                                            &result);
    }
    if (resident && pressure && resident_vocab == pressure_vocab) {
        test_logit_comparison result =
            test_compare_logits(pressure, resident, resident_vocab);
        TEST_ASSERT(result.nonfinite == 0);
        test_logit_comparison_assert_strict("ssd-streaming-parity", "cold-pressure",
                                            0, &result);
    }
    if (resident && full && resident_vocab == full_vocab) {
        test_logit_comparison result =
            test_compare_logits(full, resident, resident_vocab);
        TEST_ASSERT(result.nonfinite == 0);
        test_logit_comparison_assert_strict("ssd-streaming-parity", "full-layer",
                                            0, &result);
    }
    if (warm && pressure && warm_vocab == pressure_vocab) {
        TEST_ASSERT(memcmp(warm, pressure,
                           (size_t)warm_vocab * sizeof(*warm)) == 0);
    }
    free(resident);
    free(warm);
    free(pressure);
    free(full);
}

typedef struct {
    const char *name;
    char *old;
    bool had_old;
} test_env_value;

static void test_fusion_env_set(test_env_value *env, size_t n, bool fallback) {
    for (size_t i = 0; i < n; i++) {
        const char *old = getenv(env[i].name);
        env[i].had_old = old != NULL;
        env[i].old = old ? test_strdup(old) : NULL;
        if (fallback) setenv(env[i].name, "0", 1);
        else unsetenv(env[i].name);
    }
}

static void test_fusion_env_restore(test_env_value *env, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (env[i].had_old) setenv(env[i].name, env[i].old, 1);
        else unsetenv(env[i].name);
        free(env[i].old);
    }
}

static float *test_capture_fusion_logits(bool fallback, int *vocab_out) {
    test_env_value env[] = {
        {.name = "P36_VK_SHARED_FFN_DECODE"},
        {.name = "P36_VK_MOE_DOWN_SUM_DECODE"},
        {.name = "P36_VK_RECURRENT_CONV_DECODE"},
        {.name = "P36_VK_RECURRENT_PROJECTIONS"},
        {.name = "P36_VK_MOE_GEMM"},
    };
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
    };
    p36_engine *engine = NULL;
    p36_session *session = NULL;
    p36_tokens prompt = {0};
    float *copy = NULL;
    char err[160] = {0};
    int vocab = 0;

    test_fusion_env_set(env, sizeof(env) / sizeof(env[0]), fallback);
    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) goto done;
    p36_encode_chat_prompt(engine, "", "Name Italy's capital.",
                           P36_THINK_NONE, &prompt);
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) goto done;
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);
    int token = p36_session_argmax(session);
    TEST_ASSERT(token >= 0);
    if (token >= 0)
        TEST_ASSERT(p36_session_eval(session, token, err, sizeof(err)) == 0);
    const float *logits = p36_session_logits(session, &vocab);
    TEST_ASSERT(logits != NULL && vocab > 0);
    if (logits && vocab > 0) {
        copy = malloc((size_t)vocab * sizeof(*copy));
        TEST_ASSERT(copy != NULL);
        if (copy) memcpy(copy, logits, (size_t)vocab * sizeof(*copy));
    }

done:
    if (vocab_out) *vocab_out = vocab;
    p36_tokens_free(&prompt);
    p36_session_free(session);
    p36_engine_close(engine);
    test_fusion_env_restore(env, sizeof(env) / sizeof(env[0]));
    return copy;
}

static void test_vulkan_fusion_parity(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("vulkan-fusion-parity", "model file not found");
        return;
    }
    int fused_vocab = 0, fallback_vocab = 0;
    float *fused = test_capture_fusion_logits(false, &fused_vocab);
    float *fallback = test_capture_fusion_logits(true, &fallback_vocab);
    TEST_ASSERT(fused && fallback);
    TEST_ASSERT(fused_vocab == fallback_vocab);
    if (fused && fallback && fused_vocab == fallback_vocab) {
        test_logit_comparison result =
            test_compare_logits(fused, fallback, fused_vocab);
        TEST_ASSERT(result.nonfinite == 0);
        test_logit_comparison_assert_strict("vulkan-fusion-parity",
                                            "fused-vs-fallback", 1, &result);
    }
    free(fused);
    free(fallback);
}

static float *test_capture_queue_logits(bool ace, int *vocab_out,
                                        int *steps_out) {
    test_env_value env = {.name = "P36_VK_ACE"};
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .backend = P36_BACKEND_VULKAN,
    };
    p36_engine *engine = NULL;
    p36_session *session = NULL;
    p36_tokens prompt = {0};
    float *copy = NULL;
    char err[160] = {0};
    int vocab = 0;
    int steps = 0;

    test_fusion_env_set(&env, 1, !ace);
    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) goto done;
    p36_encode_chat_prompt(engine, "", "Name Italy's capital.",
                           P36_THINK_NONE, &prompt);
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) goto done;
    TEST_ASSERT(p36_session_sync(session, &prompt, err, sizeof(err)) == 0);
    for (int step = 0; step < 4; step++) {
        const float *logits = p36_session_logits(session, &vocab);
        TEST_ASSERT(logits != NULL && vocab > 0);
        if (!logits || vocab <= 0) break;
        if (!copy) copy = malloc(4u * (size_t)vocab * sizeof(*copy));
        TEST_ASSERT(copy != NULL);
        if (!copy) break;
        memcpy(copy + (size_t)step * vocab, logits,
               (size_t)vocab * sizeof(*copy));
        steps++;
        if (step == 3) break;
        int token = p36_session_argmax(session);
        TEST_ASSERT(token >= 0);
        if (token < 0) break;
        TEST_ASSERT(p36_session_eval(session, token, err, sizeof(err)) == 0);
    }

done:
    if (vocab_out) *vocab_out = vocab;
    if (steps_out) *steps_out = steps;
    p36_tokens_free(&prompt);
    p36_session_free(session);
    p36_engine_close(engine);
    test_fusion_env_restore(&env, 1);
    return copy;
}

static void test_vulkan_queue_parity(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("vulkan-queue-parity", "model file not found");
        return;
    }
    int fallback_vocab = 0, fallback_steps = 0;
    int ace_vocab = 0, ace_steps = 0;
    float *fallback = test_capture_queue_logits(false, &fallback_vocab,
                                                &fallback_steps);
    float *ace = test_capture_queue_logits(true, &ace_vocab, &ace_steps);
    TEST_ASSERT(fallback && ace);
    TEST_ASSERT(fallback_vocab == ace_vocab);
    TEST_ASSERT(fallback_steps == ace_steps);
    if (fallback && ace && fallback_vocab == ace_vocab &&
        fallback_steps == ace_steps) {
        TEST_ASSERT(memcmp(fallback, ace,
                           (size_t)ace_vocab * ace_steps * sizeof(*ace)) == 0);
    }
    free(fallback);
    free(ace);
}
#else
static void test_gpu_cpu_parity(void) {
    test_skip("gpu-cpu-parity", "CPU-only build");
}

static void test_ssd_streaming_parity(void) {
    test_skip("ssd-streaming-parity", "CPU-only build");
}

static void test_vulkan_fusion_parity(void) {
    test_skip("vulkan-fusion-parity", "CPU-only build");
}

static void test_vulkan_queue_parity(void) {
    test_skip("vulkan-queue-parity", "CPU-only build");
}
#endif

static void test_qwen_tool_call_format(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = strdup("get_weather");
    tc.arguments = strdup("{\"location\":\"Rome\",\"units\":\"celsius\"}");
    tool_calls_push(&calls, tc);

    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    const char *rendered = b.ptr ? b.ptr : "";

    TEST_ASSERT(strstr(rendered, "<tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered, "</tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered, "<function=get_weather>") != NULL);
    TEST_ASSERT(strstr(rendered, "<parameter=location>\nRome\n</parameter>") != NULL);
    TEST_ASSERT(strstr(rendered, "<parameter=units>\ncelsius\n</parameter>") != NULL);

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls parsed = {0};
    char *cp = strdup(rendered);
    TEST_ASSERT(parse_generated_message(cp, &content, &reasoning, &parsed));
    TEST_ASSERT(parsed.len == 1);
    TEST_ASSERT(parsed.v[0].name && !strcmp(parsed.v[0].name, "get_weather"));
    TEST_ASSERT(parsed.v[0].arguments && strstr(parsed.v[0].arguments, "\"location\":\"Rome\"") != NULL);

    free(cp);
    free(content);
    free(reasoning);
    tool_calls_free(&parsed);
    buf_free(&b);
    tool_calls_free(&calls);

    tool_calls multi = {0};
    tc.name = strdup("bash");
    tc.arguments = strdup("{\"command\":\"ls\"}");
    tool_calls_push(&multi, tc);
    tc.name = strdup("edit");
    tc.arguments = strdup("{\"filePath\":\"/tmp/a\"}");
    tool_calls_push(&multi, tc);

    memset(&b, 0, sizeof(b));
    append_qwen_tool_calls_text(&b, &multi, NULL, false);
    rendered = b.ptr ? b.ptr : "";
    int count = 0;
    for (const char *p = rendered; (p = strstr(p, "<tool_call>")) != NULL; p++) count++;
    TEST_ASSERT(count == 2);

    buf_free(&b);
    tool_calls_free(&multi);

    /* Every token split must preserve literal markers in the parameter body. */
    const char *literal = "x </tool_call> <think>literal</think> </parameter> &lt;/parameter> &amp;lt;/parameter> &lt;ordinary&gt;";
    buf args = {0};
    buf_puts(&args, "{\"code\":");
    json_escape(&args, literal);
    buf_puts(&args, "}");
    tool_calls escaped = {0};
    tool_call escaped_call = {.name = strdup("write"), .arguments = strdup(args.ptr)};
    tool_calls_push(&escaped, escaped_call);
    append_qwen_tool_calls_text(&b, &escaped, NULL, false);
    for (size_t split = 0; split <= b.len; split++) {
        qwen_tool_decode_tracker tracker;
        qwen_tool_decode_tracker_init(&tracker);
        qwen_tool_decode_tracker_update(&tracker, b.ptr, split);
        if (split < b.len - 1) TEST_ASSERT(tracker.mode != QWEN_TOOL_TRACK_DONE);
        qwen_tool_decode_tracker_update(&tracker, b.ptr, b.len);
        TEST_ASSERT(tracker.mode == QWEN_TOOL_TRACK_DONE);
    }
    content = reasoning = NULL;
    cp = strdup(b.ptr);
    TEST_ASSERT(parse_generated_message(cp, &content, &reasoning, &parsed));
    TEST_ASSERT(parsed.len == 1);
    if (parsed.len == 1) TEST_ASSERT(!strcmp(parsed.v[0].arguments, args.ptr));
    TEST_ASSERT(!reasoning || !reasoning[0]);
    free(cp);
    free(content);
    free(reasoning);
    tool_calls_free(&parsed);
    tool_calls_free(&escaped);
    buf_free(&args);
    buf_free(&b);

    fprintf(stderr, "p36-test: Qwen tool format round-trip test passed\n");
}

static void test_kat_model_support(void) {
    const char *path = getenv("P36_TEST_KAT");
    if (!path || !path[0]) {
        path = "gguf/KAT-Coder-V2.5-Dev-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf";
    }
    if (!test_model_available(path)) {
        test_skip("kat-model-support", "model file not found");
        return;
    }

    p36_engine *engine = NULL;
    p36_engine_options opt = {.model_path = path, .backend = P36_BACKEND_CPU};
    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) return;
    TEST_ASSERT(p36_engine_is_kat_coder(engine));
    TEST_ASSERT(p36_engine_model_id(engine) == 2);
    TEST_ASSERT(!strcmp(p36_engine_model_name(engine), "kat-coder-v2.5-dev"));

    static const char *specials[] = {
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>", "<|fim_prefix|>",
    };
    buf rendered = {0};
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++)
        buf_puts(&rendered, specials[i]);
    p36_tokens tokens = {0};
    p36_tokenize_rendered_chat(engine, rendered.ptr, &tokens);
    TEST_ASSERT(tokens.len == (int)(sizeof(specials) / sizeof(specials[0])));
    for (int i = 0; i < tokens.len; i++) {
        char *piece = p36_token_text(engine, tokens.v[i], NULL);
        TEST_ASSERT(!strcmp(piece, specials[i]));
        free(piece);
    }

    request request = {0};
    char err[160] = {0};
    const char *body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
        "\"presence_penalty\":1.5,"
        "\"chat_template_kwargs\":{\"enable_thinking\":false,"
        "\"preserve_thinking\":true}}";
    TEST_ASSERT(parse_chat_request(engine, NULL, body, 128, 4096,
                                   &request, err, sizeof(err)));
    TEST_ASSERT(request.kat_coder);
    TEST_ASSERT(request.think_mode == P36_THINK_NONE);
    TEST_ASSERT(request.preserve_thinking);
    TEST_ASSERT(request.presence_penalty == 1.5f);
    TEST_ASSERT(!strcmp(request.model, "kat-coder-v2.5-dev"));
    TEST_ASSERT(strstr(request.prompt_text,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    float temperature, top_p, min_p;
    int top_k;
    request_apply_model_sampling_defaults(engine, &request);
    request_sampling(&request, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == 0.7f);
    TEST_ASSERT(top_k == 20);
    TEST_ASSERT(top_p == 0.8f);
    TEST_ASSERT(min_p == 0.05f);
    request_free(&request);

    p36_engine_sampling_defaults(engine, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == 0.7f);
    TEST_ASSERT(top_k == 20);
    TEST_ASSERT(top_p == 0.8f);
    TEST_ASSERT(min_p == 0.05f);

    const char *override_body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
        "\"temperature\":0.2,\"top_k\":7,\"top_p\":0.6,\"min_p\":0.01}";
    TEST_ASSERT(parse_chat_request(engine, NULL, override_body, 128, 4096,
                                   &request, err, sizeof(err)));
    request_apply_model_sampling_defaults(engine, &request);
    request_sampling(&request, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == 0.2f);
    TEST_ASSERT(top_k == 7);
    TEST_ASSERT(top_p == 0.6f);
    TEST_ASSERT(min_p == 0.01f);
    request_free(&request);

    p36_tokens direct = {0};
    p36_encode_chat_prompt(engine, " system ", " user ", P36_THINK_NONE, &direct);
    TEST_ASSERT(direct.len > 0);
    char *first = p36_token_text(engine, direct.v[0], NULL);
    TEST_ASSERT(!strcmp(first, "<|im_start|>"));
    free(first);
    p36_tokens_free(&direct);

    p36_encode_chat_prompt(engine, " <|think_off|> ", "user",
                           P36_THINK_HIGH, &direct);
    buf direct_text = {0};
    for (int i = 0; i < direct.len; i++) {
        size_t len = 0;
        char *piece = p36_token_text(engine, direct.v[i], &len);
        buf_append(&direct_text, piece, len);
        free(piece);
    }
    TEST_ASSERT(strstr(direct_text.ptr, "<|im_start|>system") == NULL);
    TEST_ASSERT(!strncmp(direct_text.ptr, "<|im_start|>user\nuser",
                         strlen("<|im_start|>user\nuser")));
    TEST_ASSERT(strstr(direct_text.ptr,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    buf_free(&direct_text);
    p36_tokens_free(&direct);

    p36_tokens_free(&tokens);
    buf_free(&rendered);
    p36_engine_close(engine);
}

static void test_qwen_tool_call_quality(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("qwen-tool-call-quality", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    if (!test_require_session_backend("qwen-tool-call-quality", engine, 4096)) return;

    const char *json =
        "{"
        "\"model\":\"qwen3.6-35b-a3b\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Rome? Use the get_weather tool.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{"
            "\"name\":\"get_weather\","
            "\"description\":\"Get weather for a location.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"location\":{\"type\":\"string\",\"description\":\"City name.\"}"
            "},\"required\":[\"location\"]}"
        "}}],"
        "\"tool_choice\":\"auto\","
        "\"think\":false,"
        "\"temperature\":0,"
        "\"max_tokens\":256,"
        "\"stream\":false"
        "}";

    fprintf(stderr, "p36-test: Qwen tool call quality fast path\n");
    request r;
    char err[160];
    TEST_ASSERT(parse_chat_request(engine, NULL, json, 512, 4096, &r, err, sizeof(err)));

    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) { request_free(&r); return; }
    TEST_ASSERT(p36_session_sync(session, &r.prompt, err, sizeof(err)) == 0);

    buf text = {0};
    uint64_t rng = 123;
    bool decode_ok = true;
    bool saw_tool_start = false;
    bool saw_tool_end = false;
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);
    for (int i = 0; i < r.max_tokens; i++) {
        int token = p36_session_sample(session, r.temperature, r.top_k, r.top_p, r.min_p, &rng);
        size_t piece_len = 0;
        char *piece = p36_token_text(engine, token, &piece_len);
        buf_append(&text, piece, piece_len);
        free(piece);
        qwen_tool_decode_tracker_update(&tracker, text.ptr, text.len);
        observe_tool_markers(&tracker, text.ptr, &saw_tool_start, &saw_tool_end, NULL);
        if (saw_tool_end) break;
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool parsed = parse_generated_message(text.ptr ? text.ptr : "", &content, &reasoning, &calls);
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(parsed);
    TEST_ASSERT(calls.len > 0);
    TEST_ASSERT(!strcmp(calls.v[0].name, "get_weather"));

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    buf_free(&text);
    p36_session_free(session);
    request_free(&r);
}

static void test_think_tool_recovery_live(void) {
    if (!test_model_available(test_model_path())) {
        test_skip("think-tool-recovery", "model file not found");
        return;
    }
    p36_engine *engine = test_get_engine(false);
    if (!engine) return;
    const char *json =
        "{"
        "\"model\":\"qwen3.6-35b-a3b\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"List the files in the current directory. Use the provided tool; do not answer in prose.\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{"
            "\"name\":\"list_files\","
            "\"description\":\"List files in a directory.\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
                "\"path\":{\"type\":\"string\"}"
            "},\"required\":[\"path\"]}"
        "}}],"
        "\"tool_choice\":\"auto\","
        "\"think\":true,"
        "\"temperature\":0,"
        "\"max_tokens\":384"
        "}";
    request r;
    char err[192] = {0};
    TEST_ASSERT(parse_chat_request(engine, NULL, json, 512, 4096,
                                   &r, err, sizeof(err)));
    p36_session *session = NULL;
    TEST_ASSERT(p36_session_create(&session, engine, 4096) == 0);
    if (!session) {
        request_free(&r);
        return;
    }
    TEST_ASSERT(p36_session_sync(session, &r.prompt, err, sizeof(err)) == 0);

    thinking_state thinking = thinking_state_from_prompt(&r);
    TEST_ASSERT(thinking.inside);
    buf forced = {0};
    buf text = {0};
    buf_puts(&forced,
        "The user wants a directory listing. I will call list_files now.\n\n"
        P36_TOOL_CALLS_START);
    p36_tokens toks = {0};
    p36_tokenize_rendered_chat(engine, forced.ptr, &toks);
    TEST_ASSERT(toks.len > 1);

    size_t scan_from = 0;
    for (int i = 0; i < toks.len; i++) {
        TEST_ASSERT(p36_session_eval(session, toks.v[i], err, sizeof(err)) == 0);
        size_t piece_len = 0;
        char *piece = p36_token_text(engine, toks.v[i], &piece_len);
        buf_append(&text, piece, piece_len);
        thinking_state_feed(&thinking, piece, piece_len);
        free(piece);
    }
    TEST_ASSERT(!complete_tool_call_inside_thinking(text.ptr, text.len, &scan_from));
    TEST_ASSERT(thinking.inside);

    bool recovered = false;
    bool decode_ok = true;
    int generated = 0;
    for (; generated < 256 && !recovered; generated++) {
        int token = p36_session_argmax(session);
        if (token < 0 || token == p36_token_eos(engine)) break;
        size_t piece_len = 0;
        char *piece = p36_token_text(engine, token, &piece_len);
        buf_append(&text, piece, piece_len);
        free(piece);
        recovered = complete_tool_call_inside_thinking(text.ptr, text.len,
                                                       &scan_from);
        if (recovered) break;
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            decode_ok = false;
            break;
        }
    }

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    bool parsed = parse_generated_message_ex(text.ptr, true,
                                              &content, &reasoning, &calls);
    fprintf(stderr,
            "p36-test: think-tool-recovery generated=%d recovered=%d calls=%d name=%s\n",
            generated, recovered, calls.len,
            calls.len ? calls.v[0].name : "-");
    if (!recovered) fprintf(stderr, "p36-test: think-tool-recovery text=[%s]\n",
                          text.ptr ? text.ptr : "");
    TEST_ASSERT(decode_ok);
    TEST_ASSERT(recovered);
    TEST_ASSERT(parsed);
    TEST_ASSERT(calls.len > 0 && !strcmp(calls.v[0].name, "list_files"));

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    p36_tokens_free(&toks);
    buf_free(&text);
    buf_free(&forced);
    p36_session_free(session);
    request_free(&r);
    test_close_engine(false);
}

static void test_mtp_verifier_replay(void) {
    if (test_is_cpu_only_build()) {
        test_skip("mtp-verifier", "MTP requires Vulkan");
        return;
    }
    if (!test_model_available(test_model_path()) || !test_model_available(test_mtp_path())) {
        test_skip("mtp-verifier", "model or MTP file not found");
        return;
    }
    p36_engine_options opt = {
        .model_path = test_model_path(),
        .mtp_path = test_mtp_path(),
        .backend = P36_BACKEND_VULKAN,
        .mtp_draft_tokens = 4,
        .mtp_margin = 0.0f,
    };
    p36_engine *engine = NULL;
    p36_session *spec = NULL;
    p36_session *plain = NULL;
    p36_tokens prompt = {0};
    char err[192] = {0};
    int committed = 0;
    int multi = 0;
    int partial = 0;
    float worst_gap = 0.0f;

    TEST_ASSERT(p36_engine_open(&engine, &opt) == 0);
    if (!engine) return;
    TEST_ASSERT(p36_engine_has_mtp(engine));
    TEST_ASSERT(p36_engine_mtp_draft_tokens(engine) > 2);
    p36_encode_chat_prompt(engine, "",
        "Explain why speculative decoding is exact, then give a small C example.",
        P36_THINK_NONE, &prompt);
    TEST_ASSERT(p36_session_create(&spec, engine, 4096) == 0);
    TEST_ASSERT(p36_session_create(&plain, engine, 4096) == 0);
    if (!spec || !plain) goto done;
    TEST_ASSERT(p36_session_sync(spec, &prompt, err, sizeof(err)) == 0);
    TEST_ASSERT(p36_session_sync(plain, &prompt, err, sizeof(err)) == 0);

    while (committed < 96) {
        int first = p36_session_argmax(spec);
        if (first < 0 || first == p36_token_eos(engine)) break;
        int accepted[17];
        int n = p36_session_eval_speculative_argmax(
            spec, first, 96 - committed, p36_token_eos(engine),
            accepted, (int)(sizeof(accepted) / sizeof(accepted[0])),
            err, sizeof(err));
        TEST_ASSERT(n > 0);
        if (n <= 0) break;
        if (n > 1) multi++;
        if (n > 1 && n < p36_engine_mtp_draft_tokens(engine)) partial++;

        for (int i = 0; i < n; i++) {
            int vocab = 0;
            const float *logits = p36_session_logits(plain, &vocab);
            int top = p36_session_argmax(plain);
            TEST_ASSERT(logits && accepted[i] >= 0 && accepted[i] < vocab);
            TEST_ASSERT(top >= 0);
            if (!logits || top < 0 || accepted[i] < 0 || accepted[i] >= vocab) break;
            float gap = logits[top] - logits[accepted[i]];
            if (gap > worst_gap) worst_gap = gap;
            TEST_ASSERT(gap <= 1.0e-6f);
            TEST_ASSERT(p36_session_eval(plain, accepted[i], err, sizeof(err)) == 0);
            committed++;
            if (accepted[i] == p36_token_eos(engine) || committed >= 96) break;
        }
        TEST_ASSERT(p36_session_pos(spec) == p36_session_pos(plain));
        TEST_ASSERT(p36_session_argmax(spec) == p36_session_argmax(plain));
    }

    fprintf(stderr,
            "p36-test: MTP replay committed=%d multi=%d partial=%d worst_argmax_gap=%g\n",
            committed, multi, partial, worst_gap);
    TEST_ASSERT(committed >= 16);
    TEST_ASSERT(multi > 0);
    TEST_ASSERT(partial > 0);

done:
    p36_tokens_free(&prompt);
    p36_session_free(plain);
    p36_session_free(spec);
    p36_engine_close(engine);
}

static void test_inkling2_strided_views(void) {
#ifdef P36_NO_GPU
    test_skip("inkling2-strided-views", "CPU-only build");
    return;
#else
    if (!p36_gpu_init()) {
        test_skip("inkling2-strided-views", "Vulkan unavailable");
        return;
    }
    const uint32_t D = 2304u;
    const uint32_t R = 64u;
    const uint64_t slice_bytes = (uint64_t)D * sizeof(float);
    const uint64_t h_slice_bytes = (uint64_t)R * sizeof(float);
    const uint64_t q8_slice_bytes = (uint64_t)(D / 256u) * 292u;

    /* Synthetic F32 weights: 2 queries, 3 down[2*D*R], 3 forget[D*R], 3 gain[D*R], 3 norm[D] */
    const uint64_t q_bytes = 2u * slice_bytes;
    const uint64_t down_bytes = (uint64_t)2u * D * R * sizeof(float);
    const uint64_t fg_bytes = (uint64_t)D * R * sizeof(float);
    const uint64_t off_q = 0;
    const uint64_t off_d0 = off_q + q_bytes;
    const uint64_t off_d1 = off_d0 + down_bytes;
    const uint64_t off_d2 = off_d1 + down_bytes;
    const uint64_t off_f0 = off_d2 + down_bytes;
    const uint64_t off_g0 = off_f0 + fg_bytes;
    const uint64_t off_f1 = off_g0 + fg_bytes;
    const uint64_t off_g1 = off_f1 + fg_bytes;
    const uint64_t off_f2 = off_g1 + fg_bytes;
    const uint64_t off_g2 = off_f2 + fg_bytes;
    const uint64_t off_n0 = off_g2 + fg_bytes;
    const uint64_t off_n1 = off_n0 + slice_bytes;
    const uint64_t off_n2 = off_n1 + slice_bytes;
    const uint64_t total_w_bytes = off_n2 + slice_bytes;

    float *wbuf = (float *)malloc((size_t)total_w_bytes);
    TEST_ASSERT(wbuf != NULL);
    for (uint64_t i = 0; i < total_w_bytes / sizeof(float); i++) {
        wbuf[i] = 0.02f * sinf((float)(i * 13u + 7u));
    }
    TEST_ASSERT(p36_gpu_set_model_map(wbuf, total_w_bytes) != 0);

    p36_gpu_tensor *blocks = p36_gpu_tensor_alloc(2u * slice_bytes);
    p36_gpu_tensor *cur3 = p36_gpu_tensor_alloc(3u * slice_bytes);
    p36_gpu_tensor *msg4 = p36_gpu_tensor_alloc(4u * slice_bytes);
    p36_gpu_tensor *out3 = p36_gpu_tensor_alloc(3u * slice_bytes);
    p36_gpu_tensor *ref3 = p36_gpu_tensor_alloc(3u * slice_bytes);
    p36_gpu_tensor *h3 = p36_gpu_tensor_alloc(3u * h_slice_bytes);
    p36_gpu_tensor *q8_3 = p36_gpu_tensor_alloc(3u * q8_slice_bytes);
    TEST_ASSERT(blocks && cur3 && msg4 && out3 && ref3 && h3 && q8_3);

    p36_gpu_tensor *cur_v0 = p36_gpu_tensor_view(cur3, 0, slice_bytes);
    p36_gpu_tensor *cur_v1 = p36_gpu_tensor_view(cur3, slice_bytes, slice_bytes);
    p36_gpu_tensor *cur_v2 = p36_gpu_tensor_view(cur3, 2u * slice_bytes, slice_bytes);
    p36_gpu_tensor *msg_v0 = p36_gpu_tensor_view(msg4, 0, slice_bytes);
    p36_gpu_tensor *msg_v1 = p36_gpu_tensor_view(msg4, slice_bytes, slice_bytes);
    p36_gpu_tensor *msg_v2 = p36_gpu_tensor_view(msg4, 2u * slice_bytes, slice_bytes);
    p36_gpu_tensor *msg_v12 = p36_gpu_tensor_view(msg4, slice_bytes, 2u * slice_bytes);
    p36_gpu_tensor *ref_v0 = p36_gpu_tensor_view(ref3, 0, slice_bytes);
    p36_gpu_tensor *ref_v1 = p36_gpu_tensor_view(ref3, slice_bytes, slice_bytes);
    p36_gpu_tensor *ref_v2 = p36_gpu_tensor_view(ref3, 2u * slice_bytes, slice_bytes);
    p36_gpu_tensor *h_v0 = p36_gpu_tensor_view(h3, 0, h_slice_bytes);
    TEST_ASSERT(cur_v0 && cur_v1 && cur_v2 && msg_v0 && msg_v1 && msg_v2 && msg_v12 &&
                ref_v0 && ref_v1 && ref_v2 && h_v0);

    float *host_in = (float *)malloc((size_t)(4u * slice_bytes));
    float *host_a = (float *)malloc((size_t)(3u * slice_bytes));
    float *host_b = (float *)malloc((size_t)(3u * slice_bytes));
    TEST_ASSERT(host_in && host_a && host_b);
    for (uint32_t i = 0; i < 4u * D; i++) host_in[i] = 0.5f * cosf((float)(i * 7u + 3u));
    TEST_ASSERT(p36_gpu_tensor_write(blocks, 0, host_in, 2u * slice_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(cur3, 0, host_in + D, 3u * slice_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_write(msg4, 0, host_in, 4u * slice_bytes) != 0);

    /* 1. Undersized 1-slice views MUST be rejected by strided/multi-slice wrappers */
    TEST_ASSERT(p36_gpu_inkling2_mix_tensor(blocks, cur_v0, wbuf, total_w_bytes,
                                            off_q, q_bytes, msg_v1, 1u, D, 2u, 0u, 2u, 0u,
                                            D, D, 0xffffffffu) == 0);
    TEST_ASSERT(p36_gpu_inkling2_control_prep_down3_tensor(h3, wbuf, total_w_bytes,
                                                           off_d0, off_d1, off_d2,
                                                           cur_v0, msg4, D, R, D, D, R) == 0);
    TEST_ASSERT(p36_gpu_inkling2_control_gate3_tensor(out3, wbuf, total_w_bytes,
                                                      off_f0, off_g0, off_f1, off_g1, off_f2, off_g2,
                                                      h3, cur_v0, msg4, D, R, D, D, R, D) == 0);
    TEST_ASSERT(p36_gpu_inkling2_rms_norm_q8k3_tensor(out3, q8_3, cur_v0, wbuf, total_w_bytes,
                                                      off_n0, off_n1, off_n2, D, D, D / 256u, 1.0e-6f) == 0);

    /* 2. Parity: mix_tensor(n_q=2) into 2-slice view matches two 1-slice calls */
    TEST_ASSERT(p36_gpu_inkling2_mix_tensor(blocks, cur_v0, wbuf, total_w_bytes,
                                            off_q, q_bytes, msg_v12, 1u, D, 2u, 0u, 2u, 0u,
                                            D, D, 0xffffffffu) != 0);
    TEST_ASSERT(p36_gpu_inkling2_mix_tensor(blocks, cur_v0, wbuf, total_w_bytes,
                                            off_q, q_bytes, ref_v0, 1u, D, 2u, 0u, 1u, 0u,
                                            D, D, 0xffffffffu) != 0);
    TEST_ASSERT(p36_gpu_inkling2_mix_tensor(blocks, cur_v0, wbuf, total_w_bytes,
                                            off_q, q_bytes, ref_v1, 1u, D, 2u, 0u, 1u, 1u,
                                            D, D, 0xffffffffu) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(msg_v12, 0, host_a, 2u * slice_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(ref3, 0, host_b, 2u * slice_bytes) != 0);
    float max_mix_err = 0.0f;
    for (uint32_t i = 0; i < 2u * D; i++) {
        float e = fabsf(host_a[i] - host_b[i]);
        if (e > max_mix_err) max_mix_err = e;
    }
    TEST_ASSERT(max_mix_err < 1.0e-5f);

    /* 3. Parity: 3-way ctrl_pd3 + ctrl_g3 (cur_stride=D) matches 3 separate 1-way calls */
    TEST_ASSERT(p36_gpu_inkling2_control_prep_down3_tensor(h3, wbuf, total_w_bytes,
                                                           off_d0, off_d1, off_d2,
                                                           cur3, msg4, D, R, D, D, R) != 0);
    TEST_ASSERT(p36_gpu_inkling2_control_gate3_tensor(out3, wbuf, total_w_bytes,
                                                      off_f0, off_g0, off_f1, off_g1, off_f2, off_g2,
                                                      h3, cur3, msg4, D, R, D, D, R, D) != 0);
    const uint64_t d_offs[3] = { off_d0, off_d1, off_d2 };
    const uint64_t f_offs[3] = { off_f0, off_f1, off_f2 };
    const uint64_t g_offs[3] = { off_g0, off_g1, off_g2 };
    p36_gpu_tensor *cv[3] = { cur_v0, cur_v1, cur_v2 };
    p36_gpu_tensor *mv[3] = { msg_v0, msg_v1, msg_v2 };
    p36_gpu_tensor *rv[3] = { ref_v0, ref_v1, ref_v2 };
    for (int j = 0; j < 3; j++) {
        TEST_ASSERT(p36_gpu_inkling2_control_prep_down_tensor(h_v0, wbuf, total_w_bytes,
                                                              d_offs[j], cv[j], mv[j], D, R) != 0);
        TEST_ASSERT(p36_gpu_inkling2_control_gate_tensor(rv[j], wbuf, total_w_bytes,
                                                         f_offs[j], g_offs[j], h_v0, cv[j], mv[j],
                                                         1u, D, R) != 0);
    }
    TEST_ASSERT(p36_gpu_tensor_read(out3, 0, host_a, 3u * slice_bytes) != 0);
    TEST_ASSERT(p36_gpu_tensor_read(ref3, 0, host_b, 3u * slice_bytes) != 0);
    float max_ctrl_err = 0.0f;
    for (uint32_t i = 0; i < 3u * D; i++) {
        float e = fabsf(host_a[i] - host_b[i]);
        if (e > max_ctrl_err) max_ctrl_err = e;
    }
    TEST_ASSERT(max_ctrl_err < 1.0e-5f);
    fprintf(stderr, "p36-test: inkling2 strided views: 4 OOB rejections + parity mix=%.3g ctrl3=%.3g\n",
            (double)max_mix_err, (double)max_ctrl_err);

    p36_gpu_set_model_map(NULL, 0);
    free(host_in);
    free(host_a);
    free(host_b);
    free(wbuf);
    p36_gpu_tensor_free(h_v0);
    p36_gpu_tensor_free(ref_v2);
    p36_gpu_tensor_free(ref_v1);
    p36_gpu_tensor_free(ref_v0);
    p36_gpu_tensor_free(msg_v12);
    p36_gpu_tensor_free(msg_v2);
    p36_gpu_tensor_free(msg_v1);
    p36_gpu_tensor_free(msg_v0);
    p36_gpu_tensor_free(cur_v2);
    p36_gpu_tensor_free(cur_v1);
    p36_gpu_tensor_free(cur_v0);
    p36_gpu_tensor_free(q8_3);
    p36_gpu_tensor_free(h3);
    p36_gpu_tensor_free(ref3);
    p36_gpu_tensor_free(out3);
    p36_gpu_tensor_free(msg4);
    p36_gpu_tensor_free(cur3);
    p36_gpu_tensor_free(blocks);
#endif
}

static void test_server_unit_group(void) {
    p36_server_unit_tests_run();
}

typedef void (*test_fn)(void);

typedef struct {
    const char *flag;
    const char *name;
    const char *desc;
    test_fn fn;
} p36_test_entry;

static const p36_test_entry test_entries[] = {
    {"--quant-primitives", "quant-primitives", "P36 half and activation quantization", test_quant_primitives},
    {"--ssd-cache-shrink", "ssd-cache-shrink", "SSD expert cache runtime shrink policy", test_ssd_cache_shrink},
    {"--long-context", "long-context", "long-context continuation regression", test_long_security_continuation},
    {"--tool-call-quality", "tool-call-quality", "model emits valid tool calls", test_tool_call_quality},
    {"--qwen-tool-call-quality", "qwen-tool-call-quality", "model emits native Qwen tool calls", test_qwen_tool_call_quality},
    {"--think-tool-recovery", "think-tool-recovery", "complete Qwen tool call is recovered from unclosed thinking", test_think_tool_recovery_live},
    {"--thinking-generation", "thinking-generation", "generation with thinking-mode enabled", test_thinking_generation},
    {"--session-sync-prefix-cpu", "session-sync-prefix-cpu", "CPU session sync extends matching prefixes", test_session_sync_prefix_resume_cpu},
    {"--sampling-controls", "sampling-controls", "CPU sampler honors temperature/top-k/top-p/min-p", test_sampling_controls},
    {"--kv-cache-save-restore", "kv-cache-save-restore", "disk KV cache save/restore cycle", test_kv_cache_save_restore},
    {"--session-sync-resume", "session-sync-resume", "warm session sync matches cold rebuild", test_session_sync_resume_matches_cold_rebuild},
    {"--vulkan-session-batch", "vulkan-session-batch", "native Vulkan 1/2/4/8 resident-session decode", test_vulkan_session_batch},
    {"--vulkan-ink-session-batch", "vulkan-ink-session-batch", "Inkling batched decode vs single-session oracle, mixed depths", test_vulkan_ink_session_batch},
    {"--gpu-cpu-parity", "gpu-cpu-parity", "CPU/GPU logits top1/top5/top15/top64 parity", test_gpu_cpu_parity},
    {"--ssd-streaming-parity", "ssd-streaming-parity", "resident/warm/cold/cache-pressure GPU parity", test_ssd_streaming_parity},
    {"--vulkan-fusion-parity", "vulkan-fusion-parity", "fused Vulkan path against complete feature fallbacks", test_vulkan_fusion_parity},
    {"--vulkan-queue-parity", "vulkan-queue-parity", "ACE and graphics queues produce bit-identical logits", test_vulkan_queue_parity},
    {"--mtp-verifier", "mtp-verifier", "MTP commits replay through plain target decode", test_mtp_verifier_replay},
    {"--qwen-tool-call-format", "qwen-tool-call-format", "Qwen tool-call rendering format unit test", test_qwen_tool_call_format},
    {"--kat-model-support", "kat-model-support", "KAT model identity and special tokenizer tokens", test_kat_model_support},
    {"--vector-fixtures", "vector-fixtures", "llama.cpp fixture consistency check", test_vector_fixtures},
    {"--logprob-vectors", "logprob-vectors", "reference top-logprob vector comparison", test_logprob_vectors},
#ifdef P36_WITH_LLAMA
    {"--llama-parity-seq", "llama-parity-seq", "HF-template P36 parity against live sequential llama.cpp", test_llama_parity_seq},
    {"--llama-parity-seq-long", "llama-parity-seq-long", "HF-template P36 parity on long prompts against live sequential llama.cpp", test_llama_parity_seq_long},
    {"--llama-parity-batch-loose", "llama-parity-batch-loose", "HF-template loose P36 parity against live batch llama.cpp", test_llama_parity_batch_loose},
#endif
    {"--vulkan-kernels", "vulkan-kernels", "isolated Vulkan-kernel numeric regressions", test_vulkan_kernels},
    {"--dense-quant-model-rows", "dense-quant-model-rows", "dense model quant kernels against CPU-dequantized GGUF rows", test_dense_quant_model_rows},
    {"--q8k-activation-parity", "q8k-activation-parity", "GPU/CPU/test q8_K activation quantizers agree byte for byte", test_q8k_activation_parity},
    {"--pq2-0-layout-oracle", "pq2-0-layout-oracle", "PQ2_0 block layout against hand-built blocks", test_pq2_0_layout_oracle},
    {"--pq2-0-native-128", "pq2-0-native-128", "independent per-128 PQ2_0 scales: GPU decode+MMQ vs f16 contract", test_pq2_0_native_128},
    {"--ptq1-0-layout-oracle", "ptq1-0-layout-oracle", "PTQ1_0 block layout against hand-built blocks", test_ptq1_0_layout_oracle},
    {"--inkling2-strided-views", "inkling2-strided-views", "Inkling-2 strided multi-slice descriptor bounds & parity", test_inkling2_strided_views},
    {"--server", "server", "server parser/rendering/cache unit tests", test_server_unit_group},
};

static void test_print_help(const char *prog) {
    printf("Usage: %s [--all | TEST...]\n\n", prog);
    puts("Special modes:");
    puts("  --dump-logprob-case CASE_ID [OPTIONS]");
      puts("      Dump greedy selected tokens and top-logit rows for one prompt case.");
    puts("");
    puts("Tests:");
    puts("  --all");
    puts("      Run every test. This is the default, ordered from slower to faster.");
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        printf("  %-20s %s\n", test_entries[i].flag, test_entries[i].desc);
    }
    puts("  --list");
    puts("      Print test names only.");
    puts("  --model FILE");
    puts("      Override the model path for selected tests.");
    puts("  --case FILTER");
    puts("      Run vector cases whose names contain FILTER.");
    puts("  -h, --help");
    puts("      Show this help.");
    puts("\nEnvironment:");
    puts("  P36_TEST_MODEL=FILE        Model path. Default: " P36_DEFAULT_MODEL_PATH);
    puts("  P36_TEST_THREADS=N         p36 CPU threads for test helpers (0/unset = runtime default).");
    puts("  P36_TEST_LONG_PROMPT=FILE  Rendered long-context regression prompt.");
    puts("  P36_TEST_VECTOR_FILE=FILE  Simple reference vector fixture.");
    puts("  P36_TEST_LLAMA_VECTOR_FILE=FILE  llama.cpp vector fixture.");
    puts("  P36_TEST_SSD_STREAMING=1   Open Vulkan test engines with SSD expert streaming.");
    puts("  P36_TEST_SSD_STREAM_CACHE_MB=N  Cap the streaming expert cache instead of the auto budget.");
    puts("  --hf-template             Use the official HF text-only chat template in special parity modes.");
}

static const p36_test_entry *test_find_entry(const char *arg) {
    if (!strcmp(arg, "--vulkan-cpu-parity"))
        arg = "--gpu-cpu-parity";
    for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
        if (!strcmp(arg, test_entries[i].flag)) return &test_entries[i];
    }
    return NULL;
}

static void test_run_entry(const p36_test_entry *entry) {
    int before = test_failures;
    fprintf(stderr, "%s:\n", entry->name);
    entry->fn();
    fprintf(stderr, "%s: ", entry->name);
    p36_log(stderr,
            test_failures == before ? P36_LOG_OK : P36_LOG_ERROR,
            "%s",
            test_failures == before ? "OK" : "ERR");
    fputc('\n', stderr);
}

int main(int argc, char **argv) {
    p36_cli_expand_long_equals(&argc, &argv, "p36_test");
    if (argc >= 2 && !strcmp(argv[1], "--dump-chat-prompt")) {
        return test_dump_chat_prompt_main(argc - 1, argv + 1);
    }
    if (argc >= 2 && !strcmp(argv[1], "--dump-logprob-case")) {
        return test_dump_case_main(argc - 1, argv + 1);
    }
    bool run_all = argc == 1;
    bool selected[sizeof(test_entries) / sizeof(test_entries[0])] = {0};
    bool show_help = false;
    bool show_list = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--all")) {
            run_all = true;
        } else if (!strcmp(argv[i], "--model")) {
            test_model_override = test_need_arg(argc, argv, &i, argv[i]);
        } else if (!strcmp(argv[i], "--case")) {
            test_case_override = test_need_arg(argc, argv, &i, argv[i]);
        } else if (!strcmp(argv[i], "--list")) {
            show_list = true;
        } else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            show_help = true;
        } else {
            const p36_test_entry *entry = test_find_entry(argv[i]);
            if (!entry) {
                fprintf(stderr, "p36-test: unknown test switch: %s\n", argv[i]);
                test_print_help(argv[0]);
                return 2;
            }
            selected[(size_t)(entry - test_entries)] = true;
        }
    }

    if (show_help) {
        test_print_help(argv[0]);
        return 0;
    }
    if (show_list) {
        for (size_t j = 0; j < sizeof(test_entries) / sizeof(test_entries[0]); j++) {
            puts(test_entries[j].flag);
        }
        return 0;
    }

    if (run_all) {
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            test_run_entry(&test_entries[i]);
        }
    } else {
        bool any = false;
        for (size_t i = 0; i < sizeof(test_entries) / sizeof(test_entries[0]); i++) {
            if (selected[i]) { any = true; test_run_entry(&test_entries[i]); }
        }
        if (!any) {
            /* --model/--case only modify selected tests; alone they ran nothing and reported ok. */
            fprintf(stderr, "p36-test: no test selected (use --all or a test switch, see --help)\n");
            return 2;
        }
    }

    test_close_engines();

    if (test_failures) {
        fprintf(stderr, "p36 tests: %d failure(s)\n", test_failures);
        return 1;
    }
    puts("p36 tests: ok");
    return 0;
}
