#include "p36.h"
#include "p36_prompt_prefix.h"
#include "linenoise.h"
#include "p36_ssd.h"
#include "p36_cli_args.h"

/* p36 CLI.
 *
 * One-shot mode builds a single Qwen chat prompt and exits.  Interactive
 * mode keeps a rendered token transcript plus one p36_session, so follow-up
 * turns reuse the live Vulkan KV checkpoint just like the server does.  The CLI
 * deliberately keeps policy here and leaves graph/cache mechanics inside the
 * engine API. */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *prompt;
    const char *system;
    p36_prompt_prefix prefix;
    int n_predict;
    int ctx_size;
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    uint64_t seed;
    bool dump_tokens;
    const char *dump_logprobs_path;
    int dump_logprobs_top_k;
    p36_think_mode think_mode;
    bool temperature_set;
    bool top_k_set;
    bool top_p_set;
    bool min_p_set;
    bool head_test;
    bool first_token_test;
    bool vulkan_graph_test;
    bool vulkan_graph_full_test;
    bool vulkan_graph_prompt_test;
} cli_generation_options;

typedef struct {
    p36_engine_options engine;
    cli_generation_options gen;
    char *prompt_owned;
    bool inspect;
} cli_config;

static volatile sig_atomic_t cli_interrupted;

static void cli_sigint_handler(int sig) {
    (void)sig;
    cli_interrupted = 1;
}

static bool cli_interrupt_requested(void) {
    return cli_interrupted != 0;
}

static void cli_interrupt_clear(void) {
    cli_interrupted = 0;
}

static void usage(FILE *fp) {
    fprintf(fp,
        "Usage: p36 [(-p PROMPT | --prompt-file FILE)] [options]\n"
        "\n"
        "Invocation modes:\n"
        "  p36\n"
        "      Start the interactive chat prompt with a session backend: p36>\n"
        "  p36 -p TEXT\n"
        "      Run one prompt and exit.\n"
        "  p36 --prompt-file FILE\n"
        "      Run one prompt read from FILE and exit. Useful for long prompts.\n"
        "\n"
        "Model and runtime:\n"
        "  -m, --model FILE\n"
        "      GGUF model path. Default: " P36_DEFAULT_MODEL_PATH "\n"
        "  --chat-template FILE\n"
        "      Load an external .jinja chat template file (disabled by default).\n"
        "  --mtp FILE\n"
        "      Optional MTP support GGUF used for draft-token probes.\n"
        "  --prefix-file FILE\n"
        "      Preload complete USER:/ASSISTANT: conversation pairs.\n"
        "  --vision FILE\n"
        "      Qwen3-VL mmproj sidecar. It remains disk-backed.\n"
        "  --mtp-draft N\n"
        "      Maximum autoregressive MTP draft tokens per speculative step. Default: 1\n"
"  --mtp-margin F\n"
"      Minimum recursive-draft confidence for the fast N=2 verifier. Default: 3\n"
"  --lookup-order N\n"
"      Prompt-lookup match length in tokens. Default: 3\n"
"  --lookup-k N\n"
"      Prompt-lookup draft tokens per step; 0 disables the route. Default: 0\n"
        "  -c, --ctx N\n"
        "      Context size allocated for the session. Default: 32768\n"
        "  -ctk, --cache-type-k TYPE\n"
        "      KV cache K type: f16, q8_0, or q4_0. Default: Vulkan q8_0, CPU f16\n"
        "  -ctv, --cache-type-v TYPE\n"
        "      KV cache V type: f16, q8_0, or q4_0. Default: Vulkan q4_0, CPU f16\n"
        "  --vulkan\n"
        "      Use Vulkan on Linux/BC-250.\n"
        "  --cpu\n"
        "      Use the CPU reference/debug backend. Not recommended for normal inference.\n"
        "  --backend NAME\n"
        "      Select backend explicitly: vulkan, or cpu.\n"
        "  -t, --threads N\n"
        "      CPU helper threads for host-side or reference work.\n"
        "  --quality\n"
        "      Prefer exact kernels where faster approximate paths exist; MTP uses strict verification.\n"
        "  --dir-steering-file FILE\n"
        "      Load an n_layer x n_embd f32 direction matrix for directional steering.\n"
        "  --dir-steering-ffn F\n"
        "      Apply steering after FFN outputs: y -= F*v*dot(v,y). Default with file: 1\n"
        "  --dir-steering-attn F\n"
        "      Apply steering after attention outputs. Default: 0\n"
        "  --warm-weights\n"
        "      Touch mapped tensor pages before generation. Slower startup, fewer first-use stalls.\n"
        "  --ssd-streaming\n"
        "      Keep routed expert tensors on SSD and stream them into a RAM cache.\n"
        "  --ssd-streaming-cold\n"
        "      Start SSD streaming with an empty expert cache.\n"
        "  --ssd-streaming-cache-experts N|SIZEGB\n"
        "      Expert cache budget as a count or GiB value, e.g. 8 or 20GB.\n"
        "  --ssd-streaming-full-layers N\n"
        "      Keep the first N routed layers fully resident.\n"
        "  --ssd-streaming-preload-experts N\n"
        "      Preload the first N experts into the SSD streaming cache.\n"
        "  --simulate-used-memory SIZEGB\n"
        "      Reduce automatic SSD cache planning by pretending SIZEGB is already used.\n"
        "  --prefill-chunk N\n"
        "      Override prompt prefill chunk size. Default: auto.\n"
        "  --f32-fast-wide\n"
        "      Opt-in 256-thread f32 matvec. Faster, but reassociates the MoE router gate.\n"
        "      Benchmarking only: observed to break long-context chat. See README.md.\n"
        "  --attn-span N\n"
        "      Attention split-K span in keys. Default: 512. 128 measured +2.2%% at ctx 2048 only;\n"
        "      error and combine cost both scale with context/span. Not validated for long context.\n"
        "\n"
        "Prompt and generation:\n"
        "  -p, --prompt TEXT\n"
        "      Prompt to generate from.\n"
        "  --prompt-file FILE\n"
        "      Read the prompt text from FILE.\n"
        "  -sys, --system TEXT\n"
        "      System prompt. Empty string disables the default. Default: You are a helpful assistant\n"
        "  -n, --tokens N\n"
        "      Maximum tokens to generate. Default: 50000\n"
        "  --temp F\n"
        "      Sampling temperature. 0 is greedy/deterministic. Default: loaded model\n"
        "  --top-k N\n"
        "      Keep only the top-k logits before sampling. 0 disables the cap. Default: loaded model\n"
        "  --top-p F\n"
        "      Nucleus sampling probability. 1 disables it. Default: loaded model\n"
        "  --min-p F\n"
        "      Drop tokens below a minimum relative probability floor. Default: loaded model\n"
        "  --seed N\n"
        "      Sampling seed for reproducible non-greedy runs. Default: time-based\n"
        "  --think, --think-low, --think-medium, --think-high, --think-xhigh\n"
        "      Use thinking mode with the specified reasoning effort. Default: --think (high).\n"
        "  --think-max\n"
        "      Use Think Max when --ctx is at least 98304 tokens; otherwise normal thinking.\n"
        "  --nothink\n"
        "      Start assistant turns with an empty think block for direct replies.\n"
        "\n"
        "Interactive commands:\n"
        "  /help\n"
        "      Show interactive commands.\n"
        "  /think, /think-low, /think-medium, /think-high, /think-xhigh, /think-max, /nothink\n"
        "      Select thinking effort mode, context-gated Think Max, or non-thinking mode.\n"
        "  /clear\n"
        "      Clear the current chat history and reset the KV cache.\n"
        "  /ctx N\n"
        "      Recreate the interactive session with a new context size.\n"
        "  /read FILE [PROMPT]\n"
        "      Read a prompt from FILE, or submit an image with an optional PROMPT.\n"
        "  /quit, /exit\n"
        "      Leave the interactive prompt.\n"
        "  Ctrl+C\n"
        "      Stop the current generation and return to p36> without exiting.\n"
        "\n"
        "Diagnostics:\n"
        "  --inspect\n"
        "      Load the model and print a summary only.\n"
        "  --dump-tokens\n"
        "      Tokenize -p/--prompt-file exactly as written, then exit without inference.\n"
        "  --dump-logprobs FILE\n"
        "      Write greedy continuation top-logprobs as JSON without printing text.\n"
        "  --logprobs-top-k N\n"
        "      Number of local alternatives stored by --dump-logprobs. Default: 20\n"
        "  --head-test\n"
        "      Run the output HC/logits head after the CPU slice.\n"
        "  --first-token-test\n"
        "      Run an exact CPU whole-model pass for the first prompt token.\n"
        "  --vulkan-graph-test\n"
        "      Compare first GPU-resident graph stages with CPU.\n"
        "  --vulkan-graph-full-test\n"
        "      Run the GPU-resident self-token graph across all layers.\n"
        "  --vulkan-graph-prompt-test\n"
        "      Compare CPU and GPU graph logits for the full prompt.\n"
        "\n"
        "Normal CLI commands:\n"
        "  ./p36\n"
        "  ./p36 -p \"Scrivi una storia su una papera scansafatiche\"\n"
        "  ./p36 --think-max --prompt-file prompt.txt --ctx 98304\n"
        "\n"
        "Notes:\n"
        "  The CLI keeps KV cache state across interactive turns on session backends.\n"
        "  CPU mode supports interactive chat too, but it is a slow reference/debug path.\n"
        "  Long added input is processed with batched prefill; short continuations use decode.\n"
        "  Startup prints the extra context-buffer memory for the selected context size.\n"
        "\n"
        "  -h, --help\n"
        "      Show this help.\n");
}

static int parse_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v <= 0 || v > INT32_MAX) {
        fprintf(stderr, "p36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static int parse_nonnegative_int(const char *s, const char *opt) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v < 0 || v > INT32_MAX) {
        fprintf(stderr, "p36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (int)v;
}

static uint64_t parse_u64(const char *s, const char *opt) {
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (s[0] == '\0' || *end != '\0' || v == 0) {
        fprintf(stderr, "p36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return (uint64_t)v;
}

static float parse_float_range(const char *s, const char *opt, float min, float max) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (s[0] == '\0' || *end != '\0' || !isfinite(v) || v < min || v > max) {
        fprintf(stderr, "p36: invalid value for %s: %s\n", opt, s);
        exit(2);
    }
    return v;
}

static p36_backend parse_backend(const char *s) {
    if (!strcmp(s, "vulkan")) return P36_BACKEND_VULKAN;
    if (!strcmp(s, "cpu")) return P36_BACKEND_CPU;
    fprintf(stderr, "p36: invalid backend: %s\n", s);
    fprintf(stderr, "p36: valid backends are: vulkan, cpu\n");
    exit(2);
}

static p36_backend default_backend(void) {
#ifdef P36_NO_GPU
    return P36_BACKEND_CPU;
#else
    return P36_BACKEND_VULKAN;
#endif
}

static void log_context_memory(p36_backend backend, int ctx_size,
                               uint32_t prefill_chunk,
                               p36_kv_cache_type cache_type_k,
                               p36_kv_cache_type cache_type_v) {
    p36_context_memory m = p36_context_memory_estimate_configured(
            backend, ctx_size, prefill_chunk, cache_type_k, cache_type_v);
    const uint64_t kv_bytes = m.raw_bytes + m.compressed_bytes;
    const bool color = p36_log_is_tty(stderr);
    const char *green = color ? "\x1b[32m" : "";
    const char *bright_green = color ? "\x1b[1;32m" : "";
    const char *reset = color ? "\x1b[0m" : "";
    fprintf(stderr,
            "%sp36: memory: KV %.2f GiB (raw %.2f + compressed %.2f) "
            "+ buffers %.2f GiB = %s%.2f GiB context%s\n",
            green,
            (double)kv_bytes / 1073741824.0,
            (double)m.raw_bytes / 1073741824.0,
            (double)m.compressed_bytes / 1073741824.0,
            (double)m.scratch_bytes / 1073741824.0,
            bright_green,
            (double)m.total_bytes / 1073741824.0,
            reset);
    fprintf(stderr,
            "%sp36: memory detail: ctx=%d prefill_cap=%u raw_kv_rows=%u "
            "compressed_kv_rows=%u backend=%s%s\n",
            green,
            ctx_size,
            m.prefill_cap,
            m.raw_cap,
            m.comp_cap,
            p36_backend_name(backend),
            reset);
}

static bool is_rendered_chat_prompt(const char *prompt);

static p36_think_mode cli_effective_think_mode(const cli_generation_options *gen) {
    return p36_think_mode_for_context(gen->think_mode, gen->ctx_size);
}

static p36_think_mode cli_prompt_think_mode(const cli_generation_options *gen) {
    p36_think_mode mode = cli_effective_think_mode(gen);
    if (is_rendered_chat_prompt(gen->prompt)) return mode;
    bool thinking = p36_think_mode_enabled(mode);
    p36_chat_apply_thinking_control(gen->system, &thinking);
    p36_chat_apply_thinking_control(gen->prompt, &thinking);
    if (!thinking) return P36_THINK_NONE;
    return mode == P36_THINK_NONE ? P36_THINK_HIGH : mode;
}

static bool cli_think_max_downgraded(const cli_generation_options *gen) {
    return gen->think_mode == P36_THINK_MAX &&
           cli_effective_think_mode(gen) != P36_THINK_MAX;
}

static void cli_warn_think_max_downgraded(const cli_generation_options *gen, const char *name) {
    if (!cli_think_max_downgraded(gen)) return;
    p36_log(stderr,
        P36_LOG_WARNING,
        "p36: warning: %s needs --ctx >= %u; ctx=%d uses normal thinking instead\n",
        name,
        p36_think_max_min_context(),
        gen->ctx_size);
}

static double cli_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

static char *read_prompt_file(const char *path, bool fatal);

typedef struct {
    int base_tokens;
    int input_tokens;
    bool use_color;
} cli_prefill_progress;

static void cli_prefill_progress_cb(void *ud, const char *event, int current, int total) {
    (void)total;
    cli_prefill_progress *p = ud;
    if (!p || !event || strcmp(event, "prefill_chunk") || p->input_tokens <= 0) return;

    int processed = current - p->base_tokens;
    if (processed < 0) processed = 0;
    if (processed > p->input_tokens) processed = p->input_tokens;
    double pct = 100.0 * (double)processed / (double)p->input_tokens;
    if (pct > 100.0) pct = 100.0;

    if (p->use_color) {
        fputc('\r', stderr);
        p36_log(stderr,
                P36_LOG_PREFILL,
                "processing %d input tokens: %d/%d (%.1f%%)",
                p->input_tokens,
                processed,
                p->input_tokens,
                pct);
        fputs("\x1b[K", stderr);
        if (processed >= p->input_tokens) fputc('\n', stderr);
    } else {
        fprintf(stderr,
                "processing %d input tokens: %d/%d (%.1f%%)\n",
                p->input_tokens,
                processed,
                p->input_tokens,
                pct);
    }
    fflush(stderr);
}

static bool is_rendered_chat_prompt(const char *prompt) {
    return prompt &&
           (!strncmp(prompt, "<|im_start|>", strlen("<|im_start|>")) ||
            !strncmp(prompt, "<|endoftext|>", strlen("<|endoftext|>")));
}

typedef struct {
    p36_engine *engine;
    FILE *fp;
    bool format_thinking;
    bool in_think;
    bool color_open;
    bool use_color;
    bool last_output_newline;
    char pending[16];
    size_t pending_len;
} token_printer;

static bool bytes_has_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n >= plen && memcmp(p, prefix, plen) == 0;
}

static bool bytes_is_partial_prefix(const char *p, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    return n < plen && memcmp(prefix, p, n) == 0;
}

static void token_printer_set_grey(token_printer *p) {
    if (p->use_color && !p->color_open) {
        fputs("\x1b[90m", p->fp);
        p->color_open = true;
    }
}

static void token_printer_reset_color(token_printer *p) {
    if (p->use_color && p->color_open) {
        fputs("\x1b[0m", p->fp);
        p->color_open = false;
    }
}

static void token_printer_write_char(token_printer *p, char c) {
    if (p->in_think) token_printer_set_grey(p);
    fputc((unsigned char)c, p->fp);
    p->last_output_newline = c == '\n';
}

static void repl_chat_append_assistant_suffix(p36_engine *engine, p36_tokens *tokens) {
    const int eos = p36_token_eos(engine);
    p36_tokens_push(tokens, eos);

    size_t len = 0;
    char *text = p36_token_text(engine, eos, &len);
    const bool qwen_im_end = text && len == strlen("<|im_end|>") &&
                             memcmp(text, "<|im_end|>", len) == 0;
    free(text);

    if (!qwen_im_end) return;

    p36_tokens newline = {0};
    p36_tokenize_text(engine, "\n", &newline);
    for (int i = 0; i < newline.len; i++) p36_tokens_push(tokens, newline.v[i]);
    p36_tokens_free(&newline);
}

static void token_printer_process(token_printer *p, const char *text, size_t len, bool finish) {
    const char *think_open = "<think>";
    const char *think_close = "</think>";
    size_t total = p->pending_len + len;
    char *buf = malloc(total ? total : 1);
    if (!buf) return;
    if (p->pending_len) memcpy(buf, p->pending, p->pending_len);
    if (len) memcpy(buf + p->pending_len, text, len);
    p->pending_len = 0;

    size_t i = 0;
    while (i < total) {
        const char *cur = buf + i;
        const size_t rem = total - i;
        if (bytes_has_prefix(cur, rem, think_open)) {
            p->in_think = true;
            i += strlen(think_open);
            continue;
        }
        if (bytes_has_prefix(cur, rem, think_close)) {
            p->in_think = false;
            token_printer_reset_color(p);
            if (!p->last_output_newline) {
                fputc('\n', p->fp);
                p->last_output_newline = true;
            }
            i += strlen(think_close);
            continue;
        }
        if (!finish && cur[0] == '<' &&
            (bytes_is_partial_prefix(cur, rem, think_open) ||
             bytes_is_partial_prefix(cur, rem, think_close)))
        {
            if (rem < sizeof(p->pending)) {
                memcpy(p->pending, cur, rem);
                p->pending_len = rem;
            }
            break;
        }
        token_printer_write_char(p, cur[0]);
        i++;
    }

    free(buf);
}

static void token_printer_finish(token_printer *p) {
    if (p->format_thinking) {
        token_printer_process(p, NULL, 0, true);
        token_printer_reset_color(p);
    }
    fflush(p->fp);
}

static void generation_done(void *ud) {
    token_printer *p = ud;
    token_printer_finish(p);
    if (!p->last_output_newline) {
        fputc('\n', p->fp);
        p->last_output_newline = true;
    }
    fflush(p->fp);
}

static void token_printer_write_text(token_printer *p, const char *text, size_t len) {
    if (p->format_thinking) {
        token_printer_process(p, text, len, false);
    } else if (len) {
        fwrite(text, 1, len, p->fp);
        p->last_output_newline = text[len - 1] == '\n';
    }
}

static void print_generated_token(void *ud, int token) {
    token_printer *p = ud;
    size_t len = 0;
    char *text = p36_token_text(p->engine, token, &len);
    token_printer_write_text(p, text, len);
    fflush(p->fp);
    free(text);
}

static void append_cli_system_message(p36_engine *engine, p36_tokens *out,
                                      const char *system, p36_think_mode mode) {
    const char *chat_tmpl = p36_engine_chat_template(engine);
    if (chat_tmpl) {
        char *rendered = p36_jinja_render_system_block(
            chat_tmpl, system, NULL, mode, mode != P36_THINK_NONE);
        if (rendered) {
            if (rendered[0]) p36_tokenize_rendered_chat(engine, rendered, out);
            free(rendered);
            return;
        }
    }
    if (system && system[0]) {
        p36_chat_append_message(engine, out, "system", system);
    }
}

static void build_prompt(p36_engine *engine, const cli_generation_options *gen, p36_tokens *out) {
    if (is_rendered_chat_prompt(gen->prompt)) {
        p36_tokenize_rendered_chat(engine, gen->prompt, out);
    } else if (gen->prefix.count) {
        p36_think_mode mode = cli_prompt_think_mode(gen);
        p36_chat_begin(engine, out);
        if (mode == P36_THINK_MAX && !p36_engine_chat_template(engine))
            p36_chat_append_max_effort_prefix(engine, out);
        append_cli_system_message(engine, out, gen->system, mode);
        p36_prompt_prefix_append(engine, out, &gen->prefix);
        p36_chat_append_message(engine, out, "user", gen->prompt ? gen->prompt : "");
        p36_chat_append_assistant_prefix(engine, out, mode);
    } else {
        p36_encode_chat_prompt(engine, gen->system, gen->prompt,
                               cli_prompt_think_mode(gen), out);
    }
}

static int run_sampled_generation(p36_engine *engine, const cli_config *cfg, const p36_tokens *prompt) {
    p36_session *session = NULL;
    if (p36_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "p36: sampled CLI generation requires a session backend\n");
        return 1;
    }

    char err[160];
    p36_think_mode think_mode = cli_prompt_think_mode(&cfg->gen);
    token_printer printer = {
        .engine = engine,
        .fp = stdout,
        .format_thinking = p36_think_mode_enabled(think_mode),
        .in_think = p36_think_mode_enabled(think_mode),
        .use_color = isatty(fileno(stdout)) != 0,
        .last_output_newline = true,
    };
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = p36_log_is_tty(stderr),
    };

    const double t_prefill0 = cli_now_sec();
    p36_session_set_progress(session, cli_prefill_progress_cb, &progress);
    if (p36_session_sync(session, prompt, err, sizeof(err)) != 0) {
        p36_session_set_progress(session, NULL, NULL);
        fprintf(stderr, "p36: prompt processing failed: %s\n", err);
        p36_session_free(session);
        return 1;
    }
    p36_session_set_progress(session, NULL, NULL);
    const double t_prefill1 = cli_now_sec();

    int max_tokens = cfg->gen.n_predict;
    int room = p36_session_ctx(session) - p36_session_pos(session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;

    uint64_t rng = cfg->gen.seed ? cfg->gen.seed :
        ((uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock());
    int generated = 0;
    const double t_decode0 = cli_now_sec();
    while (generated < max_tokens && !cli_interrupt_requested()) {
        int token = p36_session_sample(session,
                                       cfg->gen.temperature,
                                       cfg->gen.top_k,
                                       cfg->gen.top_p,
                                       cfg->gen.min_p,
                                       &rng);
        token = p36_session_eos_to_think_close(session, token);
        if (token == p36_token_eos(engine)) break;

        int toks[17];
        int ntok = 0;
        if ((cfg->gen.temperature <= 0.0f || p36_engine_has_mtp(engine)) &&
            p36_engine_spec_enabled(engine) &&
            getenv("P36_MTP_SPEC_DISABLE") == NULL) {
            const p36_spec_params sp = {
                cfg->gen.temperature, cfg->gen.top_k, cfg->gen.top_p, cfg->gen.min_p,
                NULL, 0, 0.0f, 0.0f, 1.0f, NULL, &rng,
            };
            ntok = p36_session_eval_speculative(session,
                                                token,
                                                max_tokens - generated,
                                                p36_token_eos(engine),
                                                &sp,
                                                toks,
                                                (int)(sizeof(toks) / sizeof(toks[0])),
                                                err,
                                                sizeof(err));
            if (ntok < 0) {
                fprintf(stderr, "p36: decode failed: %s\n", err);
                p36_session_free(session);
                return 1;
            }
        } else {
            if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
                fprintf(stderr, "p36: decode failed: %s\n", err);
                p36_session_free(session);
                return 1;
            }
            toks[0] = token;
            ntok = 1;
        }

        bool stop = false;
        for (int j = 0; j < ntok; j++) {
            if (toks[j] == p36_token_eos(engine)) {
                stop = true;
                break;
            }
            size_t piece_len = 0;
            char *piece = p36_token_text(engine, toks[j], &piece_len);
            token_printer_write_text(&printer, piece, piece_len);
            fflush(stdout);
            free(piece);
            generated++;
            if (generated >= max_tokens) break;
        }
        if (stop) break;
    }
    const double t_decode1 = cli_now_sec();
    generation_done(&printer);
    if (cli_interrupt_requested()) cli_interrupt_clear();

    const double prefill_s = t_prefill1 - t_prefill0;
    const double decode_s = t_decode1 - t_decode0;
    p36_log(stderr,
            P36_LOG_TIMING,
            "p36: prefill: %.2f t/s, generation: %.2f t/s\n",
            prefill_s > 0.0 ? (double)prompt->len / prefill_s : 0.0,
            decode_s > 0.0 ? (double)generated / decode_s : 0.0);

    p36_session_free(session);
    return 0;
}

static bool json_utf8_valid(const char *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)s[i++];
        if (c < 0x80) continue;
        int need = 0;
        if (c >= 0xc2 && c <= 0xdf) need = 1;
        else if (c >= 0xe0 && c <= 0xef) need = 2;
        else if (c >= 0xf0 && c <= 0xf4) need = 3;
        else return false;
        if (i + (size_t)need > n) return false;
        unsigned char c1 = (unsigned char)s[i];
        if (c == 0xe0 && c1 < 0xa0) return false;
        if (c == 0xed && c1 >= 0xa0) return false;
        if (c == 0xf0 && c1 < 0x90) return false;
        if (c == 0xf4 && c1 >= 0x90) return false;
        for (int j = 0; j < need; j++) {
            unsigned char cc = (unsigned char)s[i + (size_t)j];
            if ((cc & 0xc0) != 0x80) return false;
        }
        i += (size_t)need;
    }
    return true;
}

static void json_write_string(FILE *fp, const char *s, size_t n) {
    bool valid_utf8 = json_utf8_valid(s, n);
    fputc('"', fp);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            fputc('\\', fp);
            fputc((char)c, fp);
        } else if (c == '\n') {
            fputs("\\n", fp);
        } else if (c == '\r') {
            fputs("\\r", fp);
        } else if (c == '\t') {
            fputs("\\t", fp);
        } else if (c < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else if (!valid_utf8 && c >= 0x80) {
            /* Tokenizer pieces can be arbitrary byte fragments.  The bytes
             * array is authoritative; this escape keeps the JSON valid. */
            fprintf(fp, "\\u%04x", (unsigned)c);
        } else {
            fputc((char)c, fp);
        }
    }
    fputc('"', fp);
}

static void json_write_token(FILE *fp, p36_engine *engine, int token) {
    size_t n = 0;
    char *text = p36_token_text(engine, token, &n);
    fprintf(fp, "{\"id\":%d,\"text\":", token);
    json_write_string(fp, text, n);
    fputs(",\"bytes\":[", fp);
    for (size_t i = 0; i < n; i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "%u", (unsigned)(unsigned char)text[i]);
    }
    fputc(']', fp);
    fputc('}', fp);
    free(text);
}

static int run_logprob_dump(p36_engine *engine, const cli_config *cfg, const p36_tokens *prompt) {
    p36_session *session = NULL;
    if (p36_session_create(&session, engine, cfg->gen.ctx_size) != 0) {
        fprintf(stderr, "p36: --dump-logprobs requires a session backend\n");
        return 1;
    }

    char err[160];
    cli_prefill_progress progress = {
        .base_tokens = 0,
        .input_tokens = prompt->len,
        .use_color = p36_log_is_tty(stderr),
    };
    p36_session_set_progress(session, cli_prefill_progress_cb, &progress);
    if (p36_session_sync(session, prompt, err, sizeof(err)) != 0) {
        p36_session_set_progress(session, NULL, NULL);
        fprintf(stderr, "p36: prompt processing failed: %s\n", err);
        p36_session_free(session);
        return 1;
    }
    p36_session_set_progress(session, NULL, NULL);

    FILE *fp = fopen(cfg->gen.dump_logprobs_path, "wb");
    if (!fp) {
        fprintf(stderr, "p36: failed to open --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        p36_session_free(session);
        return 1;
    }

    int k = cfg->gen.dump_logprobs_top_k > 0 ? cfg->gen.dump_logprobs_top_k : 20;
    if (k > 128) k = 128;
    p36_token_score *scores = calloc((size_t)k, sizeof(scores[0]));
    if (!scores) {
        fclose(fp);
        p36_session_free(session);
        return 1;
    }

    fprintf(fp, "{\n  \"source\":\"p36\",\n  \"prompt_tokens\":%d,\n  \"ctx\":%d,\n  \"top_k\":%d,\n  \"steps\":[\n",
            prompt->len, cfg->gen.ctx_size, k);
    int generated = 0;
    int max_tokens = cfg->gen.n_predict;
    int room = p36_session_ctx(session) - p36_session_pos(session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;
    for (; generated < max_tokens; generated++) {
        int n = p36_session_top_logprobs(session, scores, k);
        int token = p36_session_argmax(session);
        if (generated) fputs(",\n", fp);
        fprintf(fp, "    {\"step\":%d,\"selected\":", generated);
        json_write_token(fp, engine, token);
        fputs(",\"top_logprobs\":[", fp);
        for (int i = 0; i < n && scores[i].id >= 0; i++) {
            if (i) fputc(',', fp);
            fputs("{\"token\":", fp);
            json_write_token(fp, engine, scores[i].id);
            fprintf(fp, ",\"logit\":%.9g,\"logprob\":%.9g}", scores[i].logit, scores[i].logprob);
        }
        fputs("]}", fp);

        if (token == p36_token_eos(engine)) break;
        if (p36_session_eval(session, token, err, sizeof(err)) != 0) {
            fprintf(stderr, "p36: decode failed while dumping logprobs: %s\n", err);
            free(scores);
            fclose(fp);
            p36_session_free(session);
            return 1;
        }
    }
    fputs("\n  ]\n}\n", fp);
    if (fclose(fp) != 0) {
        fprintf(stderr, "p36: failed to close --dump-logprobs file: %s\n", cfg->gen.dump_logprobs_path);
        free(scores);
        p36_session_free(session);
        return 1;
    }
    free(scores);
    p36_session_free(session);
    return 0;
}

static int run_generation(p36_engine *engine, const cli_config *cfg) {
    p36_tokens prompt = {0};
    build_prompt(engine, &cfg->gen, &prompt);

    int rc = 0;
    if (cfg->gen.vulkan_graph_test) {
        rc = p36_engine_vulkan_graph_test(engine, &prompt);
        p36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.vulkan_graph_full_test) {
        rc = p36_engine_vulkan_graph_full_test(engine, &prompt);
        p36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.vulkan_graph_prompt_test) {
        rc = p36_engine_vulkan_graph_prompt_test(engine, &prompt, cfg->gen.ctx_size);
        p36_tokens_free(&prompt);
        return rc;
    }
    if (cfg->gen.dump_logprobs_path) {
        rc = run_logprob_dump(engine, cfg, &prompt);
        p36_tokens_free(&prompt);
        return rc;
    }

    const bool diagnostic = cfg->gen.dump_tokens ||
                            cfg->gen.head_test ||
                            cfg->gen.first_token_test;
    if (cfg->gen.head_test) {
        rc = p36_engine_head_test(engine, &prompt);
    }
    if (rc == 0 && cfg->gen.first_token_test) {
        rc = p36_engine_first_token_test(engine, &prompt);
    }
    if (cfg->gen.dump_tokens) {
        p36_engine_dump_tokens(engine, &prompt);
    }

    if (diagnostic) {
        if (rc == 0) {
            fprintf(stderr, "p36: diagnostic run completed on the %s path.\n",
                    p36_backend_name(cfg->engine.backend));
        }
    } else if (cfg->gen.temperature > 0.0f || p36_engine_spec_enabled(engine)) {
        rc = run_sampled_generation(engine, cfg, &prompt);
    } else {
        token_printer printer = {
            .engine = engine,
            .fp = stdout,
            .format_thinking = p36_think_mode_enabled(cli_prompt_think_mode(&cfg->gen)),
            .in_think = p36_think_mode_enabled(cli_prompt_think_mode(&cfg->gen)),
            .use_color = isatty(fileno(stdout)) != 0,
            .last_output_newline = true,
        };
        cli_prefill_progress progress = {
            .base_tokens = 0,
            .input_tokens = prompt.len,
            .use_color = p36_log_is_tty(stderr),
        };
        rc = p36_engine_generate_argmax(engine, &prompt, cfg->gen.n_predict,
                                        cfg->gen.ctx_size,
                                        print_generated_token,
                                        generation_done,
                                        &printer,
                                        cli_prefill_progress_cb,
                                        &progress);
    }

    p36_tokens_free(&prompt);
    return rc;
}

static char *trim_inplace(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) end--;
    *end = '\0';
    return s;
}

static void print_repl_help(void) {
    puts("Commands:");
    puts("  /help          Show this help.");
    puts("  /think         Use normal (high) thinking mode.");
    puts("  /think-low     Use low reasoning effort.");
    puts("  /think-medium  Use medium reasoning effort.");
    puts("  /think-high    Use high reasoning effort.");
    puts("  /think-xhigh   Use extra-high reasoning effort.");
    puts("  /think-max     Use Think Max only when context is at least 98304 tokens.");
    puts("  /nothink       Disable thinking mode.");
    puts("  /clear         Clear the current chat history.");
    puts("  /ctx N         Set context size for following prompts.");
    puts("  /steer F       Set FFN steering for subsequent tokens; no value shows it.");
    puts("  /read FILE     Read a prompt from FILE and run it.");
    puts("  /quit, /exit   Leave the prompt.");
    puts("  Ctrl+C         Stop generation and return to the prompt.");
}

static void history_file_path(char *buf, size_t len) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = ".";
    snprintf(buf, len, "%s/.p36_history", home);
}

typedef struct {
    p36_session *session;
    p36_tokens transcript;
    int ctx_size;
    int max_prefix_tokens;
    int system_pos;
    int system_tokens;
    p36_think_mode system_mode;
    bool system_initialized;
    p36_think_mode enabled_think_mode;
    bool thinking_enabled;
    p36_vision_span *images;
    size_t image_count;
    size_t image_cap;
} repl_chat;

static void repl_chat_trim_images(repl_chat *chat, size_t count) {
    while (chat->image_count > count) {
        chat->image_count--;
        p36_vision_embedding_free(&chat->images[chat->image_count].embedding);
    }
}

static p36_vision_span *repl_chat_add_image(repl_chat *chat) {
    if (chat->image_count == chat->image_cap) {
        size_t cap = chat->image_cap ? chat->image_cap * 2u : 4u;
        void *p = realloc(chat->images, cap * sizeof(chat->images[0]));
        if (!p) return NULL;
        chat->images = p;
        chat->image_cap = cap;
    }
    p36_vision_span *span = &chat->images[chat->image_count++];
    memset(span, 0, sizeof(*span));
    return span;
}

static p36_think_mode repl_chat_think_mode(const repl_chat *chat) {
    if (!chat->thinking_enabled) return P36_THINK_NONE;
    return p36_think_mode_for_context(chat->enabled_think_mode, chat->ctx_size);
}

static void tokens_insert(p36_tokens *dst, int pos, const p36_tokens *src) {
    if (!src || src->len <= 0) return;
    if (pos < 0) pos = 0;
    if (pos > dst->len) pos = dst->len;
    while (dst->len + src->len > dst->cap) {
        dst->cap = dst->cap ? dst->cap * 2 : 64;
        int *next = realloc(dst->v, (size_t)dst->cap * sizeof(dst->v[0]));
        if (!next) {
            perror("p36: realloc");
            exit(1);
        }
        dst->v = next;
    }
    memmove(dst->v + pos + src->len, dst->v + pos,
            (size_t)(dst->len - pos) * sizeof(dst->v[0]));
    memcpy(dst->v + pos, src->v, (size_t)src->len * sizeof(src->v[0]));
    dst->len += src->len;
}

static void tokens_remove(p36_tokens *dst, int pos, int n) {
    if (n <= 0 || pos < 0 || pos >= dst->len) return;
    if (pos + n > dst->len) n = dst->len - pos;
    memmove(dst->v + pos, dst->v + pos + n,
            (size_t)(dst->len - pos - n) * sizeof(dst->v[0]));
    dst->len -= n;
}

/* Insert/remove the Think Max prefix inside the existing transcript.  The
 * prefix lives after BOS, before any system/developer text, which mirrors the
 * API rendering path.  Changing it invalidates the session because every later
 * token position would otherwise refer to the wrong prefix. */
static void repl_chat_apply_max_prefix(p36_engine *engine, repl_chat *chat, bool enable) {
    if (p36_engine_chat_template(engine) != NULL) enable = false;
    if (enable && chat->max_prefix_tokens == 0) {
        p36_tokens prefix = {0};
        p36_chat_append_max_effort_prefix(engine, &prefix);
        tokens_insert(&chat->transcript, 1, &prefix);
        chat->max_prefix_tokens = prefix.len;
        chat->system_pos += prefix.len;
        for (size_t i = 0; i < chat->image_count; i++)
            chat->images[i].token_start += (uint32_t)prefix.len;
        p36_tokens_free(&prefix);
        if (chat->session) p36_session_invalidate(chat->session);
    } else if (!enable && chat->max_prefix_tokens > 0) {
        tokens_remove(&chat->transcript, 1, chat->max_prefix_tokens);
        chat->system_pos -= chat->max_prefix_tokens;
        for (size_t i = 0; i < chat->image_count; i++)
            chat->images[i].token_start -= (uint32_t)chat->max_prefix_tokens;
        chat->max_prefix_tokens = 0;
        if (chat->session) p36_session_invalidate(chat->session);
    }
}

static void repl_chat_sync_system(p36_engine *engine, repl_chat *chat, const char *system) {
    p36_think_mode mode = p36_engine_chat_template(engine) != NULL ?
        repl_chat_think_mode(chat) : P36_THINK_NONE;
    if (chat->system_initialized && chat->system_mode == mode) return;
    p36_tokens sys_toks = {0};
    append_cli_system_message(engine, &sys_toks, system, mode);
    int delta = sys_toks.len - chat->system_tokens;
    if (chat->system_tokens > 0) {
        tokens_remove(&chat->transcript, chat->system_pos, chat->system_tokens);
    }
    if (sys_toks.len > 0) {
        tokens_insert(&chat->transcript, chat->system_pos, &sys_toks);
    }
    if (delta != 0) {
        for (size_t i = 0; i < chat->image_count; i++) {
            chat->images[i].token_start = (uint32_t)((int)chat->images[i].token_start + delta);
        }
    }
    chat->system_tokens = sys_toks.len;
    chat->system_mode = mode;
    chat->system_initialized = true;
    p36_tokens_free(&sys_toks);
    if (chat->session) p36_session_invalidate(chat->session);
}

static int repl_chat_create_session(p36_engine *engine, repl_chat *chat, int ctx_size) {
    p36_session *session = NULL;
    if (p36_session_create(&session, engine, ctx_size) != 0) {
        fprintf(stderr, "p36: interactive chat KV cache requires a session backend\n");
        return 1;
    }
    if (chat->session) p36_session_free(chat->session);
    chat->session = session;
    chat->ctx_size = ctx_size;
    return 0;
}

static int repl_chat_prefill_prefix(repl_chat *chat) {
    char err[160] = {0};
    cli_prefill_progress progress = {
        .input_tokens = chat->transcript.len,
        .use_color = p36_log_is_tty(stderr),
    };
    p36_session_set_progress(chat->session, cli_prefill_progress_cb, &progress);
    int rc = p36_session_sync(chat->session, &chat->transcript, err, sizeof(err));
    p36_session_set_progress(chat->session, NULL, NULL);
    if (rc) fprintf(stderr, "p36: prefix prefill failed: %s\n", err);
    return rc;
}

static int repl_chat_init(p36_engine *engine, repl_chat *chat, const cli_config *cfg) {
    memset(chat, 0, sizeof(*chat));
    chat->ctx_size = cfg->gen.ctx_size;
    chat->enabled_think_mode = cfg->gen.think_mode == P36_THINK_NONE ?
        P36_THINK_HIGH : cfg->gen.think_mode;
    chat->thinking_enabled = p36_think_mode_enabled(cfg->gen.think_mode);
    p36_chat_apply_thinking_control(cfg->gen.system, &chat->thinking_enabled);
    p36_chat_begin(engine, &chat->transcript);
    chat->system_pos = chat->transcript.len;
    repl_chat_apply_max_prefix(engine, chat,
                               repl_chat_think_mode(chat) == P36_THINK_MAX);
    repl_chat_sync_system(engine, chat, cfg->gen.system);
    p36_prompt_prefix_append(engine, &chat->transcript, &cfg->gen.prefix);
    if (repl_chat_create_session(engine, chat, cfg->gen.ctx_size) != 0) {
        p36_tokens_free(&chat->transcript);
        return 1;
    }
    if (cfg->gen.prefix.count && repl_chat_prefill_prefix(chat) != 0) {
        p36_session_free(chat->session);
        p36_tokens_free(&chat->transcript);
        return 1;
    }
    return 0;
}

static void repl_chat_reset(p36_engine *engine, repl_chat *chat, const cli_config *cfg) {
    if (!chat) return;
    p36_session_invalidate(chat->session);
    p36_tokens_free(&chat->transcript);
    repl_chat_trim_images(chat, 0);
    chat->max_prefix_tokens = 0;
    chat->system_pos = 0;
    chat->system_tokens = 0;
    chat->system_initialized = false;
    chat->enabled_think_mode = cfg->gen.think_mode == P36_THINK_NONE ?
        P36_THINK_HIGH : cfg->gen.think_mode;
    chat->thinking_enabled = p36_think_mode_enabled(cfg->gen.think_mode);
    p36_chat_apply_thinking_control(cfg->gen.system, &chat->thinking_enabled);
    p36_chat_begin(engine, &chat->transcript);
    chat->system_pos = chat->transcript.len;
    repl_chat_apply_max_prefix(engine, chat,
                               repl_chat_think_mode(chat) == P36_THINK_MAX);
    repl_chat_sync_system(engine, chat, cfg->gen.system);
    p36_prompt_prefix_append(engine, &chat->transcript, &cfg->gen.prefix);
    if (cfg->gen.prefix.count) (void)repl_chat_prefill_prefix(chat);
}

static void repl_chat_free(repl_chat *chat) {
    if (!chat) return;
    p36_session_free(chat->session);
    p36_tokens_free(&chat->transcript);
    repl_chat_trim_images(chat, 0);
    free(chat->images);
    memset(chat, 0, sizeof(*chat));
}

static int repl_chat_set_ctx(p36_engine *engine, repl_chat *chat, int ctx_size) {
    p36_session_free(chat->session);
    chat->session = NULL;
    chat->ctx_size = 0;
    return repl_chat_create_session(engine, chat, ctx_size);
}

/* Undo a tentative turn: transcript length, image spans, the thinking toggle
 * the user text may have flipped, and the Think Max prefix / system block that
 * depended on it.  Shared by every path that abandons the turn before any
 * assistant token was kept. */
static void run_chat_turn_rollback(p36_engine *engine, cli_config *cfg,
                                   repl_chat *chat, int rollback_len,
                                   size_t rollback_images, bool old_thinking) {
    chat->transcript.len = rollback_len;
    repl_chat_trim_images(chat, rollback_images);
    chat->thinking_enabled = old_thinking;
    repl_chat_apply_max_prefix(engine, chat,
                               repl_chat_think_mode(chat) == P36_THINK_MAX);
    repl_chat_sync_system(engine, chat, cfg->gen.system);
}

/* Run one interactive turn.  The transcript is tentatively extended with user
 * and assistant markers, then p36_session_sync() decides whether this is a KV
 * continuation.  If prompt processing fails, the transcript rolls back before
 * returning to the prompt. */
static int run_chat_turn(p36_engine *engine, cli_config *cfg, repl_chat *chat,
                         const char *user_text, p36_vision_embedding *image) {
    if (!chat->session) {
        fprintf(stderr, "p36: no active interactive KV cache\n");
        return 1;
    }

    bool old_thinking = chat->thinking_enabled;
    p36_chat_apply_thinking_control(user_text, &chat->thinking_enabled);
    p36_think_mode think_mode = repl_chat_think_mode(chat);
    repl_chat_apply_max_prefix(engine, chat, think_mode == P36_THINK_MAX);
    repl_chat_sync_system(engine, chat, cfg->gen.system);
    const int rollback_len = chat->transcript.len;
    const size_t rollback_images = chat->image_count;
    char err[160] = {0};
    if (image) {
        p36_vision_span *span = repl_chat_add_image(chat);
        if (!span || !p36_chat_append_vision_message(
                engine, &chat->transcript, "user", user_text,
                span, image, err, sizeof(err))) {
            repl_chat_trim_images(chat, rollback_images);
            chat->transcript.len = rollback_len;
            fprintf(stderr, "p36: failed to add image: %s\n",
                    err[0] ? err : "out of memory");
            return 1;
        }
    } else {
        p36_chat_append_message(engine, &chat->transcript, "user", user_text);
    }
    p36_chat_append_assistant_prefix(engine, &chat->transcript, think_mode);

    const int old_pos = p36_session_pos(chat->session);
    const int common = p36_session_common_prefix(chat->session, &chat->transcript);
    const int cached = common == old_pos && chat->transcript.len >= old_pos ? common : 0;
    const int suffix = chat->transcript.len - cached;

    cli_prefill_progress progress = {
        .base_tokens = cached,
        .input_tokens = suffix,
        .use_color = p36_log_is_tty(stderr),
    };
    const double t_prefill0 = cli_now_sec();
    p36_session_set_progress(chat->session, cli_prefill_progress_cb, &progress);
    int sync_rc = chat->image_count ? p36_session_sync_vision(
        chat->session, &chat->transcript, chat->images, chat->image_count,
        err, sizeof(err)) : p36_session_sync(
        chat->session, &chat->transcript, err, sizeof(err));
    if (sync_rc != 0) {
        p36_session_set_progress(chat->session, NULL, NULL);
        run_chat_turn_rollback(engine, cfg, chat, rollback_len,
                               rollback_images, old_thinking);
        fprintf(stderr, "p36: prompt processing failed: %s\n", err);
        return 1;
    }
    p36_session_set_progress(chat->session, NULL, NULL);
    const double t_prefill1 = cli_now_sec();

    token_printer printer = {
        .engine = engine,
        .fp = stdout,
        .format_thinking = p36_think_mode_enabled(think_mode),
        .in_think = p36_think_mode_enabled(think_mode),
        .use_color = isatty(fileno(stdout)) != 0,
        .last_output_newline = true,
    };

    int max_tokens = cfg->gen.n_predict;
    int room = p36_session_ctx(chat->session) - p36_session_pos(chat->session);
    if (room <= 1) max_tokens = 0;
    else if (max_tokens > room - 1) max_tokens = room - 1;

    uint64_t rng = cfg->gen.seed ? cfg->gen.seed :
        ((uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock());
    int generated = 0;
    const double t_decode0 = cli_now_sec();
    while (generated < max_tokens && !cli_interrupt_requested()) {
        int token = p36_session_sample(chat->session,
                                       cfg->gen.temperature,
                                       cfg->gen.top_k,
                                       cfg->gen.top_p,
                                       cfg->gen.min_p,
                                       &rng);
        token = p36_session_eos_to_think_close(chat->session, token);
        if (token == p36_token_eos(engine)) break;

        int toks[17];
        int ntok = 0;
        if ((cfg->gen.temperature <= 0.0f || p36_engine_has_mtp(engine)) &&
            p36_engine_spec_enabled(engine) &&
            getenv("P36_MTP_SPEC_DISABLE") == NULL) {
            const p36_spec_params sp = {
                cfg->gen.temperature, cfg->gen.top_k, cfg->gen.top_p, cfg->gen.min_p,
                NULL, 0, 0.0f, 0.0f, 1.0f, NULL, &rng,
            };
            ntok = p36_session_eval_speculative(chat->session,
                                                token,
                                                max_tokens - generated,
                                                p36_token_eos(engine),
                                                &sp,
                                                toks,
                                                (int)(sizeof(toks) / sizeof(toks[0])),
                                                err,
                                                sizeof(err));
            if (ntok < 0) {
                fprintf(stderr, "p36: decode failed: %s\n", err);
                return 1;
            }
        } else {
            if (p36_session_eval(chat->session, token, err, sizeof(err)) != 0) {
                fprintf(stderr, "p36: decode failed: %s\n", err);
                return 1;
            }
            toks[0] = token;
            ntok = 1;
        }

        bool stop = false;
        for (int j = 0; j < ntok; j++) {
            if (toks[j] == p36_token_eos(engine)) {
                stop = true;
                break;
            }
            size_t piece_len = 0;
            char *piece = p36_token_text(engine, toks[j], &piece_len);
            p36_tokens_push(&chat->transcript, toks[j]);
            token_printer_write_text(&printer, piece, piece_len);
            fflush(stdout);
            free(piece);
            generated++;
            if (generated >= max_tokens) break;
        }
        if (stop) break;
    }
    const double t_decode1 = cli_now_sec();
    generation_done(&printer);

    const bool interrupted = cli_interrupt_requested();
    if (interrupted && generated == 0) {
        run_chat_turn_rollback(engine, cfg, chat, rollback_len,
                               rollback_images, old_thinking);
        p36_session_invalidate(chat->session);
    } else {
        repl_chat_append_assistant_suffix(engine, &chat->transcript);
    }

    const double prefill_s = t_prefill1 - t_prefill0;
    const double decode_s = t_decode1 - t_decode0;
    if (interrupted) cli_interrupt_clear();
    p36_log(stderr,
            P36_LOG_TIMING,
            "p36: prefill: %.2f t/s, generation: %.2f t/s\n",
            prefill_s > 0.0 ? (double)suffix / prefill_s : 0.0,
            decode_s > 0.0 ? (double)generated / decode_s : 0.0);
    return 0;
}

static bool cli_file_has_image_magic(const char *path) {
    unsigned char magic[8] = {0};
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    size_t n = fread(magic, 1, sizeof(magic), fp);
    fclose(fp);
    return (n >= 8 && !memcmp(magic, "\x89PNG\r\n\x1a\n", 8)) ||
           (n >= 2 && magic[0] == 0xff && magic[1] == 0xd8);
}

static int run_repl(p36_engine *engine, cli_config *cfg) {
    repl_chat chat;
    if (repl_chat_init(engine, &chat, cfg) != 0) return 1;

    struct sigaction old_int;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = cli_sigint_handler;
    bool sigint_installed = sigaction(SIGINT, &sa, &old_int) == 0;
    cli_interrupt_clear();

    char hist[PATH_MAX];
    history_file_path(hist, sizeof(hist));
    linenoiseSetMultiLine(1);
    linenoiseHistorySetMaxLen(512);
    linenoiseHistoryLoad(hist);
    print_repl_help();

    int rc = 0;
    for (;;) {
        errno = 0;
        char *line = linenoise("p36> ");
        if (!line) {
            if (errno == EAGAIN || cli_interrupt_requested()) {
                cli_interrupt_clear();
                continue;
            }
            break;
        }
        char *cmd = trim_inplace(line);
        if (!cmd[0]) {
            linenoiseFree(line);
            continue;
        }
        linenoiseHistoryAdd(cmd);
        linenoiseHistorySave(hist);

        if (!strcmp(cmd, "/help")) {
            print_repl_help();
        } else if (!strcmp(cmd, "/think") || !strcmp(cmd, "/think-high")) {
            cfg->gen.think_mode = P36_THINK_HIGH;
            chat.enabled_think_mode = P36_THINK_HIGH;
            chat.thinking_enabled = true;
            repl_chat_apply_max_prefix(engine, &chat, false);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            puts("Thinking mode: high.");
        } else if (!strcmp(cmd, "/think-low")) {
            cfg->gen.think_mode = P36_THINK_LOW;
            chat.enabled_think_mode = P36_THINK_LOW;
            chat.thinking_enabled = true;
            repl_chat_apply_max_prefix(engine, &chat, false);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            puts("Thinking mode: low.");
        } else if (!strcmp(cmd, "/think-medium")) {
            cfg->gen.think_mode = P36_THINK_MEDIUM;
            chat.enabled_think_mode = P36_THINK_MEDIUM;
            chat.thinking_enabled = true;
            repl_chat_apply_max_prefix(engine, &chat, false);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            puts("Thinking mode: medium.");
        } else if (!strcmp(cmd, "/think-xhigh")) {
            cfg->gen.think_mode = P36_THINK_XHIGH;
            chat.enabled_think_mode = P36_THINK_XHIGH;
            chat.thinking_enabled = true;
            repl_chat_apply_max_prefix(engine, &chat, false);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            puts("Thinking mode: xhigh.");
        } else if (!strcmp(cmd, "/think-max")) {
            cfg->gen.think_mode = P36_THINK_MAX;
            chat.enabled_think_mode = P36_THINK_MAX;
            chat.thinking_enabled = true;
            bool active = repl_chat_think_mode(&chat) == P36_THINK_MAX;
            repl_chat_apply_max_prefix(engine, &chat, active);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            cli_warn_think_max_downgraded(&cfg->gen, "/think-max");
            printf("Thinking mode: %s.\n", active ? "max" : "high (ctx below 98304)");
        } else if (!strcmp(cmd, "/nothink")) {
            cfg->gen.think_mode = P36_THINK_NONE;
            chat.enabled_think_mode = P36_THINK_HIGH;
            chat.thinking_enabled = false;
            repl_chat_apply_max_prefix(engine, &chat, false);
            repl_chat_sync_system(engine, &chat, cfg->gen.system);
            puts("Thinking mode: none.");
        } else if (!strcmp(cmd, "/clear")) {
            repl_chat_reset(engine, &chat, cfg);
            puts("Chat cleared.");
        } else if (!strncmp(cmd, "/steer", 6) &&
                   (cmd[6] == '\0' || isspace((unsigned char)cmd[6]))) {
            char *arg = trim_inplace(cmd + 6);
            if (!arg[0]) {
                printf("Steering FFN: %g.\n",
                       (double)p36_session_directional_steering_ffn(chat.session));
            } else {
                char *end = NULL;
                errno = 0;
                float scale = strtof(arg, &end);
                if (*end || errno == ERANGE || !isfinite(scale) ||
                    scale < -100.0f || scale > 100.0f) {
                    fprintf(stderr, "p36: /steer must be between -100 and 100\n");
                } else if (p36_session_set_directional_steering_ffn(
                               chat.session, scale) == 0) {
                    cfg->engine.directional_steering_ffn = scale;
                    printf("Steering FFN: %g.\n", (double)scale);
                }
            }
        } else if (!strncmp(cmd, "/ctx", 4) && (cmd[4] == '\0' || isspace((unsigned char)cmd[4]))) {
            char *arg = trim_inplace(cmd + 4);
            if (!arg[0]) {
                fprintf(stderr, "p36: /ctx needs a positive integer\n");
            } else {
                int ctx_size = parse_int(arg, "/ctx");
                if (ctx_size > P36_CONTEXT_MAX) {
                    fprintf(stderr, "p36: /ctx must not exceed %d\n", P36_CONTEXT_MAX);
                } else {
                    cfg->gen.ctx_size = ctx_size;
                    log_context_memory(cfg->engine.backend, cfg->gen.ctx_size,
                                       cfg->engine.prefill_chunk,
                                       cfg->engine.cache_type_k,
                                       cfg->engine.cache_type_v);
                    rc = repl_chat_set_ctx(engine, &chat, cfg->gen.ctx_size);
                    if (rc != 0) {
                        linenoiseFree(line);
                        break;
                    }
                    bool active = repl_chat_think_mode(&chat) == P36_THINK_MAX;
                    repl_chat_apply_max_prefix(engine, &chat, active);
                    repl_chat_sync_system(engine, &chat, cfg->gen.system);
                    cli_warn_think_max_downgraded(&cfg->gen, "/ctx");
                }
            }
        } else if (!strcmp(cmd, "/quit") || !strcmp(cmd, "/exit")) {
            linenoiseFree(line);
            break;
        } else if (!strncmp(cmd, "/read", 5) && (cmd[5] == '\0' || isspace((unsigned char)cmd[5]))) {
            char *args = trim_inplace(cmd + 5);
            char *path = args;
            char *user_prompt = "";
            if (args[0] == '"' || args[0] == '\'') {
                char quote = args[0];
                path = args + 1;
                char *end = strchr(path, quote);
                if (end) {
                    *end = '\0';
                    user_prompt = trim_inplace(end + 1);
                }
            } else {
                char *sep = strchr(args, ' ');
                if (sep) {
                    *sep = '\0';
                    user_prompt = trim_inplace(sep + 1);
                }
            }
            if (!path[0]) {
                fprintf(stderr, "p36: /read needs a file path\n");
            } else if (cli_file_has_image_magic(path)) {
                p36_vision_embedding image = {0};
                char image_err[256] = {0};
                if (!p36_engine_vision_encode_file(engine, path, &image,
                                                   image_err, sizeof(image_err))) {
                    fprintf(stderr, "p36: /read image failed: %s\n", image_err);
                } else {
                    fprintf(stderr, "p36: image %ux%u, %u image tokens\n",
                            image.width, image.height, image.token_count);
                    rc = run_chat_turn(engine, cfg, &chat, user_prompt, &image);
                    p36_vision_embedding_free(&image);
                }
            } else {
                char *prompt = read_prompt_file(path, false);
                if (prompt) {
                    rc = run_chat_turn(engine, cfg, &chat, prompt, NULL);
                    free(prompt);
                }
            }
        } else if (cmd[0] == '/') {
            fprintf(stderr, "p36: unknown command: %s\n", cmd);
            fprintf(stderr, "p36: type /help for commands\n");
        } else {
            rc = run_chat_turn(engine, cfg, &chat, cmd, NULL);
        }
        linenoiseFree(line);
    }
    if (sigint_installed) sigaction(SIGINT, &old_int, NULL);
    repl_chat_free(&chat);
    return rc;
}

static const char *need_arg(int *i, int argc, char **argv, const char *opt) {
    if (*i + 1 >= argc || p36_cli_token_is_option(argv[*i + 1])) {
        fprintf(stderr, "p36: missing value for %s\n", opt);
        exit(2);
    }
    return argv[++(*i)];
}

static char *read_prompt_file(const char *path, bool fatal) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "p36: failed to open prompt file: %s\n", path);
        if (fatal) exit(2);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "p36: failed to seek prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    long len = ftell(fp);
    if (len < 0) {
        fprintf(stderr, "p36: failed to size prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    rewind(fp);

    char *buf = malloc((size_t)len + 1);
    if (!buf) {
        fprintf(stderr, "p36: out of memory reading prompt file: %s\n", path);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    size_t nread = fread(buf, 1, (size_t)len, fp);
    if (nread != (size_t)len) {
        fprintf(stderr, "p36: failed to read prompt file: %s\n", path);
        free(buf);
        fclose(fp);
        if (fatal) exit(2);
        return NULL;
    }
    if (fclose(fp) != 0) {
        fprintf(stderr, "p36: failed to close prompt file: %s\n", path);
        free(buf);
        if (fatal) exit(2);
        return NULL;
    }
    buf[len] = '\0';
    return buf;
}

static cli_config parse_options(int argc, char **argv) {
    cli_config c = {
        .engine = {
            .model_path = P36_DEFAULT_MODEL_PATH,
            .backend = default_backend(),
            .mtp_draft_tokens = 1,
            .mtp_margin = 3.0f,
            .lookup_order = 3,
            .lookup_k = 0,
        },
        .gen = {
            .prompt = NULL,
            .system = "You are a helpful assistant",
            .n_predict = 50000,
            .ctx_size = 32768,
            .temperature = P36_DEFAULT_TEMPERATURE,
            .top_k = 0,
            .top_p = P36_DEFAULT_TOP_P,
            .min_p = P36_DEFAULT_MIN_P,
            .dump_logprobs_top_k = 20,
            .think_mode = P36_THINK_HIGH,
        },
    };

    bool directional_steering_scale_set = false;
    bool cache_type_k_set = false;
    bool cache_type_v_set = false;
    bool show_help = false;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            show_help = true;
        } else if (!strcmp(arg, "-p") || !strcmp(arg, "--prompt")) {
            if (c.gen.prompt) {
                fprintf(stderr, "p36: specify only one prompt source\n");
                exit(2);
            }
            c.gen.prompt = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--prompt-file")) {
            if (c.gen.prompt) {
                fprintf(stderr, "p36: specify only one prompt source\n");
                exit(2);
            }
            c.prompt_owned = read_prompt_file(need_arg(&i, argc, argv, arg), true);
            c.gen.prompt = c.prompt_owned;
        } else if (!strcmp(arg, "--prefix-file")) {
            if (c.gen.prefix.count) {
                fprintf(stderr, "specify --prefix-file only once\n");
                exit(2);
            }
            char err[256] = {0};
            if (p36_prompt_prefix_load(&c.gen.prefix,
                    need_arg(&i, argc, argv, arg), err, sizeof(err)) != 0) {
                fprintf(stderr, "%s\n", err);
                exit(2);
            }
        } else if (!strcmp(arg, "-sys") || !strcmp(arg, "--system")) {
            c.gen.system = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--chat-template")) {
            c.engine.chat_template = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp")) {
            c.engine.mtp_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--vision")) {
            c.engine.vision_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--mtp-draft")) {
            c.engine.mtp_draft_tokens = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--mtp-margin")) {
            c.engine.mtp_margin = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1000.0f);
        } else if (!strcmp(arg, "--lookup-order")) {
            c.engine.lookup_order = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--lookup-k")) {
            c.engine.lookup_k = parse_nonnegative_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens")) {
            c.gen.n_predict = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx")) {
            c.gen.ctx_size = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_k)) {
                fprintf(stderr, "p36: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_v)) {
                fprintf(stderr, "p36: invalid cache type for %s\n", arg);
                exit(2);
            }
            cache_type_v_set = true;
        } else if (!strcmp(arg, "--temp")) {
            c.gen.temperature = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 100.0f);
            c.gen.temperature_set = true;
        } else if (!strcmp(arg, "--top-k")) {
            c.gen.top_k = parse_nonnegative_int(need_arg(&i, argc, argv, arg), arg);
            c.gen.top_k_set = true;
        } else if (!strcmp(arg, "--top-p")) {
            c.gen.top_p = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.gen.top_p_set = true;
        } else if (!strcmp(arg, "--min-p")) {
            c.gen.min_p = parse_float_range(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.gen.min_p_set = true;
        } else if (!strcmp(arg, "--seed")) {
            c.gen.seed = parse_u64(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--quality")) {
            c.engine.quality = true;
        } else if (!strcmp(arg, "--ssd-streaming")) {
            c.engine.ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-cold")) {
            c.engine.ssd_streaming_cold = true;
        } else if (!strcmp(arg, "--ssd-streaming-cache-experts")) {
            uint32_t experts = 0;
            uint64_t bytes = 0;
            if (!p36_parse_streaming_cache_experts_arg(
                    need_arg(&i, argc, argv, arg), &experts, &bytes)) {
                fprintf(stderr,
                        "p36: --ssd-streaming-cache-experts must be a positive count or <number>GB\n");
                exit(2);
            }
            c.engine.ssd_streaming_cache_experts = experts;
            c.engine.ssd_streaming_cache_bytes = bytes;
        } else if (!strcmp(arg, "--ssd-streaming-full-layers")) {
            c.engine.ssd_streaming = true;
            c.engine.ssd_streaming_full_layers =
                (uint32_t)parse_nonnegative_int(need_arg(&i, argc, argv, arg), arg);
            c.engine.ssd_streaming_full_layers_set = true;
        } else if (!strcmp(arg, "--ssd-streaming-preload-experts")) {
            int v = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "p36: --ssd-streaming-preload-experts must be positive\n");
                exit(2);
            }
            c.engine.ssd_streaming_preload_experts = (uint32_t)v;
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!p36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.engine.simulate_used_memory_bytes)) {
                fprintf(stderr,
                        "p36: --simulate-used-memory must be a positive GiB value, e.g. 64GB\n");
                exit(2);
            }
        } else if (!strcmp(arg, "--f32-fast-wide")) {
            p36_set_gpu_fast_path_env("P36_VK_F32_FAST_WIDE", "1");
        } else if (!strcmp(arg, "--attn-span")) {
            p36_set_gpu_fast_path_env("P36_VK_ATTN_SPAN", need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--prefill-chunk")) {
            int v = parse_int(need_arg(&i, argc, argv, arg), arg);
            if (v <= 0) {
                fprintf(stderr, "p36: --prefill-chunk must be positive\n");
                exit(2);
            }
            c.engine.prefill_chunk = (uint32_t)v;
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_range(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = P36_BACKEND_CPU;
        } else if (!strcmp(arg, "--vulkan")) {
            c.engine.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--dump-tokens")) {
            c.gen.dump_tokens = true;
        } else if (!strcmp(arg, "--dump-logprobs")) {
            c.gen.dump_logprobs_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--logprobs-top-k")) {
            c.gen.dump_logprobs_top_k = parse_int(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--think") || !strcmp(arg, "--think-high")) {
            c.gen.think_mode = P36_THINK_HIGH;
        } else if (!strcmp(arg, "--think-low")) {
            c.gen.think_mode = P36_THINK_LOW;
        } else if (!strcmp(arg, "--think-medium")) {
            c.gen.think_mode = P36_THINK_MEDIUM;
        } else if (!strcmp(arg, "--think-xhigh")) {
            c.gen.think_mode = P36_THINK_XHIGH;
        } else if (!strcmp(arg, "--think-max")) {
            c.gen.think_mode = P36_THINK_MAX;
        } else if (!strcmp(arg, "--nothink")) {
            c.gen.think_mode = P36_THINK_NONE;
        } else if (!strcmp(arg, "--head-test")) {
            c.gen.head_test = true;
        } else if (!strcmp(arg, "--first-token-test")) {
            c.gen.first_token_test = true;
        } else if (!strcmp(arg, "--vulkan-graph-test")
        ) {
            c.gen.vulkan_graph_test = true;
            c.engine.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--vulkan-graph-full-test")
        ) {
            c.gen.vulkan_graph_full_test = true;
            c.engine.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--vulkan-graph-prompt-test")
        ) {
            c.gen.vulkan_graph_prompt_test = true;
            c.engine.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--cuda")) {
            fprintf(stderr, "p36: %s is not supported; use --vulkan or --cpu\n", arg);
            exit(2);
        } else if (!strcmp(arg, "--inspect")) {
            c.inspect = true;
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
        } else if (!strcmp(arg, "--server")) {
            fprintf(stderr, "p36: use p36-server for the HTTP server\n");
            exit(2);
        } else {
            fprintf(stderr, "p36: unknown option: %s\n", arg);
            usage(stderr);
            exit(2);
        }
    }

    if (show_help) {
        usage(stdout);
        exit(0);
    }
    if (c.engine.directional_steering_file && !directional_steering_scale_set) {
        c.engine.directional_steering_ffn = 1.0f;
    }
    if (c.gen.ctx_size > P36_CONTEXT_MAX) {
        fprintf(stderr, "p36: --ctx must not exceed %d\n", P36_CONTEXT_MAX);
        exit(2);
    }
    if (!cache_type_k_set)
        c.engine.cache_type_k = p36_default_kv_cache_type_k(c.engine.backend, c.engine.ssd_streaming);
    if (!cache_type_v_set)
        c.engine.cache_type_v = p36_default_kv_cache_type_v(c.engine.backend, c.engine.ssd_streaming);

    if (c.gen.prefix.count && is_rendered_chat_prompt(c.gen.prompt)) {
        fprintf(stderr, "p36: --prefix-file cannot accompany an already-rendered prompt\n");
        exit(2);
    }
    return c;
}

static void cli_apply_model_sampling_defaults(
        p36_engine             *engine,
        cli_generation_options *gen) {
    if (!engine || !gen) return;
    float temperature, top_p, min_p;
    int top_k;
    p36_engine_sampling_defaults(engine, &temperature, &top_k, &top_p, &min_p);
    if (!gen->temperature_set) gen->temperature = temperature;
    if (!gen->top_k_set) gen->top_k = top_k;
    if (!gen->top_p_set) gen->top_p = top_p;
    if (!gen->min_p_set) gen->min_p = min_p;
}

int main(int argc, char **argv) {
    p36_cli_expand_long_equals(&argc, &argv, "p36");
    cli_config cfg = parse_options(argc, argv);
    if (cfg.gen.dump_tokens) {
        if (cfg.gen.prefix.count) {
            fprintf(stderr, "p36: --dump-tokens cannot be combined with --prefix-file\n");
            p36_prompt_prefix_free(&cfg.gen.prefix);
            free(cfg.prompt_owned);
            return 2;
        }
        if (cfg.gen.prompt == NULL) {
            fprintf(stderr, "p36: --dump-tokens requires -p or --prompt-file\n");
            free(cfg.prompt_owned);
            return 2;
        }
        int rc = p36_dump_text_tokenization(cfg.engine.model_path,
                                            cfg.gen.prompt,
                                            stdout);
        free(cfg.prompt_owned);
        return rc;
    }
    p36_engine *engine = NULL;
    cfg.engine.context_size = cfg.gen.ctx_size;
    if (p36_engine_open(&engine, &cfg.engine) != 0) {
        free(cfg.prompt_owned);
        return 1;
    }
    cli_apply_model_sampling_defaults(engine, &cfg.gen);
    if (!cfg.inspect) {
        log_context_memory(cfg.engine.backend, cfg.gen.ctx_size,
                           cfg.engine.prefill_chunk,
                           cfg.engine.cache_type_k,
                           cfg.engine.cache_type_v);
        cli_warn_think_max_downgraded(&cfg.gen, "--think-max");
    }
    int rc = 0;
    if (cfg.inspect) {
        p36_engine_summary(engine);
    } else if (cfg.gen.prompt == NULL) {
        rc = run_repl(engine, &cfg);
    } else {
        rc = run_generation(engine, &cfg);
    }
    p36_engine_close(engine);
    p36_prompt_prefix_free(&cfg.gen.prefix);
    free(cfg.prompt_owned);
    return rc;
}
