// BCQ P0.4: QSA block-selection churn, measured on llama-inkling2's qwen4exp graph.
// Records every "indexer_top_k-<il>" tensor ([n_top_pool, n_tokens] I32 block ids) through cb_eval:
//   prefill: per ubatch and QSA layer, the union of blocks picked by all tokens of the ubatch;
//   decode : per step and QSA layer, blocks picked now that the previous step did not pick.
// Only positions where QSA is sparse (n_pool > n_top_pool) are counted.
// usage: qsa_churn -m MODEL -f PROMPT -c CTX -ub 512 -b 512 [llama flags]; env QSA_DECODE (default 64)
// build: tests/bcq_bench/qsa_churn.sh
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

struct state {
    bool decode = false;
    int  pos_end = 0;                                // tokens in the cache after this batch
    std::map<int, std::set<int>> prev;               // decode: last step's picks per layer
    std::vector<double> chunk_union, chunk_ntop;     // prefill samples (sparse only)
    std::vector<int> churn, ntop_dec;                // decode samples (sparse only)
    std::map<int, std::set<int>> dec_union;          // all decode picks per layer
    std::vector<int32_t> buf;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (strncmp(t->name, "indexer_top_k", 13) != 0) return false;
    if (ask) return true;
    auto * s = (state *) ud;
    const int il = atoi(strrchr(t->name, '-') + 1);
    const int n_top = (int) t->ne[0], n_tok = (int) t->ne[1];
    s->buf.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, s->buf.data(), 0, ggml_nbytes(t));
    const int n_pool = s->pos_end / 4;                // kpool 4: complete blocks
    if (n_pool <= n_top) return true;                 // dense regime: everything is picked
    if (!s->decode) {
        std::set<int> u(s->buf.begin(), s->buf.end());
        s->chunk_union.push_back(u.size());
        s->chunk_ntop.push_back(n_top);
    } else {
        std::set<int> cur(s->buf.begin(), s->buf.begin() + n_top);
        auto & p = s->prev[il];
        if (!p.empty()) {
            int fresh = 0;
            for (int b : cur) fresh += !p.count(b);
            s->churn.push_back(fresh);
            s->ntop_dec.push_back(n_top);
        }
        s->dec_union[il].insert(cur.begin(), cur.end());
        p = cur;
    }
    (void) n_tok;
    return true;
}

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (q * v.size()))];
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    state st;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_dec = getenv("QSA_DECODE") ? atoi(getenv("QSA_DECODE")) : 64;

    std::vector<llama_token> tok = common_tokenize(ctx, params.prompt, true, true);
    const int n_ctx = (int) llama_n_ctx(ctx), n_ub = (int) params.n_ubatch;
    if ((int) tok.size() > n_ctx - n_dec - 8) tok.resize(n_ctx - n_dec - 8);
    fprintf(stderr, "qsa_churn: prompt %zu tokens, ctx %d, ubatch %d, decode %d\n", tok.size(), n_ctx, n_ub, n_dec);

    for (size_t i = 0; i < tok.size(); i += n_ub) {
        const int n = (int) std::min<size_t>(n_ub, tok.size() - i);
        st.pos_end = (int) i + n;
        if (llama_decode(ctx, llama_batch_get_one(tok.data() + i, n))) { fprintf(stderr, "prefill failed at %zu\n", i); return 1; }
    }
    st.decode = true;
    llama_token t = 0;
    for (int k = 0; k < n_dec; k++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        t = (llama_token) (std::max_element(lg, lg + nv) - lg);
        st.pos_end = (int) tok.size() + k + 1;
        if (llama_decode(ctx, llama_batch_get_one(&t, 1))) { fprintf(stderr, "decode failed\n"); return 1; }
    }

    const double ntop = pct(st.chunk_ntop, 0.5);
    printf("prefill: %zu (chunk,layer) samples, budget %.0f blocks; union per %d-token chunk p50 %.0f p90 %.0f max %.0f blocks"
           " (%.2fx / %.2fx / %.2fx the budget)\n", st.chunk_union.size(), ntop, n_ub,
           pct(st.chunk_union, .5), pct(st.chunk_union, .9), pct(st.chunk_union, 1), pct(st.chunk_union, .5) / ntop,
           pct(st.chunk_union, .9) / ntop, pct(st.chunk_union, 1) / ntop);
    std::vector<double> c(st.churn.begin(), st.churn.end());
    double mean = 0; for (double x : c) mean += x; mean /= std::max<size_t>(1, c.size());
    printf("decode: %zu (step,layer) samples, budget %d blocks; new blocks per step mean %.1f p50 %.0f p90 %.0f max %.0f"
           " (mean %.2f%% of the budget)\n", c.size(), st.ntop_dec.empty() ? 0 : st.ntop_dec[0], mean, pct(c, .5), pct(c, .9),
           pct(c, 1), st.ntop_dec.empty() ? 0 : 100 * mean / st.ntop_dec[0]);
    double du = 0; for (auto & kv : st.dec_union) du += kv.second.size(); du /= std::max<size_t>(1, st.dec_union.size());
    printf("decode: union of picks over %d steps, mean per layer %.0f blocks\n", n_dec, du);
    llama_backend_free();
    return 0;
}
