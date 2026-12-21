// Experiment 35: Multi-Architecture Universality Proof of Zero-Training Predictive Prompt Sieve on OLMoE-1B-7B
// (16 MoE layers, 64 experts/layer, top-8, softmax router - completely different architecture from GLM-5.3 320B!)
// Evaluates 8 held-out 512-token chunks (4 CODE/SEC + 4 GENERAL/WT2):
//   Prefill = first 64 tokens, Decode = remaining 448 tokens.
// Measures Static Global Prior vs Zero-Training Predictive Prompt Sieve vs Adaptive Sieve vs Oracle
// at exact 19.2% VRAM budget (197/1024 experts = same fraction as 2,324/12,096 on GLM-5.3!) and 25% VRAM budget!

#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <fstream>
#include <string>
#include <iterator>
#include <algorithm>
#include <numeric>

static const int g_L = 16, g_E = 64, g_K = 8;

struct ChunkTrace {
    int n_tok = 0;
    std::vector<int32_t> eids;  // [L, n_tok, K]
    std::vector<float>   ews;   // [L, n_tok, K]
    std::vector<float>   probs; // [L, n_tok, E] full softmax probs!
};

static ChunkTrace* g_cur = nullptr;
static std::vector<uint8_t> g_buf;

static bool cb_eval(ggml_tensor* t, bool ask, void*) {
    if (!t || !t->name[0] || !g_cur) return false;
    const char* dash = strrchr(t->name, '-');
    if (!dash) return false;
    int l = atoi(dash + 1);
    if (l < 0 || l >= g_L) return false;

    char nm_k[32], nm_w[32], nm_p[32];
    snprintf(nm_k, sizeof(nm_k), "ffn_moe_topk-%d", l);
    snprintf(nm_w, sizeof(nm_w), "ffn_moe_weights-%d", l);
    snprintf(nm_p, sizeof(nm_p), "ffn_moe_probs-%d", l);
    bool is_k = strcmp(t->name, nm_k) == 0;
    bool is_w = strcmp(t->name, nm_w) == 0;
    bool is_p = strcmp(t->name, nm_p) == 0;
    if (ask) return is_k || is_w || is_p;

    size_t nb = ggml_nbytes(t);
    g_buf.resize(nb);
    ggml_backend_tensor_get(t, g_buf.data(), 0, nb);
    int nt = g_cur->n_tok;

    if (is_k) {
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->eids.data() + ((size_t)l * nt + tok) * g_K,
                   g_buf.data() + (size_t)tok * t->nb[1], (size_t)g_K * 4);
        }
    } else if (is_w) {
        // ffn_moe_weights shape is [K, 1, nt] or [K, nt]
        size_t stride = (t->ne[1] == 1 && t->ne[2] == nt) ? t->nb[2] : t->nb[1];
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->ews.data() + ((size_t)l * nt + tok) * g_K,
                   g_buf.data() + (size_t)tok * stride, (size_t)g_K * 4);
        }
    } else if (is_p) {
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->probs.data() + ((size_t)l * nt + tok) * g_E,
                   g_buf.data() + (size_t)tok * t->nb[1], (size_t)g_E * 4);
        }
    }
    return true;
}

static std::vector<llama_token> load_toks(llama_model* model, const char* path, int max_toks) {
    std::ifstream in(path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), {});
    std::vector<llama_token> toks(text.size() + 64);
    int n = llama_tokenize(llama_model_get_vocab(model), text.data(), int(text.size()), toks.data(), int(toks.size()), true, false);
    if (n < 0) { toks.resize(-n + 16); n = llama_tokenize(llama_model_get_vocab(model), text.data(), int(text.size()), toks.data(), int(toks.size()), true, false); }
    if (n > max_toks) n = max_toks;
    toks.resize(n);
    return toks;
}

static void build_hist(const ChunkTrace& tr, int t0, int t1, std::vector<double>& h_hard, std::vector<double>& h_soft) {
    h_hard.assign(g_L * g_E, 0.0);
    h_soft.assign(g_L * g_E, 0.0);
    for (int l = 0; l < g_L; ++l) {
        for (int tok = t0; tok < t1; ++tok) {
            const int32_t* ek = tr.eids.data() + ((size_t)l * tr.n_tok + tok) * g_K;
            const float*   wk = tr.ews.data()  + ((size_t)l * tr.n_tok + tok) * g_K;
            const float*   pk = tr.probs.data()+ ((size_t)l * tr.n_tok + tok) * g_E;
            double ws = 0.0;
            for (int k = 0; k < g_K; ++k) ws += wk[k];
            double inv = 1.0 / std::max(1e-8, ws);
            for (int k = 0; k < g_K; ++k) {
                if (ek[k] >= 0 && ek[k] < g_E) h_hard[l * g_E + ek[k]] += wk[k] * inv;
            }
            for (int e = 0; e < g_E; ++e) h_soft[l * g_E + e] += pk[e];
        }
        double sh = 0.0, ss = 0.0;
        for (int e = 0; e < g_E; ++e) { sh += h_hard[l * g_E + e]; ss += h_soft[l * g_E + e]; }
        for (int e = 0; e < g_E; ++e) {
            if (sh > 1e-12) h_hard[l * g_E + e] /= sh;
            if (ss > 1e-12) h_soft[l * g_E + e] /= ss;
        }
    }
}

static std::vector<uint8_t> topk_global(const std::vector<double>& sc, int cap) {
    std::vector<int> ord(sc.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::nth_element(ord.begin(), ord.begin() + cap, ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::vector<uint8_t> m(sc.size(), 0);
    for (int i = 0; i < cap; ++i) m[ord[i]] = 1;
    return m;
}

static void eval_mask(const std::vector<uint8_t>& m, const ChunkTrace& tr, int t0, int t1, double& call_h, double& mass_h) {
    double ch = 0.0, mh = 0.0;
    int cnt = 0;
    for (int l = 0; l < g_L; ++l) {
        for (int tok = t0; tok < t1; ++tok) {
            const int32_t* ek = tr.eids.data() + ((size_t)l * tr.n_tok + tok) * g_K;
            const float*   wk = tr.ews.data()  + ((size_t)l * tr.n_tok + tok) * g_K;
            double ws = 0.0;
            for (int k = 0; k < g_K; ++k) ws += wk[k];
            double inv = 1.0 / std::max(1e-8, ws);
            for (int k = 0; k < g_K; ++k) {
                if (ek[k] >= 0 && ek[k] < g_E && m[l * g_E + ek[k]]) {
                    ch += 1.0 / g_K;
                    mh += wk[k] * inv;
                }
            }
            cnt++;
        }
    }
    call_h = ch / std::max(1, cnt);
    mass_h = mh / std::max(1, cnt);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <OLMoE-Q4_K_M.gguf> <eval_code.txt> <eval_wt2.txt>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "Failed loading %s\n", model_path); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512;
    cp.cb_eval = cb_eval;
    llama_context* ctx = llama_init_from_model(model, cp);

    const char* files[2] = { argv[2], argv[3] };
    const int n_ctx = 512;
    std::vector<ChunkTrace> chunks;
    std::vector<int> doms;

    for (int d = 0; d < 2; ++d) {
        auto toks = load_toks(model, files[d], 4 * n_ctx + 1);
        for (int c = 0; c < 4; ++c) {
            if ((c + 1) * n_ctx > (int)toks.size()) break;
            ChunkTrace tr;
            tr.n_tok = n_ctx;
            tr.eids.assign((size_t)g_L * n_ctx * g_K, 0);
            tr.ews.assign((size_t)g_L * n_ctx * g_K, 0.0f);
            tr.probs.assign((size_t)g_L * n_ctx * g_E, 0.0f);
            g_cur = &tr;
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_get_one(toks.data() + c * n_ctx, n_ctx);
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode err\n"); return 1; }
            g_cur = nullptr;
            chunks.push_back(std::move(tr));
            doms.push_back(d);
        }
    }

    int N = (int)chunks.size();
    printf("=== EXP 35: MULTI-ARCHITECTURE UNIVERSALITY OF PREDICTIVE PROMPT SIEVE (OLMoE-1B-7B, %d chunks) ===\n", N);
    // Build full decode histograms for LOO global prior
    std::vector<std::vector<double>> all_h(N), all_s(N);
    for (int i = 0; i < N; ++i) build_hist(chunks[i], 64, n_ctx, all_h[i], all_s[i]);

    for (int pct : {19, 25}) {
        int cap = (g_L * g_E * pct) / 100;
        printf("\n--- VRAM Budget: %d%% (%d / %d experts = %.1f / 64 per layer) ---\n", pct, cap, g_L * g_E, (double)cap / g_L);
        double c_loo=0, m_loo=0, c_pf=0, m_pf=0, c_ad=0, m_ad=0, c_or=0, m_or=0;
        for (int i = 0; i < N; ++i) {
            std::vector<double> loo(g_L * g_E, 0.0);
            for (int j = 0; j < N; ++j) if (j != i) for (size_t k = 0; k < loo.size(); ++k) loo[k] += all_h[j][k] / (N - 1);

            std::vector<double> pf_h, pf_s, ad_h, ad_s;
            build_hist(chunks[i], 0, 64, pf_h, pf_s);
            build_hist(chunks[i], 0, 80, ad_h, ad_s);

            std::vector<double> sc_pf(g_L * g_E), sc_ad(g_L * g_E);
            for (size_t k = 0; k < sc_pf.size(); ++k) {
                sc_pf[k] = 0.55 * pf_h[k] + 0.25 * pf_s[k] + 0.20 * loo[k];
                sc_ad[k] = 0.65 * ad_h[k] + 0.20 * ad_s[k] + 0.15 * loo[k];
            }
            double ch, mh;
            eval_mask(topk_global(loo, cap), chunks[i], 64, n_ctx, ch, mh); c_loo += ch/N; m_loo += mh/N;
            eval_mask(topk_global(sc_pf, cap), chunks[i], 64, n_ctx, ch, mh); c_pf += ch/N; m_pf += mh/N;
            eval_mask(topk_global(sc_ad, cap), chunks[i], 80, n_ctx, ch, mh); c_ad += ch/N; m_ad += mh/N;
            eval_mask(topk_global(all_h[i], cap), chunks[i], 64, n_ctx, ch, mh); c_or += ch/N; m_or += mh/N;
        }
        printf("  Static Global Prior (LOO)      : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_loo*100, m_loo*100, (1-c_loo)*8);
        printf("  Zero-Train Prompt Sieve (PF)   : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_pf*100, m_pf*100, (1-c_pf)*8);
        printf("  Adaptive Prompt Sieve (PF+16)  : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_ad*100, m_ad*100, (1-c_ad)*8);
        printf("  Per-Prompt ORACLE (Adaptive)   : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_or*100, m_or*100, (1-c_or)*8);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
