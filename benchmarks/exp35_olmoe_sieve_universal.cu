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
    int seen_k[g_L] = {0}, seen_w[g_L] = {0}, seen_p[g_L] = {0};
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
        if (t->ne[0] != g_K || t->ne[1] != nt || (size_t)(nt - 1) * t->nb[1] + (size_t)g_K * 4 > nb) {
            fprintf(stderr, "Shape mismatch in %s: ne=[%lld,%lld,%lld] expected [%d,%d]\n",
                    t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], g_K, nt);
            std::exit(2);
        }
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->eids.data() + ((size_t)l * nt + tok) * g_K,
                   g_buf.data() + (size_t)tok * t->nb[1], (size_t)g_K * 4);
        }
        g_cur->seen_k[l]++;
    } else if (is_w) {
        // ffn_moe_weights shape is [1, K, nt] (ggml standard), [K, 1, nt], or [K, nt]
        bool is_1kn = (t->ne[0] == 1 && t->ne[1] == g_K && t->ne[2] == nt);
        bool is_k1n = (t->ne[0] == g_K && t->ne[1] == 1 && t->ne[2] == nt);
        bool is_kn  = (t->ne[0] == g_K && t->ne[1] == nt);
        if (!is_1kn && !is_k1n && !is_kn) {
            fprintf(stderr, "Shape mismatch in %s: ne=[%lld,%lld,%lld] expected K=%d, nt=%d\n",
                    t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], g_K, nt);
            std::exit(2);
        }
        size_t stride = (is_1kn || is_k1n) ? t->nb[2] : t->nb[1];
        if ((size_t)(nt - 1) * stride + (size_t)g_K * 4 > nb) { fprintf(stderr, "OOB in %s\n", t->name); std::exit(2); }
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->ews.data() + ((size_t)l * nt + tok) * g_K,
                   g_buf.data() + (size_t)tok * stride, (size_t)g_K * 4);
        }
        g_cur->seen_w[l]++;
    } else if (is_p) {
        if (t->ne[0] != g_E || t->ne[1] != nt || (size_t)(nt - 1) * t->nb[1] + (size_t)g_E * 4 > nb) {
            fprintf(stderr, "Shape mismatch in %s: ne=[%lld,%lld,%lld] expected [%d,%d]\n",
                    t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], g_E, nt);
            std::exit(2);
        }
        for (int tok = 0; tok < nt; ++tok) {
            memcpy(g_cur->probs.data() + ((size_t)l * nt + tok) * g_E,
                   g_buf.data() + (size_t)tok * t->nb[1], (size_t)g_E * 4);
        }
        g_cur->seen_p[l]++;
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
            // Explicitly request all-token outputs so the final MoE layer retains all n_ctx positions
            llama_batch batch = llama_batch_init(n_ctx, 0, 1);
            batch.n_tokens = n_ctx;
            for (int t = 0; t < n_ctx; ++t) {
                batch.token[t]     = toks[c * n_ctx + t];
                batch.pos[t]       = t;
                batch.n_seq_id[t]  = 1;
                batch.seq_id[t][0] = 0;
                batch.logits[t]    = 1;
            }
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) { fprintf(stderr, "decode err\n"); return 1; }
            for (int l = 0; l < g_L; ++l) {
                if (tr.seen_k[l] != 1 || tr.seen_w[l] != 1 || tr.seen_p[l] != 1) {
                    fprintf(stderr, "Incomplete layer coverage at chunk %d layer %d: k=%d w=%d p=%d\n",
                            c, l, tr.seen_k[l], tr.seen_w[l], tr.seen_p[l]);
                    return 2;
                }
            }
            g_cur = nullptr;
            chunks.push_back(std::move(tr));
            doms.push_back(d);
        }
    }

    int N = (int)chunks.size();
    printf("=== EXP 35: MULTI-ARCHITECTURE UNIVERSALITY OF PREDICTIVE PROMPT SIEVE (OLMoE-1B-7B, %d chunks) ===\n", N);
    // Build full decode histograms for LOO global prior (both 64-511 and aligned 80-511 windows)
    std::vector<std::vector<double>> all_h64(N), all_s64(N), all_h80(N), all_s80(N);
    for (int i = 0; i < N; ++i) {
        build_hist(chunks[i], 64, n_ctx, all_h64[i], all_s64[i]);
        build_hist(chunks[i], 80, n_ctx, all_h80[i], all_s80[i]);
    }

    for (int pct : {19, 25}) {
        int cap = (g_L * g_E * pct) / 100;
        printf("\n--- VRAM Budget: %d%% (%d / %d experts = %.1f / 64 per layer) ---\n", pct, cap, g_L * g_E, (double)cap / g_L);
        double c_loo64=0, m_loo64=0, c_pf64=0, m_pf64=0, c_or64=0, m_or64=0;
        double c_loo80=0, m_loo80=0, c_pf80=0, m_pf80=0, c_ad80=0, m_ad80=0, c_or80=0, m_or80=0;
        for (int i = 0; i < N; ++i) {
            std::vector<double> loo64(g_L * g_E, 0.0), loo80(g_L * g_E, 0.0);
            for (int j = 0; j < N; ++j) if (j != i) {
                for (size_t k = 0; k < loo64.size(); ++k) {
                    loo64[k] += all_h64[j][k] / (N - 1);
                    loo80[k] += all_h80[j][k] / (N - 1);
                }
            }

            std::vector<double> pf_h, pf_s, ad_h, ad_s;
            build_hist(chunks[i], 0, 64, pf_h, pf_s);
            build_hist(chunks[i], 0, 80, ad_h, ad_s);

            std::vector<double> sc_pf64(g_L * g_E), sc_pf80(g_L * g_E), sc_ad80(g_L * g_E);
            for (size_t k = 0; k < sc_pf64.size(); ++k) {
                sc_pf64[k] = 0.55 * pf_h[k] + 0.25 * pf_s[k] + 0.20 * loo64[k];
                sc_pf80[k] = 0.55 * pf_h[k] + 0.25 * pf_s[k] + 0.20 * loo80[k];
                sc_ad80[k] = 0.65 * ad_h[k] + 0.20 * ad_s[k] + 0.15 * loo80[k];
            }
            double ch, mh;
            // Window 64-511 (Prefill-only comparison)
            eval_mask(topk_global(loo64, cap),     chunks[i], 64, n_ctx, ch, mh); c_loo64 += ch/N; m_loo64 += mh/N;
            eval_mask(topk_global(sc_pf64, cap),   chunks[i], 64, n_ctx, ch, mh); c_pf64  += ch/N; m_pf64  += mh/N;
            eval_mask(topk_global(all_h64[i], cap),chunks[i], 64, n_ctx, ch, mh); c_or64  += ch/N; m_or64  += mh/N;
            // Aligned Window 80-511 (All four policies evaluated on identical suffix tokens 80-511!)
            eval_mask(topk_global(loo80, cap),     chunks[i], 80, n_ctx, ch, mh); c_loo80 += ch/N; m_loo80 += mh/N;
            eval_mask(topk_global(sc_pf80, cap),   chunks[i], 80, n_ctx, ch, mh); c_pf80  += ch/N; m_pf80  += mh/N;
            eval_mask(topk_global(sc_ad80, cap),   chunks[i], 80, n_ctx, ch, mh); c_ad80  += ch/N; m_ad80  += mh/N;
            eval_mask(topk_global(all_h80[i], cap),chunks[i], 80, n_ctx, ch, mh); c_or80  += ch/N; m_or80  += mh/N;
        }
        printf("  [Window 64-511] Static Prior (LOO)       : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_loo64*100, m_loo64*100, (1-c_loo64)*8);
        printf("  [Window 64-511] Prompt Sieve (Prefill)   : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_pf64*100,  m_pf64*100,  (1-c_pf64)*8);
        printf("  [Window 64-511] Weight-Ranked Reference  : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_or64*100,  m_or64*100,  (1-c_or64)*8);
        printf("  [Aligned 80-511] Static Prior (LOO)      : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_loo80*100, m_loo80*100, (1-c_loo80)*8);
        printf("  [Aligned 80-511] Prompt Sieve (Prefill)  : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_pf80*100,  m_pf80*100,  (1-c_pf80)*8);
        printf("  [Aligned 80-511] Adaptive Sieve (PF+16)  : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8 (%.1f%% of ref)\n", c_ad80*100, m_ad80*100, (1-c_ad80)*8, 100.0*c_ad80/std::max(1e-9, c_or80));
        printf("  [Aligned 80-511] Weight-Ranked Reference : Call = %5.1f%% | Mass = %5.1f%% | RAM/L = %4.2f/8\n", c_or80*100,  m_or80*100,  (1-c_or80)*8);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
