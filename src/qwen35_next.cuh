#pragma once
// YogoEngine v2.6 - Qwen3.5-397B-A17B Zero-NVMe P-G24 + Sieve-Gravity + Native MTP Regime-Flip Engine
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Full support for Qwen3.5-397B-A17B (60 layers: 45 Gated DeltaNet + 15 Partial-RoPE GQA,
// 512 routed experts/layer x 10 active, F_exp=1024, gated shared expert, Native MTP head):
//   - Dual-GPU (RTX 3080 Ti + RTX 3060) AND Single-12GB-GPU (--no-vault) Zero-NVMe P-G24!
//   - 3-Processor Concurrent Overlap (GPU 0 Dyn + GPU 1 Vault + Ryzen AVX2 P-G24 RAM)
//   - Zero-Training Prompt Sieve + Softmax Sieve-Gravity (+ Specialist Protection)
//   - Native MTP Speculative Decoding (Regime-Flip K=3) with exact Gated DeltaNet rollback!

#include "gguf.hpp"
#include "tokenizer.hpp"
#include "kernels_glm5.cuh"
#include "kernels_pg24.cuh"
#include "kernels_qwen35.cuh"
#include "yogo_pg24.hpp"
#include "glm5_next.cuh" // reuses Glm5Mat, Glm5Options, Glm5Stats, Q4SoA upload helpers

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace yogo {

struct Qwen35Layer {
    bool is_recr = true; // true = Gated DeltaNet (45 layers), false = Full GQA (15 layers)

    float* d_attn_norm = nullptr;      // [4096]
    float* d_post_attn_norm = nullptr; // [4096]

    // Gated DeltaNet (is_recr = true)
    Glm5Mat wqkv;      // [4096 -> 12288]
    Glm5Mat wgate;     // [4096 -> 8192]
    Glm5Mat w_alpha;   // [4096 -> 64]
    Glm5Mat w_beta;    // [4096 -> 64]
    Glm5Mat ssm_out;   // [8192 -> 4096]
    float* d_conv1d = nullptr;    // [12288 * 4]
    float* d_ssm_a = nullptr;     // [64]
    float* d_ssm_dt = nullptr;    // [64]
    float* d_ssm_norm = nullptr;  // [128]
    float* d_conv_state = nullptr;// [12288 * 3]
    float* d_gdn_state = nullptr; // [64 * 128 * 128]
    float* d_conv_ckpt = nullptr; // [12288 * 3]
    float* d_gdn_ckpt = nullptr;  // [64 * 128 * 128]

    // Full GQA Attention (is_recr = false, also MTP layer)
    Glm5Mat wq;        // [4096 -> 16384] (32 heads * 2 * 256: Q + gate)
    Glm5Mat wk;        // [4096 -> 512]   (2 KV heads * 256)
    Glm5Mat wv;        // [4096 -> 512]   (2 KV heads * 256)
    Glm5Mat wo;        // [8192 -> 4096]
    float* d_q_norm = nullptr;    // [256]
    float* d_k_norm = nullptr;    // [256]
    half*  d_k_cache = nullptr;   // [max_ctx * 512]
    half*  d_v_cache = nullptr;   // [max_ctx * 512]

    // MoE Router + Shared Expert (all 60 layers + MTP)
    float* d_router = nullptr;       // [512 * 4096] F32
    float* d_exp_grav_b = nullptr;   // [512] F32 (+delta on VRAM, 0 on RAM)
    float* d_shexp_gate_w = nullptr; // [4096] F32
    Glm5Mat sh_gate, sh_up, sh_down; // [4096 -> 1024], [1024 -> 4096]
};

struct Qwen35NextEngine {
    using SL = Qwen35PG24SlotLayout;
    static constexpr int TSD_MAX_K = 4;
    static constexpr int TSD_MAX_B = 5;

    GGUFModel model;
    TekkenTokenizer tok;
    Glm5Options opt;

    int dev_fast = 0;
    int dev_vault = -1;
    cudaStream_t st_fast = nullptr;
    cudaStream_t st_vault = nullptr;
    cudaEvent_t ev_vault_done = nullptr;

    // Arch params (Qwen3.5-397B-A17B)
    int L = 60, D = 4096, V = 248320, E = 512, K_used = 10, F_exp = 1024;
    int H_q = 32, H_kv = 2, d_head = 256, rope_dims = 64;
    int H_k = 16, H_v = 64, d_state = 128, conv_dim = 12288, d_inner = 8192;
    int full_attn_interval = 4;
    float rms_eps = 1e-6f, rope_base = 10000000.0f;

    std::vector<Qwen35Layer> layers;
    std::vector<int> gdn_idx_map;
    int gdn_cnt = 0;

    // Embeddings on host Q8_0 (saves 1.05 GiB VRAM!), LM head on GPU 0
    std::vector<uint8_t> h_tok_embd_q8;
    uint32_t tok_embd_type = GGML_Q8_0;
    float* d_out_norm = nullptr;
    Glm5Mat w_lm_head;

    // 60-Layer Dense + Router CUDA Graphs for B=1..4 (eliminates ~950 WDDM kernel launches/round!)
    bool graphs_ready = false;
    cudaGraphExec_t gdn_pre_graphs[6][64]  = {{nullptr}};
    cudaGraphExec_t gqa_pre_graphs[6][64]  = {{nullptr}};
    cudaGraphExec_t gqa_tail_graphs[6][64] = {{nullptr}};
    cudaGraphExec_t shexp_graphs[6][64]    = {{nullptr}};

    // Native MTP layer (optional, --mtp K --mtp-dense <gguf> --mtp-pg24 <pg24>)
    bool mtp_loaded = false;
    Qwen35Layer mtp_ly;
    Glm5Mat mtp_eh_proj; // [8192 -> 4096]
    float* d_mtp_enorm = nullptr;
    float* d_mtp_hnorm = nullptr;
    float* d_mtp_head_norm = nullptr;
    float* d_mtp_eh = nullptr;   // [8192]
    float* d_mtp_cur = nullptr;  // [4096]
    float* d_mtp_h0 = nullptr;   // [4096]
    float* d_mtp_h1 = nullptr;   // [4096]
    std::vector<uint8_t> mtp_pg24_ram; // [512 * SL::SLOT_BYTES] (~1.20 GiB)
    float mtp_rdte_tau = 0.0f;
    float last_mtp_p1 = 0.0f;
    float last_mtp_top_val[32] = {0};
    int32_t last_mtp_top_id[32] = {0};

    // Expert pools (100% P-G24 Zero-NVMe!)
    int dyn_cap = 0, vault_cap = 0;
    uint8_t* d_dyn_pool = nullptr;   // GPU 0
    uint8_t* d_vault_pool = nullptr; // GPU 1
    std::vector<int> dyn_slot;       // [L*E] -> slot or -1
    std::vector<int> vault_slot;     // [L*E] -> slot or -1
    std::vector<uint8_t*> ram_ptr;   // [L*E] -> host ptr or nullptr
    std::vector<uint8_t*> ram_slabs;
    uint8_t* h_swap_ev = nullptr;
    uint8_t* h_swap_ad = nullptr;

    // P-G24 GPU/CPU tables & batch scratch
    G24CpuTables g24_cpu_tbl;
    G24GpuTables g24_fast, g24_vault;

    struct PG24BatchBufs {
        PG24BatchMeta* h_meta = nullptr;
        PG24BatchMeta* d_meta = nullptr;
        int8_t*  d_xi8 = nullptr;  float* d_xsc = nullptr; int32_t* d_xsum = nullptr;
        float*   d_g   = nullptr;  float* d_u   = nullptr;
        int8_t*  d_ai8 = nullptr;  float* d_asc = nullptr; int32_t* d_asum = nullptr;
        float*   d_d   = nullptr;
    };
    PG24BatchBufs pg24_fast_b, pg24_vault_b;

    // Single & Batched (B <= 5) GPU 0 / GPU 1 Scratch
    float *d_x = nullptr, *d_norm = nullptr, *d_proj = nullptr, *d_shexp = nullptr, *d_moe_out = nullptr;
    float *d_qkv = nullptr, *d_z = nullptr, *d_alpha = nullptr, *d_beta = nullptr;
    float *d_g_val = nullptr, *d_b_val = nullptr, *d_gdn_o = nullptr;
    float *d_q_full = nullptr, *d_q = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn_o = nullptr;
    float *d_ff_g = nullptr, *d_ff_u = nullptr, *d_ff_a = nullptr;
    float *d_rlogits = nullptr, *d_logits = nullptr, *d_h_last = nullptr, *d_h_batch = nullptr;
    int32_t *d_eids = nullptr, *d_top_id = nullptr;
    float *d_ew = nullptr, *d_top_val = nullptr;
    int32_t *d_grav_prot = nullptr;

    // Batched Q8/Q4 GEMM scratch
    int8_t *d_qxb = nullptr; float *d_qsb = nullptr; const float* last_qxb_ptr = nullptr; int last_qxb_k = 0, last_qxb_b = 0;
    int8_t *d_qx = nullptr;  float *d_qs = nullptr;  const float* last_qx_ptr = nullptr;  int last_qx_k = 0;

    // Rollback scratch for Gated DeltaNet speculative verify
    float *d_tsd_step = nullptr; // [TSD_MAX_K * gdn_cnt * 10368]
    float *d_tsd_conv = nullptr; // [TSD_MAX_K * gdn_cnt * 36864]

    // Host pinned transfer buffers
    int32_t* h_eids = nullptr;
    float*   h_ew = nullptr;
    float*   h_xn_pin = nullptr;
    float*   h_y_vault = nullptr;
    float*   h_y_cpu = nullptr;
    float*   dv_xn = nullptr;
    float*   dv_y = nullptr;
    float*   d_y_vault = nullptr;
    float*   d_y_cpu = nullptr;

    // CPU AVX2 scratch
    std::vector<float> cpu_fwht_tmp, cpu_g, cpu_u, cpu_a_f32, cpu_d_b, cpu_tmp_g, cpu_tmp_u;
    std::vector<int8_t> cpu_x8_b, cpu_a8;
    float cpu_xsc_b[8] = {0}, cpu_a_sc[80] = {0};
    int32_t cpu_xsum_b[8] = {0}, cpu_a_sum[80] = {0};

    // Fast spin-then-sleep CPU worker pool (reused for P-G24 AVX2!)
    struct CpuJob {
        int kind = 0; // 0 = pg24_gemm_rows, 1 = mid_fwht_swiglu
        const uint8_t* mat_base = nullptr;
        size_t psz = 0, sc_off = 0;
        int n_oct = 0, np = 3, n_tok = 1, r0 = 0, r1 = 0;
        const int8_t* x8_ptrs[8] = {};
        float xscs[8] = {};
        int32_t xsums[8] = {};
        float* y_ptrs[8] = {};
        int mid_ml = 0, mid_p = 0;
    };
    struct JobRingSlot {
        std::vector<CpuJob> jobs;
        std::atomic<int> cursor{0};
        std::atomic<int> remain{0};
        int total = 0, gen = 0;
    };
    static constexpr int JOB_RING = 8;
    JobRingSlot job_ring[JOB_RING];
    std::vector<CpuJob> jobs;
    std::vector<std::thread> workers;
    struct WorkerSlot { std::atomic<int> gen{0}; };
    std::unique_ptr<WorkerSlot[]> w_slot;
    int n_workers = 0;
    std::atomic<int> job_gen{0};
    std::atomic<bool> pool_stop{false};
    std::mutex pool_mtx;
    std::condition_variable pool_cv;

    // Sieve & Gravity state
    bool enable_sieve = false;
    bool sieve_recording = false;
    float sieve_gravity = 0.0f;
    int sieve_protect = 0;
    bool auto_gravity = false;
    float auto_grav_max = 0.80f; // Softmax pre-logit gravity (OLMoE-calibrated!)
    float active_gravity = 0.0f;
    bool session_rec_active = false;
    std::vector<double> sieve_hard, sieve_soft, session_hard;
    Glm5Stats stats;
    float last_top_val[32] = {0};
    int32_t last_top_id[32] = {0};
    float last_batch_top_val[8][32] = {{0}};
    int32_t last_batch_top_id[8][32] = {{0}};

    ~Qwen35NextEngine() {
        if (!workers.empty()) {
            pool_stop.store(true);
            { std::lock_guard<std::mutex> lk(pool_mtx); job_gen.fetch_add(1); }
            pool_cv.notify_all();
            for (auto& t : workers) if (t.joinable()) t.join();
        }
        for (uint8_t* p : ram_slabs) _aligned_free(p);
    }

    inline void exec_cpu_job(const CpuJob& jb) {
        if (jb.kind == 0) {
            cpu_pg24_gemm_rows(g24_cpu_tbl, jb.mat_base, jb.psz, jb.sc_off,
                               jb.x8_ptrs, jb.xscs, jb.xsums, jb.y_ptrs,
                               jb.n_tok, jb.r0, jb.r1, jb.n_oct, jb.np);
        } else {
            constexpr int DN_STRIDE = SL::DN_KPAD + 16;
            int p = jb.mid_p, ml = jb.mid_ml;
            thread_local std::vector<float> tg(1024), tu(1024), ta(1024), tr(1024);
            cpu_fwht256_vec_pre(cpu_g.data() + (size_t)p * F_exp, tg.data(), F_exp, g24_cpu_tbl.sign_c_g[ml], false);
            cpu_fwht256_vec_pre(cpu_u.data() + (size_t)p * F_exp, tu.data(), F_exp, g24_cpu_tbl.sign_c_u[ml], false);
            for (int j = 0; j < F_exp; ++j) {
                float g = tg[j];
                ta[j] = (g / (1.0f + expf(-g))) * tu[j];
            }
            cpu_fwht256_vec_pre(ta.data(), tr.data(), F_exp, g24_cpu_tbl.sign_r_dn[ml], true);
            cpu_g24_quant_x_i8(tr.data(), F_exp, cpu_a8.data() + (size_t)p * DN_STRIDE, DN_STRIDE, cpu_a_sc[p], cpu_a_sum[p]);
        }
    }

    void start_pool(int nw) {
        pool_stop.store(false);
        n_workers = nw;
        w_slot.reset(new WorkerSlot[std::max(1, nw)]);
        for (int s = 0; s < JOB_RING; ++s) job_ring[s].jobs.reserve(256);
        workers.reserve(nw);
        for (int ti = 0; ti < nw; ++ti) {
            workers.emplace_back([this, ti]() {
                int seen = 0;
                while (true) {
                    int g = job_gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        int sp = 0;
                        while ((g = job_gen.load(std::memory_order_acquire)) == seen && sp < 4000) { _mm_pause(); ++sp; }
                        if (g == seen) {
                            std::unique_lock<std::mutex> lk(pool_mtx);
                            pool_cv.wait(lk, [&]() { return job_gen.load(std::memory_order_acquire) != seen || pool_stop.load(std::memory_order_acquire); });
                            g = job_gen.load(std::memory_order_acquire);
                            if (g == seen && pool_stop.load(std::memory_order_acquire)) break;
                        }
                    }
                    seen = g;
                    w_slot[ti].gen.store(g, std::memory_order_seq_cst);
                    if (job_gen.load(std::memory_order_seq_cst) == g) {
                        JobRingSlot& b = job_ring[g & (JOB_RING - 1)];
                        int tot = b.total;
                        while (true) {
                            int j = b.cursor.fetch_add(1, std::memory_order_relaxed);
                            if (j >= tot) break;
                            exec_cpu_job(b.jobs[j]);
                            b.remain.fetch_sub(1, std::memory_order_release);
                        }
                    }
                    w_slot[ti].gen.store(0, std::memory_order_release);
                }
            });
        }
    }

    void run_jobs() {
        if (jobs.empty()) return;
        int ng = job_gen.load(std::memory_order_relaxed) + 1;
        JobRingSlot& b = job_ring[ng & (JOB_RING - 1)];
        int og = b.gen;
        if (og != 0) {
            for (int ti = 0; ti < n_workers; ++ti) while (w_slot[ti].gen.load(std::memory_order_seq_cst) == og) _mm_pause();
        }
        b.jobs.swap(jobs);
        jobs.clear();
        b.total = (int)b.jobs.size();
        b.gen = ng;
        b.cursor.store(0, std::memory_order_relaxed);
        b.remain.store(b.total, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> lk(pool_mtx); job_gen.store(ng, std::memory_order_seq_cst); }
        pool_cv.notify_all();
        int tot = b.total;
        while (true) {
            int j = b.cursor.fetch_add(1, std::memory_order_relaxed);
            if (j >= tot) break;
            exec_cpu_job(b.jobs[j]);
            b.remain.fetch_sub(1, std::memory_order_release);
        }
        while (b.remain.load(std::memory_order_acquire) > 0) _mm_pause();
    }

    static inline void dequant_q8_0_row_host(const uint8_t* row, int D, float* out) {
        int nb = D / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            uint16_t dh; memcpy(&dh, blk, 2);
            float d = GGUFModel::fp16_to_f32_host(dh);
            const int8_t* qs = (const int8_t*)(blk + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
        }
    }

    size_t dense_vram_bytes = 0;

    Glm5Mat upload_mat_from(GGUFModel& src_gg, const std::string& name, bool allow_q4) {
        Glm5Mat out{};
        auto it = src_gg.tensors.find(name);
        if (it == src_gg.tensors.end()) { fprintf(stderr, "[QWEN35] Missing tensor: %s\n", name.c_str()); return out; }
        const auto& ti = it->second;
        out.K = (int)ti.dims[0];
        out.M = (int)ti.dims[1];
        std::vector<uint8_t> raw;
        if (!src_gg.read_tensor_host(name, raw)) return out;
        cudaSetDevice(dev_fast);

        if (ti.type == GGML_Q8_0) {
            if (allow_q4 && opt.dense_q4 && (out.K % 32 == 0)) {
                out.kind = 3; // Coalesced Q4_0 SoA (exact match to glm5_next.cuh!)
                int nb_row = out.K / 32;
                size_t nblk = (size_t)out.M * nb_row;
                std::vector<uint8_t> hq4(nblk * 16);
                std::vector<half>    hd4(nblk);
                auto work_q4 = [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        size_t b0 = (size_t)r * nb_row;
                        for (int bi = 0; bi < nb_row; ++bi) {
                            const uint8_t* src = raw.data() + (b0 + bi) * 34;
                            uint16_t dh; memcpy(&dh, src, 2);
                            float d8 = GGUFModel::fp16_to_f32_host(dh);
                            const int8_t* qs = (const int8_t*)(src + 2);
                            float am = 0.0f, maxv = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                float v = (float)qs[j] * d8;
                                float ax = fabsf(v);
                                if (ax > am) { am = ax; maxv = v; }
                            }
                            float d = (am > 1e-12f) ? (maxv / -8.0f) : 0.0f;
                            float id = (fabsf(d) > 1e-12f) ? (1.0f / d) : 0.0f;
                            hd4[b0 + bi] = __float2half(d);
                            uint8_t* dst = hq4.data() + (b0 + bi) * 16;
                            for (int j = 0; j < 16; ++j) {
                                int q0 = std::max(0, std::min(15, (int)lrintf((float)qs[j] * d8 * id) + 8));
                                int q1 = std::max(0, std::min(15, (int)lrintf((float)qs[j + 16] * d8 * id) + 8));
                                dst[j] = (uint8_t)(q0 | (q1 << 4));
                            }
                        }
                    }
                };
                int nthr = (out.M >= 512) ? 8 : 1;
                if (nthr == 1) work_q4(0, out.M);
                else {
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nthr; ++t) ths.emplace_back(work_q4, (out.M * t) / nthr, (out.M * (t + 1)) / nthr);
                    for (auto& th : ths) th.join();
                }
                YOGO_CUDA_CHECK(cudaMalloc(&out.d_q8, hq4.size()));
                YOGO_CUDA_CHECK(cudaMalloc(&out.d_s8, hd4.size() * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMemcpy(out.d_q8, hq4.data(), hq4.size(), cudaMemcpyHostToDevice));
                YOGO_CUDA_CHECK(cudaMemcpy(out.d_s8, hd4.data(), hd4.size() * sizeof(half), cudaMemcpyHostToDevice));
                dense_vram_bytes += hq4.size() + hd4.size() * sizeof(half);
                return out;
            }
            out.kind = 2;
            size_t total = (size_t)out.M * out.K;
            size_t nblk = total / 32;
            const auto* src = reinterpret_cast<const BlockQ8_0*>(raw.data());
            std::vector<int8_t> hq(total);
            std::vector<half>   hs(nblk);
            for (size_t b = 0; b < nblk; ++b) {
                hs[b] = src[b].d;
                memcpy(hq.data() + b * 32, src[b].qs, 32);
            }
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_q8, total));
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_s8, nblk * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_q8, hq.data(), total, cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_s8, hs.data(), nblk * sizeof(half), cudaMemcpyHostToDevice));
            dense_vram_bytes += total + nblk * sizeof(half);
            return out;
        }
        // Fallback: dequant F32 -> Q8_0 SoA
        std::vector<float> wf;
        if (!GGUFModel::dequant_tensor_f32(ti.type, raw.data(), (size_t)out.M * out.K, wf)) return out;
        size_t nb = wf.size() / 32;
        std::vector<int8_t> q8_q(nb * 32);
        std::vector<half>   q8_d(nb);
        for (size_t b = 0; b < nb; ++b) {
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::max(am, fabsf(wf[b * 32 + j]));
            float d = am / 127.0f;
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            q8_d[b] = __float2half(d);
            for (int j = 0; j < 32; ++j) q8_q[b * 32 + j] = (int8_t)std::max(-127, std::min(127, (int)lrintf(wf[b * 32 + j] * inv)));
        }
        out.kind = 2;
        YOGO_CUDA_CHECK(cudaMalloc(&out.d_q8, q8_q.size()));
        YOGO_CUDA_CHECK(cudaMalloc(&out.d_s8, q8_d.size() * sizeof(half)));
        YOGO_CUDA_CHECK(cudaMemcpy(out.d_q8, q8_q.data(), q8_q.size(), cudaMemcpyHostToDevice));
        YOGO_CUDA_CHECK(cudaMemcpy(out.d_s8, q8_d.data(), q8_d.size() * sizeof(half), cudaMemcpyHostToDevice));
        dense_vram_bytes += q8_q.size() + q8_d.size() * sizeof(half);
        return out;
    }

    float* upload_f32_from(GGUFModel& src_gg, const std::string& name) {
        auto it = src_gg.tensors.find(name);
        if (it == src_gg.tensors.end()) { fprintf(stderr, "[QWEN35] Missing f32: %s\n", name.c_str()); return nullptr; }
        std::vector<uint8_t> raw;
        if (!src_gg.read_tensor_host(name, raw)) return nullptr;
        size_t ne = (size_t)it->second.dims[0] * it->second.dims[1] * it->second.dims[2];
        std::vector<float> vf;
        GGUFModel::dequant_tensor_f32(it->second.type, raw.data(), ne, vf);
        cudaSetDevice(dev_fast);
        float* dp = nullptr;
        YOGO_CUDA_CHECK(cudaMalloc(&dp, ne * 4));
        YOGO_CUDA_CHECK(cudaMemcpy(dp, vf.data(), ne * 4, cudaMemcpyHostToDevice));
        dense_vram_bytes += ne * 4;
        return dp;
    }

    inline void gemm_batch(const Glm5Mat& m, const float* d_x_in, float* d_y, int B) {
        if (B == 1) {
            if (last_qx_ptr != d_x_in || last_qx_k != m.K) {
                quant_x_q8_32_kernel<<<m.K / 32, 32, 0, st_fast>>>(d_x_in, d_qx, d_qs, nullptr, m.K);
                last_qx_ptr = d_x_in; last_qx_k = m.K;
            }
            if (m.kind == 3) {
                gemv_q4_0_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(m.d_q8, m.d_s8, d_qx, d_qs, d_y, m.M, m.K);
            } else {
                gemv_q8_0_soa_kernel<<<(m.M + 3) / 4, 128, 0, st_fast>>>(m.d_q8, m.d_s8, d_qx, d_qs, d_y, m.M, m.K);
            }
            return;
        }
        if (last_qxb_ptr != d_x_in || last_qxb_k != m.K || last_qxb_b != B) {
            quant_x_q8_32_batch_kernel<<<dim3(m.K / 32, B), 32, 0, st_fast>>>(d_x_in, d_qxb, d_qsb, m.K);
            last_qxb_ptr = d_x_in; last_qxb_k = m.K; last_qxb_b = B;
        }
        if (m.kind == 3) {
            gemm_q4_0_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(m.d_q8, m.d_s8, d_qxb, d_qsb, d_y, m.M, m.K, B);
        } else {
            gemm_q8_0_soa_kernel<<<(m.M + 3) / 4, 128, 0, st_fast>>>(m.d_q8, m.d_s8, d_qxb, d_qsb, d_y, m.M, m.K, B);
        }
    }

    inline void f32_gemm_batch(const float* d_w, const float* d_x_in, float* d_y, int M, int K, int B) {
        glm5_f32_gemv_kernel<<<dim3((M + 7) / 8, B), 256, 0, st_fast>>>(d_w, d_x_in, d_y, M, K);
    }

    void alloc_pg24_batch(PG24BatchBufs& b, int dev) {
        cudaSetDevice(dev);
        YOGO_CUDA_CHECK(cudaMallocHost(&b.h_meta, sizeof(PG24BatchMeta)));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_meta, sizeof(PG24BatchMeta)));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_xi8,  (size_t)TSD_MAX_B * SL::GU_KPAD));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_xsc,  TSD_MAX_B * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_xsum, TSD_MAX_B * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_g,    (size_t)80 * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_u,    (size_t)80 * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_ai8,  (size_t)80 * SL::DN_KPAD));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_asc,  80 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_asum, 80 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&b.d_d,    (size_t)80 * D * 4));
    }

    bool load(const std::string& gguf_path, const std::string& pg24_path, const Glm5Options& o,
              const std::string& mtp_dense_gguf = "", const std::string& mtp_pg24_path = "") {
        opt = o;
        int nd = 0; YOGO_CUDA_CHECK(cudaGetDeviceCount(&nd));
        int best = 0, best_sm = 0;
        for (int i = 0; i < nd; ++i) {
            cudaDeviceProp p{}; cudaGetDeviceProperties(&p, i);
            printf("[QWEN35] GPU %d: %s (%d SMs, %.2f GiB)\n", i, p.name, p.multiProcessorCount, p.totalGlobalMem / (1024.0*1024.0*1024.0));
            if (p.multiProcessorCount > best_sm) { best_sm = p.multiProcessorCount; best = i; }
        }
        dev_fast = best;
        dev_vault = (opt.use_vault && nd > 1) ? ((best == 0) ? 1 : 0) : -1;
        printf("[QWEN35] Roles: fast=GPU %d | vault=%s\n", dev_fast, dev_vault >= 0 ? ("GPU " + std::to_string(dev_vault)).c_str() : "OFF (Single-GPU)");

        if (!model.load_gguf(gguf_path, true)) return false;
        tok.init(&model);
        L = model.cfg.n_layer;
        D = model.cfg.n_embd;
        V = model.cfg.n_vocab;
        E = model.cfg.n_expert;
        K_used = model.cfg.n_expert_used;
        F_exp = model.cfg.n_ff_exp_uniform ? model.cfg.n_ff_exp_uniform : 1024;
        H_q = model.cfg.n_head;
        H_kv = model.cfg.n_head_kv_uniform ? model.cfg.n_head_kv_uniform : 2;
        d_head = model.cfg.d_k ? model.cfg.d_k : 256;
        rope_dims = model.cfg.rope_dims ? model.cfg.rope_dims : 64;
        H_k = model.cfg.ssm_n_group ? model.cfg.ssm_n_group : 16;
        H_v = model.cfg.ssm_dt_rank ? model.cfg.ssm_dt_rank : 64;
        d_state = model.cfg.ssm_d_state ? model.cfg.ssm_d_state : 128;
        d_inner = model.cfg.ssm_d_inner ? model.cfg.ssm_d_inner : 8192;
        conv_dim = d_inner + 2 * H_k * d_state;
        full_attn_interval = model.cfg.full_attn_interval ? model.cfg.full_attn_interval : 4;
        rms_eps = model.cfg.rms_eps;
        rope_base = model.cfg.rope_freq_base;

        printf("[QWEN35] Arch: L=%d D=%d V=%d E=%d topK=%d F_exp=%d | GDN(Hk=%d Hv=%d S=%d) + GQA(Hq=%d Hkv=%d dk=%d rope=%d) | ctx=%d\n",
               L, D, V, E, K_used, F_exp, H_k, H_v, d_state, H_q, H_kv, d_head, rope_dims, opt.max_ctx);

        cudaSetDevice(dev_fast);
        YOGO_CUDA_CHECK(cudaStreamCreateWithFlags(&st_fast, cudaStreamNonBlocking));
        if (dev_vault >= 0) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaStreamCreateWithFlags(&st_vault, cudaStreamNonBlocking));
            YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_vault_done, cudaEventDisableTiming));
        }

        // Load embeddings to host RAM (assert Q8_0 or Q6_K/F16/BF16!)
        auto emb_it = model.tensors.find("token_embd.weight");
        if (emb_it == model.tensors.end()) { fprintf(stderr, "[QWEN35] Missing token_embd.weight!\n"); return false; }
        tok_embd_type = emb_it->second.type;
        if (tok_embd_type != GGML_Q8_0) {
            fprintf(stderr, "[QWEN35] ERROR: expected Q8_0 token_embd.weight, got ggml type %u\n", tok_embd_type);
            return false;
        }
        if (!model.read_tensor_host("token_embd.weight", h_tok_embd_q8)) return false;
        d_out_norm = upload_f32_from(model, "output_norm.weight");
        // Keep LM head at lossless Q8_0 (only ~1.05 GiB for 248K vocab) to preserve exact top-1 logits!
        std::string lm_name = model.tensors.count("output.weight") ? "output.weight" : "token_embd.weight";
        w_lm_head  = upload_mat_from(model, lm_name, false);

        layers.resize(L);
        gdn_idx_map.assign(L, -1);
        gdn_cnt = 0;
        printf("[QWEN35] Uploading dense trunk (%s) onto GPU %d...\n", opt.dense_q4 ? "Q4_0 SoA" : "Q8_0 SoA", dev_fast);
        for (int il = 0; il < L; ++il) {
            auto& ly = layers[il];
            ly.is_recr = ((il + 1) % full_attn_interval != 0);
            std::string p = "blk." + std::to_string(il) + ".";
            ly.d_attn_norm      = upload_f32_from(model, p + "attn_norm.weight");
            ly.d_post_attn_norm = upload_f32_from(model, p + "post_attention_norm.weight");
            if (ly.is_recr) {
                gdn_idx_map[il] = gdn_cnt++;
                ly.wqkv     = upload_mat_from(model, p + "attn_qkv.weight", true);
                ly.wgate    = upload_mat_from(model, p + "attn_gate.weight", true);
                ly.w_alpha  = upload_mat_from(model, p + "ssm_alpha.weight", false);
                ly.w_beta   = upload_mat_from(model, p + "ssm_beta.weight", false);
                ly.ssm_out  = upload_mat_from(model, p + "ssm_out.weight", true);
                ly.d_conv1d   = upload_f32_from(model, p + "ssm_conv1d.weight");
                ly.d_ssm_a    = upload_f32_from(model, p + "ssm_a");
                ly.d_ssm_dt   = upload_f32_from(model, p + "ssm_dt.bias");
                ly.d_ssm_norm = upload_f32_from(model, p + "ssm_norm.weight");
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_conv_state, (size_t)conv_dim * 3 * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_gdn_state,  (size_t)H_v * d_state * d_state * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_conv_ckpt,  (size_t)conv_dim * 3 * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_gdn_ckpt,   (size_t)H_v * d_state * d_state * 4));
            } else {
                ly.wq       = upload_mat_from(model, p + "attn_q.weight", true);
                ly.wk       = upload_mat_from(model, p + "attn_k.weight", true);
                ly.wv       = upload_mat_from(model, p + "attn_v.weight", true);
                ly.wo       = upload_mat_from(model, p + "attn_output.weight", true);
                ly.d_q_norm = upload_f32_from(model, p + "attn_q_norm.weight");
                ly.d_k_norm = upload_f32_from(model, p + "attn_k_norm.weight");
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_k_cache, (size_t)opt.max_ctx * H_kv * d_head * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_v_cache, (size_t)opt.max_ctx * H_kv * d_head * sizeof(half)));
            }
            ly.d_router       = upload_f32_from(model, p + "ffn_gate_inp.weight");
            ly.d_shexp_gate_w = upload_f32_from(model, p + "ffn_gate_inp_shexp.weight");
            ly.sh_gate        = upload_mat_from(model, p + "ffn_gate_shexp.weight", true);
            ly.sh_up          = upload_mat_from(model, p + "ffn_up_shexp.weight", true);
            ly.sh_down        = upload_mat_from(model, p + "ffn_down_shexp.weight", true);
            cudaSetDevice(dev_fast);
            YOGO_CUDA_CHECK(cudaMalloc(&ly.d_exp_grav_b, (size_t)E * 4));
            YOGO_CUDA_CHECK(cudaMemset(ly.d_exp_grav_b, 0, (size_t)E * 4));
            if (il % 15 == 0 || il == L - 1) printf("  loaded layer %d/%d\n", il + 1, L);
        }
        printf("[QWEN35] Dense trunk uploaded: %.2f GiB on GPU %d\n", dense_vram_bytes / (1024.0*1024.0*1024.0), dev_fast);

        // Optional Native MTP Layer
        if (opt.mtp_k > 0 && !mtp_dense_gguf.empty() && !mtp_pg24_path.empty()) {
            GGUFModel mgg;
            if (mgg.load_gguf(mtp_dense_gguf, false)) {
                mtp_ly.is_recr = false;
                mtp_eh_proj        = upload_mat_from(mgg, "mtp.eh_proj.weight", true);
                d_mtp_enorm        = upload_f32_from(mgg, "mtp.enorm.weight");
                d_mtp_hnorm        = upload_f32_from(mgg, "mtp.hnorm.weight");
                d_mtp_head_norm    = upload_f32_from(mgg, "mtp.shared_head_norm.weight");
                mtp_ly.d_attn_norm      = upload_f32_from(mgg, "mtp.attn_norm.weight");
                mtp_ly.d_post_attn_norm = upload_f32_from(mgg, "mtp.post_attention_norm.weight");
                mtp_ly.wq          = upload_mat_from(mgg, "mtp.attn_q.weight", true);
                mtp_ly.wk          = upload_mat_from(mgg, "mtp.attn_k.weight", true);
                mtp_ly.wv          = upload_mat_from(mgg, "mtp.attn_v.weight", true);
                mtp_ly.wo          = upload_mat_from(mgg, "mtp.attn_output.weight", true);
                mtp_ly.d_q_norm    = upload_f32_from(mgg, "mtp.attn_q_norm.weight");
                mtp_ly.d_k_norm    = upload_f32_from(mgg, "mtp.attn_k_norm.weight");
                mtp_ly.d_router    = upload_f32_from(mgg, "mtp.ffn_gate_inp.weight");
                mtp_ly.d_shexp_gate_w = upload_f32_from(mgg, "mtp.ffn_gate_inp_shexp.weight");
                mtp_ly.sh_gate     = upload_mat_from(mgg, "mtp.ffn_gate_shexp.weight", true);
                mtp_ly.sh_up       = upload_mat_from(mgg, "mtp.ffn_up_shexp.weight", true);
                mtp_ly.sh_down     = upload_mat_from(mgg, "mtp.ffn_down_shexp.weight", true);
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&mtp_ly.d_k_cache, (size_t)opt.max_ctx * H_kv * d_head * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&mtp_ly.d_v_cache, (size_t)opt.max_ctx * H_kv * d_head * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_eh,  (size_t)2 * D * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_cur, (size_t)D * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_h0,  (size_t)D * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_h1,  (size_t)D * 4));

                FILE* fm = fopen(mtp_pg24_path.c_str(), "rb");
                if (fm) {
                    YogoPG24Header mh{}; fread(&mh, sizeof(mh), 1, fm);
                    _fseeki64(fm, (long long)mh.data_offset, SEEK_SET);
                    mtp_pg24_ram.resize((size_t)E * SL::SLOT_BYTES);
                    fread(mtp_pg24_ram.data(), SL::SLOT_BYTES, (size_t)E, fm);
                    fclose(fm);
                    mtp_loaded = true;
                    printf("[QWEN35] Native MTP loaded: 512 P-G24 experts (%.2f GiB RAM)\n",
                           mtp_pg24_ram.size() / (1024.0*1024.0*1024.0));
                }
            }
        }

        // Scratch & P-G24 tables
        g24_cpu_tbl.init();
        cudaSetDevice(dev_fast);
        g24_fast.init_on_current_device(g24_cpu_tbl);
        alloc_pg24_batch(pg24_fast_b, dev_fast);
        if (dev_vault >= 0) {
            cudaSetDevice(dev_vault);
            g24_vault.init_on_current_device(g24_cpu_tbl);
            alloc_pg24_batch(pg24_vault_b, dev_vault);
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaMalloc(&dv_xn, (size_t)TSD_MAX_B * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_y,  (size_t)TSD_MAX_B * D * 4));
        }

        cudaSetDevice(dev_fast);
        YOGO_CUDA_CHECK(cudaMalloc(&d_x,       (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_norm,    (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_proj,    (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_shexp,   (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_moe_out, (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_y_vault, (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_y_cpu,   (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qkv,     (size_t)TSD_MAX_B * conv_dim * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_z,       (size_t)TSD_MAX_B * d_inner * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_alpha,   (size_t)TSD_MAX_B * H_v * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_beta,    (size_t)TSD_MAX_B * H_v * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_g_val,   (size_t)H_v * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_b_val,   (size_t)H_v * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_gdn_o,   (size_t)TSD_MAX_B * d_inner * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_q_full,  (size_t)TSD_MAX_B * H_q * d_head * 2 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_q,       (size_t)TSD_MAX_B * H_q * d_head * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_gate,    (size_t)TSD_MAX_B * H_q * d_head * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_k,       (size_t)TSD_MAX_B * H_kv * d_head * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_v,       (size_t)TSD_MAX_B * H_kv * d_head * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_attn_o,  (size_t)TSD_MAX_B * H_q * d_head * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_g,    (size_t)TSD_MAX_B * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_u,    (size_t)TSD_MAX_B * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_a,    (size_t)TSD_MAX_B * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_rlogits, (size_t)TSD_MAX_B * E * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_eids,    (size_t)TSD_MAX_B * K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ew,      (size_t)TSD_MAX_B * K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_logits,  (size_t)TSD_MAX_B * V * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_h_last,  (size_t)D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_h_batch, (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_top_val, (size_t)TSD_MAX_B * 32 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_top_id,  (size_t)TSD_MAX_B * 32 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_grav_prot, 4));
        YOGO_CUDA_CHECK(cudaMemset(d_grav_prot, 0, 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qx,  16384));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qs,  (16384 / 32) * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qxb, (size_t)TSD_MAX_B * 16384));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qsb, (size_t)TSD_MAX_B * (16384 / 32) * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_step, (size_t)TSD_MAX_K * gdn_cnt * 10368 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_conv, (size_t)TSD_MAX_K * gdn_cnt * conv_dim * 3 * 4));

        YOGO_CUDA_CHECK(cudaMallocHost(&h_eids,    (size_t)TSD_MAX_B * K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_ew,      (size_t)TSD_MAX_B * K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_xn_pin,  (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_y_vault, (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_y_cpu,   (size_t)TSD_MAX_B * D * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_swap_ev, SL::SLOT_BYTES));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_swap_ad, SL::SLOT_BYTES));

        cpu_fwht_tmp.resize(D);
        cpu_g.resize((size_t)80 * F_exp);
        cpu_u.resize((size_t)80 * F_exp);
        cpu_a_f32.resize((size_t)80 * F_exp);
        cpu_d_b.resize((size_t)80 * D);
        cpu_tmp_g.resize(F_exp);
        cpu_tmp_u.resize(F_exp);
        cpu_x8_b.resize((size_t)TSD_MAX_B * (SL::GU_KPAD + 16));
        cpu_a8.resize((size_t)80 * (SL::DN_KPAD + 16));

        // Load P-G24 experts across GPU 0 + GPU 1 + RAM (Zero-NVMe!)
        FILE* fp = fopen(pg24_path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "[QWEN35] Cannot open %s\n", pg24_path.c_str()); return false; }
        YogoPG24Header ph{}; fread(&ph, sizeof(ph), 1, fp);
        if (memcmp(ph.magic, "YOGOPG24", 8) != 0 || ph.slot_bytes != SL::SLOT_BYTES) {
            fprintf(stderr, "[QWEN35] Invalid Qwen3.5 PG24 header (slot_bytes=%llu expected %zu)\n",
                    (unsigned long long)ph.slot_bytes, SL::SLOT_BYTES);
            fclose(fp); return false;
        }
        int total_exps = L * E;
        // Safe auto-sizing when --dyn-gb / --vault-gb omitted (< 0)
        // (Dense trunk, KV cache, GDN states, and all scratch buffers are already allocated!)
        double dyn_gb_eff = opt.dyn_gb;
        if (dyn_gb_eff < 0.0) {
            size_t fb = 0, tb = 0; cudaSetDevice(dev_fast); cudaMemGetInfo(&fb, &tb);
            dyn_gb_eff = std::max(0.0, fb / (1024.0*1024.0*1024.0) - 0.65);
        }
        double vault_gb_eff = opt.vault_gb;
        if (dev_vault >= 0 && vault_gb_eff < 0.0) {
            size_t fb = 0, tb = 0; cudaSetDevice(dev_vault); cudaMemGetInfo(&fb, &tb);
            vault_gb_eff = std::max(0.0, fb / (1024.0*1024.0*1024.0) - 0.35);
        }
        dyn_cap   = std::max(0, std::min(total_exps, (int)((dyn_gb_eff * 1024.0 * 1024.0 * 1024.0) / SL::SLOT_BYTES)));
        vault_cap = (dev_vault >= 0) ? std::max(0, std::min(total_exps - dyn_cap, (int)((vault_gb_eff * 1024.0 * 1024.0 * 1024.0) / SL::SLOT_BYTES))) : 0;
        int ram_cap = total_exps - dyn_cap - vault_cap;

        printf("[QWEN35] Tier Plan (%d experts, %.3f MiB/exp, VRAM = %d = %.1f%%):\n",
               total_exps, SL::SLOT_BYTES / (1024.0*1024.0), dyn_cap + vault_cap, 100.0 * (dyn_cap + vault_cap) / total_exps);
        printf("  Tier 1 Dyn   (GPU %d): %5d P-G24 (%.2f GiB)\n", dev_fast, dyn_cap, (double)dyn_cap * SL::SLOT_BYTES / (1024.0*1024.0*1024.0));
        if (dev_vault >= 0)
            printf("  Tier 2 Vault (GPU %d): %5d P-G24 (%.2f GiB)\n", dev_vault, vault_cap, (double)vault_cap * SL::SLOT_BYTES / (1024.0*1024.0*1024.0));
        printf("  Tier 3 RAM Pool      : %5d P-G24 (%.2f GiB) [ZERO-NVME LOCKED]\n", ram_cap, (double)ram_cap * SL::SLOT_BYTES / (1024.0*1024.0*1024.0));
        fflush(stdout);

        cudaSetDevice(dev_fast);
        if (dyn_cap > 0) YOGO_CUDA_CHECK(cudaMalloc(&d_dyn_pool, (size_t)dyn_cap * SL::SLOT_BYTES));
        if (vault_cap > 0 && dev_vault >= 0) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaMalloc(&d_vault_pool, (size_t)vault_cap * SL::SLOT_BYTES));
        }

        dyn_slot.assign(total_exps, -1);
        vault_slot.assign(total_exps, -1);
        ram_ptr.assign(total_exps, nullptr);

        // Allocate RAM in 256-expert slabs for reliable Windows virtual memory allocation
        int per_slab = 256;
        int ram_alloc = 0;
        std::vector<uint8_t*> free_ram_ptrs;
        free_ram_ptrs.reserve(ram_cap);
        while (ram_alloc < ram_cap) {
            int cnt = std::min(per_slab, ram_cap - ram_alloc);
            uint8_t* slab = (uint8_t*)_aligned_malloc((size_t)cnt * SL::SLOT_BYTES, 4096);
            if (!slab) { fprintf(stderr, "[QWEN35] OOM allocating RAM slab at %d/%d!\n", ram_alloc, ram_cap); fclose(fp); return false; }
            ram_slabs.push_back(slab);
            for (int i = 0; i < cnt; ++i) free_ram_ptrs.push_back(slab + (size_t)i * SL::SLOT_BYTES);
            ram_alloc += cnt;
        }

        // Uniform initial placement across layers (exact remainder distribution so r_cur == ram_cap!)
        int dyn_per_l   = dyn_cap / L,   dyn_rem   = dyn_cap % L;
        int vault_per_l = vault_cap / L, vault_rem = vault_cap % L;
        int d_cur = 0, v_cur = 0, r_cur = 0;
        _fseeki64(fp, (long long)ph.data_offset, SEEK_SET);
        auto tl0 = std::chrono::steady_clock::now();
        for (int ml = 0; ml < L; ++ml) {
            int d_need = dyn_per_l   + (ml < dyn_rem   ? 1 : 0);
            int v_need = vault_per_l + (ml < vault_rem ? 1 : 0);
            for (int e = 0; e < E; ++e) {
                int idx = ml * E + e;
                if (e < d_need && d_cur < dyn_cap) {
                    fread(h_swap_ad, SL::SLOT_BYTES, 1, fp);
                    cudaSetDevice(dev_fast);
                    YOGO_CUDA_CHECK(cudaMemcpy(d_dyn_pool + (size_t)d_cur * SL::SLOT_BYTES, h_swap_ad, SL::SLOT_BYTES, cudaMemcpyHostToDevice));
                    dyn_slot[idx] = d_cur++;
                } else if (e < d_need + v_need && v_cur < vault_cap) {
                    fread(h_swap_ad, SL::SLOT_BYTES, 1, fp);
                    cudaSetDevice(dev_vault);
                    YOGO_CUDA_CHECK(cudaMemcpy(d_vault_pool + (size_t)v_cur * SL::SLOT_BYTES, h_swap_ad, SL::SLOT_BYTES, cudaMemcpyHostToDevice));
                    vault_slot[idx] = v_cur++;
                } else {
                    uint8_t* dst = free_ram_ptrs[r_cur++];
                    fread(dst, SL::SLOT_BYTES, 1, fp);
                    ram_ptr[idx] = dst;
                }
            }
            if ((ml + 1) % 10 == 0 || ml == L - 1) {
                printf("  preloaded layer %2d/%d (%.1fs)\n", ml + 1, L,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count());
                fflush(stdout);
            }
        }
        fclose(fp);
        cudaSetDevice(dev_fast);

        int hw = std::max(2, (int)std::thread::hardware_concurrency());
        start_pool(std::max(1, hw - 2));
        sieve_hard.assign(total_exps, 0.0);
        sieve_soft.assign(total_exps, 0.0);
        session_hard.assign(total_exps, 0.0);
        reset_state();
        capture_graphs();
        return true;
    }

    void capture_graphs() {
        cudaSetDevice(dev_fast);
        cudaStreamSynchronize(st_fast);
        for (int B = 1; B <= 4; ++B) {
            for (int il = 0; il < L; ++il) {
                const auto& ly = layers[il];
                if (ly.is_recr) {
                    cudaGraph_t g = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_attn_norm, d_norm, D, rms_eps);
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wqkv,    d_norm, d_qkv,   B);
                    gemm_batch(ly.wgate,   d_norm, d_z,     B);
                    gemm_batch(ly.w_alpha, d_norm, d_alpha, B);
                    gemm_batch(ly.w_beta,  d_norm, d_beta,  B);
                    int gi = gdn_idx_map[il];
                    dim3 gdn_grid(H_v, 16), gdn_blk(32, 8);
                    for (int b = 0; b < B; ++b) {
                        float* qkv_b = d_qkv + (size_t)b * conv_dim;
                        qwen35_gdn_conv_silu_kernel<<<(conv_dim + 255) / 256, 256, 0, st_fast>>>(
                            qkv_b, ly.d_conv_state, ly.d_conv1d, qkv_b, conv_dim);
                        qwen35_gdn_l2norm_qk_kernel<<<dim3(H_k * 2, 1), 128, 0, st_fast>>>(qkv_b, conv_dim, H_k, rms_eps);
                        qwen35_gdn_gate_beta_kernel<<<1, H_v, 0, st_fast>>>(
                            d_alpha + (size_t)b * H_v, d_beta + (size_t)b * H_v, ly.d_ssm_dt, ly.d_ssm_a, d_g_val, d_b_val, H_v);
                        if (B > 1 && b + 1 < B) {
                            float* sp = d_tsd_step + ((size_t)b * gdn_cnt + gi) * 10368;
                            float* cp = d_tsd_conv + ((size_t)b * gdn_cnt + gi) * ((size_t)conv_dim * 3);
                            qwen35_save_gdn_step_kernel<<<(conv_dim * 3 + 255) / 256, 256, 0, st_fast>>>(
                                qkv_b, d_g_val, d_b_val, ly.d_conv_state, sp, cp, conv_dim);
                        }
                        qwen35_gdn_step_kernel<<<gdn_grid, gdn_blk, 0, st_fast>>>(
                            qkv_b, qkv_b + 2048, qkv_b + 4096, d_g_val, d_b_val, ly.d_gdn_state, d_gdn_o + (size_t)b * d_inner, H_k);
                    }
                    qwen35_gdn_norm_gated_kernel<<<dim3(H_v, B), 128, 0, st_fast>>>(d_gdn_o, d_z, ly.d_ssm_norm, d_gdn_o, d_inner, rms_eps);
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.ssm_out, d_gdn_o, d_proj, B);
                    glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_x, d_proj, B * D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_post_attn_norm, d_norm, D, rms_eps);
                    f32_gemm_batch(ly.d_router, d_norm, d_rlogits, E, D, B);
                    qwen35_router_topk10_softmax_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                        d_rlogits, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used);
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids,   d_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,     d_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, (size_t)B * D * 4,      cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &g));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&gdn_pre_graphs[B][il], g, nullptr, nullptr, 0));
                    cudaGraphDestroy(g);
                } else {
                    cudaGraph_t gp = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_attn_norm, d_norm, D, rms_eps);
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wq, d_norm, d_q_full, B);
                    gemm_batch(ly.wk, d_norm, d_k,      B);
                    gemm_batch(ly.wv, d_norm, d_v,      B);
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gp));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&gqa_pre_graphs[B][il], gp, nullptr, nullptr, 0));
                    cudaGraphDestroy(gp);

                    cudaGraph_t gt = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wo, d_attn_o, d_proj, B);
                    glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_x, d_proj, B * D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_post_attn_norm, d_norm, D, rms_eps);
                    f32_gemm_batch(ly.d_router, d_norm, d_rlogits, E, D, B);
                    qwen35_router_topk10_softmax_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                        d_rlogits, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used);
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids,   d_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,     d_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, (size_t)B * D * 4,      cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gt));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&gqa_tail_graphs[B][il], gt, nullptr, nullptr, 0));
                    cudaGraphDestroy(gt);
                }
                cudaGraph_t gs = nullptr;
                YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_gate, d_norm, d_ff_g, B);
                gemm_batch(ly.sh_up,   d_norm, d_ff_u, B);
                qwen35_swiglu_kernel<<<(B * F_exp + 255) / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, B * F_exp);
                last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_down, d_ff_a, d_shexp, B);
                YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gs));
                YOGO_CUDA_CHECK(cudaGraphInstantiate(&shexp_graphs[B][il], gs, nullptr, nullptr, 0));
                cudaGraphDestroy(gs);
            }
        }
        graphs_ready = true;
        printf("[QWEN35] Captured 60-layer dense+router CUDA graphs for B=1..4!\n");
        fflush(stdout);
    }

    void reset_state() {
        cudaSetDevice(dev_fast);
        for (auto& ly : layers) {
            if (ly.is_recr) {
                cudaMemset(ly.d_conv_state, 0, (size_t)conv_dim * 3 * 4);
                cudaMemset(ly.d_gdn_state,  0, (size_t)H_v * d_state * d_state * 4);
            }
        }
    }

    void update_router_gravity(float delta) {
        cudaSetDevice(dev_fast);
        int32_t pk = (delta != 0.0f) ? std::max(0, std::min(K_used, sieve_protect)) : 0;
        YOGO_CUDA_CHECK(cudaMemcpy(d_grav_prot, &pk, 4, cudaMemcpyHostToDevice));
        std::vector<float> tmp(E);
        int nv = 0;
        for (int ml = 0; ml < L; ++ml) {
            for (int e = 0; e < E; ++e) {
                int idx = ml * E + e;
                bool in_vram = (dyn_slot[idx] >= 0 || vault_slot[idx] >= 0);
                if (in_vram) nv++;
                tmp[e] = (delta != 0.0f && in_vram) ? delta : 0.0f;
            }
            YOGO_CUDA_CHECK(cudaMemcpy(layers[ml].d_exp_grav_b, tmp.data(), (size_t)E * 4, cudaMemcpyHostToDevice));
        }
        if (delta != 0.0f) {
            printf("[QWEN35-GRAV] +%.3f pre-softmax logit gravity on %d VRAM experts (Top-%d protected)\n", delta, nv, pk);
            fflush(stdout);
        }
    }

    void reset_sieve() {
        active_gravity = 0.0f;
        update_router_gravity(0.0f);
        std::fill(sieve_hard.begin(), sieve_hard.end(), 0.0);
        std::fill(sieve_soft.begin(), sieve_soft.end(), 0.0);
    }

    void apply_prompt_sieve(float w_hard = 0.70f, float w_soft = 0.30f) {
        if (!enable_sieve) return;
        int Vcap = dyn_cap + vault_cap;
        if (Vcap <= 0) return;
        auto t0 = std::chrono::steady_clock::now();
        int total = L * E;
        std::vector<float> score(total, 0.0f);
        for (int ml = 0; ml < L; ++ml) {
            double sh = 0.0, ss = 0.0;
            for (int e = 0; e < E; ++e) { sh += sieve_hard[(size_t)ml * E + e]; ss += sieve_soft[(size_t)ml * E + e]; }
            for (int e = 0; e < E; ++e) {
                size_t idx = (size_t)ml * E + e;
                double hn = (sh > 1e-12) ? (sieve_hard[idx] / sh) : 0.0;
                double sn = (ss > 1e-12) ? (sieve_soft[idx] / ss) : 0.0;
                score[idx] = (float)(w_hard * hn + w_soft * sn);
            }
        }
        std::vector<int> ord(total);
        std::iota(ord.begin(), ord.end(), 0);
        std::nth_element(ord.begin(), ord.begin() + Vcap, ord.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::vector<uint8_t> want(total, 0);
        for (int i = 0; i < Vcap; ++i) want[ord[i]] = 1;

        std::vector<int> add_v, ev_v;
        for (int idx = 0; idx < total; ++idx) {
            bool inv = (dyn_slot[idx] >= 0 || vault_slot[idx] >= 0);
            if (want[idx] && !inv && ram_ptr[idx]) add_v.push_back(idx);
            else if (!want[idx] && inv) ev_v.push_back(idx);
        }
        std::sort(add_v.begin(), add_v.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::sort(ev_v.begin(), ev_v.end(), [&](int a, int b) {
            bool da = (dyn_slot[a] >= 0), db = (dyn_slot[b] >= 0);
            if (da != db) return da > db;
            return score[a] < score[b];
        });
        cudaSetDevice(dev_fast); cudaStreamSynchronize(st_fast);
        if (dev_vault >= 0) { cudaSetDevice(dev_vault); cudaStreamSynchronize(st_vault); }

        size_t m = std::min(add_v.size(), ev_v.size());
        for (size_t i = 0; i < m; ++i) {
            int a = ev_v[i], b = add_v[i];
            bool is_dyn = (dyn_slot[a] >= 0);
            int slot = is_dyn ? dyn_slot[a] : vault_slot[a];
            uint8_t* vptr = is_dyn ? (d_dyn_pool + (size_t)slot * SL::SLOT_BYTES) : (d_vault_pool + (size_t)slot * SL::SLOT_BYTES);
            int vdev = is_dyn ? dev_fast : dev_vault;
            uint8_t* rptr = ram_ptr[b];
            memcpy(h_swap_ad, rptr, SL::SLOT_BYTES);
            cudaSetDevice(vdev);
            YOGO_CUDA_CHECK(cudaMemcpy(h_swap_ev, vptr, SL::SLOT_BYTES, cudaMemcpyDeviceToHost));
            YOGO_CUDA_CHECK(cudaMemcpy(vptr, h_swap_ad, SL::SLOT_BYTES, cudaMemcpyHostToDevice));
            memcpy(rptr, h_swap_ev, SL::SLOT_BYTES);
            ram_ptr[a] = rptr; ram_ptr[b] = nullptr;
            if (is_dyn) { dyn_slot[a] = -1; dyn_slot[b] = slot; }
            else        { vault_slot[a] = -1; vault_slot[b] = slot; }
        }
        cudaSetDevice(dev_fast);
        if (sieve_gravity != 0.0f) update_router_gravity(sieve_gravity);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[QWEN35-SIEVE] Carved %zu/%d VRAM experts (0 NVMe!) in %.2fs\n", m, Vcap, dt);
        fflush(stdout);
    }

    void save_gdn_ckpt() {
        cudaSetDevice(dev_fast);
        for (auto& ly : layers) {
            if (ly.is_recr) {
                cudaMemcpyAsync(ly.d_conv_ckpt, ly.d_conv_state, (size_t)conv_dim * 3 * 4, cudaMemcpyDeviceToDevice, st_fast);
                cudaMemcpyAsync(ly.d_gdn_ckpt,  ly.d_gdn_state,  (size_t)H_v * d_state * d_state * 4, cudaMemcpyDeviceToDevice, st_fast);
            }
        }
    }

    void replay_gdn_to(int a) {
        cudaSetDevice(dev_fast);
        dim3 grid(H_v, 16), blk(32, 8);
        for (int il = 0; il < L; ++il) {
            auto& ly = layers[il];
            if (!ly.is_recr) continue;
            int gi = gdn_idx_map[il];
            // Restore conv from saved snapshot at step `a`!
            const float* csrc = d_tsd_conv + ((size_t)a * gdn_cnt + gi) * ((size_t)conv_dim * 3);
            cudaMemcpyAsync(ly.d_conv_state, csrc, (size_t)conv_dim * 3 * 4, cudaMemcpyDeviceToDevice, st_fast);
            // Restore GDN state from ckpt & replay exact steps 0..a!
            cudaMemcpyAsync(ly.d_gdn_state, ly.d_gdn_ckpt, (size_t)H_v * d_state * d_state * 4, cudaMemcpyDeviceToDevice, st_fast);
            for (int b = 0; b <= a; ++b) {
                const float* sp = d_tsd_step + ((size_t)b * gdn_cnt + gi) * 10368;
                qwen35_gdn_step_kernel<<<grid, blk, 0, st_fast>>>(
                    sp, sp, sp + 2048, sp + 10240, sp + 10304, ly.d_gdn_state, nullptr, H_k);
            }
        }
    }

    // Unified Exact Batched Forward (B = 1..5): handles prefill, B=1 decode, AND MTP verify!
    void forward_batch(const int* token_ids, int B, int pos_start, int* out_toks, bool compute_logits = true, bool save_spec = false) {
        auto t0 = std::chrono::steady_clock::now();
        cudaSetDevice(dev_fast);

        // Upload B embeddings from host Q8_0
        std::vector<float> h_emb((size_t)B * D);
        size_t row_bytes = (size_t)(D / 32) * 34;
        for (int b = 0; b < B; ++b) {
            dequant_q8_0_row_host(h_tok_embd_q8.data() + (size_t)token_ids[b] * row_bytes, D, h_emb.data() + (size_t)b * D);
        }
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_x, h_emb.data(), (size_t)B * D * 4, cudaMemcpyHostToDevice, st_fast));

        const uint8_t* v_ptrs_b[8][12]; float v_w_b[8][12]; int n_v_b[8];
        const uint8_t* f_ptrs_b[8][12]; float f_w_b[8][12]; int n_f_b[8];
        int ram_map[512], ram_exp_idx[80], ram_exp_nt[80], ram_exp_tok[80][8], ram_exp_pair[80][8];
        float ram_exp_w[80][8];
        int n_ram_b[8];
        uint8_t seen[512];

        const bool use_graph = (graphs_ready && B >= 1 && B <= 4);
        for (int il = 0; il < L; ++il) {
            const auto& ly = layers[il];

            // 1+2. Attention / Gated DeltaNet + Router (100% CUDA-graphed for B=1..4!)
            if (use_graph && ly.is_recr) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(gdn_pre_graphs[B][il], st_fast));
                cudaStreamSynchronize(st_fast);
            } else if (use_graph && !ly.is_recr) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(gqa_pre_graphs[B][il], st_fast));
                qwen35_gqa_prep_kv_kernel<<<dim3(H_q + H_kv, B), 256, 0, st_fast>>>(
                    d_q_full, d_k, d_v, ly.d_q_norm, ly.d_k_norm, d_q, d_gate, ly.d_k_cache, ly.d_v_cache,
                    pos_start, H_q, H_kv, d_head, rope_dims, rope_base, rms_eps);
                qwen35_gqa_attn_gated_kernel<<<dim3(H_q, B), 256, 0, st_fast>>>(
                    d_q, d_gate, ly.d_k_cache, ly.d_v_cache, d_attn_o, pos_start, H_q, H_kv, d_head, 1.0f / sqrtf((float)d_head));
                YOGO_CUDA_CHECK(cudaGraphLaunch(gqa_tail_graphs[B][il], st_fast));
                cudaStreamSynchronize(st_fast);
            } else {
                glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_attn_norm, d_norm, D, rms_eps);
                if (ly.is_recr) {
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wqkv,    d_norm, d_qkv,   B);
                    gemm_batch(ly.wgate,   d_norm, d_z,     B);
                    gemm_batch(ly.w_alpha, d_norm, d_alpha, B);
                    gemm_batch(ly.w_beta,  d_norm, d_beta,  B);

                    int gi = gdn_idx_map[il];
                    dim3 gdn_grid(H_v, 16), gdn_blk(32, 8);
                    for (int b = 0; b < B; ++b) {
                        float* qkv_b = d_qkv + (size_t)b * conv_dim;
                        qwen35_gdn_conv_silu_kernel<<<(conv_dim + 255) / 256, 256, 0, st_fast>>>(
                            qkv_b, ly.d_conv_state, ly.d_conv1d, qkv_b, conv_dim);
                        qwen35_gdn_l2norm_qk_kernel<<<dim3(H_k * 2, 1), 128, 0, st_fast>>>(qkv_b, conv_dim, H_k, rms_eps);
                        qwen35_gdn_gate_beta_kernel<<<1, H_v, 0, st_fast>>>(
                            d_alpha + (size_t)b * H_v, d_beta + (size_t)b * H_v, ly.d_ssm_dt, ly.d_ssm_a, d_g_val, d_b_val, H_v);
                        if (save_spec && b + 1 < B) {
                            float* sp = d_tsd_step + ((size_t)b * gdn_cnt + gi) * 10368;
                            float* cp = d_tsd_conv + ((size_t)b * gdn_cnt + gi) * ((size_t)conv_dim * 3);
                            qwen35_save_gdn_step_kernel<<<(conv_dim * 3 + 255) / 256, 256, 0, st_fast>>>(
                                qkv_b, d_g_val, d_b_val, ly.d_conv_state, sp, cp, conv_dim);
                        }
                        qwen35_gdn_step_kernel<<<gdn_grid, gdn_blk, 0, st_fast>>>(
                            qkv_b, qkv_b + 2048, qkv_b + 4096, d_g_val, d_b_val, ly.d_gdn_state, d_gdn_o + (size_t)b * d_inner, H_k);
                    }
                    qwen35_gdn_norm_gated_kernel<<<dim3(H_v, B), 128, 0, st_fast>>>(d_gdn_o, d_z, ly.d_ssm_norm, d_gdn_o, d_inner, rms_eps);
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.ssm_out, d_gdn_o, d_proj, B);
                } else {
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wq, d_norm, d_q_full, B);
                    gemm_batch(ly.wk, d_norm, d_k,      B);
                    gemm_batch(ly.wv, d_norm, d_v,      B);
                    qwen35_gqa_prep_kv_kernel<<<dim3(H_q + H_kv, B), 256, 0, st_fast>>>(
                        d_q_full, d_k, d_v, ly.d_q_norm, ly.d_k_norm, d_q, d_gate, ly.d_k_cache, ly.d_v_cache,
                        pos_start, H_q, H_kv, d_head, rope_dims, rope_base, rms_eps);
                    qwen35_gqa_attn_gated_kernel<<<dim3(H_q, B), 256, 0, st_fast>>>(
                        d_q, d_gate, ly.d_k_cache, ly.d_v_cache, d_attn_o, pos_start, H_q, H_kv, d_head, 1.0f / sqrtf((float)d_head));
                    last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                    gemm_batch(ly.wo, d_attn_o, d_proj, B);
                }
                glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_x, d_proj, B * D);

                // 2. Post-attention norm + 512-expert Softmax Router
                glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, ly.d_post_attn_norm, d_norm, D, rms_eps);
                f32_gemm_batch(ly.d_router, d_norm, d_rlogits, E, D, B);
                qwen35_router_topk10_softmax_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                    d_rlogits, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used);
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids,   d_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,     d_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, (size_t)B * D * 4,      cudaMemcpyDeviceToHost, st_fast));
                cudaStreamSynchronize(st_fast);
            }

            // Optional Prompt Sieve recording during prefill
            if (enable_sieve && sieve_recording) {
                std::vector<float> rl((size_t)B * E);
                YOGO_CUDA_CHECK(cudaMemcpy(rl.data(), d_rlogits, (size_t)B * E * 4, cudaMemcpyDeviceToHost));
                for (int b = 0; b < B; ++b) {
                    const float* r = rl.data() + (size_t)b * E;
                    float mx = r[0]; for (int e = 1; e < E; ++e) if (r[e] > mx) mx = r[e];
                    double es = 0.0; std::vector<double> ps(E);
                    for (int e = 0; e < E; ++e) { ps[e] = exp((double)(r[e] - mx)); es += ps[e]; }
                    double inv = 1.0 / std::max(1e-12, es);
                    for (int e = 0; e < E; ++e) sieve_soft[(size_t)il * E + e] += ps[e] * inv;
                    for (int k = 0; k < K_used; ++k) sieve_hard[(size_t)il * E + h_eids[b * K_used + k]] += h_ew[b * K_used + k];
                }
            }

            // 3. Deduplicate & classify experts across GPU 1 Vault, GPU 0 Dyn, CPU RAM
            memset(seen, 0, sizeof(seen));
            for (int e = 0; e < E; ++e) ram_map[e] = -1;
            int n_uniq_ram = 0, n_ram_pairs = 0, tot_vault = 0;
            for (int b = 0; b < B; ++b) {
                n_v_b[b] = 0; n_f_b[b] = 0; n_ram_b[b] = 0;
                const int32_t* eb = h_eids + b * K_used;
                const float*   wb = h_ew   + b * K_used;
                if (session_rec_active) {
                    for (int k = 0; k < K_used; ++k) session_hard[(size_t)il * E + eb[k]] += wb[k];
                }
                for (int k = 0; k < K_used; ++k) {
                    int eid = eb[k];
                    int idx = il * E + eid;
                    if (vault_slot[idx] >= 0 && dev_vault >= 0) {
                        v_ptrs_b[b][n_v_b[b]] = d_vault_pool + (size_t)vault_slot[idx] * SL::SLOT_BYTES;
                        v_w_b[b][n_v_b[b]]    = wb[k];
                        n_v_b[b]++; tot_vault++;
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_vault++; }
                    } else if (dyn_slot[idx] >= 0) {
                        f_ptrs_b[b][n_f_b[b]] = d_dyn_pool + (size_t)dyn_slot[idx] * SL::SLOT_BYTES;
                        f_w_b[b][n_f_b[b]]    = wb[k];
                        n_f_b[b]++;
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_dyn++; }
                    } else if (ram_ptr[idx] != nullptr) {
                        int u = ram_map[eid];
                        if (u < 0) {
                            u = n_uniq_ram++;
                            ram_map[eid] = u;
                            ram_exp_idx[u] = idx;
                            ram_exp_nt[u] = 0;
                            stats.misses_ram++;
                        }
                        int pu = ram_exp_nt[u]++;
                        int p  = n_ram_pairs++;
                        ram_exp_tok[u][pu]  = b;
                        ram_exp_w[u][pu]    = wb[k];
                        ram_exp_pair[u][pu] = p;
                        n_ram_b[b]++;
                    }
                }
            }

            // 3a. Launch GPU 1 Vault (RTX 3060) asynchronously!
            if (tot_vault > 0 && dev_vault >= 0) {
                cudaSetDevice(dev_vault);
                YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn, h_xn_pin, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_vault));
                auto* hm = pg24_vault_b.h_meta;
                const uint8_t* plist[80]; int vu = 0, vp = 0, vmax_nt = 1;
                for (int b = 0; b < B; ++b) {
                    hm->b_cnt[b] = 0;
                    for (int j = 0; j < n_v_b[b]; ++j) {
                        const uint8_t* ptr = v_ptrs_b[b][j];
                        int u = -1; for (int q = 0; q < vu; ++q) if (plist[q] == ptr) { u = q; break; }
                        if (u < 0) { u = vu++; plist[u] = ptr; hm->exp_ptrs[u] = ptr; hm->u_nt[u] = 0; }
                        int t = hm->u_nt[u]++; if (t + 1 > vmax_nt) vmax_nt = t + 1;
                        int p = vp++; hm->u_tok[u][t] = (uint8_t)b; hm->u_pair[u][t] = (uint8_t)p;
                        int bc = hm->b_cnt[b]++; hm->b_pair[b][bc] = (uint8_t)p; hm->b_w[b][bc] = v_w_b[b][j];
                    }
                }
                YOGO_CUDA_CHECK(cudaMemcpyAsync(pg24_vault_b.d_meta, hm, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice, st_vault));
                int smem_nt = std::min(4, vmax_nt);
                float gmul = g24_cpu_tbl.g24_scale_mul;
                g24_fwht256_quant_i8_batch_kernel<<<B, 256, (D + 16) * 4, st_vault>>>(
                    dv_xn, pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, D, SL::GU_KPAD, g24_seed_r(il, 0));
                pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, vu), 256, (size_t)smem_nt * SL::GU_KPAD, st_vault>>>(
                    pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, g24_vault.d_p4, pg24_vault_b.d_meta,
                    SL::GATE_OFF, SL::GU_PLANE_SZ, SL::GU_SC_OFF, pg24_vault_b.d_g, F_exp, SL::GU_NOCT, gmul);
                pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, vu), 256, (size_t)smem_nt * SL::GU_KPAD, st_vault>>>(
                    pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, g24_vault.d_p4, pg24_vault_b.d_meta,
                    SL::UP_OFF, SL::GU_PLANE_SZ, SL::GU_SC_OFF, pg24_vault_b.d_u, F_exp, SL::GU_NOCT, gmul);
                g24_mid_inv_swiglu_fwd_quant_kernel<<<vp, 256, (2 * F_exp + 16) * 4, st_vault>>>(
                    pg24_vault_b.d_g, pg24_vault_b.d_u, pg24_vault_b.d_ai8, pg24_vault_b.d_asc, pg24_vault_b.d_asum,
                    F_exp, SL::DN_KPAD, 0.0f, false, g24_seed_c(il, 0), g24_seed_c(il, 1), g24_seed_r(il, 2));
                pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3((D + 63) / 64, vu), 256, (size_t)smem_nt * SL::DN_KPAD, st_vault>>>(
                    pg24_vault_b.d_ai8, pg24_vault_b.d_asc, pg24_vault_b.d_asum, g24_vault.d_p4, pg24_vault_b.d_meta,
                    SL::DOWN_OFF, SL::DN_PLANE_SZ, SL::DN_SC_OFF, pg24_vault_b.d_d, D, SL::DN_NOCT, gmul);
                g24_weighted_inv_fwht256_batch_kernel<<<B, 256, D * 4, st_vault>>>(
                    pg24_vault_b.d_d, pg24_vault_b.d_meta, dv_y, D, g24_seed_c(il, 2));
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault, dv_y, (size_t)B * D * 4, cudaMemcpyDeviceToHost, st_vault));
                YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
                cudaStreamQuery(st_vault);
                cudaSetDevice(dev_fast);
            }

            // 3b. Launch GPU 0 Shared Expert (CUDA-graphed!) + Tier 1 Dyn asynchronously!
            if (use_graph) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(shexp_graphs[B][il], st_fast));
            } else {
                last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_gate, d_norm, d_ff_g, B);
                gemm_batch(ly.sh_up,   d_norm, d_ff_u, B);
                qwen35_swiglu_kernel<<<(B * F_exp + 255) / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, B * F_exp);
                last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_down, d_ff_a, d_shexp, B);
            }

            {
                auto* hm = pg24_fast_b.h_meta;
                const uint8_t* plist[80]; int fu = 0, fp = 0, fmax_nt = 1;
                for (int b = 0; b < B; ++b) {
                    hm->b_cnt[b] = 0;
                    for (int j = 0; j < n_f_b[b]; ++j) {
                        const uint8_t* ptr = f_ptrs_b[b][j];
                        int u = -1; for (int q = 0; q < fu; ++q) if (plist[q] == ptr) { u = q; break; }
                        if (u < 0) { u = fu++; plist[u] = ptr; hm->exp_ptrs[u] = ptr; hm->u_nt[u] = 0; }
                        int t = hm->u_nt[u]++; if (t + 1 > fmax_nt) fmax_nt = t + 1;
                        int p = fp++; hm->u_tok[u][t] = (uint8_t)b; hm->u_pair[u][t] = (uint8_t)p;
                        int bc = hm->b_cnt[b]++; hm->b_pair[b][bc] = (uint8_t)p; hm->b_w[b][bc] = f_w_b[b][j];
                    }
                }
                if (fu > 0) {
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(pg24_fast_b.d_meta, hm, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice, st_fast));
                    int smem_nt = std::min(4, fmax_nt);
                    float gmul = g24_cpu_tbl.g24_scale_mul;
                    g24_fwht256_quant_i8_batch_kernel<<<B, 256, (D + 16) * 4, st_fast>>>(
                        d_norm, pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, D, SL::GU_KPAD, g24_seed_r(il, 0));
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, fu), 256, (size_t)smem_nt * SL::GU_KPAD, st_fast>>>(
                        pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        SL::GATE_OFF, SL::GU_PLANE_SZ, SL::GU_SC_OFF, pg24_fast_b.d_g, F_exp, SL::GU_NOCT, gmul);
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, fu), 256, (size_t)smem_nt * SL::GU_KPAD, st_fast>>>(
                        pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        SL::UP_OFF, SL::GU_PLANE_SZ, SL::GU_SC_OFF, pg24_fast_b.d_u, F_exp, SL::GU_NOCT, gmul);
                    g24_mid_inv_swiglu_fwd_quant_kernel<<<fp, 256, (2 * F_exp + 16) * 4, st_fast>>>(
                        pg24_fast_b.d_g, pg24_fast_b.d_u, pg24_fast_b.d_ai8, pg24_fast_b.d_asc, pg24_fast_b.d_asum,
                        F_exp, SL::DN_KPAD, 0.0f, false, g24_seed_c(il, 0), g24_seed_c(il, 1), g24_seed_r(il, 2));
                    pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3((D + 63) / 64, fu), 256, (size_t)smem_nt * SL::DN_KPAD, st_fast>>>(
                        pg24_fast_b.d_ai8, pg24_fast_b.d_asc, pg24_fast_b.d_asum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        SL::DOWN_OFF, SL::DN_PLANE_SZ, SL::DN_SC_OFF, pg24_fast_b.d_d, D, SL::DN_NOCT, gmul);
                    g24_weighted_inv_fwht256_batch_kernel<<<B, 256, D * 4, st_fast>>>(
                        pg24_fast_b.d_d, pg24_fast_b.d_meta, d_moe_out, D, g24_seed_c(il, 2));
                } else {
                    cudaMemsetAsync(d_moe_out, 0, (size_t)B * D * 4, st_fast);
                }
                cudaStreamQuery(st_fast);
            }

            // 3c. Run CPU AVX2 P-G24 RAM experts CONCURRENTLY with both GPUs!
            if (n_uniq_ram > 0) {
                constexpr int GU_STRIDE = SL::GU_KPAD + 16;
                constexpr int DN_STRIDE = SL::DN_KPAD + 16;
                for (int b = 0; b < B; ++b) {
                    if (n_ram_b[b] > 0) {
                        cpu_fwht256_vec_pre(h_xn_pin + (size_t)b * D, cpu_fwht_tmp.data(), D, g24_cpu_tbl.sign_r_gu[il], true);
                        cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), D, cpu_x8_b.data() + (size_t)b * GU_STRIDE, GU_STRIDE, cpu_xsc_b[b], cpu_xsum_b[b]);
                    }
                }
                jobs.clear();
                int RCHUNK_GU = (n_uniq_ram <= 2) ? 128 : 256;
                for (int u = 0; u < n_uniq_ram; ++u) {
                    const uint8_t* bp = ram_ptr[ram_exp_idx[u]];
                    int nt = ram_exp_nt[u];
                    CpuJob jg{}, ju{};
                    jg.kind = 0; jg.mat_base = bp + SL::GATE_OFF; jg.psz = SL::GU_PLANE_SZ; jg.sc_off = SL::GU_SC_OFF; jg.n_oct = SL::GU_NOCT; jg.n_tok = nt;
                    ju.kind = 0; ju.mat_base = bp + SL::UP_OFF;   ju.psz = SL::GU_PLANE_SZ; ju.sc_off = SL::GU_SC_OFF; ju.n_oct = SL::GU_NOCT; ju.n_tok = nt;
                    for (int t = 0; t < nt; ++t) {
                        int tb = ram_exp_tok[u][t], p = ram_exp_pair[u][t];
                        jg.x8_ptrs[t] = cpu_x8_b.data() + (size_t)tb * GU_STRIDE; jg.xscs[t] = cpu_xsc_b[tb]; jg.xsums[t] = cpu_xsum_b[tb]; jg.y_ptrs[t] = cpu_g.data() + (size_t)p * F_exp;
                        ju.x8_ptrs[t] = cpu_x8_b.data() + (size_t)tb * GU_STRIDE; ju.xscs[t] = cpu_xsc_b[tb]; ju.xsums[t] = cpu_xsum_b[tb]; ju.y_ptrs[t] = cpu_u.data() + (size_t)p * F_exp;
                    }
                    for (int r0 = 0; r0 < F_exp; r0 += RCHUNK_GU) {
                        jg.r0 = r0; jg.r1 = std::min(F_exp, r0 + RCHUNK_GU);
                        ju.r0 = r0; ju.r1 = std::min(F_exp, r0 + RCHUNK_GU);
                        jobs.push_back(jg); jobs.push_back(ju);
                    }
                }
                run_jobs();
                for (int p = 0; p < n_ram_pairs; ++p) {
                    CpuJob jm{}; jm.kind = 1; jm.mid_ml = il; jm.mid_p = p; jobs.push_back(jm);
                }
                run_jobs();
                int RCHUNK_DN = (n_uniq_ram <= 2) ? 256 : 512;
                for (int u = 0; u < n_uniq_ram; ++u) {
                    const uint8_t* bd = ram_ptr[ram_exp_idx[u]] + SL::DOWN_OFF;
                    int nt = ram_exp_nt[u];
                    CpuJob jd{};
                    jd.kind = 0; jd.mat_base = bd; jd.psz = SL::DN_PLANE_SZ; jd.sc_off = SL::DN_SC_OFF; jd.n_oct = SL::DN_NOCT; jd.n_tok = nt;
                    for (int t = 0; t < nt; ++t) {
                        int p = ram_exp_pair[u][t];
                        jd.x8_ptrs[t] = cpu_a8.data() + (size_t)p * DN_STRIDE; jd.xscs[t] = cpu_a_sc[p]; jd.xsums[t] = cpu_a_sum[p]; jd.y_ptrs[t] = cpu_d_b.data() + (size_t)p * D;
                    }
                    for (int r0 = 0; r0 < D; r0 += RCHUNK_DN) {
                        jd.r0 = r0; jd.r1 = std::min(D, r0 + RCHUNK_DN); jobs.push_back(jd);
                    }
                }
                run_jobs();
                memset(h_y_cpu, 0, (size_t)B * D * 4);
                for (int u = 0; u < n_uniq_ram; ++u) {
                    for (int t = 0; t < ram_exp_nt[u]; ++t) {
                        int tb = ram_exp_tok[u][t]; float wi = ram_exp_w[u][t];
                        const float* src = cpu_d_b.data() + (size_t)ram_exp_pair[u][t] * D;
                        float* dst = h_y_cpu + (size_t)tb * D;
                        for (int j = 0; j < D; ++j) dst[j] += wi * src[j];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    if (n_ram_b[b] > 0) {
                        memcpy(cpu_fwht_tmp.data(), h_y_cpu + (size_t)b * D, (size_t)D * 4);
                        cpu_fwht256_vec_pre(cpu_fwht_tmp.data(), h_y_cpu + (size_t)b * D, D, g24_cpu_tbl.sign_c_dn[il], false);
                    }
                }
                YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu, h_y_cpu, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_fast));
            }

            // 3d. Merge Vault + CPU + Dyn + Gated Shared Expert + Residual!
            if (tot_vault > 0 && dev_vault >= 0) {
                YOGO_CUDA_CHECK(cudaEventSynchronize(ev_vault_done));
                YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_vault, h_y_vault, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_fast));
                glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_moe_out, d_y_vault, B * D);
            }
            if (n_uniq_ram > 0) {
                glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_moe_out, d_y_cpu, B * D);
            }
            qwen35_shexp_gate_merge_kernel<<<B, 256, 0, st_fast>>>(d_norm, ly.d_shexp_gate_w, d_shexp, d_moe_out, d_x, D);
        }

        // 4. Final RMSNorm (also feeds MTP h_nextn!) + LM Head
        glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_x, d_out_norm, d_h_batch, D, rms_eps);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_h_last, d_h_batch + (size_t)(B - 1) * D, (size_t)D * 4, cudaMemcpyDeviceToDevice, st_fast));
        if (compute_logits) {
            last_qx_ptr = nullptr; last_qxb_ptr = nullptr;
            gemm_batch(w_lm_head, d_h_batch, d_logits, B);
            for (int b = 0; b < B; ++b) {
                top32_f32_kernel<<<1, 1024, 0, st_fast>>>(
                    d_logits + (size_t)b * V, d_top_val + (size_t)b * 32, d_top_id + (size_t)b * 32, V);
            }
            float hv[8 * 32]; int32_t hi[8 * 32];
            YOGO_CUDA_CHECK(cudaMemcpyAsync(hv, d_top_val, (size_t)B * 32 * 4, cudaMemcpyDeviceToHost, st_fast));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(hi, d_top_id,  (size_t)B * 32 * 4, cudaMemcpyDeviceToHost, st_fast));
            cudaStreamSynchronize(st_fast);
            for (int b = 0; b < B; ++b) {
                memcpy(last_batch_top_val[b], hv + b * 32, 32 * 4);
                memcpy(last_batch_top_id[b],  hi + b * 32, 32 * 4);
                int bi = 0; for (int i = 1; i < 32; ++i) if (hv[b * 32 + i] > hv[b * 32 + bi]) bi = i;
                if (out_toks) out_toks[b] = hi[b * 32 + bi];
            }
            memcpy(last_top_val, last_batch_top_val[B - 1], 32 * 4);
            memcpy(last_top_id,  last_batch_top_id[B - 1],  32 * 4);
        } else {
            cudaStreamSynchronize(st_fast);
        }
        stats.tokens += B;
        stats.total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Native MTP KV update (~0.2 ms)
    void mtp_update_kv(int tok_next, const float* d_h_prev, int mtp_pos) {
        if (!mtp_loaded) return;
        cudaSetDevice(dev_fast);
        float h_emb[4096];
        dequant_q8_0_row_host(h_tok_embd_q8.data() + (size_t)tok_next * ((size_t)(D / 32) * 34), D, h_emb);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_proj, h_emb, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_proj,   d_mtp_enorm, d_mtp_eh,     D, rms_eps);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_h_prev, d_mtp_hnorm, d_mtp_eh + D, D, rms_eps);
        last_qx_ptr = nullptr;
        gemm_batch(mtp_eh_proj, d_mtp_eh, d_mtp_cur, 1);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, mtp_ly.d_attn_norm, d_norm, D, rms_eps);
        last_qx_ptr = nullptr;
        gemm_batch(mtp_ly.wq, d_norm, d_q_full, 1);
        gemm_batch(mtp_ly.wk, d_norm, d_k,      1);
        gemm_batch(mtp_ly.wv, d_norm, d_v,      1);
        qwen35_gqa_prep_kv_kernel<<<dim3(H_q + H_kv, 1), 256, 0, st_fast>>>(
            d_q_full, d_k, d_v, mtp_ly.d_q_norm, mtp_ly.d_k_norm, d_q, d_gate, mtp_ly.d_k_cache, mtp_ly.d_v_cache,
            mtp_pos, H_q, H_kv, d_head, rope_dims, rope_base, rms_eps);
    }

    // Native MTP Draft Step (~3.5 ms!)
    int mtp_draft_step(int tok_next, const float* d_h_prev, float* d_h_out, int mtp_pos) {
        if (!mtp_loaded) return 0;
        cudaSetDevice(dev_fast);
        float h_emb[4096];
        dequant_q8_0_row_host(h_tok_embd_q8.data() + (size_t)tok_next * ((size_t)(D / 32) * 34), D, h_emb);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_proj, h_emb, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_proj,   d_mtp_enorm, d_mtp_eh,     D, rms_eps);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_h_prev, d_mtp_hnorm, d_mtp_eh + D, D, rms_eps);
        last_qx_ptr = nullptr;
        gemm_batch(mtp_eh_proj, d_mtp_eh, d_mtp_cur, 1);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, mtp_ly.d_attn_norm, d_norm, D, rms_eps);
        last_qx_ptr = nullptr;
        gemm_batch(mtp_ly.wq, d_norm, d_q_full, 1);
        gemm_batch(mtp_ly.wk, d_norm, d_k,      1);
        gemm_batch(mtp_ly.wv, d_norm, d_v,      1);
        qwen35_gqa_prep_kv_kernel<<<dim3(H_q + H_kv, 1), 256, 0, st_fast>>>(
            d_q_full, d_k, d_v, mtp_ly.d_q_norm, mtp_ly.d_k_norm, d_q, d_gate, mtp_ly.d_k_cache, mtp_ly.d_v_cache,
            mtp_pos, H_q, H_kv, d_head, rope_dims, rope_base, rms_eps);
        qwen35_gqa_attn_gated_kernel<<<dim3(H_q, 1), 256, 0, st_fast>>>(
            d_q, d_gate, mtp_ly.d_k_cache, mtp_ly.d_v_cache, d_attn_o, mtp_pos, H_q, H_kv, d_head, 1.0f / sqrtf((float)d_head));
        last_qx_ptr = nullptr;
        gemm_batch(mtp_ly.wo, d_attn_o, d_proj, 1);
        glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_mtp_cur, d_proj, D);

        // MTP MoE FFN (10 P-G24 experts on Ryzen AVX2 overlapped with GPU 0 shared expert!)
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, mtp_ly.d_post_attn_norm, d_norm, D, rms_eps);
        f32_gemm_batch(mtp_ly.d_router, d_norm, d_rlogits, E, D, 1);
        qwen35_router_topk10_softmax_kernel<<<1, 256, 0, st_fast>>>(d_rlogits, nullptr, nullptr, d_eids, d_ew, E, K_used);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids,   d_eids, K_used * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,     d_ew,   K_used * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, (size_t)D * 4, cudaMemcpyDeviceToHost, st_fast));
        // Overlap shared expert on GPU 0!
        last_qx_ptr = nullptr;
        gemm_batch(mtp_ly.sh_gate, d_norm, d_ff_g, 1);
        gemm_batch(mtp_ly.sh_up,   d_norm, d_ff_u, 1);
        qwen35_swiglu_kernel<<<F_exp / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, F_exp);
        last_qx_ptr = nullptr;
        gemm_batch(mtp_ly.sh_down, d_ff_a, d_shexp, 1);
        cudaStreamSynchronize(st_fast);

        // Run top-K MTP P-G24 experts on CPU AVX2 (skipping tiny-weight tail < mtp_rdte_tau if enabled)
        constexpr int GU_STRIDE = SL::GU_KPAD + 16;
        constexpr int DN_STRIDE = SL::DN_KPAD + 16;
        cpu_fwht256_vec_pre(h_xn_pin, cpu_fwht_tmp.data(), D, g24_cpu_tbl.sign_r_gu[0], true);
        cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), D, cpu_x8_b.data(), GU_STRIDE, cpu_xsc_b[0], cpu_xsum_b[0]);
        int n_keep = 0, keep_ids[12]; float keep_w[12], w_kept = 0.0f;
        for (int k = 0; k < K_used; ++k) {
            if (mtp_rdte_tau > 0.0f && h_ew[k] < mtp_rdte_tau && n_keep >= 2) continue;
            keep_ids[n_keep] = h_eids[k]; keep_w[n_keep] = h_ew[k]; w_kept += h_ew[k]; n_keep++;
        }
        if (w_kept > 1e-6f && n_keep < K_used) {
            float inv_wk = 1.0f / w_kept;
            for (int i = 0; i < n_keep; ++i) keep_w[i] *= inv_wk;
        }
        jobs.clear();
        for (int i = 0; i < n_keep; ++i) {
            const uint8_t* bp = mtp_pg24_ram.data() + (size_t)keep_ids[i] * SL::SLOT_BYTES;
            CpuJob jg{}, ju{};
            jg.kind = 0; jg.mat_base = bp + SL::GATE_OFF; jg.psz = SL::GU_PLANE_SZ; jg.sc_off = SL::GU_SC_OFF; jg.n_oct = SL::GU_NOCT; jg.n_tok = 1;
            ju.kind = 0; ju.mat_base = bp + SL::UP_OFF;   ju.psz = SL::GU_PLANE_SZ; ju.sc_off = SL::GU_SC_OFF; ju.n_oct = SL::GU_NOCT; ju.n_tok = 1;
            jg.x8_ptrs[0] = cpu_x8_b.data(); jg.xscs[0] = cpu_xsc_b[0]; jg.xsums[0] = cpu_xsum_b[0]; jg.y_ptrs[0] = cpu_g.data() + (size_t)i * F_exp;
            ju.x8_ptrs[0] = cpu_x8_b.data(); ju.xscs[0] = cpu_xsc_b[0]; ju.xsums[0] = cpu_xsum_b[0]; ju.y_ptrs[0] = cpu_u.data() + (size_t)i * F_exp;
            for (int r0 = 0; r0 < F_exp; r0 += 256) { jg.r0 = r0; jg.r1 = std::min(F_exp, r0 + 256); ju.r0 = r0; ju.r1 = std::min(F_exp, r0 + 256); jobs.push_back(jg); jobs.push_back(ju); }
        }
        run_jobs();
        for (int i = 0; i < n_keep; ++i) { CpuJob jm{}; jm.kind = 1; jm.mid_ml = 0; jm.mid_p = i; jobs.push_back(jm); }
        run_jobs();
        for (int i = 0; i < n_keep; ++i) {
            const uint8_t* bd = mtp_pg24_ram.data() + (size_t)keep_ids[i] * SL::SLOT_BYTES + SL::DOWN_OFF;
            CpuJob jd{};
            jd.kind = 0; jd.mat_base = bd; jd.psz = SL::DN_PLANE_SZ; jd.sc_off = SL::DN_SC_OFF; jd.n_oct = SL::DN_NOCT; jd.n_tok = 1;
            jd.x8_ptrs[0] = cpu_a8.data() + (size_t)i * DN_STRIDE; jd.xscs[0] = cpu_a_sc[i]; jd.xsums[0] = cpu_a_sum[i]; jd.y_ptrs[0] = cpu_d_b.data() + (size_t)i * D;
            for (int r0 = 0; r0 < D; r0 += 512) { jd.r0 = r0; jd.r1 = std::min(D, r0 + 512); jobs.push_back(jd); }
        }
        run_jobs();
        memset(h_y_cpu, 0, (size_t)D * 4);
        for (int i = 0; i < n_keep; ++i) {
            const float* src = cpu_d_b.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) h_y_cpu[j] += keep_w[i] * src[j];
        }
        memcpy(cpu_fwht_tmp.data(), h_y_cpu, (size_t)D * 4);
        cpu_fwht256_vec_pre(cpu_fwht_tmp.data(), h_y_cpu, D, g24_cpu_tbl.sign_c_dn[0], false);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_moe_out, h_y_cpu, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));

        qwen35_shexp_gate_merge_kernel<<<1, 256, 0, st_fast>>>(d_norm, mtp_ly.d_shexp_gate_w, d_shexp, d_moe_out, d_mtp_cur, D);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, d_mtp_head_norm ? d_mtp_head_norm : d_out_norm, d_h_out, D, rms_eps);
        last_qx_ptr = nullptr;
        gemm_batch(w_lm_head, d_h_out, d_logits, 1);
        top32_f32_kernel<<<1, 1024, 0, st_fast>>>(d_logits, d_top_val, d_top_id, V);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(last_mtp_top_val, d_top_val, 32 * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(last_mtp_top_id,  d_top_id,  32 * 4, cudaMemcpyDeviceToHost, st_fast));
        cudaStreamSynchronize(st_fast);

        int bi = 0; for (int i = 1; i < 32; ++i) if (last_mtp_top_val[i] > last_mtp_top_val[bi]) bi = i;
        float mx = last_mtp_top_val[bi], s = 0.0f;
        for (int i = 0; i < 32; ++i) s += expf(last_mtp_top_val[i] - mx);
        last_mtp_p1 = 1.0f / std::max(1e-6f, s);
        return last_mtp_top_id[bi];
    }

    // Qwen3.5 ChatML formatting (<|im_start|>=248045, <|im_end|>=248046, <think>=248068, </think>=248069)
    std::vector<int> encode_qwen35_messages(const std::vector<ChatMessage>& msgs, const std::string& effort, bool& out_in_think) {
        std::vector<int> ids;
        auto push_str = [&](const std::string& s) {
            auto v = tok.encode(s);
            ids.insert(ids.end(), v.begin(), v.end());
        };
        for (const auto& m : msgs) {
            ids.push_back(248045); // <|im_start|>
            push_str(m.role + "\n" + m.content);
            ids.push_back(248046); // <|im_end|>
            push_str("\n");
        }
        ids.push_back(248045); // <|im_start|>
        push_str("assistant\n");
        bool no_think = (effort == "none" || effort == "off");
        ids.push_back(248068); // <think>
        push_str("\n");
        if (no_think) {
            ids.push_back(248069); // </think>
            push_str("\n\n");
            out_in_think = false;
        } else {
            out_in_think = true;
        }
        return ids;
    }
};

} // namespace yogo
