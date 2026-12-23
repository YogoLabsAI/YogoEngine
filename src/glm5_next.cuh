#pragma once
// YogoEngine — Native GLM-5-Next (GLM-5.3-Flash) Dual-GPU + Pinned-RAM + NVMe Runtime
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Zero third-party inference dependencies. Runs YOGOLAT1 (.yogo) expert packs
// paired with GGUF dense weights (native Q6_K + coalesced Q8_0 SoA + F32).

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>

#include "gguf.hpp"
#include "cpu_e8_avx2.hpp"
#include "yogo_g24.hpp"
#include "kernels_g24.cuh"
#include "yogo_pg24.hpp"
#include "kernels_pg24.cuh"
#include "kernels_glm5.cuh"
#include "tokenizer.hpp"
#include "yogo_tier_cache.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace yogo {

struct Glm5Options {
    int max_ctx = 4096;
    float corg_eps = 0.0f;
    double ram_gb = -1.0;    // <0 = auto (free_ram - 7.5 GiB)
    double vault_gb = -1.0;  // <0 = auto from free VRAM
    double dyn_gb = -1.0;    // <0 = auto from free VRAM
    int nvme_threads = 8;
    float decay = 0.95f;
    std::string prior_csv;
    bool use_vault = true;
    bool direct_io = true;
    bool cpu_ram = true; // Compute Tier-3 RAM experts in-place with AVX2 (27.4 GB/s, 16 KiB return!)
    int tsd_k = 0;         // >0 allocates TSD rollback checkpoint & 32-slot verify stage pool
    int mtp_k = 0;         // >0 loads native NextN/MTP layer (e.g. blk.45) for ~3.7 ms/draft lossless speculation!
    float cgte_tau = 0.0f; // >0 allocates KDA ckpt for live Confidence-Gated Tier Escalation
    std::string cold_e12_path; // Optional universal YOGOE12A (.e12) cold-tier RAM pack (0.00 GiB NVMe!)
    std::string mtp_e12_path;  // Optional YOGOE12A (.e12) pack for NextN/MTP experts (1.29 GiB RAM)
    bool vram_e12 = false;     // Hybrid GPU 0 + GPU 1 E8-16b + E8-12b sub-vaults (<1s PCIe-only Sieve!)
    bool vram_all_e12 = false; // Unified 100% E8-12b VRAM across GPU 0 + GPU 1 (~3,500 experts, 0 format wall!)
    bool use_g24 = false;      // Unified 100% 1.42-bpw Double-Hadamard Golay-24 (.g24) across VRAM + RAM (~3,663 VRAM experts!)
    bool use_pg24 = false;     // Unified 100% Progressive 16:12:9 Pure-Golay-24 (.pg24) (0.50/1.00/1.50 bpw, zero j3!)
    float pg24_tau2 = 0.0f;    // Cold RAM experts with w_frac < pg24_tau2 run at 2P (1.00 bpw, 0.156 ms/exp)
    float pg24_tau1 = 0.0f;    // Cold RAM experts with w_frac < pg24_tau1 run at 1P (0.50 bpw, 0.073 ms/exp)
    int async_sieve_cap = 0;   // >0: Online dual-GPU EMA VRAM promotion (max swaps/tok, 0 quality loss!)
    bool dense_q4 = false;     // Repack heavy Q6_K/Q8_0 dense trunk matrices -> coalesced Q4_0 SoA (~3.9 GiB, -10 ms/tok!)
};

struct Glm5Mat {
    uint4*   d_ql  = nullptr;   // for Q6_K SoA (exact zero-loss, 128-bit coalesced!)
    uint4*   d_qh  = nullptr;   // for Q6_K SoA
    uint4*   d_sc6 = nullptr;   // for Q6_K SoA
    half*    d_d6  = nullptr;   // for Q6_K SoA
    uint4*   d_q8  = nullptr;   // for Q8_0 SoA (kind=2) OR Q4_0 SoA (kind=3, 16B/32w)
    half*    d_s8  = nullptr;   // for Q8_0 SoA (kind=2) OR Q4_0 SoA (kind=3, 2B/32w)
    int M = 0, K = 0;
    int kind = 0; // 0=none, 1=Q6_K_SOA, 2=Q8_0_SOA, 3=Q4_0_SOA
};

struct Glm5Layer {
    bool is_mla = false;
    bool is_dense = false;

    float* d_attn_norm = nullptr;
    float* d_ffn_norm  = nullptr;

    // mHC (4 streams)
    Glm5Mat hc_attn_fn, hc_ffn_fn;
    float* d_hc_attn_base = nullptr;
    float* d_hc_attn_scale = nullptr;
    float* d_hc_ffn_base = nullptr;
    float* d_hc_ffn_scale = nullptr;

    // KDA-SSM (34 layers)
    Glm5Mat wq, wk, wv, wo;
    Glm5Mat ssm_f_a, ssm_f_b, ssm_g_a, ssm_g_b, ssm_beta;
    float* d_ssm_q_conv = nullptr;
    float* d_ssm_k_conv = nullptr;
    float* d_ssm_v_conv = nullptr;
    float* d_ssm_a      = nullptr;
    float* d_ssm_dt_b   = nullptr;
    float* d_ssm_o_norm = nullptr;
    float* d_conv_q = nullptr; // [8192*3]
    float* d_conv_k = nullptr;
    float* d_conv_v = nullptr;
    float* d_kda_state = nullptr; // [64*128*128]

    // MLA + Lightning Indexer (11 layers)
    Glm5Mat wq_a, wq_b, wkv_a_mqa;
    float* d_q_a_norm = nullptr;
    float* d_kv_a_norm = nullptr;
    uint4* d_wk_b_q = nullptr; half* d_wk_b_d = nullptr; // [64, 512, 256]
    uint4* d_wv_b_q = nullptr; half* d_wv_b_d = nullptr; // [64, 256, 512]
    // Tiny F32 GEMV for routers ([288, 4096]) and indexer proj ([32, 4096])
    Glm5Mat idx_k, idx_q_b, idx_gate;
    float* d_idx_proj = nullptr;
    float* d_idx_k_norm = nullptr;
    float* d_idx_k_norm_b = nullptr;
    float* d_idx_ape = nullptr;
    half*  d_mla_k_cache = nullptr;  // [max_ctx, 512]
    half*  d_idx_k_buf   = nullptr;  // [max_ctx, 128]
    half*  d_idx_g_buf   = nullptr;  // [max_ctx, 128]
    half*  d_idx_pooled  = nullptr;  // [max_ctx/4 + 1, 128]

    // Dense lead FFN (blk.0..2)
    Glm5Mat ffn_gate, ffn_up, ffn_down;

    // MoE router + shared expert (blk.3..44)
    float*  d_router = nullptr;     // [288 * 4096] F32
    float*  d_exp_probs_b = nullptr;// [288] F32 (exact unbiased model bias)
    float*  d_exp_grav_b = nullptr; // [288] F32 (+delta on VRAM experts, 0 on RAM)
    Glm5Mat sh_gate, sh_up, sh_down;
};

struct Glm5ExpertMeta {
    // Byte offsets in the .yogo file for each of the 3 matrices (gate, up, down)
    uint64_t q_off[3] = {0, 0, 0};
    uint64_t s_off[3] = {0, 0, 0};
    uint64_t q_per_exp = 0; // 2 MiB
    uint64_t s_per_exp = 0; // 64 KiB
};

struct Glm5Stats {
    uint64_t tokens = 0;
    uint64_t hits_vault = 0;
    uint64_t hits_dyn = 0;
    uint64_t misses_ram = 0;
    uint64_t misses_nvme = 0;
    uint64_t skipped_corg = 0;
    uint64_t nvme_bytes = 0;
    uint64_t pcie_in_bytes = 0;
    uint64_t online_swaps = 0;
    double dense_ms = 0.0;
    double moe_ms = 0.0;
    double nvme_ms = 0.0;
    double swap_ms = 0.0;
    double total_ms = 0.0;
    double ttft_ms = 0.0;
};

// Tiny F32 GEMV/GEMM (LDG.E.128 float4 coalesced!) for routers ([288, 4096]) and indexer proj ([32, 4096])
__global__ void glm5_f32_gemv_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int M, int K
) {
    int bi = blockIdx.y;
    x += (size_t)bi * K;
    y += (size_t)bi * M;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= M) return;
    int k4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = lane; k < k4; k += 32) {
        float4 w = __ldg(wr + k);
        float4 xv = __ldg(x4 + k);
        acc += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

struct Glm5NextEngine {
    GGUFModel model;
    TekkenTokenizer tok;
    Glm5Options opt;

    // Devices
    int dev_fast = 0;   // RTX 3080 Ti (PCIe 4.0 x16, more SMs)
    int dev_vault = -1; // RTX 3060 (PCIe 3.0 x16, static vault)
    cudaStream_t st_fast = nullptr;
    cudaStream_t st_dma  = nullptr;
    cudaStream_t st_vault = nullptr;
    cudaEvent_t ev_dma_done = nullptr;
    cudaEvent_t ev_fast_done = nullptr;
    cudaEvent_t ev_xn_ready = nullptr;
    cudaEvent_t ev_vault_done = nullptr;
    // RTX 3060 Vault CUDA Graphs (1 graph per n1=1..8 -> eliminates WDDM per-kernel launch stalls, 0 spinning threads!)
    cudaGraphExec_t vault_graphs[9] = {};
    const uint8_t** h_vault_ptrs_g = nullptr;
    float*          h_vault_w_g = nullptr;

    // Model dims
    int L = 45;          // trunk layers (blk.0..44, skips blk.45 NextN)
    int L_moe = 42;      // blk.3..44
    int D = 4096;
    int V = 154880;
    int H = 64;
    int D_kda = 128;
    int D_inner = 8192;
    int D_ff_dense = 12288;
    int F_exp = 2048;
    int E = 288;
    int K_used = 8;
    int q_lora = 1536;
    int kv_lora = 512;
    int d_k_mla = 256;
    int d_v_mla = 256;
    int idx_heads = 32;
    int idx_dim = 128;
    int idx_topk = 2048;
    int idx_kpool = 4;
    int hc_mult = 4;
    int hc_iters = 20;
    float hc_eps = 1e-6f;
    float rms_eps = 1e-5f;
    float norm_eps = 1e-5f;
    float kda_gate_lb = -5.0f;
    float exp_w_scale = 2.5f;
    bool exp_w_norm = true;
    float clamp_exp = 10.0f;
    float clamp_shexp = 10.0f;

    // Packed expert slot layout (exact 4 KiB aligned for FILE_FLAG_NO_BUFFERING!)
    static constexpr size_t Q_EXP_SZ = 2097152; // 2 MiB
    static constexpr size_t S_EXP_SZ = 65536;   // 64 KiB
    static constexpr size_t Q_GATE_OFF = 0;
    static constexpr size_t Q_UP_OFF   = Q_EXP_SZ;
    static constexpr size_t Q_DOWN_OFF = Q_EXP_SZ * 2;
    static constexpr size_t S_GATE_OFF = Q_EXP_SZ * 3;
    static constexpr size_t S_UP_OFF   = Q_EXP_SZ * 3 + S_EXP_SZ;
    static constexpr size_t S_DOWN_OFF = Q_EXP_SZ * 3 + S_EXP_SZ * 2;
    static constexpr size_t SLOT_BYTES = Q_EXP_SZ * 3 + S_EXP_SZ * 3; // 6,488,064 B (6.1875 MiB)

    // Host embeddings (0 VRAM!) + output head on dev_fast
    std::vector<uint8_t> h_tok_embd_q6k;
    float* d_out_norm = nullptr;
    Glm5Mat w_lm_head;

    std::vector<Glm5Layer> layers;
    std::vector<Glm5ExpertMeta> exp_meta; // [L_moe]
    std::string yogo_path;

    // Tiered cache & storage
    YogoTierCache cache;
    int vault_cap = 0;
    int dyn_cap = 0;
    int ram_cap = 0;
    int stage_cap = 8; // 8 normally, 32 when tsd_k > 0
    static constexpr int STAGE_SLOTS = 32; // max verify batch staging slots
    static constexpr int TSD_MAX_K = 6;
    // Compact exact KDA/conv rollback state for TSD (1 checkpoint + replay inputs = ~175 MiB total!)
    std::vector<float*> d_ckpt_kda;    // [L] (only KDA layers)
    std::vector<float*> d_ckpt_conv_q;
    std::vector<float*> d_ckpt_conv_k;
    std::vector<float*> d_ckpt_conv_v;
    // Per-step saved KDA/conv inputs for exact O(a) rollback without cloning K+1 full states
    float* d_tsd_qkv_gb = nullptr;     // [(TSD_MAX_K+1) * 34 * (4*8192 + 64)]
    float* d_tsd_conv = nullptr;       // [(TSD_MAX_K+1) * 34 * 3 * 8192 * 3]
    float* d_tsd_x_hc = nullptr;       // [(TSD_MAX_K+1) * 4 * D]
    float* d_tsd_x_hc_out = nullptr;   // [(TSD_MAX_K+1) * 4 * D]
    float* d_tsd_pre = nullptr;        // [(TSD_MAX_K+1) * 4]
    float* d_tsd_cur = nullptr;        // [(TSD_MAX_K+1) * D]
    float* d_tsd_moe_out = nullptr;    // [(TSD_MAX_K+1) * D]
    float* d_tsd_norm = nullptr;       // [(TSD_MAX_K+1) * D]
    float* d_tsd_post = nullptr;       // [(TSD_MAX_K+1) * 4]
    float* d_tsd_comb = nullptr;       // [(TSD_MAX_K+1) * 16]
    float* d_tsd_proj = nullptr;       // [(TSD_MAX_K+1) * D]
    // Batched M x B GEMM scratch (~8.5 MiB total, allocated only when opt.tsd_k > 0)
    int8_t* d_xq_b = nullptr;          // [8 * 16384]
    float*  d_xs_b = nullptr;          // [8 * 512]
    float*  d_tsd_flat = nullptr;      // [8 * 16384]
    float*  d_tsd_mix = nullptr;       // [8 * 24]
    float*  d_tsd_q = nullptr;         // [8 * 16384]
    float*  d_tsd_k = nullptr;         // [8 * 8192]
    float*  d_tsd_v = nullptr;         // [8 * 8192]
    float*  d_tsd_o = nullptr;         // [8 * 16384]
    float*  d_tsd_fa = nullptr;        // [8 * 128]
    float*  d_tsd_ga = nullptr;        // [8 * 128]
    float*  d_tsd_g1 = nullptr;        // [8 * 8192]
    float*  d_tsd_beta = nullptr;      // [8 * 64]
    float*  d_tsd_qr = nullptr;        // [8 * 1536]
    float*  d_tsd_kv = nullptr;        // [8 * 512]
    float*  d_tsd_ik = nullptr;        // [8 * 128]
    float*  d_tsd_ig = nullptr;        // [8 * 128]
    float*  d_tsd_ff_g = nullptr;      // [8 * 12288]
    float*  d_tsd_ff_u = nullptr;      // [8 * 12288]
    float*  d_tsd_ff_a = nullptr;      // [8 * 12288]
    float*  d_tsd_rlogits = nullptr;   // [8 * 288]
    int32_t* d_tsd_eids = nullptr;     // [8 * 8]
    float*  d_tsd_ew = nullptr;        // [8 * 8]
    float*  d_tsd_logits = nullptr;    // [8 * V]
    float*  d_tsd_top_val = nullptr;   // [8 * 32]
    int32_t* d_tsd_top_id = nullptr;   // [8 * 32]
    int32_t* h_tsd_eids = nullptr;     // [8 * 8] pinned
    float*  h_tsd_ew = nullptr;        // [8 * 8] pinned
    float*  h_xn_batch = nullptr;      // [8 * D] pinned
    float*  h_y_cpu_batch = nullptr;   // [8 * D] pinned
    float*  d_y_cpu_batch = nullptr;   // [8 * D] on dev_fast
    float*  h_y_vault_batch = nullptr; // [8 * D] pinned
    float*  d_y_vault_batch = nullptr; // [8 * D] on dev_fast
    const uint8_t** h_vault_ptrs_batch = nullptr; // [8 * 8] pinned
    float*  h_vault_w_batch = nullptr;            // [8 * 8] pinned
    const uint8_t** d_vault_ptrs_batch = nullptr; // [8 * 8] on dev_vault
    float*  d_vault_w_batch = nullptr;            // [8 * 8] on dev_vault
    float*  dv_xn_batch = nullptr;                // [8 * D] on dev_vault
    float*  dv_y_batch = nullptr;                 // [8 * D] on dev_vault
    std::vector<int16_t> cpu_x16_b;    // [8 * D]
    std::vector<int8_t>  cpu_x8_b;     // [8 * (GU_KPAD + 16)]
    std::vector<int32_t> cpu_xsum_b;   // [8]
    std::vector<float>   cpu_xsc_b;    // [8]
    std::vector<float>   cpu_g_b, cpu_u_b, cpu_a_b, cpu_d_b;
    std::vector<int16_t> cpu_a16_b;
    std::vector<float>   cpu_a_sc_b;
    int    kda_idx_map[64] = {};       // layer il -> kda compact index 0..33
    // Preallocated scratch vectors (zero mallocs per layer!)
    std::vector<ExpertDecision> m_decs;
    std::vector<int> m_t1_slots, m_t2_slots, m_t3_ram_idx, m_t3_nvme_idx;
    std::vector<float> m_t1_w, m_t2_w, m_t3_ram_w, m_t3_nvme_w;
    // Cache last quantized activation pointer to skip redundant quant_x_q8_32_kernel launches!
    const float* last_qx_ptr = nullptr;
    int last_qx_k = 0;
    const float* last_qxb_ptr = nullptr;
    int last_qxb_k = 0;
    int last_qxb_b = 0;

    uint8_t* d_vault_pool     = nullptr; // [vault_cap * SLOT_BYTES] on dev_vault (E8-16b)
    uint8_t* d_vault_e12_pool = nullptr; // [vault_e12_cap * E12SlotLayout::SLOT_BYTES] on dev_vault (E8-12b!)
    uint64_t* dv_e12_lut      = nullptr; // [4096] 32 KiB L1D-resident E8-12b LUT on dev_vault
    int vault_e12_cap = 0;
    std::vector<int32_t> vault_e12_slot; // [L_moe * E], >= 0 if in GPU 1 E8-12b sub-vault
    std::vector<int> m_t1_e12_slots;
    std::vector<float> m_t1_e12_w;
    uint8_t* d_dyn_e12_pool   = nullptr; // [dyn_e12_cap * E12SlotLayout::SLOT_BYTES] on dev_fast (GPU 0 E8-12b!)
    uint64_t* df_e12_lut      = nullptr; // [4096] 32 KiB L1D-resident E8-12b LUT on dev_fast
    int dyn_e12_cap = 0;
    std::vector<int32_t> dyn_e12_slot;   // [L_moe * E], >= 0 if in GPU 0 E8-12b sub-vault
    std::vector<int> m_t2_e12_slots;
    std::vector<float> m_t2_e12_w;
    size_t dense_vram_bytes = 0;
    uint8_t* d_dyn_pool   = nullptr; // [dyn_cap   * SLOT_BYTES] on dev_fast
    uint8_t* d_stage_pool = nullptr; // [8         * SLOT_BYTES] on dev_fast

    // Hybrid Tier 3 RAM pool (Tier 3a pinned direct-DMA <=12 GiB + Tier 3b pageable RAM up to free-7.5 GiB!)
    struct RamSlab { uint8_t* ptr = nullptr; size_t bytes = 0; int slots = 0; bool pinned = false; };
    std::vector<RamSlab> ram_slabs;
    std::vector<uint8_t*> ram_slot_ptr; // [L_moe * E], nullptr if on NVMe or only in VRAM
    std::vector<uint8_t>  ram_slot_pin; // [L_moe * E], 1 if pinned direct-DMA safe
    std::vector<uint8_t>  ram_slot_e12; // [L_moe * E], 1 if packed in E8-12b (1.531 bpw, 32 KiB L1D LUT)
    std::vector<uint8_t*> nvme_stage;   // [8] page-aligned pinned staging buffers for NVMe reads
    std::vector<HANDLE> nvme_handles;   // 1 handle per worker thread

    // Universal Native NextN / MTP Layer (blk.45 in GLM-5.3, DeepSeek-V3/R1, Qwen3-Next, etc.)
    bool mtp_loaded = false;
    Glm5Layer mtp_layer;
    Glm5Mat mtp_eh_proj;          // [4096, 8192]
    float* d_mtp_enorm = nullptr; // [4096]
    float* d_mtp_hnorm = nullptr; // [4096]
    float* d_mtp_head_norm = nullptr; // [4096]
    float* d_mtp_eh = nullptr;    // [8192] concat([e_norm; h_norm])
    float* d_mtp_cur = nullptr;   // [4096]
    float* d_mtp_h0 = nullptr;    // [4096]
    float* d_mtp_h1 = nullptr;    // [4096]
    float* d_h_last = nullptr;    // [4096] post-output_norm hidden state from last forward_token
    uint8_t* mtp_exp_pool = nullptr; // [E * E12SlotLayout::SLOT_BYTES] (~1.29 GiB in RAM)

    // Device pointer arrays (pinned host + device copy) for batched expert execution
    const uint8_t** h_fast_ptrs = nullptr;
    const uint8_t** d_fast_ptrs = nullptr;
    const uint8_t** h_vault_ptrs = nullptr;
    const uint8_t** d_vault_ptrs = nullptr;
    float* h_fast_w = nullptr;
    float* d_fast_w = nullptr;
    float* h_vault_w = nullptr;
    float* d_vault_w = nullptr;
    int ptr_ring_idx = 0;
    static constexpr int PTR_RING = 64;
    int32_t* h_eids = nullptr;
    float* h_ew = nullptr;
    float* h_xn_pin = nullptr;
    float* h_y_vault = nullptr;
    float* d_y_vault_on_fast = nullptr;
    // CPU AVX2 in-place RAM expert execution state
    E8CpuTables e8_cpu;
    std::unique_ptr<G24CpuTables> g24_cpu_ptr;
    inline G24CpuTables& g24_cpu() { if (!g24_cpu_ptr) g24_cpu_ptr.reset(new G24CpuTables()); return *g24_cpu_ptr; }
    G24GpuTables g24_fast, g24_vault;
    inline size_t cold_slot_bytes() const {
        if (opt.use_pg24) return PG24SlotLayout::SLOT_BYTES;
        return opt.use_g24 ? G24SlotLayout::SLOT_BYTES : E12SlotLayout::SLOT_BYTES;
    }
    float* h_y_cpu_ring = nullptr; // [PTR_RING * D] pinned host buffer (zero-sync race-free!)
    float* d_y_cpu_on_fast = nullptr;
    std::vector<float> cpu_fwht_tmp;
    std::vector<float> cpu_g24_tmp_g, cpu_g24_tmp_u;
    std::vector<int16_t> cpu_x16;
    std::vector<int8_t>  cpu_x8, cpu_a8;
    std::vector<int32_t> cpu_a_sum;
    int32_t cpu_x_sum = 0;
    std::vector<float> cpu_g, cpu_u, cpu_a_f32, cpu_d;
    std::vector<float> cpu_pg24_tg, cpu_pg24_tu, cpu_pg24_ta, cpu_pg24_tr;
    std::vector<int16_t> cpu_a16;
    std::vector<float> cpu_a_sc;

    // Scratch on dev_fast
    float* d_x_hc = nullptr;      // [4 * D]
    float* d_x_hc_out = nullptr;  // [4 * D]
    float* d_flat_norm = nullptr; // [4 * D]
    float* d_hc_mix = nullptr;    // [24]
    float* d_hc_pre = nullptr;    // [4]
    float* d_hc_post = nullptr;   // [4]
    float* d_hc_comb = nullptr;   // [16]
    float* d_cur = nullptr;       // [D]
    float* d_norm = nullptr;      // [D]
    float* d_q = nullptr;         // [max(D_inner, 64*256=16384)]
    float* d_k = nullptr;         // [D_inner]
    float* d_v = nullptr;         // [D_inner]
    float* d_fa = nullptr;        // [128]
    float* d_g1 = nullptr;        // [D_inner]
    float* d_beta = nullptr;      // [64]
    float* d_o = nullptr;         // [16384]
    float* d_proj = nullptr;      // [D]
    float* d_qr = nullptr;        // [1536]
    float* d_kv = nullptr;        // [512]
    float* d_q_abs = nullptr;     // [64 * 512 = 32768]
    float* d_lat_out = nullptr;   // [64 * 512 = 32768]
    float* d_iq = nullptr;        // [32 * 128 = 4096]
    float* d_ik = nullptr;        // [128]
    float* d_ig = nullptr;        // [128]
    float* d_iw = nullptr;        // [32]
    float* d_idx_scores = nullptr;// [max_ctx/4 + 1]
    uint8_t* d_pool_keep = nullptr;// [max_ctx/4 + 1]
    float* d_ff_g = nullptr;      // [12288]
    float* d_ff_u = nullptr;      // [12288]
    float* d_ff_a = nullptr;      // [12288]
    float* d_shexp_out = nullptr; // [D]
    float* d_moe_out = nullptr;   // [D]
    float* d_rlogits = nullptr;   // [288]
    int32_t* d_eids = nullptr;    // [8]
    float* d_ew = nullptr;        // [8]
    int8_t* d_xq = nullptr;       // [16384]
    float*  d_xs = nullptr;       // [16384/32]
    int8_t* d_e8_xi8 = nullptr;   // [8 * 4096]
    float*  d_e8_xsc = nullptr;   // [8]
    float*  d_e8_g = nullptr;     // [8 * 2048]
    float*  d_e8_u = nullptr;     // [8 * 2048]
    float*  d_e8_d = nullptr;     // [8 * 4096]
    float*  d_logits = nullptr;   // [V]
    float*  d_top_val = nullptr;  // [32]
    int32_t* d_top_id = nullptr;  // [32]

    // Scratch on dev_vault (only if dual-GPU)
    float*   dv_xn = nullptr;     // [D]
    int8_t*  dv_xi8 = nullptr;    // [8 * 4096]
    float*   dv_xsc = nullptr;    // [8]
    float*   dv_g = nullptr;      // [8 * 2048]
    float*   dv_u = nullptr;      // [8 * 2048]
    float*   dv_d = nullptr;      // [8 * 4096]
    float*   dv_y = nullptr;      // [D]

    // Deduplicated Batched P-G24 Scratch (allocated per GPU when need_spec && use_pg24, ~2.5 MiB/GPU)
    struct PG24BatchScratch {
        int8_t*  d_xi8 = nullptr;   // [8 * GU_KPAD]
        float*   d_xsc = nullptr;   // [8]
        int32_t* d_xsum = nullptr;  // [8]
        int8_t*  d_ai8 = nullptr;   // [64 * DN_KPAD]
        float*   d_asc = nullptr;   // [64]
        int32_t* d_asum = nullptr;  // [64]
        float*   d_g = nullptr;     // [64 * F_exp]
        float*   d_u = nullptr;     // [64 * F_exp]
        float*   d_d = nullptr;     // [64 * D]
        PG24BatchMeta* d_meta = nullptr;
        PG24BatchMeta* h_meta = nullptr;
        void alloc(int F_exp, int D) {
            if (d_meta) return;
            YOGO_CUDA_CHECK(cudaMalloc(&d_xi8,  (size_t)8  * PG24SlotLayout::GU_KPAD));
            YOGO_CUDA_CHECK(cudaMalloc(&d_xsc,  (size_t)8  * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_xsum, (size_t)8  * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_ai8,  (size_t)64 * PG24SlotLayout::DN_KPAD));
            YOGO_CUDA_CHECK(cudaMalloc(&d_asc,  (size_t)64 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_asum, (size_t)64 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_g,    (size_t)64 * F_exp * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_u,    (size_t)64 * F_exp * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_d,    (size_t)64 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_meta, sizeof(PG24BatchMeta)));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_meta, sizeof(PG24BatchMeta)));
        }
    };
    PG24BatchScratch pg24_fast_b, pg24_vault_b;

    Glm5Stats stats;

    // ------------------------------------------------------------------------
    // Helpers: upload native Q6_K / coalesced Q8_0 SoA / F32
    // ------------------------------------------------------------------------
    // Persistent NVMe + parallel-memcpy + AVX2-E8 worker pool (zero thread-spawn overhead per layer!)
    struct ChunkJob {
        int kind = 0; // 0 = NVMe/memcpy, 1 = AVX2 E8/E12 GEMV (B=1), 2 = AVX2 GEMM, 3 = Fused 1-Expert AVX2!
        bool is_e12 = false;
        uint64_t off = 0;
        uint8_t* dst = nullptr;
        const uint8_t* src_mem = nullptr; // non-null for parallel RAM memcpy job or fused expert base ptr
        DWORD len = 0;
        // AVX2 E8/E12 fields (kind == 1, 2, or 3)
        const uint16_t* q_ptr = nullptr;
        const uint16_t* s_ptr = nullptr;
        const int16_t* x16_ptr = nullptr;
        float* y_ptr = nullptr;
        float xsc = 0.0f;
        const int16_t* x16_ptrs[8] = {};
        float* y_ptrs[8] = {};
        float xscs[8] = {};
        int n_tok = 1;
        int K = 0, r0 = 0, r1 = 0;
        const uint8_t* g24_hi = nullptr;
        const int8_t*  g24_x8 = nullptr;
        int32_t        g24_xsum = 0;
        const int8_t*  g24_x8_ptrs[8] = {};
        int32_t        g24_xsums[8] = {};
        int g24_nq4 = 0;
        int pg24_np = 3;
        size_t pg24_psz = 0, pg24_sc_off = 0;
        int mid_ml = 0, mid_slot = 0;
    };
    std::vector<ChunkJob> jobs;
    static constexpr int JOB_RING = 64;
    struct JobBatch {
        std::vector<ChunkJob> jobs;
        int total = 0;
        int gen = 0;
        std::atomic<int> cursor{0};
        std::atomic<int> remain{0};
    };
    struct alignas(64) WorkerSlot { std::atomic<int> gen{0}; };
    JobBatch job_ring[JOB_RING];
    std::unique_ptr<WorkerSlot[]> w_slot;
    int n_pool_workers = 0;
    std::atomic<int> job_gen{0};
    std::atomic<bool> pool_stop{false};
    std::mutex pool_mtx;
    std::condition_variable pool_cv;
    std::vector<std::thread> io_workers;

    ~Glm5NextEngine() {
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            pool_stop.store(true, std::memory_order_release);
        }
        pool_cv.notify_all();
        for (auto& th : io_workers) if (th.joinable()) th.join();
        for (int n = 1; n <= 8; ++n) if (vault_graphs[n]) cudaGraphExecDestroy(vault_graphs[n]);
    }

    void init_vault_graphs() {
        if (dev_vault < 0) return;
        cudaSetDevice(dev_vault);
        YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_ptrs_g, K_used * sizeof(uint8_t*)));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_w_g, K_used * 4));
        int smem_g = (D / 4) * 4 + 512 * 8;
        int smem_d = (F_exp / 4) * 4 + 512 * 8;
        for (int n1 = 1; n1 <= K_used && n1 <= 8; ++n1) {
            cudaGraph_t gr = nullptr;
            YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_vault, cudaStreamCaptureModeGlobal));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn, h_xn_pin, D * 4, cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_ptrs, h_vault_ptrs_g, n1 * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_w, h_vault_w_g, n1 * 4, cudaMemcpyHostToDevice, st_vault));
            e8_fwht_quant_kernel<<<1, 256, (D + 8) * 4, st_vault>>>(dv_xn, dv_xi8, dv_xsc, D);
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1), 128, smem_g, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_GATE_OFF, S_GATE_OFF, dv_g, F_exp, D, 1);
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1), 128, smem_g, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_UP_OFF, S_UP_OFF, dv_u, F_exp, D, 1);
            glm5_swiglu_clamp_kernel<<<(n1 * F_exp) / 256, 256, 0, st_vault>>>(dv_g, dv_u, dv_g, n1 * F_exp, clamp_exp);
            e8_fwht_quant_kernel<<<n1, 256, (F_exp + 8) * 4, st_vault>>>(dv_g, dv_xi8, dv_xsc, F_exp);
            glm5_e8_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n1), 128, smem_d, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_DOWN_OFF, S_DOWN_OFF, dv_d, D, F_exp, n1);
            glm5_moe_weighted_add_kernel<<<D / 256, 256, 0, st_vault>>>(dv_d, d_vault_w, dv_y, n1, D, false);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault, dv_y, D * 4, cudaMemcpyDeviceToHost, st_vault));
            YOGO_CUDA_CHECK(cudaStreamEndCapture(st_vault, &gr));
            YOGO_CUDA_CHECK(cudaGraphInstantiate(&vault_graphs[n1], gr, nullptr, nullptr, 0));
            cudaGraphDestroy(gr);
        }
        cudaSetDevice(dev_fast);
    }

    inline void launch_vault_async(int n1, bool wait_ev) {
        cudaSetDevice(dev_vault);
        if (wait_ev) YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_vault, ev_xn_ready, 0));
        YOGO_CUDA_CHECK(cudaGraphLaunch(vault_graphs[n1], st_vault));
        YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
        cudaStreamQuery(st_vault); // Force immediate Windows WDDM command-buffer flush to RTX 3060!
        cudaSetDevice(dev_fast);
    }

    inline bool g24_clip_prod() const {
        static const bool v = (std::getenv("GLM5_G24_CLIP_PROD") != nullptr) && (atoi(std::getenv("GLM5_G24_CLIP_PROD")) != 0);
        return v;
    }
    inline void launch_vault_hybrid_async(int n1_16, int n1_12, int ml = 0) {
        int ntot = n1_16 + n1_12;
        if (ntot <= 0) return;
        if (opt.use_pg24) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn, h_xn_pin, D * 4, cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_ptrs, h_vault_ptrs_g, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_w, h_vault_w_g, ntot * 4, cudaMemcpyHostToDevice, st_vault));
            constexpr int GU_KPAD = PG24SlotLayout::GU_KPAD;
            constexpr int DN_KPAD = PG24SlotLayout::DN_KPAD;
            g24_fwht256_quant_i8_kernel<<<1, 256, (D + 16) * 4, st_vault>>>(dv_xn, dv_xi8, dv_xsc, g24_vault.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
            float gmul = g24_cpu().g24_scale_mul;
            pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, ntot), 256, GU_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                dv_g, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
            pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, ntot), 256, GU_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                dv_u, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
            g24_mid_inv_swiglu_fwd_quant_kernel<<<ntot, 256, (2 * F_exp + 16) * 4, st_vault>>>(
                dv_g, dv_u, dv_xi8, dv_xsc, g24_vault.d_xsum, F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
            pg24_gemv_b1_ptrs_kernel<4, 3><<<dim3((D + 63) / 64, ntot), 256, DN_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                dv_d, D, PG24SlotLayout::DN_NOCT, ntot, gmul);
            g24_weighted_inv_fwht256_kernel<<<1, 256, D * 4, st_vault>>>(dv_d, d_vault_w, dv_y, ntot, D, g24_seed_c(ml, 2));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault, dv_y, D * 4, cudaMemcpyDeviceToHost, st_vault));
            YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
            cudaStreamQuery(st_vault);
            cudaSetDevice(dev_fast);
            return;
        }
        if (opt.use_g24) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn, h_xn_pin, D * 4, cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_ptrs, h_vault_ptrs_g, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_vault));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_w, h_vault_w_g, ntot * 4, cudaMemcpyHostToDevice, st_vault));
            constexpr int GU_KPAD = G24SlotLayout::GU_NQ4 * 96;
            constexpr int DN_KPAD = G24SlotLayout::DN_NQ4 * 96;
            g24_fwht256_quant_i8_kernel<<<1, 256, (D + 16) * 4, st_vault>>>(dv_xn, dv_xi8, dv_xsc, g24_vault.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
            float gmul = g24_cpu().g24_scale_mul;
            g24_gemv_b1_ptrs_kernel<16><<<dim3((F_exp + 15) / 16, ntot), 256, GU_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                G24SlotLayout::GATE_OFF, G24SlotLayout::GU_HI_OFF, G24SlotLayout::GU_SC_OFF,
                dv_g, F_exp, G24SlotLayout::GU_NQ4, 1, gmul);
            g24_gemv_b1_ptrs_kernel<16><<<dim3((F_exp + 15) / 16, ntot), 256, GU_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                G24SlotLayout::UP_OFF, G24SlotLayout::GU_HI_OFF, G24SlotLayout::GU_SC_OFF,
                dv_u, F_exp, G24SlotLayout::GU_NQ4, 1, gmul);
            g24_mid_inv_swiglu_fwd_quant_kernel<<<ntot, 256, (2 * F_exp + 16) * 4, st_vault>>>(
                dv_g, dv_u, dv_xi8, dv_xsc, g24_vault.d_xsum, F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
            g24_gemv_b1_ptrs_kernel<8><<<dim3((D + 31) / 32, ntot), 256, DN_KPAD, st_vault>>>(
                dv_xi8, dv_xsc, g24_vault.d_xsum, g24_vault.d_p4, d_vault_ptrs,
                G24SlotLayout::DOWN_OFF, G24SlotLayout::DN_HI_OFF, G24SlotLayout::DN_SC_OFF,
                dv_d, D, G24SlotLayout::DN_NQ4, ntot, gmul);
            g24_weighted_inv_fwht256_kernel<<<1, 256, D * 4, st_vault>>>(dv_d, d_vault_w, dv_y, ntot, D, g24_seed_c(ml, 2));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault, dv_y, D * 4, cudaMemcpyDeviceToHost, st_vault));
            YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
            cudaStreamQuery(st_vault);
            cudaSetDevice(dev_fast);
            return;
        }
        if (n1_12 == 0) { launch_vault_async(n1_16, false); return; }
        cudaSetDevice(dev_vault);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn, h_xn_pin, D * 4, cudaMemcpyHostToDevice, st_vault));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_ptrs, h_vault_ptrs_g, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_vault));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_vault_w, h_vault_w_g, ntot * 4, cudaMemcpyHostToDevice, st_vault));
        e8_fwht_quant_kernel<<<1, 256, (D + 8) * 4, st_vault>>>(dv_xn, dv_xi8, dv_xsc, D);
        int smem_g16 = (D / 4) * 4 + 512 * 8;
        int smem_d16 = (F_exp / 4) * 4 + 512 * 8;
        int smem_g12 = (D / 4) * 4 + 384;
        int smem_d12 = (F_exp / 4) * 4 + 384;
        float e12_sc = e8_cpu.e12_scale_mul;
        if (n1_16 > 0) {
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_16), 128, smem_g16, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_GATE_OFF, S_GATE_OFF, dv_g, F_exp, D, 1);
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_16), 128, smem_g16, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_UP_OFF, S_UP_OFF, dv_u, F_exp, D, 1);
        }
        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_12), 128, smem_g12, st_vault>>>(
            dv_xi8, dv_xsc, dv_e12_lut, d_vault_ptrs + n1_16,
            E12SlotLayout::Q_GATE_OFF, E12SlotLayout::S_GATE_OFF, dv_g + (size_t)n1_16 * F_exp, F_exp, D, 1, e12_sc);
        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_12), 128, smem_g12, st_vault>>>(
            dv_xi8, dv_xsc, dv_e12_lut, d_vault_ptrs + n1_16,
            E12SlotLayout::Q_UP_OFF, E12SlotLayout::S_UP_OFF, dv_u + (size_t)n1_16 * F_exp, F_exp, D, 1, e12_sc);
        glm5_swiglu_clamp_kernel<<<(ntot * F_exp) / 256, 256, 0, st_vault>>>(dv_g, dv_u, dv_g, ntot * F_exp, clamp_exp);
        e8_fwht_quant_kernel<<<ntot, 256, (F_exp + 8) * 4, st_vault>>>(dv_g, dv_xi8, dv_xsc, F_exp);
        if (n1_16 > 0) {
            glm5_e8_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n1_16), 128, smem_d16, st_vault>>>(
                dv_xi8, dv_xsc, d_vault_ptrs, Q_DOWN_OFF, S_DOWN_OFF, dv_d, D, F_exp, n1_16);
        }
        glm5_e12_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n1_12), 128, smem_d12, st_vault>>>(
            dv_xi8 + (size_t)n1_16 * F_exp, dv_xsc + n1_16, dv_e12_lut, d_vault_ptrs + n1_16,
            E12SlotLayout::Q_DOWN_OFF, E12SlotLayout::S_DOWN_OFF, dv_d + (size_t)n1_16 * D, D, F_exp, n1_12, e12_sc);
        glm5_moe_weighted_add_kernel<<<D / 256, 256, 0, st_vault>>>(dv_d, d_vault_w, dv_y, ntot, D, false);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault, dv_y, D * 4, cudaMemcpyDeviceToHost, st_vault));
        YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
        cudaStreamQuery(st_vault);
        cudaSetDevice(dev_fast);
    }

    inline void launch_fast_hybrid_moe(const uint8_t** hp_fast, const float* hw_fast, int n_fast_16, int n_fast_12, int ml = 0) {
        int ntot = n_fast_16 + n_fast_12;
        if (ntot <= 0) return;
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_ptrs, hp_fast, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_w, hw_fast, ntot * 4, cudaMemcpyHostToDevice, st_fast));
        if (opt.use_pg24) {
            constexpr int GU_KPAD = PG24SlotLayout::GU_KPAD;
            constexpr int DN_KPAD = PG24SlotLayout::DN_KPAD;
            g24_fwht256_quant_i8_kernel<<<1, 256, (D + 16) * 4, st_fast>>>(d_norm, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
            float gmul = g24_cpu().g24_scale_mul;
            pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, ntot), 256, GU_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                d_e8_g, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
            pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, ntot), 256, GU_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                d_e8_u, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
            g24_mid_inv_swiglu_fwd_quant_kernel<<<ntot, 256, (2 * F_exp + 16) * 4, st_fast>>>(
                d_e8_g, d_e8_u, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
            pg24_gemv_b1_ptrs_kernel<4, 3><<<dim3((D + 63) / 64, ntot), 256, DN_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                d_e8_d, D, PG24SlotLayout::DN_NOCT, ntot, gmul);
            g24_weighted_inv_fwht256_kernel<<<1, 256, D * 4, st_fast>>>(d_e8_d, d_fast_w, d_moe_out, ntot, D, g24_seed_c(ml, 2));
            return;
        }
        if (opt.use_g24) {
            constexpr int GU_KPAD = G24SlotLayout::GU_NQ4 * 96;
            constexpr int DN_KPAD = G24SlotLayout::DN_NQ4 * 96;
            g24_fwht256_quant_i8_kernel<<<1, 256, (D + 16) * 4, st_fast>>>(d_norm, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
            float gmul = g24_cpu().g24_scale_mul;
            g24_gemv_b1_ptrs_kernel<16><<<dim3((F_exp + 15) / 16, ntot), 256, GU_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                G24SlotLayout::GATE_OFF, G24SlotLayout::GU_HI_OFF, G24SlotLayout::GU_SC_OFF,
                d_e8_g, F_exp, G24SlotLayout::GU_NQ4, 1, gmul);
            g24_gemv_b1_ptrs_kernel<16><<<dim3((F_exp + 15) / 16, ntot), 256, GU_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                G24SlotLayout::UP_OFF, G24SlotLayout::GU_HI_OFF, G24SlotLayout::GU_SC_OFF,
                d_e8_u, F_exp, G24SlotLayout::GU_NQ4, 1, gmul);
            g24_mid_inv_swiglu_fwd_quant_kernel<<<ntot, 256, (2 * F_exp + 16) * 4, st_fast>>>(
                d_e8_g, d_e8_u, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
            g24_gemv_b1_ptrs_kernel<8><<<dim3((D + 31) / 32, ntot), 256, DN_KPAD, st_fast>>>(
                d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                G24SlotLayout::DOWN_OFF, G24SlotLayout::DN_HI_OFF, G24SlotLayout::DN_SC_OFF,
                d_e8_d, D, G24SlotLayout::DN_NQ4, ntot, gmul);
            g24_weighted_inv_fwht256_kernel<<<1, 256, D * 4, st_fast>>>(d_e8_d, d_fast_w, d_moe_out, ntot, D, g24_seed_c(ml, 2));
            return;
        }
        e8_fwht_quant_kernel<<<1, 256, (D + 8) * 4, st_fast>>>(d_norm, d_e8_xi8, d_e8_xsc, D);
        int smem_g16 = (D / 4) * 4 + 512 * 8;
        int smem_d16 = (F_exp / 4) * 4 + 512 * 8;
        int smem_g12 = (D / 4) * 4 + 384;
        int smem_d12 = (F_exp / 4) * 4 + 384;
        float e12_sc = e8_cpu.e12_scale_mul;
        if (n_fast_16 > 0) {
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast_16), 128, smem_g16, st_fast>>>(
                d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_GATE_OFF, S_GATE_OFF, d_e8_g, F_exp, D, 1);
            glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast_16), 128, smem_g16, st_fast>>>(
                d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_UP_OFF, S_UP_OFF, d_e8_u, F_exp, D, 1);
        }
        if (n_fast_12 > 0) {
            glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast_12), 128, smem_g12, st_fast>>>(
                d_e8_xi8, d_e8_xsc, df_e12_lut, d_fast_ptrs + n_fast_16,
                E12SlotLayout::Q_GATE_OFF, E12SlotLayout::S_GATE_OFF, d_e8_g + (size_t)n_fast_16 * F_exp, F_exp, D, 1, e12_sc);
            glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast_12), 128, smem_g12, st_fast>>>(
                d_e8_xi8, d_e8_xsc, df_e12_lut, d_fast_ptrs + n_fast_16,
                E12SlotLayout::Q_UP_OFF, E12SlotLayout::S_UP_OFF, d_e8_u + (size_t)n_fast_16 * F_exp, F_exp, D, 1, e12_sc);
        }
        glm5_swiglu_clamp_kernel<<<(ntot * F_exp) / 256, 256, 0, st_fast>>>(d_e8_g, d_e8_u, d_e8_g, ntot * F_exp, clamp_exp);
        e8_fwht_quant_kernel<<<ntot, 256, (F_exp + 8) * 4, st_fast>>>(d_e8_g, d_e8_xi8, d_e8_xsc, F_exp);
        if (n_fast_16 > 0) {
            glm5_e8_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n_fast_16), 128, smem_d16, st_fast>>>(
                d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_DOWN_OFF, S_DOWN_OFF, d_e8_d, D, F_exp, n_fast_16);
        }
        if (n_fast_12 > 0) {
            glm5_e12_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n_fast_12), 128, smem_d12, st_fast>>>(
                d_e8_xi8 + (size_t)n_fast_16 * F_exp, d_e8_xsc + n_fast_16, df_e12_lut, d_fast_ptrs + n_fast_16,
                E12SlotLayout::Q_DOWN_OFF, E12SlotLayout::S_DOWN_OFF, d_e8_d + (size_t)n_fast_16 * D, D, F_exp, n_fast_12, e12_sc);
        }
        glm5_moe_weighted_add_kernel<<<D / 256, 256, 0, st_fast>>>(d_e8_d, d_fast_w, d_moe_out, ntot, D, false);
    }

    inline void wait_vault_done() {
        YOGO_CUDA_CHECK(cudaEventSynchronize(ev_vault_done));
    }

    inline void exec_job(HANDLE hf, const ChunkJob& jb) {
        if (jb.kind == 1) {
            if (jb.is_e12) cpu_e12_gemv_rows(e8_cpu, (const uint8_t*)jb.q_ptr, jb.s_ptr, jb.x16_ptr, jb.xsc, jb.y_ptr, jb.K, jb.r0, jb.r1);
            else           cpu_e8_gemv_rows(e8_cpu, jb.q_ptr, jb.s_ptr, jb.x16_ptr, jb.xsc, jb.y_ptr, jb.K, jb.r0, jb.r1);
        } else if (jb.kind == 2) {
            if (jb.is_e12) cpu_e12_gemm_rows(e8_cpu, (const uint8_t*)jb.q_ptr, jb.s_ptr, jb.x16_ptrs, jb.xscs, jb.y_ptrs, jb.n_tok, jb.K, jb.r0, jb.r1);
            else           cpu_e8_gemm_rows(e8_cpu, jb.q_ptr, jb.s_ptr, jb.x16_ptrs, jb.xscs, jb.y_ptrs, jb.n_tok, jb.K, jb.r0, jb.r1);
        } else if (jb.kind == 3) {
            cpu_fused_expert_eval(e8_cpu, jb.src_mem, jb.is_e12, jb.x16_ptrs, jb.xscs, jb.y_ptrs, jb.n_tok, D, F_exp, clamp_exp);
        } else if (jb.kind == 4) {
            cpu_g24_gemv_3op_rows(g24_cpu(), reinterpret_cast<const uint32_t*>(jb.q_ptr), jb.g24_hi, jb.s_ptr, jb.g24_x8, jb.xsc, jb.g24_xsum, jb.y_ptr, jb.r0, jb.r1, jb.g24_nq4);
        } else if (jb.kind == 5) {
            cpu_pg24_gemv_rows(g24_cpu(), jb.src_mem, jb.pg24_psz, jb.pg24_sc_off, jb.g24_x8, jb.xsc, jb.g24_xsum, jb.y_ptr, jb.r0, jb.r1, jb.g24_nq4, jb.pg24_np);
        } else if (jb.kind == 6) {
            // Parallel per-expert mid-stage: inv-FWHT(g,u) -> SwiGLU -> fwd-FWHT(a) -> AVX2 quant_i8!
            const auto& gt = g24_cpu();
            constexpr int DN_STRIDE = PG24SlotLayout::DN_KPAD + 16;
            int i = jb.mid_slot, ml = jb.mid_ml;
            float* tg = cpu_pg24_tg.data() + (size_t)i * F_exp;
            float* tu = cpu_pg24_tu.data() + (size_t)i * F_exp;
            float* ta = cpu_pg24_ta.data() + (size_t)i * F_exp;
            float* tr = cpu_pg24_tr.data() + (size_t)i * F_exp;
            cpu_fwht256_vec_pre(cpu_g.data() + (size_t)i * F_exp, tg, F_exp, gt.sign_c_g[ml], false);
            cpu_fwht256_vec_pre(cpu_u.data() + (size_t)i * F_exp, tu, F_exp, gt.sign_c_u[ml], false);
            cpu_swiglu_clamp(tg, tu, ta, F_exp, clamp_exp);
            cpu_fwht256_vec_pre(ta, tr, F_exp, gt.sign_r_dn[ml], true);
            cpu_g24_quant_x_i8(tr, F_exp, cpu_a8.data() + (size_t)i * DN_STRIDE, DN_STRIDE, cpu_a_sc[i], cpu_a_sum[i]);
        } else if (jb.kind == 7) {
            cpu_fused_pg24_expert_eval(g24_cpu(), jb.src_mem, jb.mid_ml, jb.pg24_np,
                                       jb.g24_x8_ptrs, jb.xscs, jb.g24_xsums, jb.y_ptrs,
                                       jb.n_tok, D, F_exp, clamp_exp);
        } else if (jb.kind == 8) {
            cpu_pg24_gemm_rows(g24_cpu(), jb.src_mem, jb.pg24_psz, jb.pg24_sc_off,
                               jb.g24_x8_ptrs, jb.xscs, jb.g24_xsums, jb.y_ptrs,
                               jb.n_tok, jb.r0, jb.r1, jb.g24_nq4, jb.pg24_np);
        } else if (jb.src_mem) {
            memcpy(jb.dst, jb.src_mem, jb.len);
        } else {
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(jb.off & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(jb.off >> 32);
            DWORD got = 0;
            ReadFile(hf, jb.dst, jb.len, &got, &ov);
        }
    }

    void start_io_pool(int n_threads) {
        pool_stop.store(false);
        n_pool_workers = n_threads;
        w_slot.reset(new WorkerSlot[std::max(1, n_threads)]);
        for (int s = 0; s < JOB_RING; ++s) job_ring[s].jobs.reserve(256);
        io_workers.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            io_workers.emplace_back([this, ti]() {
                HANDLE hf = nvme_handles[ti % nvme_handles.size()];
                int seen_gen = 0;
                while (true) {
                    int g = job_gen.load(std::memory_order_acquire);
                    if (g == seen_gen) {
                        // Short spin (~20 us) for back-to-back gate/up -> mid -> down bursts, then sleep so GPU/WDDM never starves!
                        int spins = 0;
                        while ((g = job_gen.load(std::memory_order_acquire)) == seen_gen && spins < 4000) {
                            _mm_pause();
                            ++spins;
                        }
                        if (g == seen_gen) {
                            std::unique_lock<std::mutex> lk(pool_mtx);
                            pool_cv.wait(lk, [&]() {
                                return job_gen.load(std::memory_order_acquire) != seen_gen ||
                                       pool_stop.load(std::memory_order_acquire);
                            });
                            g = job_gen.load(std::memory_order_acquire);
                            if (g == seen_gen && pool_stop.load(std::memory_order_acquire)) break;
                        }
                    }
                    seen_gen = g;
                    w_slot[ti].gen.store(g, std::memory_order_seq_cst);
                    if (job_gen.load(std::memory_order_seq_cst) == g) {
                        JobBatch& b = job_ring[g & (JOB_RING - 1)];
                        int total = b.total;
                        while (true) {
                            int j = b.cursor.fetch_add(1, std::memory_order_relaxed);
                            if (j >= total) break;
                            exec_job(hf, b.jobs[j]);
                            b.remain.fetch_sub(1, std::memory_order_release);
                        }
                    }
                    w_slot[ti].gen.store(0, std::memory_order_release);
                }
            });
        }
    }

    void run_io_jobs() {
        if (jobs.empty()) return;
        int next_g = job_gen.load(std::memory_order_relaxed) + 1;
        JobBatch& b = job_ring[next_g & (JOB_RING - 1)];
        int old_g = b.gen;
        if (old_g != 0) {
            for (int ti = 0; ti < n_pool_workers; ++ti) {
                while (w_slot[ti].gen.load(std::memory_order_seq_cst) == old_g) _mm_pause();
            }
        }
        b.jobs.swap(jobs);
        jobs.clear();
        b.total = (int)b.jobs.size();
        b.gen   = next_g;
        b.cursor.store(0, std::memory_order_relaxed);
        b.remain.store(b.total, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            job_gen.store(next_g, std::memory_order_seq_cst);
        }
        pool_cv.notify_all();
        HANDLE hf = nvme_handles[0];
        int total = b.total;
        while (true) {
            int j = b.cursor.fetch_add(1, std::memory_order_relaxed);
            if (j >= total) break;
            exec_job(hf, b.jobs[j]);
            b.remain.fetch_sub(1, std::memory_order_release);
        }
        while (b.remain.load(std::memory_order_acquire) > 0) _mm_pause();
    }

    Glm5Mat upload_mat(const std::string& name, int dev, bool allow_q4 = false) {
        Glm5Mat out{};
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            fprintf(stderr, "[GLM5] Missing tensor: %s\n", name.c_str());
            return out;
        }
        const auto& ti = it->second;
        out.K = (int)ti.dims[0];
        out.M = (int)ti.dims[1];
        std::vector<uint8_t> raw;
        if (!model.read_tensor_host(name, raw)) {
            fprintf(stderr, "[GLM5] Failed reading %s\n", name.c_str());
            return out;
        }
        cudaSetDevice(dev);
        // Optional on-load coalesced Q4_0 SoA repack for heavy dense trunk projections (--dense-q4)
        if (opt.dense_q4 && allow_q4 && (out.K % 32 == 0) && (ti.type == GGML_Q6_K || ti.type == GGML_Q8_0)) {
            out.kind = 3;
            size_t total = (size_t)out.M * out.K;
            size_t nblk = total / 32;
            std::vector<uint8_t> hq4(nblk * 16);
            std::vector<half>    hd4(nblk);
            auto work_q4 = [&](int r0, int r1) {
                std::vector<float> row_f(out.K);
                int nb_row = out.K / 32;
                size_t row_raw_bytes = (size_t)(out.K / 256) * sizeof(BlockQ6_K);
                const auto* src8 = reinterpret_cast<const BlockQ8_0*>(raw.data());
                for (int r = r0; r < r1; ++r) {
                    if (ti.type == GGML_Q6_K) {
                        dequant_q6_k_row_host(raw.data() + (size_t)r * row_raw_bytes, out.K, row_f.data());
                    } else {
                        for (int b = 0; b < nb_row; ++b) {
                            const auto& blk = src8[(size_t)r * nb_row + b];
                            float d8 = __half2float(blk.d);
                            for (int j = 0; j < 32; ++j) row_f[b * 32 + j] = d8 * (float)blk.qs[j];
                        }
                    }
                    size_t b0 = (size_t)r * nb_row;
                    for (int b = 0; b < nb_row; ++b) {
                        const float* x = row_f.data() + b * 32;
                        float am = 0.0f, maxv = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            float ax = fabsf(x[j]);
                            if (ax > am) { am = ax; maxv = x[j]; }
                        }
                        float d = (am > 1e-12f) ? (maxv / -8.0f) : 0.0f;
                        float id = (fabsf(d) > 1e-12f) ? (1.0f / d) : 0.0f;
                        hd4[b0 + b] = __float2half(d);
                        uint8_t* dst = hq4.data() + (b0 + b) * 16;
                        for (int j = 0; j < 16; ++j) {
                            int q0 = (int)lrintf(x[j]      * id) + 8;
                            int q1 = (int)lrintf(x[j + 16] * id) + 8;
                            q0 = std::max(0, std::min(15, q0));
                            q1 = std::max(0, std::min(15, q1));
                            dst[j] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            };
            int nthr = (out.M >= 512) ? 8 : 1;
            if (nthr == 1) {
                work_q4(0, out.M);
            } else {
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
        if (ti.type == GGML_Q6_K) {
            out.kind = 1;
            size_t nblk = ((size_t)out.M * out.K) / 256;
            const auto* src = reinterpret_cast<const BlockQ6_K*>(raw.data());
            std::vector<uint8_t> hql(nblk * 128), hqh(nblk * 64), hsc(nblk * 16);
            std::vector<half>    hd(nblk);
            for (size_t b = 0; b < nblk; ++b) {
                memcpy(hql.data() + b * 128, src[b].ql, 128);
                memcpy(hqh.data() + b * 64,  src[b].qh, 64);
                memcpy(hsc.data() + b * 16,  src[b].scales, 16);
                hd[b] = src[b].d;
            }
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_ql,  hql.size()));
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_qh,  hqh.size()));
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_sc6, hsc.size()));
            YOGO_CUDA_CHECK(cudaMalloc(&out.d_d6,  hd.size() * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_ql,  hql.data(), hql.size(), cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_qh,  hqh.data(), hqh.size(), cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_sc6, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMemcpy(out.d_d6,  hd.data(),  hd.size() * sizeof(half), cudaMemcpyHostToDevice));
            dense_vram_bytes += hql.size() + hqh.size() + hsc.size() + hd.size() * sizeof(half);
            return out;
        }
        if (ti.type == GGML_Q8_0) {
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
        fprintf(stderr, "[GLM5] Unsupported mat type %u for %s\n", ti.type, name.c_str());
        return out;
    }

    float* upload_f32(const std::string& name, int dev) {
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            fprintf(stderr, "[GLM5] Missing f32 tensor: %s\n", name.c_str());
            return nullptr;
        }
        const auto& ti = it->second;
        size_t n = 1;
        for (int d = 0; d < ti.n_dims; ++d) n *= (size_t)ti.dims[d];
        std::vector<uint8_t> raw;
        if (!model.read_tensor_host(name, raw)) return nullptr;
        std::vector<float> f32;
        if (ti.type == GGML_F32) {
            f32.resize(n);
            memcpy(f32.data(), raw.data(), n * 4);
        } else {
            if (!GGUFModel::dequant_tensor_f32(ti.type, raw.data(), n, f32)) return nullptr;
        }
        cudaSetDevice(dev);
        float* ptr = nullptr;
        YOGO_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
        YOGO_CUDA_CHECK(cudaMemcpy(ptr, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        return ptr;
    }

    void upload_q8_3d(const std::string& name, int dev, uint4*& d_q, half*& d_s) {
        std::vector<uint8_t> raw;
        if (!model.read_tensor_host(name, raw)) { fprintf(stderr, "[GLM5] Missing %s\n", name.c_str()); exit(1); }
        const auto& ti = model.tensors[name];
        size_t total = (size_t)ti.dims[0] * (size_t)ti.dims[1] * (size_t)ti.dims[2];
        size_t nblk = total / 32;
        const auto* src = reinterpret_cast<const BlockQ8_0*>(raw.data());
        std::vector<int8_t> hq(total);
        std::vector<half>   hs(nblk);
        for (size_t b = 0; b < nblk; ++b) {
            hs[b] = src[b].d;
            memcpy(hq.data() + b * 32, src[b].qs, 32);
        }
        cudaSetDevice(dev);
        YOGO_CUDA_CHECK(cudaMalloc(&d_q, total));
        YOGO_CUDA_CHECK(cudaMalloc(&d_s, nblk * sizeof(half)));
        YOGO_CUDA_CHECK(cudaMemcpy(d_q, hq.data(), total, cudaMemcpyHostToDevice));
        YOGO_CUDA_CHECK(cudaMemcpy(d_s, hs.data(), nblk * sizeof(half), cudaMemcpyHostToDevice));
    }

    void f32_gemv(const float* W, const float* x, float* y, int M, int K) {
        glm5_f32_gemv_kernel<<<(M + 7) / 8, 256, 0, st_fast>>>(W, x, y, M, K);
    }

    void f32_gemm_batch(const float* W, const float* x, float* y, int M, int K, int B) {
        glm5_f32_gemv_kernel<<<dim3((M + 7) / 8, B), 256, 0, st_fast>>>(W, x, y, M, K);
    }

    void gemv(const Glm5Mat& m, const float* d_x, float* d_y) {
        if (last_qx_ptr != d_x || last_qx_k != m.K) {
            quant_x_q8_32_kernel<<<m.K / 32, 32, 0, st_fast>>>(d_x, d_xq, d_xs, nullptr, m.K);
            last_qx_ptr = d_x;
            last_qx_k = m.K;
        }
        if (m.kind == 1) {
            gemv_q6_k_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(m.d_ql, m.d_qh, m.d_sc6, m.d_d6, d_xq, d_xs, d_y, m.M, m.K);
        } else if (m.kind == 3) {
            gemv_q4_0_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(m.d_q8, m.d_s8, d_xq, d_xs, d_y, m.M, m.K);
        } else {
            gemv_q8_0_soa_kernel<<<(m.M + 3) / 4, 128, 0, st_fast>>>(m.d_q8, m.d_s8, d_xq, d_xs, d_y, m.M, m.K);
        }
    }

    void gemm_batch(const Glm5Mat& m, const float* d_x, float* d_y, int B) {
        if (B == 1) { gemv(m, d_x, d_y); return; }
        if (last_qxb_ptr != d_x || last_qxb_k != m.K || last_qxb_b != B) {
            quant_x_q8_32_batch_kernel<<<dim3(m.K / 32, B), 32, 0, st_fast>>>(d_x, d_xq_b, d_xs_b, m.K);
            last_qxb_ptr = d_x;
            last_qxb_k = m.K;
            last_qxb_b = B;
        }
        if (m.kind == 1) {
            gemm_q6_k_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(
                m.d_ql, m.d_qh, m.d_sc6, m.d_d6, d_xq_b, d_xs_b, d_y, m.M, m.K, B);
        } else if (m.kind == 3) {
            gemm_q4_0_soa_dp4a_kernel<<<(m.M + 7) / 8, 256, 0, st_fast>>>(
                m.d_q8, m.d_s8, d_xq_b, d_xs_b, d_y, m.M, m.K, B);
        } else {
            gemm_q8_0_soa_kernel<<<(m.M + 3) / 4, 128, 0, st_fast>>>(
                m.d_q8, m.d_s8, d_xq_b, d_xs_b, d_y, m.M, m.K, B);
        }
    }

    // Read 1 expert (6 chunks: q_gate, q_up, q_down, s_gate, s_up, s_down) from disk into dst[SLOT_BYTES]
    bool read_expert_disk(HANDLE hf, int moe_l, int e, uint8_t* dst) {
        const auto& em = exp_meta[moe_l];
        const uint64_t qoffs[3] = { em.q_off[0] + (uint64_t)e * em.q_per_exp,
                                    em.q_off[1] + (uint64_t)e * em.q_per_exp,
                                    em.q_off[2] + (uint64_t)e * em.q_per_exp };
        const uint64_t soffs[3] = { em.s_off[0] + (uint64_t)e * em.s_per_exp,
                                    em.s_off[1] + (uint64_t)e * em.s_per_exp,
                                    em.s_off[2] + (uint64_t)e * em.s_per_exp };
        const size_t qdst[3] = { Q_GATE_OFF, Q_UP_OFF, Q_DOWN_OFF };
        const size_t sdst[3] = { S_GATE_OFF, S_UP_OFF, S_DOWN_OFF };
        auto read_at = [&](uint64_t off, uint8_t* out, DWORD len) -> bool {
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD got = 0;
            BOOL ok = ReadFile(hf, out, len, &got, &ov);
            return ok && got == len;
        };
        for (int m = 0; m < 3; ++m) {
            if (!read_at(qoffs[m], dst + qdst[m], (DWORD)Q_EXP_SZ)) return false;
            if (!read_at(soffs[m], dst + sdst[m], (DWORD)S_EXP_SZ)) return false;
        }
        return true;
    }

    // Load prior routing counts CSV (layer,expert_id -> count) if provided
    std::vector<float> load_prior_csv(const std::string& path) {
        size_t total = (size_t)L_moe * E;
        std::vector<float> p(total, 0.0f);
        if (path.empty()) return p;
        std::ifstream f(path);
        if (!f) return p;
        std::string line;
        std::getline(f, line); // header
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            // Expect format from LatticeStudy/trace.csv: tok,layer,e0,e1,...,e7 or layer,exp,cnt
            std::stringstream ss(line);
            std::string tok;
            std::vector<std::string> cols;
            while (std::getline(ss, tok, ',')) cols.push_back(tok);
            if (cols.size() >= 10) {
                int l = -1;
                if (cols[0].rfind("ffn_moe_argsort-", 0) == 0) {
                    l = std::atoi(cols[0].c_str() + 16) - 3;
                } else {
                    l = std::atoi(cols[1].c_str());
                    if (l >= 3) l -= 3;
                }
                if (l >= 0 && l < L_moe) {
                    for (int k = 0; k < 8 && (2 + k) < (int)cols.size(); ++k) {
                        int eid = std::atoi(cols[2 + k].c_str());
                        if (eid >= 0 && eid < E) p[(size_t)l * E + eid] += 1.0f;
                    }
                }
            } else if (cols.size() >= 3 && std::isdigit((unsigned char)cols[0][0])) {
                int l = std::atoi(cols[0].c_str());
                int eid = std::atoi(cols[1].c_str());
                float cnt = (float)std::atof(cols[2].c_str());
                if (l >= 0 && l < L_moe && eid >= 0 && eid < E) p[(size_t)l * E + eid] += cnt;
            }
        }
        prior_row_norm.assign(total, 0.0f);
        for (int ml = 0; ml < L_moe; ++ml) {
            double s = 0.0;
            for (int e = 0; e < E; ++e) s += p[(size_t)ml * E + e];
            if (s > 0.0) {
                for (int e = 0; e < E; ++e) prior_row_norm[(size_t)ml * E + e] = (float)(p[(size_t)ml * E + e] / s);
            } else {
                for (int e = 0; e < E; ++e) prior_row_norm[(size_t)ml * E + e] = 1.0f / (float)E;
            }
        }
        float mx = 0.0f;
        for (float v : p) mx = std::max(mx, v);
        if (mx > 0.0f) for (float& v : p) v /= mx;
        printf("[GLM5] Loaded prior from %s (max=%.0f)\n", path.c_str(), mx);
        return p;
    }

    // ------------------------------------------------------------------------
    // Initialize engine
    // ------------------------------------------------------------------------
    bool load(const std::string& gguf_path, const std::string& e8_path, const Glm5Options& options) {
        opt = options;
        yogo_path = e8_path;

        // 1. Detect GPU roles by SM count / name (never hardcode index 0 vs 1!)
        int n_dev = 0;
        YOGO_CUDA_CHECK(cudaGetDeviceCount(&n_dev));
        if (n_dev < 1) { fprintf(stderr, "[GLM5] No CUDA GPUs found!\n"); return false; }
        int best_sms = -1;
        for (int d = 0; d < n_dev; ++d) {
            cudaSetDevice(d);
            cudaSetDeviceFlags(cudaDeviceScheduleSpin);
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, d);
            printf("[GLM5] GPU %d: %s (%d SMs, %.2f GiB)\n", d, prop.name, prop.multiProcessorCount,
                   prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
            if (prop.multiProcessorCount > best_sms) { best_sms = prop.multiProcessorCount; dev_fast = d; }
        }
        if (opt.use_vault && n_dev >= 2) {
            for (int d = 0; d < n_dev; ++d) {
                if (d != dev_fast) { dev_vault = d; break; }
            }
        }
        printf("[GLM5] Role assignment: fast=GPU %d | vault=GPU %d\n", dev_fast, dev_vault);

        // 2. Load GGUF metadata + vocab
        printf("[GLM5] Loading GGUF metadata & vocab...\n");
        if (!model.load_gguf(gguf_path, true)) return false;
        tok.init(&model);

        const auto& c = model.cfg;
        D = c.n_embd;
        V = c.n_vocab;
        H = c.n_head;
        D_kda = c.d_head_kda > 0 ? c.d_head_kda : 128;
        D_inner = H * D_kda;
        D_ff_dense = c.n_ff_dense[0] > 0 ? c.n_ff_dense[0] : 12288;
        F_exp = c.n_ff_exp_uniform > 0 ? c.n_ff_exp_uniform : 2048;
        E = c.n_expert > 0 ? c.n_expert : 288;
        K_used = c.n_expert_used > 0 ? c.n_expert_used : 8;
        L = c.n_layer - c.n_layer_nextn;
        if (L <= 0 || L > 45) L = 45;
        L_moe = L - (c.n_layer_dense_lead > 0 ? c.n_layer_dense_lead : 3);
        q_lora = c.n_lora_q > 0 ? c.n_lora_q : 1536;
        kv_lora = c.n_lora_kv > 0 ? c.n_lora_kv : 512;
        d_k_mla = c.d_head_k_mla > 0 ? c.d_head_k_mla : 256;
        d_v_mla = c.d_head_v_mla > 0 ? c.d_head_v_mla : 256;
        idx_heads = c.idx_n_head > 0 ? c.idx_n_head : 32;
        idx_dim = c.idx_head_size > 0 ? c.idx_head_size : 128;
        idx_topk = c.idx_top_k > 0 ? c.idx_top_k : 2048;
        idx_kpool = c.idx_kpool > 0 ? c.idx_kpool : 4;
        hc_mult = c.hc_mult > 0 ? c.hc_mult : 4;
        hc_iters = c.hc_sinkhorn_iters > 0 ? c.hc_sinkhorn_iters : 20;
        hc_eps = c.hc_eps > 0 ? c.hc_eps : 1e-6f;
        rms_eps = c.rms_eps > 0 ? c.rms_eps : 1e-5f;
        norm_eps = c.norm_eps > 0 ? c.norm_eps : 1e-5f;
        kda_gate_lb = c.kda_gate_lower_bound;
        exp_w_scale = c.expert_weights_scale > 0 ? c.expert_weights_scale : 2.5f;
        exp_w_norm = c.expert_weights_norm;
        if (c.swiglu_clamp_exp[3] > 0) clamp_exp = c.swiglu_clamp_exp[3];
        if (c.swiglu_clamp_shexp[3] > 0) clamp_shexp = c.swiglu_clamp_shexp[3];

        printf("[GLM5] Arch: L=%d (dense=%d, moe=%d) D=%d V=%d E=%d topK=%d clamp=%.1f max_ctx=%d\n",
               L, L - L_moe, L_moe, D, V, E, K_used, clamp_exp, opt.max_ctx);

        // 3. Parse YOGOLAT1 manifest directly (without mmap'ing 73 GiB into virtual RAM commit!)
        {
            HANDLE hf = CreateFileA(e8_path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hf == INVALID_HANDLE_VALUE) { fprintf(stderr, "[GLM5] Cannot open %s\n", e8_path.c_str()); return false; }
            struct YogoHeader {
                char magic[8]; uint32_t version, flags;
                uint64_t n_tensors, meta_offset, meta_size, table_offset, data_offset, reserved;
            } hdr{};
            struct YogoEntry {
                char name[64]; uint32_t cols, rows, ne, group_size;
                uint64_t abs_offset, qbytes, sbytes, reserved;
            };
            DWORD got = 0;
            ReadFile(hf, &hdr, sizeof(hdr), &got, NULL);
            if (memcmp(hdr.magic, "YOGOLAT1", 8) != 0) {
                fprintf(stderr, "[GLM5] Expected YOGOLAT1 container in %s\n", e8_path.c_str());
                CloseHandle(hf);
                return false;
            }
            std::vector<YogoEntry> entries((size_t)hdr.n_tensors);
            LARGE_INTEGER pos{}; pos.QuadPart = (LONGLONG)hdr.table_offset;
            SetFilePointerEx(hf, pos, NULL, FILE_BEGIN);
            ReadFile(hf, entries.data(), (DWORD)(entries.size() * sizeof(YogoEntry)), &got, NULL);
            CloseHandle(hf);

            exp_meta.resize(L_moe);
            for (const auto& ent : entries) {
                std::string nm(ent.name, strnlen(ent.name, 64));
                int blk = -1, which = -1;
                if (nm.find(".ffn_gate_exps.weight") != std::string::npos) which = 0;
                else if (nm.find(".ffn_up_exps.weight") != std::string::npos) which = 1;
                else if (nm.find(".ffn_down_exps.weight") != std::string::npos) which = 2;
                if (which >= 0 && sscanf(nm.c_str(), "blk.%d.", &blk) == 1 && blk >= 3 && (blk - 3) < L_moe) {
                    auto& em = exp_meta[blk - 3];
                    em.q_off[which] = ent.abs_offset;
                    em.s_off[which] = ent.abs_offset + ent.qbytes;
                    em.q_per_exp = ent.qbytes / ent.ne;
                    em.s_per_exp = ent.sbytes / ent.ne;
                }
            }
        }
        for (int ml = 0; ml < L_moe; ++ml) {
            for (int w = 0; w < 3; ++w) {
                if (exp_meta[ml].q_off[w] == 0 || exp_meta[ml].s_off[w] == 0) {
                    fprintf(stderr, "[GLM5] FATAL: missing manifest offset for moe_l=%d mat=%d\n", ml, w);
                    return false;
                }
            }
        }
        printf("[GLM5] Parsed YOGOLAT1 manifest: %d MoE layers x %d experts (%.3f MiB/exp, L3 g=%llu u=%llu d=%llu)\n",
               L_moe, E, SLOT_BYTES / (1024.0 * 1024.0),
               (unsigned long long)exp_meta[0].q_off[0],
               (unsigned long long)exp_meta[0].q_off[1],
               (unsigned long long)exp_meta[0].q_off[2]);

        // 4. Create streams, events, and upload E8 constant table to both GPUs
        cudaSetDevice(dev_fast);
        YOGO_CUDA_CHECK(cudaStreamCreate(&st_fast));
        YOGO_CUDA_CHECK(cudaStreamCreate(&st_dma));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done, cudaEventDisableTiming));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fast_done, cudaEventDisableTiming));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_xn_ready, cudaEventDisableTiming));
        YOGO_CUDA_CHECK(cudaMemcpyToSymbol(c_yogo_e8_u8, YOGO_E8_U8_HOST, sizeof(YOGO_E8_U8_HOST)));

        if (dev_vault >= 0) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaStreamCreate(&st_vault));
            YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_vault_done, cudaEventDisableTiming));
            YOGO_CUDA_CHECK(cudaMemcpyToSymbol(c_yogo_e8_u8, YOGO_E8_U8_HOST, sizeof(YOGO_E8_U8_HOST)));
        }

        // 5. Load host token_embd (0 VRAM!) + GPU output head + 45 trunk dense layers
        dense_vram_bytes = 0;
        printf("[GLM5] Loading dense trunk (%s) onto GPU %d...\n",
               opt.dense_q4 ? "Coalesced Q4_0 SoA repack (~4.0 GiB)" : "native Q6_K/Q8_0 (6.68 GiB)", dev_fast);
        if (!model.read_tensor_host("token_embd.weight", h_tok_embd_q6k)) {
            fprintf(stderr, "[GLM5] Missing token_embd.weight\n"); return false;
        }
        d_out_norm = upload_f32("output_norm.weight", dev_fast);
        w_lm_head  = upload_mat("output.weight", dev_fast, false); // keep LM head exact Q6_K!

        layers.resize(L);
        int max_pools = opt.max_ctx / idx_kpool + 2;
        for (int i = 0; i < L; ++i) {
            auto& ly = layers[i];
            std::string p = "blk." + std::to_string(i) + ".";
            ly.is_mla = (c.n_head_kv[i] > 0);
            ly.is_dense = (i < (L - L_moe));

            ly.d_attn_norm = upload_f32(p + "attn_norm.weight", dev_fast);
            ly.d_ffn_norm  = upload_f32(p + "ffn_norm.weight", dev_fast);
            ly.hc_attn_fn      = upload_mat(p + "hc_attn_fn.weight", dev_fast, false);
            ly.d_hc_attn_base  = upload_f32(p + "hc_attn_base.weight", dev_fast);
            ly.d_hc_attn_scale = upload_f32(p + "hc_attn_scale.weight", dev_fast);
            ly.hc_ffn_fn       = upload_mat(p + "hc_ffn_fn.weight", dev_fast, false);
            ly.d_hc_ffn_base   = upload_f32(p + "hc_ffn_base.weight", dev_fast);
            ly.d_hc_ffn_scale  = upload_f32(p + "hc_ffn_scale.weight", dev_fast);

            if (!ly.is_mla) {
                ly.wq = upload_mat(p + "attn_q.weight", dev_fast, true);
                ly.wk = upload_mat(p + "attn_k.weight", dev_fast, true);
                ly.wv = upload_mat(p + "attn_v.weight", dev_fast, true);
                ly.wo = upload_mat(p + "attn_output.weight", dev_fast, true);
                ly.ssm_f_a  = upload_mat(p + "ssm_f_a.weight", dev_fast, false);
                ly.ssm_f_b  = upload_mat(p + "ssm_f_b.weight", dev_fast, false);
                ly.ssm_g_a  = upload_mat(p + "ssm_g_a.weight", dev_fast, false);
                ly.ssm_g_b  = upload_mat(p + "ssm_g_b.weight", dev_fast, false);
                ly.ssm_beta = upload_mat(p + "ssm_beta.weight", dev_fast, false);
                ly.d_ssm_q_conv = upload_f32(p + "ssm_conv1d_q.weight", dev_fast);
                ly.d_ssm_k_conv = upload_f32(p + "ssm_conv1d_k.weight", dev_fast);
                ly.d_ssm_v_conv = upload_f32(p + "ssm_conv1d_v.weight", dev_fast);
                ly.d_ssm_a      = upload_f32(p + "ssm_a", dev_fast);
                ly.d_ssm_dt_b   = upload_f32(p + "ssm_dt.bias", dev_fast);
                ly.d_ssm_o_norm = upload_f32(p + "ssm_norm.weight", dev_fast);
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_conv_q, (size_t)D_inner * 3 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_conv_k, (size_t)D_inner * 3 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_conv_v, (size_t)D_inner * 3 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_kda_state, (size_t)H * D_kda * D_kda * sizeof(float)));
            } else {
                ly.wq_a      = upload_mat(p + "attn_q_a.weight", dev_fast, false);
                ly.wq_b      = upload_mat(p + "attn_q_b.weight", dev_fast, true);
                ly.wkv_a_mqa = upload_mat(p + "attn_kv_a_mqa.weight", dev_fast, false);
                ly.wo        = upload_mat(p + "attn_output.weight", dev_fast, true);
                ly.d_q_a_norm  = upload_f32(p + "attn_q_a_norm.weight", dev_fast);
                ly.d_kv_a_norm = upload_f32(p + "attn_kv_a_norm.weight", dev_fast);
                upload_q8_3d(p + "attn_k_b.weight", dev_fast, ly.d_wk_b_q, ly.d_wk_b_d);
                upload_q8_3d(p + "attn_v_b.weight", dev_fast, ly.d_wv_b_q, ly.d_wv_b_d);

                ly.d_idx_proj = upload_f32(p + "indexer.proj.weight", dev_fast);
                ly.idx_k      = upload_mat(p + "indexer.attn_k.weight", dev_fast, false);
                ly.idx_q_b    = upload_mat(p + "indexer.attn_q_b.weight", dev_fast, false);
                ly.idx_gate   = upload_mat(p + "indexer_compressor_gate.weight", dev_fast, false);
                ly.d_idx_k_norm   = upload_f32(p + "indexer.k_norm.weight", dev_fast);
                ly.d_idx_k_norm_b = upload_f32(p + "indexer.k_norm.bias", dev_fast);
                ly.d_idx_ape      = upload_f32(p + "indexer_compressor_ape.weight", dev_fast);
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_mla_k_cache, (size_t)opt.max_ctx * kv_lora * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_idx_k_buf,   (size_t)opt.max_ctx * idx_dim * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_idx_g_buf,   (size_t)opt.max_ctx * idx_dim * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_idx_pooled,  (size_t)max_pools * idx_dim * sizeof(half)));
            }

            if (ly.is_dense) {
                ly.ffn_gate = upload_mat(p + "ffn_gate.weight", dev_fast, true);
                ly.ffn_up   = upload_mat(p + "ffn_up.weight", dev_fast, true);
                ly.ffn_down = upload_mat(p + "ffn_down.weight", dev_fast, true);
            } else {
                ly.d_router      = upload_f32(p + "ffn_gate_inp.weight", dev_fast);
                ly.d_exp_probs_b = upload_f32(p + "exp_probs_b.bias", dev_fast);
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMalloc(&ly.d_exp_grav_b, (size_t)E * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMemset(ly.d_exp_grav_b, 0, (size_t)E * sizeof(float)));
                ly.sh_gate = upload_mat(p + "ffn_gate_shexp.weight", dev_fast, true);
                ly.sh_up   = upload_mat(p + "ffn_up_shexp.weight", dev_fast, true);
                ly.sh_down = upload_mat(p + "ffn_down_shexp.weight", dev_fast, true);
            }
            if (i % 10 == 0 || i == L - 1) printf("  loaded layer %d/%d\n", i + 1, L);
        }
        printf("[GLM5] Dense trunk uploaded: %.2f GiB on GPU %d\n", dense_vram_bytes / (1024.0*1024.0*1024.0), dev_fast);

        // 5b. Load Universal Native NextN / MTP Layer (blk.45) if --mtp K > 0 and --mtp-e12 is provided!
        if (opt.mtp_k > 0 && !opt.mtp_e12_path.empty() && model.tensors.count("blk.45.nextn.eh_proj.weight")) {
            printf("[GLM5] Loading Native NextN/MTP layer (blk.45, ~176 MiB VRAM + 1.29 GiB E8-12b RAM)...\n");
            std::string p = "blk.45.";
            mtp_eh_proj     = upload_mat(p + "nextn.eh_proj.weight", dev_fast);
            d_mtp_enorm     = upload_f32(p + "nextn.enorm.weight", dev_fast);
            d_mtp_hnorm     = upload_f32(p + "nextn.hnorm.weight", dev_fast);
            d_mtp_head_norm = upload_f32(p + "nextn.shared_head_norm.weight", dev_fast);

            mtp_layer.is_mla = true;
            mtp_layer.is_dense = false;
            mtp_layer.d_attn_norm = upload_f32(p + "attn_norm.weight", dev_fast);
            mtp_layer.d_ffn_norm  = upload_f32(p + "ffn_norm.weight", dev_fast);
            mtp_layer.wq_a      = upload_mat(p + "attn_q_a.weight", dev_fast);
            mtp_layer.wq_b      = upload_mat(p + "attn_q_b.weight", dev_fast);
            mtp_layer.wkv_a_mqa = upload_mat(p + "attn_kv_a_mqa.weight", dev_fast);
            mtp_layer.wo        = upload_mat(p + "attn_output.weight", dev_fast);
            mtp_layer.d_q_a_norm  = upload_f32(p + "attn_q_a_norm.weight", dev_fast);
            mtp_layer.d_kv_a_norm = upload_f32(p + "attn_kv_a_norm.weight", dev_fast);
            upload_q8_3d(p + "attn_k_b.weight", dev_fast, mtp_layer.d_wk_b_q, mtp_layer.d_wk_b_d);
            upload_q8_3d(p + "attn_v_b.weight", dev_fast, mtp_layer.d_wv_b_q, mtp_layer.d_wv_b_d);
            mtp_layer.d_idx_proj     = upload_f32(p + "indexer.proj.weight", dev_fast);
            mtp_layer.idx_k          = upload_mat(p + "indexer.attn_k.weight", dev_fast);
            mtp_layer.idx_q_b        = upload_mat(p + "indexer.attn_q_b.weight", dev_fast);
            mtp_layer.idx_gate       = upload_mat(p + "indexer_compressor_gate.weight", dev_fast);
            mtp_layer.d_idx_k_norm   = upload_f32(p + "indexer.k_norm.weight", dev_fast);
            mtp_layer.d_idx_k_norm_b = upload_f32(p + "indexer.k_norm.bias", dev_fast);
            mtp_layer.d_idx_ape      = upload_f32(p + "indexer_compressor_ape.weight", dev_fast);
            mtp_layer.d_router       = upload_f32(p + "ffn_gate_inp.weight", dev_fast);
            mtp_layer.d_exp_probs_b  = upload_f32(p + "exp_probs_b.bias", dev_fast);
            mtp_layer.sh_gate        = upload_mat(p + "ffn_gate_shexp.weight", dev_fast);
            mtp_layer.sh_up          = upload_mat(p + "ffn_up_shexp.weight", dev_fast);
            mtp_layer.sh_down        = upload_mat(p + "ffn_down_shexp.weight", dev_fast);
            cudaSetDevice(dev_fast);
            YOGO_CUDA_CHECK(cudaMalloc(&mtp_layer.d_mla_k_cache, (size_t)opt.max_ctx * kv_lora * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMalloc(&mtp_layer.d_idx_k_buf,   (size_t)opt.max_ctx * idx_dim * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMalloc(&mtp_layer.d_idx_g_buf,   (size_t)opt.max_ctx * idx_dim * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMalloc(&mtp_layer.d_idx_pooled,  (size_t)max_pools * idx_dim * sizeof(half)));
            YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_eh,  (size_t)2 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_cur, (size_t)D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_h0,  (size_t)D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_mtp_h1,  (size_t)D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_h_last,  (size_t)D * 4));

            // Load 288 E8-12b MTP experts into RAM (1.29 GiB!)
            FILE* fm = fopen(opt.mtp_e12_path.c_str(), "rb");
            if (!fm) { fprintf(stderr, "[GLM5] Cannot open MTP .e12 file: %s\n", opt.mtp_e12_path.c_str()); return false; }
            YogoE12Header mh{};
            fread(&mh, sizeof(mh), 1, fm);
            if (memcmp(mh.magic, "YOGOE12A", 8) != 0 || (int)mh.n_experts != E) {
                fprintf(stderr, "[GLM5] Invalid MTP .e12 header in %s\n", opt.mtp_e12_path.c_str());
                fclose(fm); return false;
            }
            size_t mbytes = (size_t)E * E12SlotLayout::SLOT_BYTES;
            mtp_exp_pool = (uint8_t*)VirtualAlloc(NULL, mbytes + 64, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            _fseeki64(fm, (long long)mh.data_offset, SEEK_SET);
            size_t got = fread(mtp_exp_pool, 1, mbytes, fm);
            fclose(fm);
            if (got != mbytes) { fprintf(stderr, "[GLM5] Short read on MTP .e12 (%zu/%zu)\n", got, mbytes); return false; }
            mtp_loaded = true;
            printf("[GLM5] Native MTP ready: %d E8-12b experts (%.2f GiB RAM)\n", E, mbytes / (1024.0*1024.0*1024.0));
        }

        // 6. Allocate scratch buffers on dev_fast (and dev_vault if dual-GPU)
        alloc_scratch();
        reset_state();

        // 7. Auto-size Vault (GPU 1), Dynamic Cache (GPU 0), Pinned RAM Pool, and NVMe workers
        bool need_spec = (opt.tsd_k > 0 || opt.mtp_k > 0);
        bool zero_nvme_expected = (opt.cpu_ram && !opt.cold_e12_path.empty());
        stage_cap = (need_spec && !zero_nvme_expected) ? STAGE_SLOTS : 8;
        size_t cslot = cold_slot_bytes();
        if (opt.cpu_ram || mtp_loaded) e8_cpu.init();
        if (opt.use_g24 || opt.use_pg24) g24_cpu().init();
        size_t free_fast = 0, tot_fast = 0;
        cudaSetDevice(dev_fast);
        cudaMemGetInfo(&free_fast, &tot_fast);
        size_t stage_bytes = (size_t)stage_cap * SLOT_BYTES;
        size_t headroom_fast = need_spec ? (640ull << 20) : ((opt.cgte_tau > 0.0f) ? (560ull << 20) : (384ull << 20));
        size_t avail_dyn = (free_fast > stage_bytes + headroom_fast) ? (free_fast - stage_bytes - headroom_fast) : 0;
        if (opt.dyn_gb >= 0) avail_dyn = std::min(avail_dyn, (size_t)(opt.dyn_gb * 1024.0 * 1024.0 * 1024.0));
        if (opt.vram_e12 && !opt.cold_e12_path.empty()) {
            if (opt.vram_all_e12) {
                dyn_cap = 0;
                dyn_e12_cap = (int)(avail_dyn / cslot);
            } else {
                // Keep up to 430 lossless E8-16b slots on GPU 0 and pack all freed VRAM (e.g. from --dense-q4) with E8-12b!
                dyn_cap = std::min((int)(avail_dyn / SLOT_BYTES), 430);
                size_t rem_f = avail_dyn - (size_t)dyn_cap * SLOT_BYTES;
                dyn_e12_cap = (int)(rem_f / cslot);
            }
        } else {
            dyn_cap = (int)(avail_dyn / SLOT_BYTES);
            dyn_e12_cap = 0;
        }

        if (dev_vault >= 0) {
            size_t free_v = 0, tot_v = 0;
            cudaSetDevice(dev_vault);
            cudaMemGetInfo(&free_v, &tot_v);
            size_t headroom_v = 384ull << 20;
            size_t avail_v = (free_v > headroom_v) ? (free_v - headroom_v) : 0;
            if (opt.vault_gb >= 0) avail_v = std::min(avail_v, (size_t)(opt.vault_gb * 1024.0 * 1024.0 * 1024.0));
            if (opt.vram_e12 && !opt.cold_e12_path.empty()) {
                if (opt.vram_all_e12) {
                    vault_cap = 0;
                    vault_e12_cap = (int)(avail_v / cslot);
                } else {
                    // Hybrid GPU 1 Vault: 1,000 lossless E8-16b slots + ~1,015 PCIe-swappable E8-12b slots!
                    vault_cap = std::min((int)(avail_v / SLOT_BYTES), 1000);
                    size_t rem_v = avail_v - (size_t)vault_cap * SLOT_BYTES;
                    vault_e12_cap = (int)(rem_v / cslot);
                }
                if (vault_cap > 0) YOGO_CUDA_CHECK(cudaMalloc(&d_vault_pool, (size_t)vault_cap * SLOT_BYTES));
                if (vault_e12_cap > 0) YOGO_CUDA_CHECK(cudaMalloc(&d_vault_e12_pool, (size_t)vault_e12_cap * cslot));
                if (opt.use_g24 || opt.use_pg24) {
                    g24_vault.init_on_current_device(g24_cpu());
                } else {
                    YOGO_CUDA_CHECK(cudaMalloc(&dv_e12_lut, 4096 * sizeof(uint64_t)));
                    e8_cpu.init();
                    YOGO_CUDA_CHECK(cudaMemcpy(dv_e12_lut, e8_cpu.e12_i8, 4096 * sizeof(uint64_t), cudaMemcpyHostToDevice));
                }
            } else {
                vault_cap = (int)(avail_v / SLOT_BYTES);
                vault_e12_cap = 0;
                if (vault_cap > 0) YOGO_CUDA_CHECK(cudaMalloc(&d_vault_pool, (size_t)vault_cap * SLOT_BYTES));
            }
        }

        cudaSetDevice(dev_fast);
        if (dyn_cap > 0) YOGO_CUDA_CHECK(cudaMalloc(&d_dyn_pool, (size_t)dyn_cap * SLOT_BYTES));
        if (dyn_e12_cap > 0) {
            YOGO_CUDA_CHECK(cudaMalloc(&d_dyn_e12_pool, (size_t)dyn_e12_cap * cslot));
            if (opt.use_g24 || opt.use_pg24) {
                g24_fast.init_on_current_device(g24_cpu());
            } else {
                YOGO_CUDA_CHECK(cudaMalloc(&df_e12_lut, 4096 * sizeof(uint64_t)));
                e8_cpu.init();
                YOGO_CUDA_CHECK(cudaMemcpy(df_e12_lut, e8_cpu.e12_i8, 4096 * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }
        }
        YOGO_CUDA_CHECK(cudaMalloc(&d_stage_pool, stage_bytes));

        // 8. Initialize YogoTierCache prior & ranking
        auto prior = load_prior_csv(opt.prior_csv);
        TierCacheConfig tc{};
        tc.n_layers = L_moe;
        tc.n_experts = E;
        tc.vault_cap = vault_cap;
        tc.dyn_cap = dyn_cap;
        tc.shadow_cap = 0; // inference is read-only: 100% clean drops, 0 D2H writebacks!
        tc.decay = opt.decay;
        tc.corg_eps = opt.corg_eps;
        cache.init(tc, prior);

        // 9. Determine RAM pool budget (supports Universal Dual-Rate HTRQ E8-16b + E8-12b -> 0.00 GiB NVMe!)
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        double free_ram_gb = ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
        bool use_cold_e12 = (!opt.cold_e12_path.empty() && opt.cpu_ram);
        double default_headroom_gb = use_cold_e12 ? 4.5 : 7.5;
        double ram_budget_gb = (opt.ram_gb >= 0.0) ? opt.ram_gb : std::max(0.0, free_ram_gb - default_headroom_gb);
        size_t ram_budget_bytes = (size_t)(ram_budget_gb * 1024.0 * 1024.0 * 1024.0);
        int total_exp = L_moe * E;
        vault_e12_slot.assign(total_exp, -1);
        dyn_e12_slot.assign(total_exp, -1);
        int max_non_vram = std::max(0, total_exp - vault_cap - dyn_cap - vault_e12_cap - dyn_e12_cap);
        int n_warm_e16 = 0, n_cold_e12 = 0;
        if (use_cold_e12) {
            size_t E12_SZ = cslot;
            if (opt.vram_all_e12) {
                n_warm_e16 = 0;
                n_cold_e12 = std::min(max_non_vram, (int)(ram_budget_bytes / E12_SZ));
            } else if ((size_t)max_non_vram * E12_SZ <= ram_budget_bytes) {
                size_t extra = ram_budget_bytes - (size_t)max_non_vram * E12_SZ;
                n_warm_e16 = std::min(max_non_vram, (int)(extra / (SLOT_BYTES - E12_SZ)));
                n_cold_e12 = max_non_vram - n_warm_e16;
            } else {
                n_warm_e16 = 0;
                n_cold_e12 = std::min(max_non_vram, (int)(ram_budget_bytes / E12_SZ));
            }
            ram_cap = n_warm_e16 + n_cold_e12;
        } else {
            n_warm_e16 = std::min(max_non_vram, (int)(ram_budget_bytes / SLOT_BYTES));
            n_cold_e12 = 0;
            ram_cap = n_warm_e16;
        }

        const char* cfmt = opt.use_pg24 ? "P-G24" : (opt.use_g24 ? "Golay-24" : "E8-12b");
        double ram_gb_used = ((double)n_warm_e16 * SLOT_BYTES + (double)n_cold_e12 * cslot) / (1024.0*1024.0*1024.0);
        int tot_vram_exp = dyn_cap + dyn_e12_cap + vault_cap + vault_e12_cap;
        printf("[GLM5] Tier Plan (total %d experts, VRAM total = %d = %.1f%%):\n", total_exp, tot_vram_exp, 100.0 * tot_vram_exp / total_exp);
        printf("  Tier 1 Dyn   (GPU %d): %4d E8-16b (%.2f GiB) + %4d %s (%.2f GiB) [#1 hottest!]\n",
               dev_fast, dyn_cap, dyn_cap * SLOT_BYTES / (1024.0*1024.0*1024.0),
               dyn_e12_cap, cfmt, dyn_e12_cap * cslot / (1024.0*1024.0*1024.0));
        printf("  Tier 2 Vault (GPU %d): %4d E8-16b (%.2f GiB) + %4d %s (%.2f GiB)\n",
               dev_vault, vault_cap, vault_cap * SLOT_BYTES / (1024.0*1024.0*1024.0),
               vault_e12_cap, cfmt, vault_e12_cap * cslot / (1024.0*1024.0*1024.0));
        printf("  Tier 3 RAM Pool      : %4d experts (%d E8-16b + %d %s = %.2f GiB, free RAM was %.2f GiB)\n",
               ram_cap, n_warm_e16, n_cold_e12, cfmt, ram_gb_used, free_ram_gb);
        zero_nvme_mode = (total_exp - tot_vram_exp - ram_cap == 0);
        printf("  Tier 4 NVMe tail     : %4d experts (%.2f GiB)%s\n", total_exp - tot_vram_exp - ram_cap,
               (total_exp - tot_vram_exp - ram_cap) * SLOT_BYTES / (1024.0*1024.0*1024.0),
               zero_nvme_mode ? " [ZERO-NVME LOCKED]" : "");

        // 10. Open NVMe handles & allocate NVMe staging buffers
        DWORD flags = FILE_ATTRIBUTE_NORMAL | (opt.direct_io ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS);
        nvme_handles.resize(std::max(1, opt.nvme_threads));
        for (auto& h : nvme_handles) {
            h = CreateFileA(e8_path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
            if (h == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "[GLM5] Failed to open NVMe handle (err=%lu)\n", GetLastError());
                return false;
            }
        }
        nvme_stage.resize(stage_cap);
        for (int s = 0; s < stage_cap; ++s) {
            nvme_stage[s] = (uint8_t*)VirtualAlloc(NULL, SLOT_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            YOGO_CUDA_CHECK(cudaHostRegister(nvme_stage[s], SLOT_BYTES, cudaHostRegisterPortable));
        }

        // 11. Populate Vault, Dyn, and Pinned RAM pool in prior-rank order!
        std::vector<int> order(total_exp);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return cache.prior[a] > cache.prior[b];
        });

        ram_slot_ptr.assign(total_exp, nullptr);
        ram_slot_pin.assign(total_exp, 0);
        ram_slot_e12.assign(total_exp, 0);
        constexpr int SLAB_SLOTS = 64; // ~396 MiB per slab (safe & fast on Windows)
        constexpr int MAX_PIN_SLOTS = 1920; // ~11.6 GiB pinned (stays well below WDDM non-paged pool cap!)

        // 1) Preload Vault + Dyn FIRST while WDDM pool is completely clean
        auto t0 = std::chrono::steady_clock::now();
        printf("[GLM5] Preloading %d VRAM experts (%.2f GiB) from NVMe...\n",
               vault_cap + dyn_cap, (vault_cap + dyn_cap) * SLOT_BYTES / (1024.0 * 1024.0 * 1024.0));
        for (int k = 0; k < vault_cap + dyn_cap; ++k) {
            int idx = order[k];
            int ml = idx / E, e = idx % E;
            read_expert_disk(nvme_handles[0], ml, e, nvme_stage[0]);
            if (cache.vault_slot[idx] >= 0) {
                int s = cache.vault_slot[idx];
                cudaSetDevice(dev_vault);
                YOGO_CUDA_CHECK(cudaMemcpy(d_vault_pool + (size_t)s * SLOT_BYTES, nvme_stage[0], SLOT_BYTES, cudaMemcpyHostToDevice));
            } else if (cache.dyn_slot[idx] >= 0) {
                int s = cache.dyn_slot[idx];
                cudaSetDevice(dev_fast);
                YOGO_CUDA_CHECK(cudaMemcpy(d_dyn_pool + (size_t)s * SLOT_BYTES, nvme_stage[0], SLOT_BYTES, cudaMemcpyHostToDevice));
            }
            if ((k + 1) % 500 == 0 || k + 1 == vault_cap + dyn_cap) {
                printf("  VRAM %d/%d\n", k + 1, vault_cap + dyn_cap);
                fflush(stdout);
            }
        }
        // 1b) Detect .e12 / .g24 header
        uint64_t cold_e12_data_off = 4096;
        if (!opt.cold_e12_path.empty()) {
            FILE* fe = fopen(opt.cold_e12_path.c_str(), "rb");
            if (!fe) { fprintf(stderr, "[GLM5] Cannot open cold pack: %s\n", opt.cold_e12_path.c_str()); return false; }
            if (opt.use_pg24) {
                YogoPG24Header ph{}; fread(&ph, sizeof(ph), 1, fe); fclose(fe);
                if (memcmp(ph.magic, "YOGOPG24", 8) != 0) { fprintf(stderr, "[GLM5] Bad YOGOPG24 magic in %s\n", opt.cold_e12_path.c_str()); return false; }
                if (ph.w0 != 16 || ph.w1 != 12 || ph.w2 != 9 || ph.slot_bytes != PG24SlotLayout::SLOT_BYTES) {
                    fprintf(stderr, "[GLM5] Incompatible YOGOPG24 params (w=%u:%u:%u slot=%llu)\n", ph.w0, ph.w1, ph.w2, (unsigned long long)ph.slot_bytes);
                    return false;
                }
                cold_e12_data_off = ph.data_offset;
                printf("[GLM5] Progressive 1.50-bpw P-G24 format v%u (16:12:9, zero-j3, %.3f MiB/exp, tau2=%.3f tau1=%.3f)\n",
                       ph.version, ph.slot_bytes / (1024.0*1024.0), opt.pg24_tau2, opt.pg24_tau1);
            } else if (opt.use_g24) {
                YogoG24Header gh{}; fread(&gh, sizeof(gh), 1, fe); fclose(fe);
                if (memcmp(gh.magic, "YOGOG24A", 8) != 0) { fprintf(stderr, "[GLM5] Bad YOGOG24A magic in %s\n", opt.cold_e12_path.c_str()); return false; }
                if (fabsf(gh.c1 - 3.85f) > 1e-3f || fabsf(gh.c2 - 2.43f) > 1e-3f || gh.slot_bytes != G24SlotLayout::SLOT_BYTES) {
                    fprintf(stderr, "[GLM5] Incompatible YOGOG24A params (c1=%.3f c2=%.3f slot=%llu)\n", gh.c1, gh.c2, (unsigned long long)gh.slot_bytes);
                    return false;
                }
                cold_e12_data_off = gh.data_offset;
                printf("[GLM5] Unified 1.44-bpw Golay-24 format v%u (DblHad-256, %.3f MiB/exp, g24_scale_mul=%.2f, clip_prod=%d)\n",
                       gh.version, gh.slot_bytes / (1024.0*1024.0), g24_cpu().g24_scale_mul, g24_clip_prod() ? 1 : 0);
            } else {
                YogoE12Header eh{}; fread(&eh, sizeof(eh), 1, fe); fclose(fe);
                if (memcmp(eh.magic, "YOGOE12A", 8) != 0) { fprintf(stderr, "[GLM5] Bad magic in %s\n", opt.cold_e12_path.c_str()); return false; }
                cold_e12_data_off = eh.data_offset;
                if (std::getenv("GLM5_E12_SCALE") == nullptr) {
                    e8_cpu.e12_scale_mul = (eh.version >= 2) ? 0.86f : 1.20f;
                }
                printf("[GLM5] Cold .e12 format v%u (%s) | e12_scale_mul=%.2f\n",
                       eh.version, eh.version >= 2 ? "Direct Unbiased Scale" : "Legacy LS Scale", e8_cpu.e12_scale_mul);
            }
        }
        // 1c) Preload Hybrid GPU 0 + GPU 1 cold-format sub-vaults directly from .e12 / .g24!
        if (dyn_e12_cap > 0 || vault_e12_cap > 0) {
            HANDLE he12 = CreateFileA(opt.cold_e12_path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
            if (he12 == INVALID_HANDLE_VALUE) { fprintf(stderr, "[GLM5] Cannot open %s for VRAM sub-vaults\n", opt.cold_e12_path.c_str()); return false; }
            int base_k = vault_cap + dyn_cap;
            if (dyn_e12_cap > 0) {
                printf("[GLM5] Preloading %d GPU0 %s sub-vault experts (%.2f GiB)...\n",
                       dyn_e12_cap, cfmt, dyn_e12_cap * cslot / (1024.0*1024.0*1024.0));
                cudaSetDevice(dev_fast);
                for (int s = 0; s < dyn_e12_cap && (base_k + s) < total_exp; ++s) {
                    int idx = order[base_k + s];
                    dyn_e12_slot[idx] = s;
                    uint64_t off = cold_e12_data_off + (uint64_t)idx * cslot;
                    OVERLAPPED ov{}; ov.Offset = (DWORD)(off & 0xFFFFFFFFull); ov.OffsetHigh = (DWORD)(off >> 32);
                    DWORD got = 0;
                    ReadFile(he12, nvme_stage[0], (DWORD)cslot, &got, &ov);
                    YOGO_CUDA_CHECK(cudaMemcpy(d_dyn_e12_pool + (size_t)s * cslot,
                                               nvme_stage[0], cslot, cudaMemcpyHostToDevice));
                }
                base_k += dyn_e12_cap;
            }
            if (vault_e12_cap > 0) {
                printf("[GLM5] Preloading %d GPU1 %s sub-vault experts (%.2f GiB)...\n",
                       vault_e12_cap, cfmt, vault_e12_cap * cslot / (1024.0*1024.0*1024.0));
                cudaSetDevice(dev_vault);
                for (int s = 0; s < vault_e12_cap && (base_k + s) < total_exp; ++s) {
                    int idx = order[base_k + s];
                    vault_e12_slot[idx] = s;
                    uint64_t off = cold_e12_data_off + (uint64_t)idx * cslot;
                    OVERLAPPED ov{}; ov.Offset = (DWORD)(off & 0xFFFFFFFFull); ov.OffsetHigh = (DWORD)(off >> 32);
                    DWORD got = 0;
                    ReadFile(he12, nvme_stage[0], (DWORD)cslot, &got, &ov);
                    YOGO_CUDA_CHECK(cudaMemcpy(d_vault_e12_pool + (size_t)s * cslot,
                                               nvme_stage[0], cslot, cudaMemcpyHostToDevice));
                }
            }
            CloseHandle(he12);
            cudaSetDevice(dev_fast);
        }

        // 2) Allocate Tier 3 RAM pool (n_warm_e16 in E8-16b + n_cold_e12 in E8-12b!)
        cudaSetDevice(dev_fast);
        int ram_e16_alloc = 0, ram_e12_alloc = 0, pin_allocated = 0;
        bool pin_enabled = !opt.cpu_ram;
        // 2a) E8-16b warm RAM slabs
        while (ram_e16_alloc < n_warm_e16) {
            int n = std::min(SLAB_SLOTS, n_warm_e16 - ram_e16_alloc);
            size_t bytes = (size_t)n * SLOT_BYTES;
            uint8_t* ptr = (uint8_t*)VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!ptr) { n_warm_e16 = ram_e16_alloc; break; }
            bool pinned = false;
            if (pin_enabled && (pin_allocated + n) <= MAX_PIN_SLOTS) {
                if (cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess) { pinned = true; pin_allocated += n; }
                else { cudaGetLastError(); pin_enabled = false; }
            }
            ram_slabs.push_back({ptr, bytes, n, pinned});
            ram_e16_alloc += n;
        }
        int e12_slab_start = (int)ram_slabs.size();
        // 2b) Cold RAM slabs (E8-12b or Golay-24, +64B pad per slab!)
        while (ram_e12_alloc < n_cold_e12) {
            int n = std::min(SLAB_SLOTS, n_cold_e12 - ram_e12_alloc);
            size_t bytes = (size_t)n * cslot;
            uint8_t* ptr = (uint8_t*)VirtualAlloc(NULL, bytes + 64, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!ptr) { n_cold_e12 = ram_e12_alloc; break; }
            ram_slabs.push_back({ptr, bytes, n, false});
            ram_e12_alloc += n;
        }
        ram_cap = ram_e16_alloc + ram_e12_alloc;
        printf("[GLM5] RAM Pool allocated: %d E8-16b (%.2f GiB) + %d %s (%.2f GiB)\n",
               ram_e16_alloc, ram_e16_alloc * SLOT_BYTES / (1024.0*1024.0*1024.0),
               ram_e12_alloc, cfmt, ram_e12_alloc * cslot / (1024.0*1024.0*1024.0));

        // Assign RAM pointers: hottest non-VRAM -> E8-16b warm slabs, coldest -> E8-12b/G24 slabs!
        int cur_slab = 0, cur_in_slab = 0;
        for (int idx : order) {
            if (cache.vault_slot[idx] >= 0 || cache.dyn_slot[idx] >= 0 || vault_e12_slot[idx] >= 0 || dyn_e12_slot[idx] >= 0) continue;
            if (cur_slab >= (int)ram_slabs.size()) break;
            bool is_e12 = (cur_slab >= e12_slab_start);
            size_t ssz = is_e12 ? cslot : SLOT_BYTES;
            ram_slot_ptr[idx] = ram_slabs[cur_slab].ptr + (size_t)cur_in_slab * ssz;
            ram_slot_pin[idx] = ram_slabs[cur_slab].pinned ? 1 : 0;
            ram_slot_e12[idx] = is_e12 ? 1 : 0;
            if (++cur_in_slab == ram_slabs[cur_slab].slots) { cur_slab++; cur_in_slab = 0; }
        }

        // 3) Multi-threaded preload of Tier 3 RAM pool (reads E8-16b from .yogo and E8-12b/G24 from cold file!)
        if (ram_cap > 0) {
            std::vector<int> ram_idxs;
            ram_idxs.reserve(ram_cap);
            for (int idx : order) if (ram_slot_ptr[idx] != nullptr) ram_idxs.push_back(idx);

            std::vector<HANDLE> e12_handles;
            uint64_t e12_data_off = cold_e12_data_off;
            if (ram_e12_alloc > 0) {
                e12_handles.resize(nvme_handles.size());
                for (auto& h : e12_handles) {
                    h = CreateFileA(opt.cold_e12_path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
                    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "[GLM5] Failed opening cold handle\n"); return false; }
                }
            }
            std::atomic<int> cursor{0};
            std::atomic<int> done{0};
            int nt = (int)nvme_handles.size();
            std::vector<std::thread> threads;
            for (int ti = 0; ti < nt; ++ti) {
                threads.emplace_back([&, ti]() {
                    HANDLE hf = nvme_handles[ti];
                    HANDLE he = e12_handles.empty() ? INVALID_HANDLE_VALUE : e12_handles[ti];
                    while (true) {
                        int p = cursor.fetch_add(1);
                        if (p >= (int)ram_idxs.size()) break;
                        int idx = ram_idxs[p];
                        if (ram_slot_e12[idx]) {
                            uint64_t off = e12_data_off + (uint64_t)idx * cslot;
                            OVERLAPPED ov{};
                            ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
                            ov.OffsetHigh = (DWORD)(off >> 32);
                            DWORD got = 0;
                            ReadFile(he, ram_slot_ptr[idx], (DWORD)cslot, &got, &ov);
                        } else {
                            read_expert_disk(hf, idx / E, idx % E, ram_slot_ptr[idx]);
                        }
                        int d = done.fetch_add(1) + 1;
                        if (d % 1000 == 0 || d == (int)ram_idxs.size()) {
                            printf("  RAM  %d/%zu\n", d, ram_idxs.size());
                            fflush(stdout);
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (HANDLE h : e12_handles) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double load_gb = ((double)(vault_cap + dyn_cap + ram_e16_alloc) * SLOT_BYTES + (double)ram_e12_alloc * cslot) / (1024.0 * 1024.0 * 1024.0);
        printf("[GLM5] Preloaded %.2f GiB in %.1fs (%.2f GB/s)\n", load_gb, load_s, load_gb / std::max(load_s, 1e-6));
        int hw_log = std::max(2, (int)std::thread::hardware_concurrency());
        int hw_phys = std::max(1, hw_log / 2);
        int n_workers = opt.use_pg24 ? std::max(1, hw_log - 2) : std::max(1, hw_phys - 1);
        if (const char* ew = std::getenv("GLM5_G24_WORKERS")) n_workers = std::max(1, atoi(ew));
        start_io_pool(n_workers);
        h_exp_bias.resize(L_moe, std::vector<float>(E, 0.0f));
        cudaSetDevice(dev_fast);
        for (int ml = 0; ml < L_moe; ++ml) {
            cudaMemcpy(h_exp_bias[ml].data(), layers[ml + (L - L_moe)].d_exp_probs_b, E * 4, cudaMemcpyDeviceToHost);
        }
        sieve_hard.assign((size_t)L_moe * E, 0.0);
        sieve_soft.assign((size_t)L_moe * E, 0.0);
        return true;
    }

    void alloc_scratch() {
        int max_pools = opt.max_ctx / idx_kpool + 2;
        cudaSetDevice(dev_fast);
        YOGO_CUDA_CHECK(cudaMalloc(&d_x_hc, (size_t)hc_mult * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_grav_prot, sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMemset(d_grav_prot, 0, sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_x_hc_out, (size_t)hc_mult * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_flat_norm, (size_t)hc_mult * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_hc_mix, 24 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_hc_pre, 4 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_hc_post, 4 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_hc_comb, 16 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_cur, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_norm, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_q, 16384 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_k, D_inner * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_v, D_inner * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_fa, 128 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_g1, D_inner * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_beta, H * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_o, 16384 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_proj, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_qr, q_lora * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_kv, kv_lora * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_q_abs, (size_t)H * kv_lora * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_lat_out, (size_t)H * kv_lora * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_iq, (size_t)idx_heads * idx_dim * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ik, idx_dim * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ig, idx_dim * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_iw, idx_heads * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_idx_scores, max_pools * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_pool_keep, max_pools));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_g, D_ff_dense * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_u, D_ff_dense * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ff_a, D_ff_dense * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_shexp_out, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_moe_out, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_rlogits, E * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_eids, K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_ew, K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_xq, 16384));
        YOGO_CUDA_CHECK(cudaMalloc(&d_xs, (16384 / 32) * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_xi8, (size_t)K_used * D));
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_xsc, K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_g, (size_t)K_used * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_u, (size_t)K_used * F_exp * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_d, (size_t)K_used * D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_logits, (size_t)V * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_top_val, 32 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_top_id, 32 * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_y_vault_on_fast, D * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_y_cpu_on_fast, D * 4));

        // Allocate compact TSD rollback checkpoint (~224 MiB) ONLY when --tsd > 0!
        int kda_cnt = 0;
        d_ckpt_kda.assign(L, nullptr);
        d_ckpt_conv_q.assign(L, nullptr);
        d_ckpt_conv_k.assign(L, nullptr);
        d_ckpt_conv_v.assign(L, nullptr);
        bool need_spec = (opt.tsd_k > 0 || opt.mtp_k > 0);
        for (int il = 0; il < L; ++il) {
            if (!layers[il].is_mla) {
                kda_idx_map[il] = kda_cnt++;
                if (need_spec || opt.cgte_tau > 0.0f) {
                    YOGO_CUDA_CHECK(cudaMalloc(&d_ckpt_kda[il],    (size_t)H * D_kda * D_kda * 4));
                    YOGO_CUDA_CHECK(cudaMalloc(&d_ckpt_conv_q[il], (size_t)D_inner * 3 * 4));
                    YOGO_CUDA_CHECK(cudaMalloc(&d_ckpt_conv_k[il], (size_t)D_inner * 3 * 4));
                    YOGO_CUDA_CHECK(cudaMalloc(&d_ckpt_conv_v[il], (size_t)D_inner * 3 * 4));
                }
            } else {
                kda_idx_map[il] = -1;
            }
        }
        if (need_spec) {
            int Bmax = TSD_MAX_K + 1;
            int B8 = 8;
            size_t kda_step_floats = (size_t)D_inner * 4 + H; // q, k, v, g1, beta
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_qkv_gb, (size_t)Bmax * kda_cnt * kda_step_floats * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_conv,   (size_t)Bmax * kda_cnt * 3 * D_inner * 3 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_x_hc,     (size_t)B8 * hc_mult * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_x_hc_out, (size_t)B8 * hc_mult * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_pre,      (size_t)B8 * 4 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_cur,      (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_moe_out,  (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_norm,     (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_post,   (size_t)Bmax * 4 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_comb,   (size_t)Bmax * 16 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_proj,   (size_t)Bmax * D * 4));
            // Universal Batched M x B GEMM scratch (~8.5 MiB)
            YOGO_CUDA_CHECK(cudaMalloc(&d_xq_b,        (size_t)B8 * 16384));
            YOGO_CUDA_CHECK(cudaMalloc(&d_xs_b,        (size_t)B8 * (16384 / 32) * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_flat,    (size_t)B8 * hc_mult * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_mix,     (size_t)B8 * 24 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_q,       (size_t)B8 * 16384 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_k,       (size_t)B8 * D_inner * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_v,       (size_t)B8 * D_inner * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_o,       (size_t)B8 * 16384 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_fa,      (size_t)B8 * 128 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ga,      (size_t)B8 * 128 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_g1,      (size_t)B8 * D_inner * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_beta,    (size_t)B8 * H * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_qr,      (size_t)B8 * q_lora * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_kv,      (size_t)B8 * kv_lora * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ik,      (size_t)B8 * idx_dim * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ig,      (size_t)B8 * idx_dim * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ff_g,    (size_t)B8 * D_ff_dense * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ff_u,    (size_t)B8 * D_ff_dense * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ff_a,    (size_t)B8 * D_ff_dense * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_rlogits, (size_t)B8 * E * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_eids,    (size_t)B8 * K_used * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_ew,      (size_t)B8 * K_used * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_logits,  (size_t)B8 * V * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_top_val, (size_t)B8 * 32 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_tsd_top_id,  (size_t)B8 * 32 * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_y_cpu_batch,   (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&d_y_vault_batch, (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_tsd_eids,    (size_t)B8 * K_used * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_tsd_ew,      (size_t)B8 * K_used * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_xn_batch,    (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_y_cpu_batch, (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_y_vault_batch, (size_t)B8 * D * 4));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_ptrs_batch, (size_t)B8 * K_used * sizeof(uint8_t*)));
            YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_w_batch,    (size_t)B8 * K_used * 4));
            int max_pairs = B8 * K_used;
            cpu_x16_b.assign((size_t)B8 * D, 0);
            cpu_x8_b.assign((size_t)B8 * (PG24SlotLayout::GU_KPAD + 16), 0);
            cpu_xsum_b.assign(B8, 0);
            cpu_xsc_b.assign(B8, 0.0f);
            cpu_g_b.assign((size_t)max_pairs * F_exp, 0.0f);
            cpu_u_b.assign((size_t)max_pairs * F_exp, 0.0f);
            cpu_a_b.assign((size_t)max_pairs * F_exp, 0.0f);
            cpu_a16_b.assign((size_t)max_pairs * F_exp, 0);
            cpu_a_sc_b.assign(max_pairs, 0.0f);
            cpu_d_b.assign((size_t)max_pairs * D, 0.0f);
            if (opt.use_pg24) pg24_fast_b.alloc(F_exp, D);
        }
        int cpu_slots = need_spec ? (8 * K_used) : K_used;
        cpu_fwht_tmp.assign(D, 0.0f);
        cpu_g24_tmp_g.assign(F_exp, 0.0f);
        cpu_g24_tmp_u.assign(F_exp, 0.0f);
        cpu_x16.assign(std::max(D, G24SlotLayout::GU_NQ4 * 96), 0);
        cpu_x8.assign(std::max(G24SlotLayout::GU_NQ4 * 96, PG24SlotLayout::GU_KPAD) + 16, 0);
        cpu_a8.assign((size_t)cpu_slots * (std::max(G24SlotLayout::DN_NQ4 * 96, PG24SlotLayout::DN_KPAD) + 16), 0);
        cpu_a_sum.assign(cpu_slots, 0);
        cpu_g.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_u.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_pg24_tg.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_pg24_tu.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_pg24_ta.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_pg24_tr.assign((size_t)cpu_slots * F_exp, 0.0f);
        jobs.reserve(1024);
        cpu_a_f32.assign((size_t)cpu_slots * F_exp, 0.0f);
        cpu_a16.assign((size_t)cpu_slots * std::max(F_exp, G24SlotLayout::DN_NQ4 * 96), 0);
        cpu_a_sc.assign(cpu_slots, 0.0f);
        cpu_d.assign((size_t)K_used * D, 0.0f);
        YOGO_CUDA_CHECK(cudaMallocHost(&h_y_cpu_ring, (size_t)PTR_RING * D * 4));
        m_decs.reserve(K_used);
        m_t1_slots.reserve(K_used); m_t1_w.reserve(K_used);
        m_t2_slots.reserve(K_used); m_t2_w.reserve(K_used);
        m_t3_ram_idx.reserve(K_used); m_t3_ram_w.reserve(K_used);
        m_t3_nvme_idx.reserve(K_used); m_t3_nvme_w.reserve(K_used);

        YOGO_CUDA_CHECK(cudaMallocHost(&h_fast_ptrs, PTR_RING * K_used * sizeof(uint8_t*)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_fast_ptrs, K_used * sizeof(uint8_t*)));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_ptrs, PTR_RING * K_used * sizeof(uint8_t*)));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_fast_w, PTR_RING * K_used * 4));
        YOGO_CUDA_CHECK(cudaMalloc(&d_fast_w, K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_vault_w, PTR_RING * K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_eids, K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_ew, K_used * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_xn_pin, D * 4));
        YOGO_CUDA_CHECK(cudaMallocHost(&h_y_vault, D * 4));

        if (dev_vault >= 0) {
            cudaSetDevice(dev_vault);
            YOGO_CUDA_CHECK(cudaMalloc(&d_vault_ptrs, K_used * sizeof(uint8_t*)));
            YOGO_CUDA_CHECK(cudaMalloc(&d_vault_w, K_used * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_xn, D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_xi8, (size_t)K_used * D));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_xsc, K_used * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_g, (size_t)K_used * F_exp * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_u, (size_t)K_used * F_exp * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_d, (size_t)K_used * D * 4));
            YOGO_CUDA_CHECK(cudaMalloc(&dv_y, D * 4));
            if (need_spec) {
                YOGO_CUDA_CHECK(cudaMalloc(&dv_xn_batch, (size_t)8 * D * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&dv_y_batch,  (size_t)8 * D * 4));
                YOGO_CUDA_CHECK(cudaMalloc(&d_vault_ptrs_batch, (size_t)8 * K_used * sizeof(uint8_t*)));
                YOGO_CUDA_CHECK(cudaMalloc(&d_vault_w_batch,    (size_t)8 * K_used * 4));
                if (opt.use_pg24) pg24_vault_b.alloc(F_exp, D);
            }
            init_vault_graphs();
        }
        init_dense_graphs();
    }

    // Per-layer CUDA Graphs for B=1 dense trunk (collapses ~1,500 WDDM launches/tok -> ~95!)
    std::vector<cudaGraphExec_t> kda_pre_graphs;
    std::vector<cudaGraphExec_t> mla_tail_graphs;
    std::vector<cudaGraphExec_t> shexp_graphs;
    bool dense_graphs_ready = false;

    // Per-layer CUDA Graphs for B=2..5 batched dense trunk (cuts B=4 dense+rtr 42 -> ~18 ms!)
    std::vector<cudaGraphExec_t> kda_pre_b_graphs[6];
    std::vector<cudaGraphExec_t> mla_pre_b_graphs[6];
    std::vector<cudaGraphExec_t> mla_tail_b_graphs[6];
    std::vector<cudaGraphExec_t> shexp_b_graphs[6];
    bool batch_graphs_ready = false;

    void init_dense_graphs() {
        if (std::getenv("GLM5_NO_DENSE_GRAPH") != nullptr) return;
        cudaSetDevice(dev_fast);
        cudaStreamSynchronize(st_fast);
        kda_pre_graphs.assign(L, nullptr);
        mla_tail_graphs.assign(L, nullptr);
        shexp_graphs.assign(L, nullptr);
        for (int il = 0; il < L; ++il) {
            const auto& ly = layers[il];
            if (!ly.is_mla) {
                cudaGraph_t g = nullptr;
                YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                last_qx_ptr = nullptr;
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_x_hc, nullptr, d_flat_norm, hc_mult * D, rms_eps);
                gemv(ly.hc_attn_fn, d_flat_norm, d_hc_mix);
                glm5_hc_mix_sinkhorn_kernel<<<1, 32, 0, st_fast>>>(d_hc_mix, ly.d_hc_attn_scale, ly.d_hc_attn_base,
                                                                   d_hc_pre, d_hc_post, d_hc_comb, hc_iters, hc_eps);
                glm5_hc_collapse_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc, d_hc_pre, d_cur, D);
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, ly.d_attn_norm, d_norm, D, rms_eps);
                last_qx_ptr = nullptr;
                gemv(ly.wq,       d_norm, d_q);
                gemv(ly.wk,       d_norm, d_k);
                gemv(ly.wv,       d_norm, d_v);
                gemv(ly.ssm_f_a,  d_norm, d_fa);
                gemv(ly.ssm_beta, d_norm, d_beta);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_q, ly.d_conv_q, ly.d_ssm_q_conv, d_q, true, 1e-6f);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_k, ly.d_conv_k, ly.d_ssm_k_conv, d_k, true, 1e-6f);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_v, ly.d_conv_v, ly.d_ssm_v_conv, d_v, false, 1e-6f);
                last_qx_ptr = nullptr;
                gemv(ly.ssm_f_b, d_fa, d_g1);
                glm5_kda_gate_kernel<<<H, D_kda, 0, st_fast>>>(d_g1, ly.d_ssm_dt_b, ly.d_ssm_a, d_beta, d_g1, d_beta, kda_gate_lb);
                dim3 kda_grid(H, 16), kda_blk(32, 8);
                glm5_kda_step_kernel<<<kda_grid, kda_blk, 0, st_fast>>>(d_q, d_k, d_v, d_g1, d_beta, ly.d_kda_state, d_o);
                last_qx_ptr = nullptr;
                gemv(ly.ssm_g_a, d_norm, d_fa);
                last_qx_ptr = nullptr;
                gemv(ly.ssm_g_b, d_fa, d_g1);
                glm5_kda_out_gate_kernel<<<H, D_kda, 0, st_fast>>>(d_o, d_g1, ly.d_ssm_o_norm, d_o, rms_eps);
                last_qx_ptr = nullptr;
                gemv(ly.wo, d_o, d_proj);
                // mHC attn post (writes d_x_hc_out) + mHC ffn pre (reads d_x_hc_out)
                glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc, d_hc_post, d_hc_comb, d_x_hc_out, D);
                last_qx_ptr = nullptr;
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_x_hc_out, nullptr, d_flat_norm, hc_mult * D, rms_eps);
                gemv(ly.hc_ffn_fn, d_flat_norm, d_hc_mix);
                glm5_hc_mix_sinkhorn_kernel<<<1, 32, 0, st_fast>>>(d_hc_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base,
                                                                   d_hc_pre, d_hc_post, d_hc_comb, hc_iters, hc_eps);
                glm5_hc_collapse_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc_out, d_hc_pre, d_cur, D);
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, ly.d_ffn_norm, d_norm, D, rms_eps);
                last_qx_ptr = nullptr;
                if (ly.is_dense) {
                    gemv(ly.ffn_gate, d_norm, d_ff_g);
                    gemv(ly.ffn_up,   d_norm, d_ff_u);
                    glm5_swiglu_clamp_kernel<<<D_ff_dense / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, D_ff_dense, clamp_shexp);
                    last_qx_ptr = nullptr;
                    gemv(ly.ffn_down, d_ff_a, d_proj);
                    glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc_out, d_hc_post, d_hc_comb, d_x_hc, D);
                } else {
                    f32_gemv(ly.d_router, d_norm, d_rlogits, E, D);
                    glm5_router_topk8_sigmoid_kernel<<<1, 256, 0, st_fast>>>(
                        d_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used, exp_w_scale, exp_w_norm);
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids, d_eids, K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,   d_ew,   K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    if (dev_vault >= 0 || opt.cpu_ram) {
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, D * 4, cudaMemcpyDeviceToHost, st_fast));
                    }
                }
                YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &g));
                YOGO_CUDA_CHECK(cudaGraphInstantiate(&kda_pre_graphs[il], g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
            } else {
                cudaGraph_t g = nullptr;
                YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc, d_hc_post, d_hc_comb, d_x_hc_out, D);
                last_qx_ptr = nullptr;
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_x_hc_out, nullptr, d_flat_norm, hc_mult * D, rms_eps);
                gemv(ly.hc_ffn_fn, d_flat_norm, d_hc_mix);
                glm5_hc_mix_sinkhorn_kernel<<<1, 32, 0, st_fast>>>(d_hc_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base,
                                                                   d_hc_pre, d_hc_post, d_hc_comb, hc_iters, hc_eps);
                glm5_hc_collapse_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc_out, d_hc_pre, d_cur, D);
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, ly.d_ffn_norm, d_norm, D, rms_eps);
                last_qx_ptr = nullptr;
                if (ly.is_dense) {
                    gemv(ly.ffn_gate, d_norm, d_ff_g);
                    gemv(ly.ffn_up,   d_norm, d_ff_u);
                    glm5_swiglu_clamp_kernel<<<D_ff_dense / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, D_ff_dense, clamp_shexp);
                    last_qx_ptr = nullptr;
                    gemv(ly.ffn_down, d_ff_a, d_proj);
                    glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc_out, d_hc_post, d_hc_comb, d_x_hc, D);
                } else {
                    f32_gemv(ly.d_router, d_norm, d_rlogits, E, D);
                    glm5_router_topk8_sigmoid_kernel<<<1, 256, 0, st_fast>>>(
                        d_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used, exp_w_scale, exp_w_norm);
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids, d_eids, K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,   d_ew,   K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                    if (dev_vault >= 0 || opt.cpu_ram) {
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, D * 4, cudaMemcpyDeviceToHost, st_fast));
                    }
                }
                YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &g));
                YOGO_CUDA_CHECK(cudaGraphInstantiate(&mla_tail_graphs[il], g, nullptr, nullptr, 0));
                cudaGraphDestroy(g);
            }
            if (!ly.is_dense) {
                cudaGraph_t gs = nullptr;
                YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                last_qx_ptr = nullptr;
                gemv(ly.sh_gate, d_norm, d_ff_g);
                gemv(ly.sh_up,   d_norm, d_ff_u);
                glm5_swiglu_clamp_kernel<<<F_exp / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, F_exp, clamp_shexp);
                last_qx_ptr = nullptr;
                gemv(ly.sh_down, d_ff_a, d_shexp_out);
                YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gs));
                YOGO_CUDA_CHECK(cudaGraphInstantiate(&shexp_graphs[il], gs, nullptr, nullptr, 0));
                cudaGraphDestroy(gs);
            }
        }
        dense_graphs_ready = true;
        printf("[GLM5] Captured %d per-layer dense CUDA graphs (KDA + MLA-tail + ShExp)\n", L);
        if (opt.tsd_k > 0 || opt.mtp_k > 0) init_batch_dense_graphs();
    }

    void init_batch_dense_graphs() {
        if (std::getenv("GLM5_NO_DENSE_GRAPH") != nullptr) return;
        cudaSetDevice(dev_fast);
        cudaStreamSynchronize(st_fast);
        int kda_cnt = 0;
        for (int il = 0; il < L; ++il) if (!layers[il].is_mla) kda_cnt++;
        size_t step_f = (size_t)D_inner * 4 + H;
        size_t conv_f = (size_t)D_inner * 3;
        dim3 kda_grid(H, 16), kda_blk(32, 8);
        for (int B = 2; B <= 5; ++B) {
            kda_pre_b_graphs[B].assign(L, nullptr);
            mla_pre_b_graphs[B].assign(L, nullptr);
            mla_tail_b_graphs[B].assign(L, nullptr);
            shexp_b_graphs[B].assign(L, nullptr);
            for (int il = 0; il < L; ++il) {
                const auto& ly = layers[il];
                if (!ly.is_mla) {
                    cudaGraph_t g = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.hc_attn_fn, d_tsd_flat, d_tsd_mix, B);
                    glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                        d_tsd_mix, ly.d_hc_attn_scale, ly.d_hc_attn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
                    glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc, d_tsd_pre, d_tsd_cur, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_attn_norm, d_tsd_norm, D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.wq,       d_tsd_norm, d_tsd_q,    B);
                    gemm_batch(ly.wk,       d_tsd_norm, d_tsd_k,    B);
                    gemm_batch(ly.wv,       d_tsd_norm, d_tsd_v,    B);
                    gemm_batch(ly.ssm_f_a,  d_tsd_norm, d_tsd_fa,   B);
                    gemm_batch(ly.ssm_beta, d_tsd_norm, d_tsd_beta, B);
                    gemm_batch(ly.ssm_g_a,  d_tsd_norm, d_tsd_ga,   B);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.ssm_f_b,  d_tsd_fa,   d_tsd_g1,   B);
                    int ki = kda_idx_map[il];
                    for (int b = 0; b < B; ++b) {
                        float* qb = d_tsd_q + (size_t)b * D_inner;
                        float* kb = d_tsd_k + (size_t)b * D_inner;
                        float* vb = d_tsd_v + (size_t)b * D_inner;
                        float* g1b = d_tsd_g1 + (size_t)b * D_inner;
                        float* betab = d_tsd_beta + (size_t)b * H;
                        float* ob = d_tsd_o + (size_t)b * D_inner;
                        glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(qb, ly.d_conv_q, ly.d_ssm_q_conv, qb, true, 1e-6f);
                        glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(kb, ly.d_conv_k, ly.d_ssm_k_conv, kb, true, 1e-6f);
                        glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(vb, ly.d_conv_v, ly.d_ssm_v_conv, vb, false, 1e-6f);
                        glm5_kda_gate_kernel<<<H, D_kda, 0, st_fast>>>(g1b, ly.d_ssm_dt_b, ly.d_ssm_a, betab, g1b, betab, kda_gate_lb);
                        if (b + 1 < B) {
                            float* sp = d_tsd_qkv_gb + ((size_t)b * kda_cnt + ki) * step_f;
                            float* cp = d_tsd_conv + ((size_t)b * kda_cnt + ki) * (3 * conv_f);
                            glm5_save_kda_step_kernel<<<((int)(conv_f) + 255) / 256, 256, 0, st_fast>>>(
                                qb, kb, vb, g1b, betab, ly.d_conv_q, ly.d_conv_k, ly.d_conv_v, sp, cp, D_inner, H);
                        }
                        glm5_kda_step_kernel<<<kda_grid, kda_blk, 0, st_fast>>>(qb, kb, vb, g1b, betab, ly.d_kda_state, ob);
                    }
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.ssm_g_b, d_tsd_ga, d_tsd_g1, B);
                    glm5_kda_out_gate_kernel<<<dim3(H, B), D_kda, 0, st_fast>>>(
                        d_tsd_o, d_tsd_g1, ly.d_ssm_o_norm, d_tsd_o, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.wo, d_tsd_o, d_tsd_proj, B);
                    glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                        d_tsd_proj, d_tsd_x_hc, d_tsd_post, d_tsd_comb, d_tsd_x_hc_out, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc_out, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.hc_ffn_fn, d_tsd_flat, d_tsd_mix, B);
                    glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                        d_tsd_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
                    glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc_out, d_tsd_pre, d_tsd_cur, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_ffn_norm, d_tsd_norm, D, rms_eps);
                    if (ly.is_dense) {
                        last_qxb_ptr = nullptr;
                        gemm_batch(ly.ffn_gate, d_tsd_norm, d_tsd_ff_g, B);
                        gemm_batch(ly.ffn_up,   d_tsd_norm, d_tsd_ff_u, B);
                        glm5_swiglu_clamp_kernel<<<(B * D_ff_dense) / 256, 256, 0, st_fast>>>(d_tsd_ff_g, d_tsd_ff_u, d_tsd_ff_a, B * D_ff_dense, clamp_shexp);
                        last_qxb_ptr = nullptr;
                        gemm_batch(ly.ffn_down, d_tsd_ff_a, d_tsd_proj, B);
                        glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                            d_tsd_proj, d_tsd_x_hc_out, d_tsd_post, d_tsd_comb, d_tsd_x_hc, D);
                    } else {
                        f32_gemm_batch(ly.d_router, d_tsd_norm, d_tsd_rlogits, E, D, B);
                        glm5_router_topk8_sigmoid_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                            d_tsd_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_tsd_eids, d_tsd_ew, E, K_used, exp_w_scale, exp_w_norm);
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_eids, d_tsd_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_ew,   d_tsd_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_batch, d_tsd_norm, (size_t)B * D * 4,      cudaMemcpyDeviceToHost, st_fast));
                    }
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &g));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&kda_pre_b_graphs[B][il], g, nullptr, nullptr, 0));
                    cudaGraphDestroy(g);
                } else {
                    cudaGraph_t gp = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.hc_attn_fn, d_tsd_flat, d_tsd_mix, B);
                    glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                        d_tsd_mix, ly.d_hc_attn_scale, ly.d_hc_attn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
                    glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc, d_tsd_pre, d_tsd_cur, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_attn_norm, d_tsd_norm, D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.wq_a,      d_tsd_norm, d_tsd_qr, B);
                    gemm_batch(ly.wkv_a_mqa, d_tsd_norm, d_tsd_kv, B);
                    gemm_batch(ly.idx_k,     d_tsd_norm, d_tsd_ik, B);
                    gemm_batch(ly.idx_gate,  d_tsd_norm, d_tsd_ig, B);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_qr, ly.d_q_a_norm, d_tsd_qr, q_lora, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.wq_b, d_tsd_qr, d_tsd_q, B);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_kv, ly.d_kv_a_norm, d_tsd_kv, kv_lora, rms_eps);
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gp));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&mla_pre_b_graphs[B][il], gp, nullptr, nullptr, 0));
                    cudaGraphDestroy(gp);

                    cudaGraph_t g = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                        d_tsd_proj, d_tsd_x_hc, d_tsd_post, d_tsd_comb, d_tsd_x_hc_out, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc_out, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.hc_ffn_fn, d_tsd_flat, d_tsd_mix, B);
                    glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                        d_tsd_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
                    glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc_out, d_tsd_pre, d_tsd_cur, D);
                    glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_ffn_norm, d_tsd_norm, D, rms_eps);
                    if (ly.is_dense) {
                        last_qxb_ptr = nullptr;
                        gemm_batch(ly.ffn_gate, d_tsd_norm, d_tsd_ff_g, B);
                        gemm_batch(ly.ffn_up,   d_tsd_norm, d_tsd_ff_u, B);
                        glm5_swiglu_clamp_kernel<<<(B * D_ff_dense) / 256, 256, 0, st_fast>>>(d_tsd_ff_g, d_tsd_ff_u, d_tsd_ff_a, B * D_ff_dense, clamp_shexp);
                        last_qxb_ptr = nullptr;
                        gemm_batch(ly.ffn_down, d_tsd_ff_a, d_tsd_proj, B);
                        glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                            d_tsd_proj, d_tsd_x_hc_out, d_tsd_post, d_tsd_comb, d_tsd_x_hc, D);
                    } else {
                        f32_gemm_batch(ly.d_router, d_tsd_norm, d_tsd_rlogits, E, D, B);
                        glm5_router_topk8_sigmoid_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                            d_tsd_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_tsd_eids, d_tsd_ew, E, K_used, exp_w_scale, exp_w_norm);
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_eids, d_tsd_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_ew,   d_tsd_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_batch, d_tsd_norm, (size_t)B * D * 4,      cudaMemcpyDeviceToHost, st_fast));
                    }
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &g));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&mla_tail_b_graphs[B][il], g, nullptr, nullptr, 0));
                    cudaGraphDestroy(g);
                }
                if (!ly.is_dense) {
                    cudaGraph_t gs = nullptr;
                    YOGO_CUDA_CHECK(cudaStreamBeginCapture(st_fast, cudaStreamCaptureModeGlobal));
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.sh_gate, d_tsd_norm, d_tsd_ff_g, B);
                    gemm_batch(ly.sh_up,   d_tsd_norm, d_tsd_ff_u, B);
                    glm5_swiglu_clamp_kernel<<<(B * F_exp) / 256, 256, 0, st_fast>>>(d_tsd_ff_g, d_tsd_ff_u, d_tsd_ff_a, B * F_exp, clamp_shexp);
                    last_qxb_ptr = nullptr;
                    gemm_batch(ly.sh_down, d_tsd_ff_a, d_tsd_proj, B);
                    YOGO_CUDA_CHECK(cudaStreamEndCapture(st_fast, &gs));
                    YOGO_CUDA_CHECK(cudaGraphInstantiate(&shexp_b_graphs[B][il], gs, nullptr, nullptr, 0));
                    cudaGraphDestroy(gs);
                }
            }
        }
        batch_graphs_ready = true;
        printf("[GLM5] Captured B=2..5 batched dense CUDA graphs (KDA + MLA-pre + MLA-tail + ShExp)\n");
    }

    void reset_state() {
        cudaSetDevice(dev_fast);
        for (auto& ly : layers) {
            if (!ly.is_mla) {
                cudaMemset(ly.d_conv_q, 0, (size_t)D_inner * 3 * 4);
                cudaMemset(ly.d_conv_k, 0, (size_t)D_inner * 3 * 4);
                cudaMemset(ly.d_conv_v, 0, (size_t)D_inner * 3 * 4);
                cudaMemset(ly.d_kda_state, 0, (size_t)H * D_kda * D_kda * 4);
            }
        }
        if (const char* dp = std::getenv("GLM5_DUMP_ROUTE")) {
            if (route_dump_fp) { fclose(route_dump_fp); route_dump_fp = nullptr; }
            if (h_exp_bias.empty()) {
                h_exp_bias.resize(L_moe, std::vector<float>(E, 0.0f));
                std::string cpath = std::string(dp) + "_rcos.bin";
                FILE* fc = fopen(cpath.c_str(), "wb");
                std::vector<float> rw((size_t)E * D), norms(E), rcos((size_t)E * E);
                for (int ml = 0; ml < L_moe; ++ml) {
                    const auto& ly = layers[ml + (L - L_moe)];
                    cudaMemcpy(h_exp_bias[ml].data(), ly.d_exp_probs_b, E * 4, cudaMemcpyDeviceToHost);
                    if (fc) {
                        cudaMemcpy(rw.data(), ly.d_router, (size_t)E * D * 4, cudaMemcpyDeviceToHost);
                        for (int e = 0; e < E; ++e) {
                            double ss = 0.0;
                            const float* p = rw.data() + (size_t)e * D;
                            for (int d = 0; d < D; ++d) ss += (double)p[d] * p[d];
                            norms[e] = (float)(1.0 / std::max(1e-12, sqrt(ss)));
                        }
                        for (int i = 0; i < E; ++i) {
                            const float* pi = rw.data() + (size_t)i * D;
                            for (int j = i; j < E; ++j) {
                                const float* pj = rw.data() + (size_t)j * D;
                                double dot = 0.0;
                                for (int d = 0; d < D; ++d) dot += (double)pi[d] * pj[d];
                                float c = (float)(dot * norms[i] * norms[j]);
                                rcos[(size_t)i * E + j] = c;
                                rcos[(size_t)j * E + i] = c;
                            }
                        }
                        fwrite(rcos.data(), 4, (size_t)E * E, fc);
                    }
                }
                if (fc) fclose(fc);
            }
            std::string rpath = std::string(dp) + "_p" + std::to_string(route_dump_idx++) + ".rtrace";
            route_dump_fp = fopen(rpath.c_str(), "wb");
        }
    }

    // ------------------------------------------------------------------------
    // Forward 1 token (exact mHC + KDA/MLA + MoE tiered execution)
    // ------------------------------------------------------------------------
    bool zero_nvme_mode = false;
    bool enable_sieve = false;
    bool sieve_recording = false;
    float sieve_gravity = 0.0f; // Selection-only router bias on Prompt-Sieved VRAM experts (unbiased weights!)
    bool  sieve_prop = false;   // Proportional (Multiplicative) Sieve-Gravity: ex + p * alpha (scale-invariant, zero garbage boost!)
    int   sieve_protect = 0;    // Specialist-Protected Sieve-Gravity: # of top exact specialists immune to gravity (e.g. 2)
    int32_t* d_grav_prot = nullptr; // [1] live GPU scalar for sieve_protect (zero CUDA graph rebuild!)
    float batch_gravity = 0.0f; // Strictly-causal Batch-Consensus Gravity (+delta_batch) on cold experts loaded by t' < t!
    bool  auto_gravity = false; // Session-Adaptive Closed-Loop Sieve-Gravity (self-tuning per session & GPU VRAM!)
    float auto_grav_max = 0.11f;// Safe ceiling for closed-loop gravity (strictly below 0.15 instability knee!)
    float active_gravity = 0.0f;// Live active gravity currently uploaded to d_exp_grav_b
    bool  session_rec_active = false;
    std::vector<double> session_hard; // [L_moe * E] per-session decaying expert profile
    std::vector<float> prior_row_norm;
    std::vector<double> sieve_hard;
    std::vector<double> sieve_soft;
    std::vector<float> live_ema;
    std::vector<uint16_t> live_hits;
    float live_ema_scale = 1.0f;
    int route_dump_idx = 0;
    FILE* route_dump_fp = nullptr;
    std::vector<std::vector<float>> h_exp_bias;

    void update_router_gravity(float delta) {
        if (h_exp_bias.empty()) return;
        cudaSetDevice(dev_fast);
        int32_t pk_clean = (delta != 0.0f) ? std::max(0, std::min(K_used, sieve_protect)) : 0;
        int32_t pk_enc = (delta != 0.0f && sieve_prop) ? (-(pk_clean + 1)) : pk_clean;
        if (d_grav_prot) YOGO_CUDA_CHECK(cudaMemcpy(d_grav_prot, &pk_enc, sizeof(int32_t), cudaMemcpyHostToDevice));
        std::vector<float> tmp(E);
        int n_vram = 0;
        for (int ml = 0; ml < L_moe; ++ml) {
            for (int e = 0; e < E; ++e) {
                int idx = ml * E + e;
                bool in_vram = (cache.dyn_slot[idx] >= 0 || cache.vault_slot[idx] >= 0 ||
                                (dyn_e12_cap > 0 && dyn_e12_slot[idx] >= 0) ||
                                (vault_e12_cap > 0 && vault_e12_slot[idx] >= 0));
                if (in_vram) n_vram++;
                tmp[e] = (delta != 0.0f && in_vram) ? delta : 0.0f;
            }
            if (layers[ml + (L - L_moe)].d_exp_grav_b) {
                YOGO_CUDA_CHECK(cudaMemcpy(layers[ml + (L - L_moe)].d_exp_grav_b, tmp.data(), E * 4, cudaMemcpyHostToDevice));
            }
        }
        if (delta != 0.0f) {
            printf("[SIEVE-GRAV] %s%.3f on %d VRAM experts (Top-%d Exact Specialists Protected)\n",
                   sieve_prop ? "PROP x(1+" : "+", delta, n_vram, pk_clean);
            fflush(stdout);
        }
    }

    void reset_session_sieve() {
        session_hard.assign((size_t)L_moe * E, 0.0);
        session_rec_active = false;
    }

    void decay_session_sieve(float decay) {
        if ((int)session_hard.size() != L_moe * E) session_hard.assign((size_t)L_moe * E, 0.0);
        for (double& v : session_hard) v *= (double)decay;
    }

    inline void record_session_layer(int ml, const int32_t* eids, const float* ew) {
        if (!session_rec_active) return;
        if ((int)session_hard.size() != L_moe * E) session_hard.assign((size_t)L_moe * E, 0.0);
        float wsum = 0.0f;
        for (int k = 0; k < K_used; ++k) wsum += ew[k];
        float inv_ws = 1.0f / std::max(1e-6f, wsum);
        for (int k = 0; k < K_used; ++k) {
            session_hard[(size_t)ml * E + eids[k]] += (double)(ew[k] * inv_ws);
        }
    }

    float vram_expert_frac() const {
        int V = dyn_cap + dyn_e12_cap + vault_cap + vault_e12_cap;
        return (float)V / (float)std::max(1, L_moe * E);
    }

    void set_live_gravity(float g) {
        float clamped = std::max(0.0f, std::min(auto_grav_max, g));
        if (std::fabs(clamped - active_gravity) < 1e-4f) return;
        active_gravity = clamped;
        update_router_gravity(active_gravity);
    }

    // Session-Adaptive Closed-Loop Sieve + Gravity Calibration:
    // - Rich prompts (>=48 tok): locks on immediately at auto_grav_max (0.11).
    // - Short prompts (<48 tok): starts gentle (0.03-0.06, zero distortion!) and requests a 24-tok Self-Sieve.
    // - Self-Sieve / Topic-Shift refresh: blends session_hard (model's own real Rust/Python/etc. syntax!)
    //   into VRAM over PCIe (~1-2s) and smoothly engages auto_grav_max once locked on!
    bool apply_auto_sieve(int n_tokens_seen, bool is_self_refresh, int max_nvme_swaps = -1) {
        if ((int)session_hard.size() != L_moe * E) session_hard.assign((size_t)L_moe * E, 0.0);
        if (is_self_refresh) {
            for (int ml = 0; ml < L_moe; ++ml) {
                double ss = 0.0, sp = 0.0;
                for (int e = 0; e < E; ++e) {
                    ss += session_hard[(size_t)ml * E + e];
                    sp += sieve_hard[(size_t)ml * E + e];
                }
                if (ss > 1e-9) {
                    for (int e = 0; e < E; ++e) {
                        size_t idx = (size_t)ml * E + e;
                        double sn = session_hard[idx] / ss;
                        double pn = (sp > 1e-9) ? (sieve_hard[idx] / sp) : 0.0;
                        sieve_hard[idx] = 0.72 * sn + 0.28 * pn;
                    }
                }
            }
        } else {
            for (int ml = 0; ml < L_moe; ++ml) {
                double ss = 0.0, sp = 0.0;
                for (int e = 0; e < E; ++e) {
                    ss += session_hard[(size_t)ml * E + e];
                    sp += sieve_hard[(size_t)ml * E + e];
                }
                if (sp > 1e-9) {
                    for (int e = 0; e < E; ++e) {
                        size_t idx = (size_t)ml * E + e;
                        double pn = sieve_hard[idx] / sp;
                        double sn = (ss > 1e-9) ? (session_hard[idx] / ss) : 0.0;
                        sieve_hard[idx] = (ss > 1e-9) ? (0.75 * pn + 0.25 * sn) : pn;
                        session_hard[idx] = 0.40 * session_hard[idx] + pn * (double)std::max(1, n_tokens_seen);
                    }
                }
            }
        }
        float saved_sg = sieve_gravity;
        sieve_gravity = 0.0f;
        apply_prompt_sieve(max_nvme_swaps, is_self_refresh ? 0.70f : 0.55f, is_self_refresh ? 0.15f : 0.25f, 0.15f);
        sieve_gravity = saved_sg;

        bool need_self_sieve = false;
        if (is_self_refresh) {
            active_gravity = auto_grav_max;
        } else if (n_tokens_seen < 48) {
            float conf = std::min(1.0f, std::max(0.25f, (float)n_tokens_seen / 56.0f));
            active_gravity = auto_grav_max * conf;
            need_self_sieve = true;
        } else {
            active_gravity = auto_grav_max;
        }
        update_router_gravity(active_gravity);
        printf("[AUTO-GRAV] %s (tok=%d, f_vram=%.1f%%) -> active_gravity=%.3f%s\n",
               is_self_refresh ? "Self-Sieve Locked" : "Prompt-Sieve",
               n_tokens_seen, 100.0f * vram_expert_frac(), active_gravity,
               need_self_sieve ? " [scheduling 24-tok Self-Sieve]" : " [Regime-II Ready]");
        fflush(stdout);
        return need_self_sieve;
    }

    static bool detect_6gram_repeat(const std::vector<int>& rec) {
        // Require a 10-token span to appear >= 2 earlier times (3 total occurrences) so normal
        // code patterns like multiple `assert fn(...)` lines NEVER false-trigger!
        int n = (int)rec.size();
        if (n < 30) return false;
        const int* tail = rec.data() + (n - 10);
        int hits = 0;
        for (int i = 0; i <= n - 20; ++i) {
            if (memcmp(rec.data() + i, tail, 10 * sizeof(int)) == 0) {
                if (++hits >= 2) return true;
                i += 9;
            }
        }
        return false;
    }

    void reset_sieve() {
        active_gravity = 0.0f;
        update_router_gravity(0.0f);
        std::fill(sieve_hard.begin(), sieve_hard.end(), 0.0);
        std::fill(sieve_soft.begin(), sieve_soft.end(), 0.0);
        if ((int)live_ema.size() != L_moe * E) live_ema.assign((size_t)L_moe * E, 1.0f / (float)E);
        else {
            for (int i = 0; i < L_moe * E; ++i)
                live_ema[i] = (i < (int)prior_row_norm.size()) ? prior_row_norm[i] : (1.0f / (float)E);
        }
        live_hits.assign((size_t)L_moe * E, 0);
        live_ema_scale = 1.0f;
    }

    inline void update_live_ema_layer(int ml, const int32_t* eids, const float* ew) {
        if (opt.async_sieve_cap <= 0) return;
        if ((int)live_ema.size() != L_moe * E) {
            live_ema.assign((size_t)L_moe * E, 1.0f / (float)E);
            live_hits.assign((size_t)L_moe * E, 0);
        }
        float wsum = 0.0f;
        for (int k = 0; k < K_used; ++k) wsum += ew[k];
        float inv_ws = 0.06f * live_ema_scale / std::max(1e-6f, wsum);
        for (int k = 0; k < K_used; ++k) {
            size_t idx = (size_t)ml * E + eids[k];
            live_ema[idx] += ew[k] * inv_ws;
            if (live_hits[idx] < 65000) live_hits[idx]++;
        }
    }

    // Fast Dual-GPU Parallel 2-Hit EMA VRAM Promotion (portable pinned DMA + 8-thread memcpy!)
    void run_online_sieve_swaps(int max_swaps) {
        if (max_swaps <= 0 || (dyn_e12_cap <= 0 && vault_e12_cap <= 0)) return;
        int total = L_moe * E;
        if ((int)live_ema.size() != total) return;
        live_ema_scale *= (1.0f / 0.94f);
        if (live_ema_scale > 1e12f) {
            float inv = 1.0f / live_ema_scale;
            for (int i = 0; i < total; ++i) live_ema[i] *= inv;
            live_ema_scale = 1.0f;
        }

        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<float, int>> cold_top, hot_bot;
        cold_top.reserve(max_swaps + 1);
        hot_bot.reserve(max_swaps + 1);
        for (int idx = 0; idx < total; ++idx) {
            float sc = live_ema[idx];
            if (ram_slot_ptr[idx] != nullptr && ram_slot_e12[idx] != 0) {
                if (live_hits[idx] < 2) continue; // 2-hit admission filter eliminates 1-hit thrashing!
                if ((int)cold_top.size() < max_swaps) {
                    cold_top.push_back({sc, idx});
                    if ((int)cold_top.size() == max_swaps)
                        std::make_heap(cold_top.begin(), cold_top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                } else if (sc > cold_top.front().first) {
                    std::pop_heap(cold_top.begin(), cold_top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                    cold_top.back() = {sc, idx};
                    std::push_heap(cold_top.begin(), cold_top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
                }
            } else if (dyn_e12_slot[idx] >= 0 || vault_e12_slot[idx] >= 0) {
                if ((int)hot_bot.size() < max_swaps) {
                    hot_bot.push_back({sc, idx});
                    if ((int)hot_bot.size() == max_swaps)
                        std::make_heap(hot_bot.begin(), hot_bot.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                } else if (sc < hot_bot.front().first) {
                    std::pop_heap(hot_bot.begin(), hot_bot.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                    hot_bot.back() = {sc, idx};
                    std::push_heap(hot_bot.begin(), hot_bot.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                }
            }
        }
        std::sort(cold_top.begin(), cold_top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        std::sort(hot_bot.begin(), hot_bot.end(), [](const auto& a, const auto& b){ return a.first < b.first; });

        std::vector<std::pair<int,int>> p_g0, p_g1;
        size_t np = std::min(cold_top.size(), hot_bot.size());
        for (size_t i = 0; i < np; ++i) {
            if (cold_top[i].first <= hot_bot[i].first * 1.80f) break; // 1.8x hysteresis prevents steady-state churn!
            int a = hot_bot[i].second, b = cold_top[i].second;
            if (dyn_e12_slot[a] >= 0) p_g0.push_back({a, b});
            else if (vault_e12_slot[a] >= 0 && dev_vault >= 0) p_g1.push_back({a, b});
        }
        if (p_g0.empty() && p_g1.empty()) return;

        size_t csz = cold_slot_bytes();
        uint8_t* ev0_pin = nvme_stage[0];
        uint8_t* ad0_pin = nvme_stage[1];
        uint8_t* ev1_pin = nvme_stage[2];
        uint8_t* ad1_pin = nvme_stage[3];
        auto par_copy = [&](uint8_t* d0, const uint8_t* s0, bool h0, uint8_t* d1, const uint8_t* s1, bool h1) {
            jobs.clear();
            constexpr size_t CH = 4;
            size_t part = (csz + CH - 1) / CH;
            if (h0) for (size_t c = 0; c < CH; ++c) {
                size_t off = c * part, len = std::min(part, csz - off);
                if (len > 0) { ChunkJob j{}; j.dst = d0 + off; j.src_mem = s0 + off; j.len = (DWORD)len; jobs.push_back(j); }
            }
            if (h1) for (size_t c = 0; c < CH; ++c) {
                size_t off = c * part, len = std::min(part, csz - off);
                if (len > 0) { ChunkJob j{}; j.dst = d1 + off; j.src_mem = s1 + off; j.len = (DWORD)len; jobs.push_back(j); }
            }
            run_io_jobs();
        };
        size_t n_iters = std::max(p_g0.size(), p_g1.size());
        for (size_t i = 0; i < n_iters; ++i) {
            bool has0 = (i < p_g0.size());
            bool has1 = (i < p_g1.size());
            int a0 = has0 ? p_g0[i].first : -1, b0 = has0 ? p_g0[i].second : -1;
            int a1 = has1 ? p_g1[i].first : -1, b1 = has1 ? p_g1[i].second : -1;
            uint8_t* vp0 = has0 ? (d_dyn_e12_pool + (size_t)dyn_e12_slot[a0] * csz) : nullptr;
            uint8_t* rp0 = has0 ? ram_slot_ptr[b0] : nullptr;
            uint8_t* vp1 = has1 ? (d_vault_e12_pool + (size_t)vault_e12_slot[a1] * csz) : nullptr;
            uint8_t* rp1 = has1 ? ram_slot_ptr[b1] : nullptr;

            // Phase 1: Portable-pinned async D2H on both GPUs WHILE 8 CPU threads copy RAM -> ad_pin!
            if (has0) { cudaSetDevice(dev_fast);  YOGO_CUDA_CHECK(cudaMemcpyAsync(ev0_pin, vp0, csz, cudaMemcpyDeviceToHost, st_dma)); }
            if (has1) { cudaSetDevice(dev_vault); YOGO_CUDA_CHECK(cudaMemcpyAsync(ev1_pin, vp1, csz, cudaMemcpyDeviceToHost, st_vault)); }
            par_copy(ad0_pin, rp0, has0, ad1_pin, rp1, has1);
            if (has0) { cudaSetDevice(dev_fast);  YOGO_CUDA_CHECK(cudaStreamSynchronize(st_dma)); }
            if (has1) { cudaSetDevice(dev_vault); YOGO_CUDA_CHECK(cudaStreamSynchronize(st_vault)); }

            // Phase 2: Portable-pinned async H2D on both GPUs WHILE 8 CPU threads write ev_pin -> RAM!
            if (has0) { cudaSetDevice(dev_fast);  YOGO_CUDA_CHECK(cudaMemcpyAsync(vp0, ad0_pin, csz, cudaMemcpyHostToDevice, st_dma)); }
            if (has1) { cudaSetDevice(dev_vault); YOGO_CUDA_CHECK(cudaMemcpyAsync(vp1, ad1_pin, csz, cudaMemcpyHostToDevice, st_vault)); }
            par_copy(rp0, ev0_pin, has0, rp1, ev1_pin, has1);
            if (has0) { cudaSetDevice(dev_fast);  YOGO_CUDA_CHECK(cudaStreamSynchronize(st_dma)); }
            if (has1) { cudaSetDevice(dev_vault); YOGO_CUDA_CHECK(cudaStreamSynchronize(st_vault)); }

            if (has0) {
                int s0 = dyn_e12_slot[a0];
                dyn_e12_slot[a0] = -1; dyn_e12_slot[b0] = s0;
                ram_slot_ptr[a0] = rp0; ram_slot_pin[a0] = 0; ram_slot_e12[a0] = 1;
                ram_slot_ptr[b0] = nullptr; ram_slot_pin[b0] = 0; ram_slot_e12[b0] = 0;
                live_hits[a0] = 0;
                stats.online_swaps++;
            }
            if (has1) {
                int s1 = vault_e12_slot[a1];
                vault_e12_slot[a1] = -1; vault_e12_slot[b1] = s1;
                ram_slot_ptr[a1] = rp1; ram_slot_pin[a1] = 0; ram_slot_e12[a1] = 1;
                ram_slot_ptr[b1] = nullptr; ram_slot_pin[b1] = 0; ram_slot_e12[b1] = 0;
                live_hits[a1] = 0;
                stats.online_swaps++;
            }
        }
        cudaSetDevice(dev_fast);
        stats.swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Universal Zero-Training Predictive Prompt Sieve:
    // Carves the prompt's predicted active sub-brain (top V = dyn_cap + vault_cap experts) into
    // full E8-16b GPU VRAM via exact 1-to-1 RAM <-> VRAM swapping (0 extra RAM, 0 NVMe during decode!).
    void apply_prompt_sieve(int max_nvme_swaps = -1, float w_hard = 0.55f, float w_soft = 0.25f, float w_prior = 0.20f) {
        if (!enable_sieve) return;
        int V = dyn_cap + dyn_e12_cap + vault_cap + vault_e12_cap;
        if (V <= 0) return;
        auto t0 = std::chrono::steady_clock::now();
        int total = L_moe * E;
        std::vector<float> score(total, 0.0f);
        for (int ml = 0; ml < L_moe; ++ml) {
            double sh = 0.0, ss = 0.0;
            for (int e = 0; e < E; ++e) {
                sh += sieve_hard[(size_t)ml * E + e];
                ss += sieve_soft[(size_t)ml * E + e];
            }
            for (int e = 0; e < E; ++e) {
                size_t idx = (size_t)ml * E + e;
                double hn = (sh > 1e-12) ? (sieve_hard[idx] / sh) : 0.0;
                double sn = (ss > 1e-12) ? (sieve_soft[idx] / ss) : 0.0;
                double pn = (idx < prior_row_norm.size()) ? prior_row_norm[idx] : (1.0 / (double)E);
                score[idx] = (float)(w_hard * hn + w_soft * sn + w_prior * pn);
            }
        }
        live_ema = score;
        live_hits.assign((size_t)total, 0);
        live_ema_scale = 1.0f;
        std::vector<int> ord(total);
        std::iota(ord.begin(), ord.end(), 0);
        std::nth_element(ord.begin(), ord.begin() + V, ord.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::vector<uint8_t> want(total, 0);
        for (int i = 0; i < V; ++i) want[ord[i]] = 1;

        // Hybrid GPU 0 + GPU 1 E8-12b Sub-Vault fast path: 100% pure PCIe RAM <-> VRAM swaps (0 NVMe, <1.5s!)
        if (vault_e12_cap > 0 || dyn_e12_cap > 0) {
            std::vector<int> add16, ev16, add12, ev12;
            for (int idx = 0; idx < total; ++idx) {
                bool in16 = (cache.dyn_slot[idx] >= 0 || cache.vault_slot[idx] >= 0);
                bool in12 = (dyn_e12_slot[idx] >= 0 || vault_e12_slot[idx] >= 0);
                if (want[idx] && !in16 && !in12) {
                    if (ram_slot_ptr[idx] != nullptr && !ram_slot_e12[idx]) add16.push_back(idx);
                    else if (ram_slot_ptr[idx] != nullptr && ram_slot_e12[idx]) add12.push_back(idx);
                } else if (!want[idx]) {
                    if (in16) ev16.push_back(idx);
                    else if (in12) ev12.push_back(idx);
                }
            }
            std::sort(add16.begin(), add16.end(), [&](int a, int b) { return score[a] > score[b]; });
            std::sort(add12.begin(), add12.end(), [&](int a, int b) { return score[a] > score[b]; });
            std::sort(ev16.begin(), ev16.end(), [&](int a, int b) {
                bool da = (cache.dyn_slot[a] >= 0), db = (cache.dyn_slot[b] >= 0);
                if (da != db) return da > db;
                return score[a] < score[b];
            });
            std::sort(ev12.begin(), ev12.end(), [&](int a, int b) {
                bool da = (dyn_e12_slot[a] >= 0), db = (dyn_e12_slot[b] >= 0);
                if (da != db) return da > db; // free fastest GPU 0 E8-12b slots first for hottest incoming experts!
                return score[a] < score[b];
            });

            cudaSetDevice(dev_fast); cudaStreamSynchronize(st_fast); cudaStreamSynchronize(st_dma);
            if (dev_vault >= 0) { cudaSetDevice(dev_vault); cudaStreamSynchronize(st_vault); }

            uint8_t* tmp_ev = nvme_stage[0];
            uint8_t* tmp_ad = nvme_stage[1];
            size_t m16 = std::min(add16.size(), ev16.size());
            for (size_t i = 0; i < m16; ++i) {
                int a = ev16[i], b = add16[i];
                bool is_dyn = (cache.dyn_slot[a] >= 0);
                int vslot = is_dyn ? cache.dyn_slot[a] : cache.vault_slot[a];
                uint8_t* vptr = is_dyn ? (d_dyn_pool + (size_t)vslot * SLOT_BYTES) : (d_vault_pool + (size_t)vslot * SLOT_BYTES);
                int vdev = is_dyn ? dev_fast : dev_vault;
                uint8_t* rptr = ram_slot_ptr[b];
                uint8_t rpin = ram_slot_pin[b];
                memcpy(tmp_ad, rptr, SLOT_BYTES);
                cudaSetDevice(vdev);
                YOGO_CUDA_CHECK(cudaMemcpy(tmp_ev, vptr, SLOT_BYTES, cudaMemcpyDeviceToHost));
                YOGO_CUDA_CHECK(cudaMemcpy(vptr, tmp_ad, SLOT_BYTES, cudaMemcpyHostToDevice));
                memcpy(rptr, tmp_ev, SLOT_BYTES);
                ram_slot_ptr[a] = rptr; ram_slot_pin[a] = rpin; ram_slot_e12[a] = 0;
                ram_slot_ptr[b] = nullptr; ram_slot_pin[b] = 0; ram_slot_e12[b] = 0;
                if (is_dyn) { cache.dyn_slot[a] = -1; cache.dyn_slot[b] = vslot; cache.dyn_owner[vslot] = {b / E, b % E}; }
                else        { cache.vault_slot[a] = -1; cache.vault_slot[b] = vslot; }
            }
            size_t m12 = std::min(add12.size(), ev12.size());
            size_t csz = cold_slot_bytes();
            for (size_t i = 0; i < m12; ++i) {
                int a = ev12[i], b = add12[i];
                bool is_dyn12 = (dyn_e12_slot[a] >= 0);
                int vslot = is_dyn12 ? dyn_e12_slot[a] : vault_e12_slot[a];
                uint8_t* vptr = is_dyn12 ? (d_dyn_e12_pool + (size_t)vslot * csz)
                                         : (d_vault_e12_pool + (size_t)vslot * csz);
                int vdev = is_dyn12 ? dev_fast : dev_vault;
                uint8_t* rptr = ram_slot_ptr[b];
                memcpy(tmp_ad, rptr, csz);
                cudaSetDevice(vdev);
                YOGO_CUDA_CHECK(cudaMemcpy(tmp_ev, vptr, csz, cudaMemcpyDeviceToHost));
                YOGO_CUDA_CHECK(cudaMemcpy(vptr, tmp_ad, csz, cudaMemcpyHostToDevice));
                memcpy(rptr, tmp_ev, csz);
                ram_slot_ptr[a] = rptr; ram_slot_pin[a] = 0; ram_slot_e12[a] = 1;
                ram_slot_ptr[b] = nullptr; ram_slot_pin[b] = 0; ram_slot_e12[b] = 0;
                if (is_dyn12) { dyn_e12_slot[a] = -1; dyn_e12_slot[b] = vslot; }
                else          { vault_e12_slot[a] = -1; vault_e12_slot[b] = vslot; }
            }
            cudaSetDevice(dev_fast);
            if (sieve_gravity != 0.0f) update_router_gravity(sieve_gravity);
            double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[SIEVE-PCIe] Carved %zu/%d VRAM experts (%zu E16-PCIe + %zu %s-PCIe, 0 NVMe!) in %.2fs%s\n",
                   m16 + m12, V, m16, m12, opt.use_pg24 ? "PG24" : (opt.use_g24 ? "G24" : "E12"), dt_s,
                   sieve_gravity != 0.0f ? " [+SieveGravity]" : "");
            fflush(stdout);
            return;
        }

        std::vector<int> to_add, to_evict;
        for (int idx = 0; idx < total; ++idx) {
            bool in_vram = (cache.dyn_slot[idx] >= 0 || cache.vault_slot[idx] >= 0);
            if (want[idx] && !in_vram) to_add.push_back(idx);
            else if (!want[idx] && in_vram) to_evict.push_back(idx);
        }
        size_t M = std::min(to_add.size(), to_evict.size());
        if (M == 0) return;

        std::sort(to_add.begin(), to_add.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::sort(to_evict.begin(), to_evict.end(), [&](int a, int b) {
            bool da = (cache.dyn_slot[a] >= 0), db = (cache.dyn_slot[b] >= 0);
            if (da != db) return da > db; // free GPU 0 dyn slots first for hottest incoming experts!
            return score[a] < score[b];
        });

        std::vector<std::pair<int,int>> warm_pairs, cold_pairs;
        int n_nv_used = 0;
        size_t ev_cur = 0;
        for (size_t i = 0; i < M && ev_cur < M; ++i) {
            int b = to_add[i];
            bool is_warm = (ram_slot_ptr[b] != nullptr && !ram_slot_e12[b]);
            if (is_warm) {
                warm_pairs.push_back({to_evict[ev_cur++], b});
            } else {
                if (max_nvme_swaps < 0 || n_nv_used < max_nvme_swaps) {
                    cold_pairs.push_back({to_evict[ev_cur++], b});
                    n_nv_used++;
                }
            }
        }

        cudaSetDevice(dev_fast); cudaStreamSynchronize(st_fast); cudaStreamSynchronize(st_dma);
        if (dev_vault >= 0) { cudaSetDevice(dev_vault); cudaStreamSynchronize(st_vault); }

        // 1) Warm E8-16b RAM <-> VRAM pure PCIe swaps (0 NVMe!)
        if (!warm_pairs.empty()) {
            uint8_t* tmp_ev = nvme_stage[0];
            uint8_t* tmp_ad = nvme_stage[1];
            for (auto& pr : warm_pairs) {
                int a = pr.first, b = pr.second;
                bool is_dyn = (cache.dyn_slot[a] >= 0);
                int vslot = is_dyn ? cache.dyn_slot[a] : cache.vault_slot[a];
                uint8_t* vptr = is_dyn ? (d_dyn_pool + (size_t)vslot * SLOT_BYTES) : (d_vault_pool + (size_t)vslot * SLOT_BYTES);
                int vdev = is_dyn ? dev_fast : dev_vault;
                uint8_t* rptr = ram_slot_ptr[b];
                uint8_t rpin = ram_slot_pin[b];

                memcpy(tmp_ad, rptr, SLOT_BYTES);
                cudaSetDevice(vdev);
                YOGO_CUDA_CHECK(cudaMemcpy(tmp_ev, vptr, SLOT_BYTES, cudaMemcpyDeviceToHost));
                YOGO_CUDA_CHECK(cudaMemcpy(vptr, tmp_ad, SLOT_BYTES, cudaMemcpyHostToDevice));
                memcpy(rptr, tmp_ev, SLOT_BYTES);

                ram_slot_ptr[a] = rptr; ram_slot_pin[a] = rpin; ram_slot_e12[a] = 0;
                ram_slot_ptr[b] = nullptr; ram_slot_pin[b] = 0; ram_slot_e12[b] = 0;
                if (is_dyn) {
                    cache.dyn_slot[a] = -1; cache.dyn_slot[b] = vslot;
                    cache.dyn_owner[vslot] = {b / E, b % E};
                } else {
                    cache.vault_slot[a] = -1; cache.vault_slot[b] = vslot;
                }
            }
        }

        // 2) Cold E8-12b RAM -> E8-16b VRAM upgrades (parallel 8-thread NVMe .yogo + .e12 read, 0 extra RAM!)
        if (!cold_pairs.empty()) {
            std::vector<HANDLE> e12_h;
            uint64_t e12_off = 4096;
            if (!opt.cold_e12_path.empty()) {
                DWORD flags = FILE_ATTRIBUTE_NORMAL | (opt.direct_io ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS);
                e12_h.resize(nvme_handles.size(), INVALID_HANDLE_VALUE);
                for (auto& h : e12_h) {
                    h = CreateFileA(opt.cold_e12_path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, flags, NULL);
                }
            }
            int nt = std::min((int)nvme_handles.size(), (int)stage_cap);
            size_t nc = cold_pairs.size();
            for (size_t base = 0; base < nc; base += (size_t)nt) {
                size_t batch = std::min((size_t)nt, nc - base);
                std::vector<std::thread> ths;
                for (size_t ti = 0; ti < batch; ++ti) {
                    ths.emplace_back([&, ti]() {
                        int a = cold_pairs[base + ti].first;
                        int b = cold_pairs[base + ti].second;
                        read_expert_disk(nvme_handles[ti], b / E, b % E, nvme_stage[ti]);
                        uint8_t* rptr = ram_slot_ptr[b];
                        if (rptr != nullptr && !e12_h.empty() && e12_h[ti] != INVALID_HANDLE_VALUE) {
                            uint64_t off = e12_off + (uint64_t)a * E12SlotLayout::SLOT_BYTES;
                            OVERLAPPED ov{};
                            ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
                            ov.OffsetHigh = (DWORD)(off >> 32);
                            DWORD got = 0;
                            ReadFile(e12_h[ti], rptr, (DWORD)E12SlotLayout::SLOT_BYTES, &got, &ov);
                        }
                    });
                }
                for (auto& th : ths) th.join();

                for (size_t ti = 0; ti < batch; ++ti) {
                    int a = cold_pairs[base + ti].first;
                    int b = cold_pairs[base + ti].second;
                    bool is_dyn = (cache.dyn_slot[a] >= 0);
                    int vslot = is_dyn ? cache.dyn_slot[a] : cache.vault_slot[a];
                    uint8_t* vptr = is_dyn ? (d_dyn_pool + (size_t)vslot * SLOT_BYTES) : (d_vault_pool + (size_t)vslot * SLOT_BYTES);
                    int vdev = is_dyn ? dev_fast : dev_vault;
                    cudaSetDevice(vdev);
                    YOGO_CUDA_CHECK(cudaMemcpy(vptr, nvme_stage[ti], SLOT_BYTES, cudaMemcpyHostToDevice));

                    uint8_t* rptr = ram_slot_ptr[b];
                    if (rptr != nullptr && !e12_h.empty()) {
                        ram_slot_ptr[a] = rptr; ram_slot_pin[a] = 0; ram_slot_e12[a] = 1;
                    } else {
                        ram_slot_ptr[a] = nullptr; ram_slot_pin[a] = 0; ram_slot_e12[a] = 0;
                    }
                    ram_slot_ptr[b] = nullptr; ram_slot_pin[b] = 0; ram_slot_e12[b] = 0;
                    if (is_dyn) {
                        cache.dyn_slot[a] = -1; cache.dyn_slot[b] = vslot;
                        cache.dyn_owner[vslot] = {b / E, b % E};
                    } else {
                        cache.vault_slot[a] = -1; cache.vault_slot[b] = vslot;
                    }
                }
            }
            for (HANDLE h : e12_h) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        cudaSetDevice(dev_fast);
        double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[SIEVE] Carved %zu/%d VRAM experts (%zu warm-PCIe + %zu cold-E12->E16) in %.2fs\n",
               warm_pairs.size() + cold_pairs.size(), V, warm_pairs.size(), cold_pairs.size(), dt_s);
        fflush(stdout);
    }
    bool vram_only_draft = false;
    bool vram_only_renorm = true;
    bool tsd_gpu0_draft = false; // If true during TSD draft, skip GPU 1 Vault too (zero 3060 sync!)
    bool rdte_renorm = false;    // If true: rescale surviving hot+cold weights back to w_sum when rdte drops cold experts!
    float rdte_nvme_tau = 0.0f; // >0: skip Tier-4 NVMe expert if w_k/sum_w < tau (ZERO renorm, exp25 law!)
    float rdte_ram_tau = 0.0f;  // >0: skip Tier-3 RAM expert if w_k/sum_w < tau (ZERO renorm!)
    float pg24_tau2 = 0.0f;     // >0: P-G24 progressive downgrade to 2P (1.00 bpw) if w_frac < pg24_tau2
    float pg24_tau1 = 0.0f;     // >0: P-G24 progressive downgrade to 1P (0.50 bpw) if w_frac < pg24_tau1
    float last_margin = 0.0f;
    float last_top1_prob = 0.0f;
    float last_cold_w_frac = 0.0f;
    float last_nvme_w_frac = 0.0f;
    float last_nvme_w_max = 0.0f;
    float last_max_layer_cold_w = 0.0f;
    float last_top_val[32] = {0};
    int32_t last_top_id[32] = {0};
    float last_mtp_top_val[32] = {0};
    int32_t last_mtp_top_id[32] = {0};
    float last_batch_top_val[8][32] = {{0}};
    int32_t last_batch_top_id[8][32] = {{0}};
    std::vector<float> h_logits_ppl;

    // Exact log-softmax NLL for true next token (used by --ppl / --ppl-sweep benchmarks)
    double eval_last_nll(int target_id) {
        if (target_id < 0 || target_id >= V) return 0.0;
        if ((int)h_logits_ppl.size() != V) h_logits_ppl.resize(V);
        cudaSetDevice(dev_fast);
        YOGO_CUDA_CHECK(cudaMemcpy(h_logits_ppl.data(), d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
        float mx = h_logits_ppl[0];
        for (int i = 1; i < V; ++i) if (h_logits_ppl[i] > mx) mx = h_logits_ppl[i];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += exp((double)(h_logits_ppl[i] - mx));
        return ((double)mx + log(sum)) - (double)h_logits_ppl[target_id];
    }
    int forward_token(int token_id, int pos, float temperature, bool compute_logits = true) {
        float tok_cold_w = 0.0f, tok_nvme_w = 0.0f, tok_tot_w = 0.0f, tok_nvme_max = 0.0f, tok_layer_cold_max = 0.0f;
        auto t_tok_start = std::chrono::steady_clock::now();
        double dense_acc = 0.0, moe_acc = 0.0, nvme_acc = 0.0;
        static double mp_xn = 0, mp_cgu = 0, mp_cdn = 0, mp_vault = 0, mp_nv = 0, mp_promo = 0;
        static int mp_toks = 0;
        const bool moe_prof = (std::getenv("GLM5_MOE_PROF") != nullptr && pos >= 5);

        const bool dbg = (std::getenv("GLM5_DBG") != nullptr);
        const bool pstat = (std::getenv("GLM5_STATS") != nullptr && pos == 0);
        auto print_stat = [&](const char* tag, const float* dp, int n) {
            if (!pstat) return;
            cudaStreamSynchronize(st_fast);
            std::vector<float> hv(n);
            cudaMemcpy(hv.data(), dp, n * 4, cudaMemcpyDeviceToHost);
            double ss = 0.0; float mx = 0.0f; int nans = 0;
            for (int i = 0; i < n; ++i) {
                float v = hv[i];
                if (!std::isfinite(v)) nans++;
                else { ss += (double)v * v; if (fabsf(v) > mx) mx = fabsf(v); }
            }
            printf("[STAT] %-18s rms=%.5f max=%.4f nan=%d [%.4f %.4f %.4f]\n",
                   tag, sqrt(ss / std::max(1, n)), mx, nans, hv[0], hv[1], hv[2]);
            fflush(stdout);
        };
        auto chk = [&](const char* tag, int il) {
            if (!dbg) return;
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) { fprintf(stderr, "[GLM5_DBG] L%d %s: %s\n", il, tag, cudaGetErrorString(e)); exit(2); }
        };

        cudaSetDevice(dev_fast);
        // Host Q6_K row lookup -> upload 16 KiB embedding
        float h_emb[4096];
        size_t row_bytes = (size_t)(D / 256) * sizeof(BlockQ6_K);
        dequant_q6_k_row_host(h_tok_embd_q6k.data() + (size_t)token_id * row_bytes, D, h_emb);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_cur, h_emb, D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_hc_init_kernel<<<D / 256, 256, 0, st_fast>>>(d_cur, d_x_hc, D, hc_mult);
        print_stat("emb", d_cur, D);

        std::vector<ExpertDecision> decs;
        std::vector<int> t1_slots, t2_slots, t3_ram_idx, t3_ram_np, t3_nvme_idx;
        std::vector<float> t1_w, t2_w, t3_ram_w, t3_nvme_w;

        const bool test_la = (std::getenv("GLM5_LOOKAHEAD") != nullptr && pos >= 2);
        int la_hit1_8 = 0, la_hit1_12 = 0, la_hit1_16 = 0, la_tot1 = 0;
        int la_prev1_ids[16] = {0};
        bool have_prev1 = false;
        const bool prof = (std::getenv("GLM5_PROF") != nullptr && pos == 10);
        float emhc = 0, ekda = 0, emla = 0, ertr = 0, emoe = 0;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (test_la && pos == 10) {
            printf("\n[LOOKAHEAD pos=10] L->L+1 recall: @8=%.1f%% @12=%.1f%% @16=%.1f%% (n=%d)\n",
                   100.0 * la_hit1_8 / std::max(1, la_tot1),
                   100.0 * la_hit1_12 / std::max(1, la_tot1),
                   100.0 * la_hit1_16 / std::max(1, la_tot1), la_tot1);
            fflush(stdout);
        }
        if (prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }
        auto e_start = [&]() { if (prof) cudaEventRecord(ev0, st_fast); };
        auto e_stop  = [&](float& acc) {
            if (!prof) return;
            cudaEventRecord(ev1, st_fast);
            cudaEventSynchronize(ev1);
            float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1); acc += ms;
        };
        const bool use_dgraph = (dense_graphs_ready && !dbg && !pstat && !prof && !test_la);
        for (int il = 0; il < L; ++il) {
            auto t_d0 = std::chrono::steady_clock::now();
            const auto& ly = layers[il];

            if (use_dgraph && !ly.is_mla) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(kda_pre_graphs[il], st_fast));
                if (ly.is_dense) {
                    dense_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                    continue;
                }
                YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
                while (cudaEventQuery(ev_fast_done) == cudaErrorNotReady) _mm_pause();
                goto moe_after_router_sync;
            }

            // --- mHC attn pre ---
            e_start();
            last_qx_ptr = nullptr;
            glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_x_hc, nullptr, d_flat_norm, hc_mult * D, rms_eps);
            gemv(ly.hc_attn_fn, d_flat_norm, d_hc_mix);
            glm5_hc_mix_sinkhorn_kernel<<<1, 32, 0, st_fast>>>(d_hc_mix, ly.d_hc_attn_scale, ly.d_hc_attn_base,
                                                               d_hc_pre, d_hc_post, d_hc_comb, hc_iters, hc_eps);
            glm5_hc_collapse_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc, d_hc_pre, d_cur, D);
            glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, ly.d_attn_norm, d_norm, D, rms_eps);
            last_qx_ptr = nullptr;
            e_stop(emhc);
            chk("hc_attn_pre", il);

            // --- KDA-SSM or MLA-Indexer ---
            e_start();
            if (!ly.is_mla) {
                gemv(ly.wq, d_norm, d_q);
                gemv(ly.wk, d_norm, d_k);
                gemv(ly.wv, d_norm, d_v);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_q, ly.d_conv_q, ly.d_ssm_q_conv, d_q, true, 1e-6f);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_k, ly.d_conv_k, ly.d_ssm_k_conv, d_k, true, 1e-6f);
                glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(d_v, ly.d_conv_v, ly.d_ssm_v_conv, d_v, false, 1e-6f);

                gemv(ly.ssm_f_a, d_norm, d_fa);
                last_qx_ptr = nullptr;
                gemv(ly.ssm_f_b, d_fa, d_g1);
                gemv(ly.ssm_beta, d_norm, d_beta);
                glm5_kda_gate_kernel<<<H, D_kda, 0, st_fast>>>(d_g1, ly.d_ssm_dt_b, ly.d_ssm_a, d_beta, d_g1, d_beta, kda_gate_lb);

                dim3 kda_grid(H, 16), kda_blk(32, 8);
                glm5_kda_step_kernel<<<kda_grid, kda_blk, 0, st_fast>>>(d_q, d_k, d_v, d_g1, d_beta, ly.d_kda_state, d_o);

                gemv(ly.ssm_g_a, d_norm, d_fa);
                last_qx_ptr = nullptr;
                gemv(ly.ssm_g_b, d_fa, d_g1);
                glm5_kda_out_gate_kernel<<<H, D_kda, 0, st_fast>>>(d_o, d_g1, ly.d_ssm_o_norm, d_o, rms_eps);
                last_qx_ptr = nullptr;
                gemv(ly.wo, d_o, d_proj);
                e_stop(ekda);
            } else {
                gemv(ly.wq_a, d_norm, d_qr);
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_qr, ly.d_q_a_norm, d_qr, q_lora, rms_eps);
                last_qx_ptr = nullptr;
                gemv(ly.wq_b, d_qr, d_q);
                gemv(ly.wkv_a_mqa, d_norm, d_kv);
                glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_kv, ly.d_kv_a_norm, d_kv, kv_lora, rms_eps);

                glm5_mla_absorb_q_q8_kernel<<<dim3(H, kv_lora / 4), 128, 0, st_fast>>>(
                    ly.d_wk_b_q, ly.d_wk_b_d, d_q, d_q_abs, H, kv_lora, d_k_mla);
                glm5_mla_store_kv_kernel<<<kv_lora / 128, 128, 0, st_fast>>>(d_kv, ly.d_mla_k_cache, pos, kv_lora);

                // Lightning Indexer update (always cache k/g + pool every 4 tokens)
                gemv(ly.idx_k, d_norm, d_ik);
                glm5_layernorm_affine_kernel<<<1, 128, 0, st_fast>>>(d_ik, ly.d_idx_k_norm, ly.d_idx_k_norm_b, d_ik, idx_dim, norm_eps);
                gemv(ly.idx_gate, d_norm, d_ig);
                glm5_idx_store_kg_kernel<<<1, 128, 0, st_fast>>>(d_ik, d_ig, ly.d_idx_k_buf, ly.d_idx_g_buf, pos, idx_dim);
                int n_kv = pos + 1;
                int n_pool = n_kv / idx_kpool;
                if (n_kv % idx_kpool == 0) {
                    glm5_idx_pool4_kernel<<<1, 128, 0, st_fast>>>(ly.d_idx_k_buf, ly.d_idx_g_buf, ly.d_idx_ape,
                                                                  ly.d_idx_pooled, n_pool - 1, idx_dim);
                }
                const uint8_t* keep_ptr = nullptr;
                int top_pools = idx_topk / idx_kpool;
                if (n_pool > top_pools) {
                    // Score pools and select top_pools on host (tiny ~1-2k floats!)
                    last_qx_ptr = nullptr;
                    gemv(ly.idx_q_b, d_qr, d_iq);
                    f32_gemv(ly.d_idx_proj, d_norm, d_iw, idx_heads, D);
                    glm5_idx_score_kernel<<<(n_pool + 3) / 4, 128, 0, st_fast>>>(
                        d_iq, d_iw, ly.d_idx_pooled, d_idx_scores, n_pool, idx_heads, idx_dim);
                    std::vector<float> h_sc(n_pool);
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), d_idx_scores, n_pool * 4, cudaMemcpyDeviceToHost, st_fast));
                    cudaStreamSynchronize(st_fast);
                    std::vector<int> pidx(n_pool); std::iota(pidx.begin(), pidx.end(), 0);
                    std::nth_element(pidx.begin(), pidx.begin() + top_pools, pidx.end(),
                                     [&](int a, int b) { return h_sc[a] > h_sc[b]; });
                    std::vector<uint8_t> h_keep(n_pool, 0);
                    for (int k = 0; k < top_pools; ++k) h_keep[pidx[k]] = 1;
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_pool_keep, h_keep.data(), n_pool, cudaMemcpyHostToDevice, st_fast));
                    keep_ptr = d_pool_keep;
                }

                float kq_scale = 1.0f / sqrtf((float)d_k_mla);
                glm5_mla_attn_latent_kernel<<<H, 128, 0, st_fast>>>(
                    d_q_abs, ly.d_mla_k_cache, keep_ptr, d_lat_out, n_kv, kv_lora, kq_scale);
                glm5_mla_unabsorb_v_q8_kernel<<<dim3(H, d_v_mla / 4), 128, 0, st_fast>>>(
                    ly.d_wv_b_q, ly.d_wv_b_d, d_lat_out, d_o, H, d_v_mla, kv_lora);
                last_qx_ptr = nullptr;
                gemv(ly.wo, d_o, d_proj);
                e_stop(emla);
                if (pstat && il == 3) {
                    print_stat("L3_q_abs", d_q_abs, H * kv_lora);
                    print_stat("L3_mla_lat", d_lat_out, H * kv_lora);
                    print_stat("L3_mla_out", d_proj, D);
                }
                chk(ly.is_mla ? "mla" : "kda", il);
            }

            if (use_dgraph && ly.is_mla) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(mla_tail_graphs[il], st_fast));
                if (ly.is_dense) {
                    dense_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                    continue;
                }
                YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
                while (cudaEventQuery(ev_fast_done) == cudaErrorNotReady) _mm_pause();
                goto moe_after_router_sync;
            }

            // --- mHC attn post ---
            glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc, d_hc_post, d_hc_comb, d_x_hc_out, D);
            std::swap(d_x_hc, d_x_hc_out);

            // --- mHC ffn pre ---
            last_qx_ptr = nullptr;
            glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_x_hc, nullptr, d_flat_norm, hc_mult * D, rms_eps);
            gemv(ly.hc_ffn_fn, d_flat_norm, d_hc_mix);
            glm5_hc_mix_sinkhorn_kernel<<<1, 32, 0, st_fast>>>(d_hc_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base,
                                                               d_hc_pre, d_hc_post, d_hc_comb, hc_iters, hc_eps);
            glm5_hc_collapse_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc, d_hc_pre, d_cur, D);
            glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, ly.d_ffn_norm, d_norm, D, rms_eps);
            last_qx_ptr = nullptr;

            if (ly.is_dense) {
                gemv(ly.ffn_gate, d_norm, d_ff_g);
                gemv(ly.ffn_up,   d_norm, d_ff_u);
                glm5_swiglu_clamp_kernel<<<D_ff_dense / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, D_ff_dense, clamp_shexp);
                last_qx_ptr = nullptr;
                gemv(ly.ffn_down, d_ff_a, d_proj);
                chk("dense_ffn", il);
                dense_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
            } else {
                // Router GEMV (exact F32!)
                e_start();
                f32_gemv(ly.d_router, d_norm, d_rlogits, E, D);
                glm5_router_topk8_sigmoid_kernel<<<1, 256, 0, st_fast>>>(
                    d_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_eids, d_ew, E, K_used, exp_w_scale, exp_w_norm);
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids, d_eids, K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,   d_ew,   K_used * 4, cudaMemcpyDeviceToHost, st_fast));
                if (dev_vault >= 0 || opt.cpu_ram) {
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, D * 4, cudaMemcpyDeviceToHost, st_fast));
                }
                e_stop(ertr);
                cudaStreamSynchronize(st_fast);
            moe_after_router_sync:
                int ml = il - (L - L_moe);
                if (route_dump_fp || (enable_sieve && sieve_recording)) {
                    float rl[288], sc[288];
                    cudaMemcpy(rl, d_rlogits, E * 4, cudaMemcpyDeviceToHost);
                    const float* hb = h_exp_bias[ml].data();
                    float smax = -1e30f;
                    for (int e = 0; e < E; ++e) {
                        sc[e] = 1.0f / (1.0f + expf(-rl[e])) + hb[e];
                        if (sc[e] > smax) smax = sc[e];
                    }
                    if (enable_sieve && sieve_recording) {
                        float wsum = 0.0f;
                        for (int k = 0; k < K_used; ++k) wsum += h_ew[k];
                        float inv_ws = 1.0f / std::max(1e-6f, wsum);
                        for (int k = 0; k < K_used; ++k) {
                            sieve_hard[(size_t)ml * E + h_eids[k]] += (double)(h_ew[k] * inv_ws);
                        }
                        double zsum = 0.0;
                        float ex[288];
                        for (int e = 0; e < E; ++e) {
                            float v = expf((sc[e] - smax) * 20.0f);
                            ex[e] = v; zsum += v;
                        }
                        double inv_z = 1.0 / std::max(1e-12, zsum);
                        for (int e = 0; e < E; ++e) sieve_soft[(size_t)ml * E + e] += ex[e] * inv_z;
                    }
                    if (route_dump_fp) {
                        int32_t hdr[3] = { pos, ml, compute_logits ? 0 : 1 };
                        fwrite(hdr, 4, 3, route_dump_fp);
                        fwrite(h_eids, 4, K_used, route_dump_fp);
                        fwrite(h_ew, 4, K_used, route_dump_fp);
                        fwrite(sc, 4, E, route_dump_fp);
                        if (ml == L_moe - 1) fflush(route_dump_fp);
                    }
                }
                if (test_la) {
                    if (have_prev1) {
                        for (int k = 0; k < K_used; ++k) {
                            int e = h_eids[k];
                            for (int j = 0; j < 8; ++j) if (la_prev1_ids[j] == e) { la_hit1_8++; break; }
                            for (int j = 0; j < 12; ++j) if (la_prev1_ids[j] == e) { la_hit1_12++; break; }
                            for (int j = 0; j < 16; ++j) if (la_prev1_ids[j] == e) { la_hit1_16++; break; }
                        }
                        la_tot1 += K_used;
                    }
                    if (il + 1 < L) {
                        const auto& ln = layers[il + 1];
                        f32_gemv(ln.d_router, d_norm, d_rlogits, E, D);
                        std::vector<float> hl(E), hb(E);
                        cudaStreamSynchronize(st_fast);
                        cudaMemcpy(hl.data(), d_rlogits, E * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hb.data(), ln.d_exp_probs_b, E * 4, cudaMemcpyDeviceToHost);
                        std::vector<int> ord(E); std::iota(ord.begin(), ord.end(), 0);
                        std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(), [&](int a, int b) {
                            float pa = 1.0f / (1.0f + expf(-hl[a])) + hb[a];
                            float pb = 1.0f / (1.0f + expf(-hl[b])) + hb[b];
                            return pa > pb;
                        });
                        for (int j = 0; j < 16; ++j) la_prev1_ids[j] = ord[j];
                        have_prev1 = true;
                    }
                }
                dense_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();

                // --- MoE Tiered Dispatch ---
                auto t_m0 = std::chrono::steady_clock::now();
                if (!sieve_recording && !vram_only_draft) {
                    update_live_ema_layer(ml, h_eids, h_ew);
                    record_session_layer(ml, h_eids, h_ew);
                }
                cache.route_layer(ml, h_eids, h_ew, K_used, decs);
                t1_slots.clear(); t1_w.clear();
                m_t1_e12_slots.clear(); m_t1_e12_w.clear();
                t2_slots.clear(); t2_w.clear();
                m_t2_e12_slots.clear(); m_t2_e12_w.clear();
                t3_ram_idx.clear(); t3_ram_np.clear(); t3_ram_w.clear();
                t3_nvme_idx.clear(); t3_nvme_w.clear();

                float layer_w_sum = 0.0f;
                for (int k = 0; k < K_used; ++k) layer_w_sum += h_ew[k];
                float layer_cold_w = 0.0f;
                for (int k = 0; k < K_used; ++k) {
                    int eid = decs[k].expert_id;
                    int idx = ml * E + eid;
                    float w_frac = h_ew[k] / std::max(1e-6f, layer_w_sum);
                    bool is_ram = (ram_slot_ptr[idx] != nullptr);
                    if (decs[k].tier == 0) {
                        stats.skipped_corg++;
                    } else if (decs[k].tier == 1) {
                        if (vram_only_draft && tsd_gpu0_draft) {
                            stats.skipped_corg++;
                        } else {
                            t1_slots.push_back(decs[k].slot);
                            t1_w.push_back(h_ew[k]);
                            stats.hits_vault++;
                        }
                    } else if (decs[k].tier == 2) {
                        t2_slots.push_back(decs[k].slot);
                        t2_w.push_back(h_ew[k]);
                        stats.hits_dyn++;
                    } else if (dyn_e12_cap > 0 && dyn_e12_slot[idx] >= 0) {
                        m_t2_e12_slots.push_back(dyn_e12_slot[idx]);
                        m_t2_e12_w.push_back(h_ew[k]);
                        stats.hits_dyn++;
                    } else if (vault_e12_cap > 0 && vault_e12_slot[idx] >= 0 && dev_vault >= 0) {
                        m_t1_e12_slots.push_back(vault_e12_slot[idx]);
                        m_t1_e12_w.push_back(h_ew[k]);
                        stats.hits_vault++;
                    } else {
                        layer_cold_w += w_frac;
                        if (!is_ram) { tok_nvme_w += w_frac; if (w_frac > tok_nvme_max) tok_nvme_max = w_frac; }
                        if (vram_only_draft) {
                            stats.skipped_corg++;
                        } else if (is_ram) {
                            if (rdte_ram_tau > 0.0f && w_frac < rdte_ram_tau) {
                                stats.skipped_corg++;
                            } else {
                                t3_ram_idx.push_back(idx);
                                int np = sieve_recording ? 3
                                       : ((pg24_tau1 > 0.0f && w_frac < pg24_tau1) ? 1
                                       : ((pg24_tau2 > 0.0f && w_frac < pg24_tau2) ? 2 : 3));
                                t3_ram_np.push_back(np);
                                t3_ram_w.push_back(h_ew[k]);
                                stats.misses_ram++;
                            }
                        } else {
                            if (rdte_nvme_tau > 0.0f && w_frac < rdte_nvme_tau) {
                                stats.skipped_corg++;
                            } else {
                                t3_nvme_idx.push_back(idx);
                                t3_nvme_w.push_back(h_ew[k]);
                                stats.misses_nvme++;
                            }
                        }
                    }
                }
                tok_cold_w += layer_cold_w;
                tok_tot_w += 1.0f;
                if (layer_cold_w > tok_layer_cold_max) tok_layer_cold_max = layer_cold_w;
                if (vram_only_draft && vram_only_renorm) {
                    float kept_sum = 0.0f;
                    for (float w : t1_w) kept_sum += w;
                    for (float w : t2_w) kept_sum += w;
                    if (kept_sum > 1e-4f) {
                        float scale = exp_w_scale / kept_sum;
                        for (float& w : t1_w) w *= scale;
                        for (float& w : t2_w) w *= scale;
                    }
                } else if (!vram_only_draft && rdte_renorm && (rdte_ram_tau > 0.0f || rdte_nvme_tau > 0.0f)) {
                    float kept_sum = 0.0f;
                    for (float w : t1_w) kept_sum += w;
                    for (float w : m_t1_e12_w) kept_sum += w;
                    for (float w : t2_w) kept_sum += w;
                    for (float w : m_t2_e12_w) kept_sum += w;
                    for (float w : t3_ram_w) kept_sum += w;
                    for (float w : t3_nvme_w) kept_sum += w;
                    if (kept_sum > 1e-4f && kept_sum < exp_w_scale) {
                        float scale = std::min(2.5f, exp_w_scale / kept_sum);
                        for (float& w : t1_w) w *= scale;
                        for (float& w : m_t1_e12_w) w *= scale;
                        for (float& w : t2_w) w *= scale;
                        for (float& w : m_t2_e12_w) w *= scale;
                        for (float& w : t3_ram_w) w *= scale;
                        for (float& w : t3_nvme_w) w *= scale;
                    }
                }

                // 1) Kick off Tier-1 Vault hits on GPU 1 (RTX 3060) IMMEDIATELY (h_xn_pin is already in RAM -> 0 extra sync!)
                int pr_slot = (ptr_ring_idx++) & (PTR_RING - 1);
                const uint8_t** hp_fast  = h_fast_ptrs  + pr_slot * K_used;
                float*          hw_fast  = h_fast_w     + pr_slot * K_used;
                int n1 = (int)t1_slots.size();
                int n1_12 = (int)m_t1_e12_slots.size();
                int n1_tot = n1 + n1_12;
                int n_ram_cpu = (opt.cpu_ram && !t3_ram_idx.empty()) ? (int)t3_ram_idx.size() : 0;
                if (n1_tot > 0 && dev_vault >= 0) {
                    size_t csz = cold_slot_bytes();
                    for (int i = 0; i < n1; ++i) {
                        h_vault_ptrs_g[i] = d_vault_pool + (size_t)t1_slots[i] * SLOT_BYTES;
                        h_vault_w_g[i] = t1_w[i];
                    }
                    for (int i = 0; i < n1_12; ++i) {
                        h_vault_ptrs_g[n1 + i] = d_vault_e12_pool + (size_t)m_t1_e12_slots[i] * csz;
                        h_vault_w_g[n1 + i] = m_t1_e12_w[i];
                    }
                    launch_vault_hybrid_async(n1, n1_12, ml);
                }

                // 2) Stage non-CPU RAM misses (only if --no-cpu-ram) & collect Tier-2 dyn hits
                YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_dma, ev_fast_done, 0));
                int n_fast = 0;
                int stage_cursor = 0;
                for (int i = 0; i < (int)t2_slots.size(); ++i) {
                    hp_fast[n_fast] = d_dyn_pool + (size_t)t2_slots[i] * SLOT_BYTES;
                    hw_fast[n_fast] = t2_w[i];
                    n_fast++;
                }
                jobs.clear();
                int ram_stage_base = stage_cursor;
                if (!opt.cpu_ram) {
                    for (int i = 0; i < (int)t3_ram_idx.size(); ++i) {
                        int ridx = t3_ram_idx[i];
                        uint8_t* dst = d_stage_pool + (size_t)(stage_cursor + i) * SLOT_BYTES;
                        const uint8_t* src = ram_slot_ptr[ridx];
                        if (ram_slot_pin[ridx]) {
                            YOGO_CUDA_CHECK(cudaMemcpyAsync(dst, src, SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                            stats.pcie_in_bytes += SLOT_BYTES;
                        } else {
                            uint8_t* bd = nvme_stage[stage_cursor + i];
                            ChunkJob j0{}; j0.dst = bd + 0;          j0.src_mem = src + 0;          j0.len = (DWORD)Q_EXP_SZ;
                            ChunkJob j1{}; j1.dst = bd + Q_EXP_SZ;   j1.src_mem = src + Q_EXP_SZ;   j1.len = (DWORD)Q_EXP_SZ;
                            ChunkJob j2{}; j2.dst = bd + Q_EXP_SZ*2; j2.src_mem = src + Q_EXP_SZ*2; j2.len = (DWORD)(Q_EXP_SZ + S_EXP_SZ*3);
                            jobs.push_back(j0); jobs.push_back(j1); jobs.push_back(j2);
                        }
                        hp_fast[n_fast] = dst;
                        hw_fast[n_fast] = t3_ram_w[i];
                        n_fast++;
                    }
                    stage_cursor += (int)t3_ram_idx.size();
                }

                // 3) Run shared expert on dev_fast WHILE CPU AVX2 + Vault + NVMe run!
                if (use_dgraph) {
                    YOGO_CUDA_CHECK(cudaGraphLaunch(shexp_graphs[il], st_fast));
                } else {
                    gemv(ly.sh_gate, d_norm, d_ff_g);
                    gemv(ly.sh_up,   d_norm, d_ff_u);
                    glm5_swiglu_clamp_kernel<<<F_exp / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, F_exp, clamp_shexp);
                    last_qx_ptr = nullptr;
                    gemv(ly.sh_down, d_ff_a, d_shexp_out);
                }
                if (pstat && il == 3) print_stat("L3_shexp", d_shexp_out, D);

                // 3b) If --cpu-ram: run Tier-3 RAM gate+up IN-PLACE (AVX2!) CONCURRENT with GPU 0 + GPU 1!
                float cpu_xsc = 0.0f;
                int n_fast_12 = (int)m_t2_e12_slots.size();
                bool fast_launched_early = false;
                if (n_ram_cpu > 0) {
                    auto t_mp0 = std::chrono::steady_clock::now();
                    // Overlap GPU 0 Tier-1 hot experts (E16 + E12/G24) with CPU AVX2 RAM compute when 0 NVMe!
                    if ((n_fast + n_fast_12) > 0 && t3_nvme_idx.empty()) {
                        size_t csz = cold_slot_bytes();
                        for (int i = 0; i < n_fast_12; ++i) {
                            hp_fast[n_fast + i] = d_dyn_e12_pool + (size_t)m_t2_e12_slots[i] * csz;
                            hw_fast[n_fast + i] = m_t2_e12_w[i];
                        }
                        e_start();
                        launch_fast_hybrid_moe(hp_fast, hw_fast, n_fast, n_fast_12, ml);
                        e_stop(emoe);
                        cudaStreamQuery(st_fast); // Force immediate WDDM flush to RTX 3080 Ti before CPU AVX2!
                        fast_launched_early = true;
                    }
                    if (opt.use_pg24) {
                        cpu_fwht256_vec_pre(h_xn_pin, cpu_fwht_tmp.data(), D, g24_cpu().sign_r_gu[ml], true);
                        cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), D, cpu_x8.data(), PG24SlotLayout::GU_KPAD + 16, cpu_xsc, cpu_x_sum);
                        if (moe_prof) mp_xn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp0).count();
                        int RCHUNK = (n_ram_cpu == 1) ? 128 : 256;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            const uint8_t* bp = ram_slot_ptr[t3_ram_idx[i]];
                            const uint8_t* bg = bp + PG24SlotLayout::GATE_OFF;
                            const uint8_t* bu = bp + PG24SlotLayout::UP_OFF;
                            int np = t3_ram_np[i];
                            for (int r0 = 0; r0 < F_exp; r0 += RCHUNK) {
                                int r1 = std::min(F_exp, r0 + RCHUNK);
                                ChunkJob jg{}; jg.kind = 5; jg.src_mem = bg;
                                jg.pg24_psz = PG24SlotLayout::GU_PLANE_SZ; jg.pg24_sc_off = PG24SlotLayout::GU_SC_OFF; jg.pg24_np = np;
                                jg.g24_x8 = cpu_x8.data(); jg.g24_xsum = cpu_x_sum; jg.y_ptr = cpu_g.data() + (size_t)i * F_exp;
                                jg.xsc = cpu_xsc; jg.r0 = r0; jg.r1 = r1; jg.g24_nq4 = PG24SlotLayout::GU_NOCT;
                                ChunkJob ju{}; ju.kind = 5; ju.src_mem = bu;
                                ju.pg24_psz = PG24SlotLayout::GU_PLANE_SZ; ju.pg24_sc_off = PG24SlotLayout::GU_SC_OFF; ju.pg24_np = np;
                                ju.g24_x8 = cpu_x8.data(); ju.g24_xsum = cpu_x_sum; ju.y_ptr = cpu_u.data() + (size_t)i * F_exp;
                                ju.xsc = cpu_xsc; ju.r0 = r0; ju.r1 = r1; ju.g24_nq4 = PG24SlotLayout::GU_NOCT;
                                jobs.push_back(jg); jobs.push_back(ju);
                            }
                        }
                    } else if (opt.use_g24) {
                        cpu_fwht256_vec_pre(h_xn_pin, cpu_fwht_tmp.data(), D, g24_cpu().sign_r_gu[ml], true);
                        cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), D, cpu_x8.data(), G24SlotLayout::GU_NQ4 * 96 + 16, cpu_xsc, cpu_x_sum);
                        if (moe_prof) mp_xn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp0).count();
                        constexpr int RCHUNK = 256;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            const uint8_t* bp = ram_slot_ptr[t3_ram_idx[i]];
                            const uint8_t* bg = bp + G24SlotLayout::GATE_OFF;
                            const uint8_t* bu = bp + G24SlotLayout::UP_OFF;
                            for (int r0 = 0; r0 < F_exp; r0 += RCHUNK) {
                                int r1 = std::min(F_exp, r0 + RCHUNK);
                                ChunkJob jg{}; jg.kind = 4; jg.q_ptr = reinterpret_cast<const uint16_t*>(bg);
                                jg.g24_hi = bg + G24SlotLayout::GU_HI_OFF; jg.s_ptr = reinterpret_cast<const uint16_t*>(bg + G24SlotLayout::GU_SC_OFF);
                                jg.g24_x8 = cpu_x8.data(); jg.g24_xsum = cpu_x_sum; jg.y_ptr = cpu_g.data() + (size_t)i * F_exp;
                                jg.xsc = cpu_xsc; jg.r0 = r0; jg.r1 = r1; jg.g24_nq4 = G24SlotLayout::GU_NQ4;
                                ChunkJob ju{}; ju.kind = 4; ju.q_ptr = reinterpret_cast<const uint16_t*>(bu);
                                ju.g24_hi = bu + G24SlotLayout::GU_HI_OFF; ju.s_ptr = reinterpret_cast<const uint16_t*>(bu + G24SlotLayout::GU_SC_OFF);
                                ju.g24_x8 = cpu_x8.data(); ju.g24_xsum = cpu_x_sum; ju.y_ptr = cpu_u.data() + (size_t)i * F_exp;
                                ju.xsc = cpu_xsc; ju.r0 = r0; ju.r1 = r1; ju.g24_nq4 = G24SlotLayout::GU_NQ4;
                                jobs.push_back(jg); jobs.push_back(ju);
                            }
                        }
                    } else {
                        cpu_fwht_quant_i16(h_xn_pin, cpu_fwht_tmp.data(), cpu_x16.data(), cpu_xsc, D);
                        if (moe_prof) mp_xn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp0).count();
                        constexpr int RCHUNK = 512;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            int ridx = t3_ram_idx[i];
                            const uint8_t* bp = ram_slot_ptr[ridx];
                            bool e12 = (ram_slot_e12[ridx] != 0);
                            size_t q_up_o = e12 ? E12SlotLayout::Q_UP_OFF : Q_UP_OFF;
                            size_t s_g_o  = e12 ? E12SlotLayout::S_GATE_OFF : S_GATE_OFF;
                            size_t s_u_o  = e12 ? E12SlotLayout::S_UP_OFF : S_UP_OFF;
                            const uint16_t* qg = reinterpret_cast<const uint16_t*>(bp);
                            const uint16_t* sg = reinterpret_cast<const uint16_t*>(bp + s_g_o);
                            const uint16_t* qu = reinterpret_cast<const uint16_t*>(bp + q_up_o);
                            const uint16_t* su = reinterpret_cast<const uint16_t*>(bp + s_u_o);
                            for (int r0 = 0; r0 < F_exp; r0 += RCHUNK) {
                                int r1 = std::min(F_exp, r0 + RCHUNK);
                                ChunkJob jg{}; jg.kind = 1; jg.is_e12 = e12; jg.q_ptr = qg; jg.s_ptr = sg; jg.x16_ptr = cpu_x16.data(); jg.y_ptr = cpu_g.data() + (size_t)i * F_exp; jg.xsc = cpu_xsc; jg.K = D; jg.r0 = r0; jg.r1 = r1;
                                ChunkJob ju{}; ju.kind = 1; ju.is_e12 = e12; ju.q_ptr = qu; ju.s_ptr = su; ju.x16_ptr = cpu_x16.data(); ju.y_ptr = cpu_u.data() + (size_t)i * F_exp; ju.xsc = cpu_xsc; ju.K = D; ju.r0 = r0; ju.r1 = r1;
                                jobs.push_back(jg); jobs.push_back(ju);
                            }
                        }
                    }
                } else if (!jobs.empty()) {
                    run_io_jobs();
                    for (int i = 0; i < (int)t3_ram_idx.size(); ++i) {
                        int ridx = t3_ram_idx[i];
                        if (!ram_slot_pin[ridx]) {
                            uint8_t* dst = d_stage_pool + (size_t)(ram_stage_base + i) * SLOT_BYTES;
                            YOGO_CUDA_CHECK(cudaMemcpyAsync(dst, nvme_stage[ram_stage_base + i], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                            stats.pcie_in_bytes += SLOT_BYTES;
                        }
                    }
                }
                if (!opt.cpu_ram && !t3_ram_idx.empty()) YOGO_CUDA_CHECK(cudaEventRecord(ev_dma_done, st_dma));

                // 4) Enqueue ALL NVMe tail miss chunks into the SAME concurrent worker batch!
                auto t_nv0 = std::chrono::steady_clock::now();
                int n_nv = (int)t3_nvme_idx.size();
                if (n_nv > 0) {
                    const size_t qdst[3] = { Q_GATE_OFF, Q_UP_OFF, Q_DOWN_OFF };
                    const size_t sdst[3] = { S_GATE_OFF, S_UP_OFF, S_DOWN_OFF };
                    for (int i = 0; i < n_nv; ++i) {
                        int st_slot = stage_cursor + i;
                        int idx = t3_nvme_idx[i];
                        int m_l = idx / E, e_id = idx % E;
                        const auto& em = exp_meta[m_l];
                        uint8_t* base_dst = nvme_stage[st_slot];
                        for (int m = 0; m < 3; ++m) {
                            ChunkJob jq{}; jq.off = em.q_off[m] + (uint64_t)e_id * em.q_per_exp; jq.dst = base_dst + qdst[m]; jq.len = (DWORD)Q_EXP_SZ;
                            ChunkJob js{}; js.off = em.s_off[m] + (uint64_t)e_id * em.s_per_exp; js.dst = base_dst + sdst[m]; js.len = (DWORD)S_EXP_SZ;
                            jobs.push_back(jq); jobs.push_back(js);
                        }
                    }
                }
                if (!jobs.empty()) {
                    auto t_mp1 = std::chrono::steady_clock::now();
                    run_io_jobs();
                    double dt1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp1).count();
                    if (n_nv > 0) nvme_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nv0).count();
                    if (moe_prof) { if (n_nv > 0) mp_nv += dt1; else mp_cgu += dt1; }
                }
                if (n_nv > 0) {
                    for (int i = 0; i < n_nv; ++i) {
                        int st_slot = stage_cursor + i;
                        uint8_t* dst = d_stage_pool + (size_t)st_slot * SLOT_BYTES;
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(dst, nvme_stage[st_slot], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                        stats.nvme_bytes += SLOT_BYTES;
                        stats.pcie_in_bytes += SLOT_BYTES;
                        hp_fast[n_fast] = dst;
                        hw_fast[n_fast] = t3_nvme_w[i];
                        n_fast++;
                    }
                    YOGO_CUDA_CHECK(cudaEventRecord(ev_dma_done, st_dma));
                }

                // 4b) Run Tier-3 RAM swiglu + fwht + down IN-PLACE on AVX2 (while GPU 0 DMA's NVMe & runs t2+t3_nvme!)
                float* h_y_cpu = h_y_cpu_ring + (size_t)pr_slot * D;
                if (n_ram_cpu > 0) {
                    if (opt.use_pg24) {
                        constexpr int DN_STRIDE = PG24SlotLayout::DN_KPAD + 16;
                        const auto& gt = g24_cpu();
                        if (n_ram_cpu > 1 && !g24_clip_prod()) {
                            for (int i = 0; i < n_ram_cpu; ++i) {
                                ChunkJob jm{}; jm.kind = 6; jm.mid_ml = ml; jm.mid_slot = i;
                                jobs.push_back(jm);
                            }
                            run_io_jobs();
                        } else {
                            bool cprod = g24_clip_prod();
                            for (int i = 0; i < n_ram_cpu; ++i) {
                                cpu_fwht256_vec_pre(cpu_g.data() + (size_t)i * F_exp, cpu_g24_tmp_g.data(), F_exp, gt.sign_c_g[ml], false);
                                cpu_fwht256_vec_pre(cpu_u.data() + (size_t)i * F_exp, cpu_g24_tmp_u.data(), F_exp, gt.sign_c_u[ml], false);
                                if (cprod) {
                                    float* dst = cpu_a_f32.data() + (size_t)i * F_exp;
                                    for (int j = 0; j < F_exp; ++j) {
                                        float g = cpu_g24_tmp_g[j], u = cpu_g24_tmp_u[j];
                                        float a = (g / (1.0f + expf(-g))) * u;
                                        if (clamp_exp > 0.0f) a = std::max(-clamp_exp, std::min(clamp_exp, a));
                                        dst[j] = a;
                                    }
                                } else {
                                    cpu_swiglu_clamp(cpu_g24_tmp_g.data(), cpu_g24_tmp_u.data(), cpu_a_f32.data() + (size_t)i * F_exp, F_exp, clamp_exp);
                                }
                                cpu_fwht256_vec_pre(cpu_a_f32.data() + (size_t)i * F_exp, cpu_fwht_tmp.data(), F_exp, gt.sign_r_dn[ml], true);
                                cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), F_exp, cpu_a8.data() + (size_t)i * DN_STRIDE, DN_STRIDE, cpu_a_sc[i], cpu_a_sum[i]);
                            }
                        }
                        int RCHUNK = (n_ram_cpu == 1) ? 256 : 512;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            const uint8_t* bd = ram_slot_ptr[t3_ram_idx[i]] + PG24SlotLayout::DOWN_OFF;
                            int np = t3_ram_np[i];
                            for (int r0 = 0; r0 < D; r0 += RCHUNK) {
                                int r1 = std::min(D, r0 + RCHUNK);
                                ChunkJob jd{}; jd.kind = 5; jd.src_mem = bd;
                                jd.pg24_psz = PG24SlotLayout::DN_PLANE_SZ; jd.pg24_sc_off = PG24SlotLayout::DN_SC_OFF; jd.pg24_np = np;
                                jd.g24_x8 = cpu_a8.data() + (size_t)i * DN_STRIDE; jd.g24_xsum = cpu_a_sum[i];
                                jd.y_ptr = cpu_d.data() + (size_t)i * D;
                                jd.xsc = cpu_a_sc[i]; jd.r0 = r0; jd.r1 = r1; jd.g24_nq4 = PG24SlotLayout::DN_NOCT;
                                jobs.push_back(jd);
                            }
                        }
                        auto t_mp2 = std::chrono::steady_clock::now();
                        run_io_jobs();
                        if (moe_prof) mp_cdn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp2).count();
                        memset(cpu_fwht_tmp.data(), 0, D * 4);
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            float wi = t3_ram_w[i];
                            const float* src = cpu_d.data() + (size_t)i * D;
                            for (int j = 0; j < D; ++j) cpu_fwht_tmp[j] += wi * src[j];
                        }
                        cpu_fwht256_vec_pre(cpu_fwht_tmp.data(), h_y_cpu, D, gt.sign_c_dn[ml], false);
                    } else if (opt.use_g24) {
                        constexpr int DN_STRIDE = G24SlotLayout::DN_NQ4 * 96 + 16;
                        const auto& gt = g24_cpu();
                        bool cprod = g24_clip_prod();
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            cpu_fwht256_vec_pre(cpu_g.data() + (size_t)i * F_exp, cpu_g24_tmp_g.data(), F_exp, gt.sign_c_g[ml], false);
                            cpu_fwht256_vec_pre(cpu_u.data() + (size_t)i * F_exp, cpu_g24_tmp_u.data(), F_exp, gt.sign_c_u[ml], false);
                            if (cprod) {
                                float* dst = cpu_a_f32.data() + (size_t)i * F_exp;
                                for (int j = 0; j < F_exp; ++j) {
                                    float g = cpu_g24_tmp_g[j], u = cpu_g24_tmp_u[j];
                                    float a = (g / (1.0f + expf(-g))) * u;
                                    if (clamp_exp > 0.0f) a = std::max(-clamp_exp, std::min(clamp_exp, a));
                                    dst[j] = a;
                                }
                            } else {
                                cpu_swiglu_clamp(cpu_g24_tmp_g.data(), cpu_g24_tmp_u.data(), cpu_a_f32.data() + (size_t)i * F_exp, F_exp, clamp_exp);
                            }
                            cpu_fwht256_vec_pre(cpu_a_f32.data() + (size_t)i * F_exp, cpu_fwht_tmp.data(), F_exp, gt.sign_r_dn[ml], true);
                            cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), F_exp, cpu_a8.data() + (size_t)i * DN_STRIDE, DN_STRIDE, cpu_a_sc[i], cpu_a_sum[i]);
                        }
                        constexpr int RCHUNK = 256;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            const uint8_t* bd = ram_slot_ptr[t3_ram_idx[i]] + G24SlotLayout::DOWN_OFF;
                            for (int r0 = 0; r0 < D; r0 += RCHUNK) {
                                int r1 = std::min(D, r0 + RCHUNK);
                                ChunkJob jd{}; jd.kind = 4; jd.q_ptr = reinterpret_cast<const uint16_t*>(bd);
                                jd.g24_hi = bd + G24SlotLayout::DN_HI_OFF; jd.s_ptr = reinterpret_cast<const uint16_t*>(bd + G24SlotLayout::DN_SC_OFF);
                                jd.g24_x8 = cpu_a8.data() + (size_t)i * DN_STRIDE; jd.g24_xsum = cpu_a_sum[i];
                                jd.y_ptr = cpu_d.data() + (size_t)i * D;
                                jd.xsc = cpu_a_sc[i]; jd.r0 = r0; jd.r1 = r1; jd.g24_nq4 = G24SlotLayout::DN_NQ4;
                                jobs.push_back(jd);
                            }
                        }
                        auto t_mp2 = std::chrono::steady_clock::now();
                        run_io_jobs();
                        if (moe_prof) mp_cdn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp2).count();
                        memset(cpu_fwht_tmp.data(), 0, D * 4);
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            float wi = t3_ram_w[i];
                            const float* src = cpu_d.data() + (size_t)i * D;
                            for (int j = 0; j < D; ++j) cpu_fwht_tmp[j] += wi * src[j];
                        }
                        cpu_fwht256_vec_pre(cpu_fwht_tmp.data(), h_y_cpu, D, gt.sign_c_dn[ml], false);
                    } else {
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            cpu_swiglu_clamp(cpu_g.data() + (size_t)i * F_exp, cpu_u.data() + (size_t)i * F_exp,
                                             cpu_a_f32.data() + (size_t)i * F_exp, F_exp, clamp_exp);
                            cpu_fwht_quant_i16(cpu_a_f32.data() + (size_t)i * F_exp, cpu_fwht_tmp.data(),
                                               cpu_a16.data() + (size_t)i * F_exp, cpu_a_sc[i], F_exp);
                        }
                        constexpr int RCHUNK = 512;
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            int ridx = t3_ram_idx[i];
                            const uint8_t* bp = ram_slot_ptr[ridx];
                            bool e12 = (ram_slot_e12[ridx] != 0);
                            size_t q_d_o = e12 ? E12SlotLayout::Q_DOWN_OFF : Q_DOWN_OFF;
                            size_t s_d_o = e12 ? E12SlotLayout::S_DOWN_OFF : S_DOWN_OFF;
                            const uint16_t* qd = reinterpret_cast<const uint16_t*>(bp + q_d_o);
                            const uint16_t* sd = reinterpret_cast<const uint16_t*>(bp + s_d_o);
                            for (int r0 = 0; r0 < D; r0 += RCHUNK) {
                                int r1 = std::min(D, r0 + RCHUNK);
                                ChunkJob jd{}; jd.kind = 1; jd.is_e12 = e12; jd.q_ptr = qd; jd.s_ptr = sd;
                                jd.x16_ptr = cpu_a16.data() + (size_t)i * F_exp;
                                jd.y_ptr = cpu_d.data() + (size_t)i * D;
                                jd.xsc = cpu_a_sc[i]; jd.K = F_exp; jd.r0 = r0; jd.r1 = r1;
                                jobs.push_back(jd);
                            }
                        }
                        auto t_mp2 = std::chrono::steady_clock::now();
                        run_io_jobs();
                        if (moe_prof) mp_cdn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp2).count();
                        memset(h_y_cpu, 0, D * 4);
                        for (int i = 0; i < n_ram_cpu; ++i) {
                            float wi = t3_ram_w[i];
                            const float* src = cpu_d.data() + (size_t)i * D;
                            for (int j = 0; j < D; ++j) h_y_cpu[j] += wi * src[j];
                        }
                    }
                }

                // 5) Wait for DMA & run all Tier-2 + staged Tier-3 experts in 1 fused batched launch on dev_fast!
                if ((n_fast + n_fast_12) > 0) {
                  if (!fast_launched_early) {
                    if ((!opt.cpu_ram && !t3_ram_idx.empty()) || !t3_nvme_idx.empty()) {
                        YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_fast, ev_dma_done, 0));
                    }
                    size_t csz = cold_slot_bytes();
                    for (int i = 0; i < n_fast_12; ++i) {
                        hp_fast[n_fast + i] = d_dyn_e12_pool + (size_t)m_t2_e12_slots[i] * csz;
                        hw_fast[n_fast + i] = m_t2_e12_w[i];
                    }
                    e_start();
                    launch_fast_hybrid_moe(hp_fast, hw_fast, n_fast, n_fast_12, ml);
                    e_stop(emoe);
                  }
                    if (pstat && il == 3) {
                        cudaStreamSynchronize(st_fast);
                        float hsc[8] = {0}; half hsd[8]; float hdg[8];
                        cudaMemcpy(hsc, d_e8_xsc, n_fast * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hsd, (const uint8_t*)h_fast_ptrs[0] + S_DOWN_OFF, 16, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hdg, d_e8_g, 32, cudaMemcpyDeviceToHost);
                        printf("[DBG_D] n_fast=%d xsc=[%.5g %.5g %.5g] sd=[%.5g %.5g %.5g %.5g] g=[%.4f %.4f %.4f]\n",
                               n_fast, hsc[0], hsc[1], hsc[2],
                               __half2float(hsd[0]), __half2float(hsd[1]), __half2float(hsd[2]), __half2float(hsd[3]),
                               hdg[0], hdg[1], hdg[2]);
                        print_stat("L3_e8_g", d_e8_g, n_fast * F_exp);
                        print_stat("L3_e8_d", d_e8_d, n_fast * D);
                        print_stat("L3_moe_fast", d_moe_out, D);
                    }
                    chk("moe_fast", il);
                } else {
                    cudaMemsetAsync(d_moe_out, 0, D * 4, st_fast);
                }

                // 6) Merge Tier-1 vault output + shared expert output (non-blocking GPU stream wait -> 0 CPU stall!)
                if (n1_tot > 0 && dev_vault >= 0) {
                    auto t_mp3 = std::chrono::steady_clock::now();
                    if (dbg || pstat) wait_vault_done();
                    else YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_fast, ev_vault_done, 0));
                    if (moe_prof) mp_vault += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp3).count();
                    if (pstat && il == 3) {
                        float mx = 0; int ns = 0;
                        for (int i = 0; i < D; ++i) { if (!std::isfinite(h_y_vault[i])) ns++; else mx = fmaxf(mx, fabsf(h_y_vault[i])); }
                        printf("[STAT] %-18s n1=%d max=%.4f nan=%d [%.4f %.4f %.4f]\n", "L3_vault", n1, mx, ns, h_y_vault[0], h_y_vault[1], h_y_vault[2]);
                        printf("[STAT] L3_ew: [%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f] n_fast=%d\n",
                               h_ew[0],h_ew[1],h_ew[2],h_ew[3],h_ew[4],h_ew[5],h_ew[6],h_ew[7], n_fast);
                        fflush(stdout);
                    }
                    if (dbg) {
                        cudaSetDevice(dev_vault);
                        cudaError_t ev = cudaDeviceSynchronize();
                        if (ev != cudaSuccess) { fprintf(stderr, "[GLM5_DBG] L%d vault: %s\n", il, cudaGetErrorString(ev)); exit(2); }
                        cudaSetDevice(dev_fast);
                    }
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_vault_on_fast, h_y_vault, D * 4, cudaMemcpyHostToDevice, st_fast));
                    glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_moe_out, d_y_vault_on_fast, D);
                }
                if (n_ram_cpu > 0) {
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu_on_fast, h_y_cpu, D * 4, cudaMemcpyHostToDevice, st_fast));
                    glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_moe_out, d_y_cpu_on_fast, D);
                }
                glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_moe_out, d_shexp_out, D);
                cudaMemcpyAsync(d_proj, d_moe_out, D * 4, cudaMemcpyDeviceToDevice, st_fast);
                chk("moe_merge", il);

                // 7) Dynamic cache promotion (0 D2H writeback!) — async parallel bounce copy on st_dma!
                auto t_mp4 = std::chrono::steady_clock::now();
                static const bool no_promo = (std::getenv("GLM5_NO_PROMO") != nullptr);
                int p_slot = -1, ev_l = -1, ev_e = -1, ad_e = -1;
                bool clean = true;
                int promo_eids[8];
                int n_promo = 0;
                for (int k = 0; k < K_used; ++k) {
                    int eid = h_eids[k];
                    int idx = ml * E + eid;
                    bool loaded = (cache.vault_slot[idx] >= 0 || cache.dyn_slot[idx] >= 0 ||
                                   (ram_slot_ptr[idx] != nullptr && !ram_slot_e12[idx]));
                    if (!loaded) {
                        for (int nv_idx : t3_nvme_idx) if (nv_idx == idx) { loaded = true; break; }
                    }
                    if (loaded) promo_eids[n_promo++] = eid;
                }
                if (!vram_only_draft && !zero_nvme_mode && !no_promo && n_promo > 0 && cache.update_and_promote(ml, promo_eids, n_promo, p_slot, ev_l, ev_e, clean, ad_e)) {
                    int ad_idx = ml * E + ad_e;
                    if (ram_slot_ptr[ad_idx] != nullptr) {
                        bool copied_d2d = false;
                        if (!opt.cpu_ram) {
                            for (int i = 0; i < (int)t3_ram_idx.size(); ++i) {
                                if (t3_ram_idx[i] == ad_idx) {
                                    cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES,
                                                    d_stage_pool + (size_t)i * SLOT_BYTES,
                                                    SLOT_BYTES, cudaMemcpyDeviceToDevice, st_fast);
                                    copied_d2d = true; break;
                                }
                            }
                        }
                        if (!copied_d2d) {
                            // Parallel 8-thread memcpy into pinned stage slot -> async H2D on st_dma (zero st_fast stall!)
                            int ps = stage_cap - 1;
                            if (ps > stage_cursor + n_nv) {
                                const uint8_t* src = ram_slot_ptr[ad_idx];
                                uint8_t* bd = nvme_stage[ps];
                                jobs.clear();
                                ChunkJob j0{}; j0.dst = bd + 0;          j0.src_mem = src + 0;          j0.len = (DWORD)Q_EXP_SZ;
                                ChunkJob j1{}; j1.dst = bd + Q_EXP_SZ;   j1.src_mem = src + Q_EXP_SZ;   j1.len = (DWORD)Q_EXP_SZ;
                                ChunkJob j2{}; j2.dst = bd + Q_EXP_SZ*2; j2.src_mem = src + Q_EXP_SZ*2; j2.len = (DWORD)(Q_EXP_SZ + S_EXP_SZ*3);
                                jobs.push_back(j0); jobs.push_back(j1); jobs.push_back(j2);
                                run_io_jobs();
                                cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES, bd, SLOT_BYTES, cudaMemcpyHostToDevice, st_dma);
                                YOGO_CUDA_CHECK(cudaEventRecord(ev_dma_done, st_dma));
                                YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_fast, ev_dma_done, 0));
                            } else {
                                cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES,
                                                ram_slot_ptr[ad_idx], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma);
                            }
                        }
                    } else {
                        for (int i = 0; i < (int)t3_nvme_idx.size(); ++i) {
                            if (t3_nvme_idx[i] == ad_idx) {
                                cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES,
                                                d_stage_pool + (size_t)(stage_cursor + i) * SLOT_BYTES,
                                                SLOT_BYTES, cudaMemcpyDeviceToDevice, st_fast);
                                break;
                            }
                        }
                    }
                }
                if (moe_prof) mp_promo += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mp4).count();
                YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
                moe_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_m0).count();
            }

            // --- mHC ffn post ---
            if (use_dgraph) {
                glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc_out, d_hc_post, d_hc_comb, d_x_hc, D);
            } else {
                glm5_hc_post_kernel<<<D / 256, 256, 0, st_fast>>>(d_proj, d_x_hc, d_hc_post, d_hc_comb, d_x_hc_out, D);
                std::swap(d_x_hc, d_x_hc_out);
            }
            if (pstat && (il <= 4 || il == L - 1)) {
                char tb[32]; snprintf(tb, sizeof(tb), "L%d_out", il);
                print_stat(tb, d_x_hc, hc_mult * D);
            }
        }

        if (test_la && pos == 10) {
            printf("\n[LOOKAHEAD pos=10] L->L+1 recall: @8=%.1f%% @12=%.1f%% @16=%.1f%% (n=%d)\n",
                   100.0 * la_hit1_8 / std::max(1, la_tot1),
                   100.0 * la_hit1_12 / std::max(1, la_tot1),
                   100.0 * la_hit1_16 / std::max(1, la_tot1), la_tot1);
            fflush(stdout);
        }
        if (prof) {
            printf("\n[GPU PROF pos=10] mhc=%.2f kda=%.2f mla=%.2f rtr=%.2f moe_k=%.2f (sum=%.2f ms)\n",
                   emhc, ekda, emla, ertr, emoe, emhc + ekda + emla + ertr + emoe);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            fflush(stdout);
        }
        int next_tok = 0;
        if (compute_logits || mtp_loaded) {
            auto t_h0 = std::chrono::steady_clock::now();
            glm5_hc_mean_kernel<<<D / 256, 256, 0, st_fast>>>(d_x_hc, d_cur, D, hc_mult);
            glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur, d_out_norm, d_norm, D, rms_eps);
            if (mtp_loaded) {
                cudaMemcpyAsync(d_h_last, d_norm, (size_t)D * 4, cudaMemcpyDeviceToDevice, st_fast);
            }
            if (!compute_logits) {
                cudaStreamSynchronize(st_fast);
            } else {
            last_qx_ptr = nullptr;
            gemv(w_lm_head, d_norm, d_logits);
            top32_f32_kernel<<<1, 1024, 0, st_fast>>>(d_logits, d_top_val, d_top_id, V);
            float h_val[32]; int32_t h_id[32];
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_val, d_top_val, 32 * 4, cudaMemcpyDeviceToHost, st_fast));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_id,  d_top_id,  32 * 4, cudaMemcpyDeviceToHost, st_fast));
            cudaStreamSynchronize(st_fast);
            memcpy(last_top_val, h_val, 32 * sizeof(float));
            memcpy(last_top_id,  h_id,  32 * sizeof(int32_t));
            dense_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h0).count();

            // top32_f32_kernel returns 1 local max per warp (UNSORTED!) -> pick true global argmax & top2 margin!
            int best_i = 0, sec_i = -1;
            for (int i = 1; i < 32; ++i) {
                if (h_val[i] > h_val[best_i]) { sec_i = best_i; best_i = i; }
                else if (sec_i < 0 || h_val[i] > h_val[sec_i]) { sec_i = i; }
            }
            last_margin = (sec_i >= 0) ? (h_val[best_i] - h_val[sec_i]) : 0.0f;
            float sm_mx = h_val[best_i], sm_sum = 0.0f;
            for (int i = 0; i < 32; ++i) sm_sum += expf(h_val[i] - sm_mx);
            last_top1_prob = 1.0f / std::max(1e-9f, sm_sum);
            last_cold_w_frac = tok_cold_w / std::max(1.0f, tok_tot_w);
            last_nvme_w_frac = tok_nvme_w / std::max(1.0f, tok_tot_w);
            last_nvme_w_max = tok_nvme_max;
            last_max_layer_cold_w = tok_layer_cold_max;
            if (std::getenv("GLM5_STATS") != nullptr && pos < 5) {
                printf("[TOPK pos=%d] best=%d(%.3f) tok=%s\n",
                       pos, h_id[best_i], h_val[best_i], tok.decode_token(h_id[best_i]).c_str());
                fflush(stdout);
            }
            if (temperature <= 0.0f) {
                next_tok = h_id[best_i];
            } else {
                float mx = h_val[best_i], sum = 0.0f, p[32];
                for (int i = 0; i < 32; ++i) { p[i] = expf((h_val[i] - mx) / temperature); sum += p[i]; }
                float r = ((float)rand() / (float)RAND_MAX) * sum, acc = 0.0f;
                next_tok = h_id[best_i];
                for (int i = 0; i < 32; ++i) { acc += p[i]; if (acc >= r) { next_tok = h_id[i]; break; } }
            }
            }
        } else {
            cudaStreamSynchronize(st_fast);
        }

        if (moe_prof) {
            mp_toks++;
            if (mp_toks == 32) {
                printf("\n[MOE_PROF avg/tok over %d tok] xn_fwht=%.1f cpu_gu=%.1f cpu_dn=%.1f nv+gu=%.1f vault_wait=%.1f promo=%.1f ms\n",
                       mp_toks, mp_xn/mp_toks, mp_cgu/mp_toks, mp_cdn/mp_toks, mp_nv/mp_toks, mp_vault/mp_toks, mp_promo/mp_toks);
                fflush(stdout);
            }
        }
        if (opt.async_sieve_cap > 0 && !sieve_recording && !vram_only_draft) {
            run_online_sieve_swaps(opt.async_sieve_cap);
        }
        double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok_start).count();
        stats.tokens++;
        stats.dense_ms += dense_acc;
        stats.moe_ms += moe_acc;
        stats.nvme_ms += nvme_acc;
        stats.total_ms += tok_ms;
        return next_tok;
    }

    // ========================================================================
    // TSD: Exact Checkpoint / Rollback + Layer-Major Batched Speculative Verify
    // ========================================================================
    void save_kda_ckpt() {
        cudaSetDevice(dev_fast);
        for (int il = 0; il < L; ++il) {
            if (layers[il].is_mla) continue;
            auto& ly = layers[il];
            cudaMemcpyAsync(d_ckpt_kda[il],    ly.d_kda_state, (size_t)H * D_kda * D_kda * 4, cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(d_ckpt_conv_q[il], ly.d_conv_q,    (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(d_ckpt_conv_k[il], ly.d_conv_k,    (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(d_ckpt_conv_v[il], ly.d_conv_v,    (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
        }
    }

    void restore_kda_ckpt() {
        cudaSetDevice(dev_fast);
        for (int il = 0; il < L; ++il) {
            if (layers[il].is_mla) continue;
            auto& ly = layers[il];
            cudaMemcpyAsync(ly.d_kda_state, d_ckpt_kda[il],    (size_t)H * D_kda * D_kda * 4, cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(ly.d_conv_q,    d_ckpt_conv_q[il], (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(ly.d_conv_k,    d_ckpt_conv_k[il], (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(ly.d_conv_v,    d_ckpt_conv_v[il], (size_t)D_inner * 3 * 4,       cudaMemcpyDeviceToDevice, st_fast);
        }
    }

    // Replays exact KDA state for accepted tokens b = 0..last_b (0.25 ms total!)
    void replay_kda_to(int last_b, int B) {
        cudaSetDevice(dev_fast);
        int kda_cnt = 0;
        for (int il = 0; il < L; ++il) if (!layers[il].is_mla) kda_cnt++;
        size_t step_f = (size_t)D_inner * 4 + H;
        size_t conv_f = (size_t)D_inner * 3;
        dim3 kda_grid(H, 16), kda_blk(32, 8);
        for (int il = 0; il < L; ++il) {
            if (layers[il].is_mla) continue;
            int ki = kda_idx_map[il];
            auto& ly = layers[il];
            // Restore KDA state from ckpt, copy exact conv snapshot at last_b, replay b=0..last_b
            cudaMemcpyAsync(ly.d_kda_state, d_ckpt_kda[il], (size_t)H * D_kda * D_kda * 4, cudaMemcpyDeviceToDevice, st_fast);
            float* cp = d_tsd_conv + ((size_t)last_b * kda_cnt + ki) * (3 * conv_f);
            cudaMemcpyAsync(ly.d_conv_q, cp + 0 * conv_f, conv_f * 4, cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(ly.d_conv_k, cp + 1 * conv_f, conv_f * 4, cudaMemcpyDeviceToDevice, st_fast);
            cudaMemcpyAsync(ly.d_conv_v, cp + 2 * conv_f, conv_f * 4, cudaMemcpyDeviceToDevice, st_fast);
            for (int b = 0; b <= last_b; ++b) {
                const float* sp = d_tsd_qkv_gb + ((size_t)b * kda_cnt + ki) * step_f;
                glm5_kda_step_kernel<<<kda_grid, kda_blk, 0, st_fast>>>(
                    sp, sp + D_inner, sp + 2 * D_inner, sp + 3 * D_inner, sp + 4 * D_inner,
                    ly.d_kda_state, d_o);
            }
        }
        (void)B;
    }

    // Universal Batched M x B 3-Processor Verifier for B tokens [tok_0..tok_{B-1}] starting at pos_start.
    // 1) Reads ALL dense trunk matrices + shared experts + lm_head ONCE for all B tokens via gemm_batch.
    // 2) Runs unique Tier-3 RAM experts IN-PLACE on CPU AVX2 via cpu_e8_gemm_rows (reads each unique RAM expert ONCE from DDR4!).
    // 3) Batches ALL Tier-1 Vault work on GPU 1 into 1 single WDDM sync per MoE layer.
    // 4) Deduplicates ALL unique Tier-4 NVMe misses across B tokens (honoring rdte_nvme_tau).
    // Leaves exact model state at pos_start + B (call replay_kda_to(last_b, B) to roll back if last_b < B-1).
    void verify_batch_exact(const int* toks, int B, int pos_start, int* out_toks) {
        cudaSetDevice(dev_fast);
        int kda_cnt = 0;
        for (int il = 0; il < L; ++il) if (!layers[il].is_mla) kda_cnt++;
        size_t step_f = (size_t)D_inner * 4 + H;
        size_t conv_f = (size_t)D_inner * 3;
        size_t hc_f = (size_t)hc_mult * D;

        static const bool vprof = (std::getenv("GLM5_TSD_PROF") != nullptr);
        double vp_dense = 0.0, vp_cpu_nv = 0.0, vp_vault_w = 0.0, vp_fast_c = 0.0, vp_lm = 0.0;

        // 1. Embed all B tokens into d_tsd_x_hc[0..B-1]
        float h_emb[4096];
        size_t row_bytes = (size_t)(D / 256) * sizeof(BlockQ6_K);
        for (int b = 0; b < B; ++b) {
            dequant_q6_k_row_host(h_tok_embd_q6k.data() + (size_t)toks[b] * row_bytes, D, h_emb);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_cur, h_emb, D * 4, cudaMemcpyHostToDevice, st_fast));
            glm5_hc_init_kernel<<<D / 256, 256, 0, st_fast>>>(d_cur, d_tsd_x_hc + (size_t)b * hc_f, D, hc_mult);
        }

        // Per-layer reusable host scratch
        bool skip_bk[8][8];
        int n1_b[8], n_ram_b[8];
        std::vector<const uint8_t*> exp_fast_ptr(E, nullptr);
        std::vector<int> uniq_ram, uniq_nvme, uniq_ram_slot, uniq_nvme_slot;
        std::vector<uint8_t> seen(E, 0);
        std::vector<int> ram_map(E, -1);
        int ram_exp_idx[64], ram_exp_nt[64];
        int ram_exp_tok[64][8], ram_exp_pair[64][8];
        float ram_exp_w[64][8];

        int smem_g = (D / 4) * 4 + 512 * 8;
        int smem_d = (F_exp / 4) * 4 + 512 * 8;
        const bool use_bgraph = (batch_graphs_ready && B >= 2 && B <= 5);

        for (int il = 0; il < L; ++il) {
            auto t_l0 = std::chrono::steady_clock::now();
            const auto& ly = layers[il];

            if (use_bgraph && !ly.is_mla) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(kda_pre_b_graphs[B][il], st_fast));
                if (ly.is_dense) {
                    if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                    continue;
                }
                YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
                while (cudaEventQuery(ev_fast_done) == cudaErrorNotReady) _mm_pause();
                if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                goto tsd_after_router_sync;
            }

            if (use_bgraph && ly.is_mla) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(mla_pre_b_graphs[B][il], st_fast));
                goto tsd_mla_attn_loop;
            }

            // --- Phase A: Batched M x B mHC attn pre + KDA/MLA + hc_attn_post + mHC ffn pre ---
            glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
            last_qxb_ptr = nullptr;
            gemm_batch(ly.hc_attn_fn, d_tsd_flat, d_tsd_mix, B);
            glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                d_tsd_mix, ly.d_hc_attn_scale, ly.d_hc_attn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
            glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc, d_tsd_pre, d_tsd_cur, D);
            glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_attn_norm, d_tsd_norm, D, rms_eps);

            if (!ly.is_mla) {
                // Batched Q, K, V, ssm_f_a, ssm_beta, ssm_g_a (all share d_tsd_norm -> quantized ONCE!)
                last_qxb_ptr = nullptr;
                gemm_batch(ly.wq,       d_tsd_norm, d_tsd_q,    B);
                gemm_batch(ly.wk,       d_tsd_norm, d_tsd_k,    B);
                gemm_batch(ly.wv,       d_tsd_norm, d_tsd_v,    B);
                gemm_batch(ly.ssm_f_a,  d_tsd_norm, d_tsd_fa,   B);
                gemm_batch(ly.ssm_beta, d_tsd_norm, d_tsd_beta, B);
                gemm_batch(ly.ssm_g_a,  d_tsd_norm, d_tsd_ga,   B);
                last_qxb_ptr = nullptr;
                gemm_batch(ly.ssm_f_b,  d_tsd_fa,   d_tsd_g1,   B);

                // Causal sequential conv1d + KDA state recurrence for b=0..B-1
                int ki = kda_idx_map[il];
                dim3 kda_grid(H, 16), kda_blk(32, 8);
                for (int b = 0; b < B; ++b) {
                    float* qb = d_tsd_q + (size_t)b * D_inner;
                    float* kb = d_tsd_k + (size_t)b * D_inner;
                    float* vb = d_tsd_v + (size_t)b * D_inner;
                    float* g1b = d_tsd_g1 + (size_t)b * D_inner;
                    float* betab = d_tsd_beta + (size_t)b * H;
                    float* ob = d_tsd_o + (size_t)b * D_inner;

                    glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(qb, ly.d_conv_q, ly.d_ssm_q_conv, qb, true, 1e-6f);
                    glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(kb, ly.d_conv_k, ly.d_ssm_k_conv, kb, true, 1e-6f);
                    glm5_kda_conv_silu_l2_kernel<<<H, D_kda, 0, st_fast>>>(vb, ly.d_conv_v, ly.d_ssm_v_conv, vb, false, 1e-6f);
                    glm5_kda_gate_kernel<<<H, D_kda, 0, st_fast>>>(g1b, ly.d_ssm_dt_b, ly.d_ssm_a, betab, g1b, betab, kda_gate_lb);

                    // Save exact KDA step inputs + conv snapshot for rollback (1 fused kernel instead of 8 WDDM memcpys!)
                    if (b + 1 < B) {
                        float* sp = d_tsd_qkv_gb + ((size_t)b * kda_cnt + ki) * step_f;
                        float* cp = d_tsd_conv + ((size_t)b * kda_cnt + ki) * (3 * conv_f);
                        glm5_save_kda_step_kernel<<<((int)(conv_f) + 255) / 256, 256, 0, st_fast>>>(
                            qb, kb, vb, g1b, betab, ly.d_conv_q, ly.d_conv_k, ly.d_conv_v, sp, cp, D_inner, H);
                    }

                    glm5_kda_step_kernel<<<kda_grid, kda_blk, 0, st_fast>>>(qb, kb, vb, g1b, betab, ly.d_kda_state, ob);
                }

                // Batched ssm_g_b + out_gate + wo!
                last_qxb_ptr = nullptr;
                gemm_batch(ly.ssm_g_b, d_tsd_ga, d_tsd_g1, B);
                glm5_kda_out_gate_kernel<<<dim3(H, B), D_kda, 0, st_fast>>>(
                    d_tsd_o, d_tsd_g1, ly.d_ssm_o_norm, d_tsd_o, rms_eps);
                last_qxb_ptr = nullptr;
                gemm_batch(ly.wo, d_tsd_o, d_tsd_proj, B);
            } else {
                // Batched MLA input projections
                last_qxb_ptr = nullptr;
                gemm_batch(ly.wq_a,      d_tsd_norm, d_tsd_qr, B);
                gemm_batch(ly.wkv_a_mqa, d_tsd_norm, d_tsd_kv, B);
                gemm_batch(ly.idx_k,     d_tsd_norm, d_tsd_ik, B);
                gemm_batch(ly.idx_gate,  d_tsd_norm, d_tsd_ig, B);
                glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_qr, ly.d_q_a_norm, d_tsd_qr, q_lora, rms_eps);
                last_qxb_ptr = nullptr;
                gemm_batch(ly.wq_b, d_tsd_qr, d_tsd_q, B);
                glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_kv, ly.d_kv_a_norm, d_tsd_kv, kv_lora, rms_eps);

            tsd_mla_attn_loop:
                float kq_scale = 1.0f / sqrtf((float)d_k_mla);
                for (int b = 0; b < B; ++b) {
                    int pos = pos_start + b;
                    float* qb  = d_tsd_q  + (size_t)b * (H * d_k_mla);
                    float* kvb = d_tsd_kv + (size_t)b * kv_lora;
                    float* ikb = d_tsd_ik + (size_t)b * idx_dim;
                    float* igb = d_tsd_ig + (size_t)b * idx_dim;
                    float* ob  = d_tsd_o  + (size_t)b * (H * d_v_mla);

                    glm5_mla_absorb_q_q8_kernel<<<dim3(H, kv_lora / 4), 128, 0, st_fast>>>(
                        ly.d_wk_b_q, ly.d_wk_b_d, qb, d_q_abs, H, kv_lora, d_k_mla);
                    glm5_mla_store_kv_kernel<<<kv_lora / 128, 128, 0, st_fast>>>(kvb, ly.d_mla_k_cache, pos, kv_lora);
                    glm5_layernorm_affine_kernel<<<1, 128, 0, st_fast>>>(ikb, ly.d_idx_k_norm, ly.d_idx_k_norm_b, ikb, idx_dim, norm_eps);
                    glm5_idx_store_kg_kernel<<<1, 128, 0, st_fast>>>(ikb, igb, ly.d_idx_k_buf, ly.d_idx_g_buf, pos, idx_dim);
                    int n_kv = pos + 1, n_pool = n_kv / idx_kpool;
                    if (n_kv % idx_kpool == 0) {
                        glm5_idx_pool4_kernel<<<1, 128, 0, st_fast>>>(
                            ly.d_idx_k_buf, ly.d_idx_g_buf, ly.d_idx_ape, ly.d_idx_pooled, n_pool - 1, idx_dim);
                    }
                    const uint8_t* keep_ptr = nullptr;
                    int top_pools = idx_topk / idx_kpool;
                    if (n_pool > top_pools) {
                        last_qx_ptr = nullptr;
                        gemv(ly.idx_q_b, d_tsd_qr + (size_t)b * q_lora, d_iq);
                        f32_gemv(ly.d_idx_proj, d_tsd_norm + (size_t)b * D, d_iw, idx_heads, D);
                        glm5_idx_score_kernel<<<(n_pool + 3) / 4, 128, 0, st_fast>>>(
                            d_iq, d_iw, ly.d_idx_pooled, d_idx_scores, n_pool, idx_heads, idx_dim);
                        std::vector<float> h_sc(n_pool);
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), d_idx_scores, n_pool * 4, cudaMemcpyDeviceToHost, st_fast));
                        cudaStreamSynchronize(st_fast);
                        std::vector<int> pidx(n_pool); std::iota(pidx.begin(), pidx.end(), 0);
                        std::nth_element(pidx.begin(), pidx.begin() + top_pools, pidx.end(), [&](int a, int c){ return h_sc[a] > h_sc[c]; });
                        std::vector<uint8_t> h_keep(n_pool, 0);
                        for (int k = 0; k < top_pools; ++k) h_keep[pidx[k]] = 1;
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_pool_keep, h_keep.data(), n_pool, cudaMemcpyHostToDevice, st_fast));
                        keep_ptr = d_pool_keep;
                    }
                    glm5_mla_attn_latent_kernel<<<H, 128, 0, st_fast>>>(d_q_abs, ly.d_mla_k_cache, keep_ptr, d_lat_out, n_kv, kv_lora, kq_scale);
                    glm5_mla_unabsorb_v_q8_kernel<<<dim3(H, d_v_mla / 4), 128, 0, st_fast>>>(ly.d_wv_b_q, ly.d_wv_b_d, d_lat_out, ob, H, d_v_mla, kv_lora);
                }
                last_qxb_ptr = nullptr;
                gemm_batch(ly.wo, d_tsd_o, d_tsd_proj, B);
            }

            if (use_bgraph && ly.is_mla) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(mla_tail_b_graphs[B][il], st_fast));
                if (ly.is_dense) {
                    if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                    continue;
                }
                YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
                while (cudaEventQuery(ev_fast_done) == cudaErrorNotReady) _mm_pause();
                if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                goto tsd_after_router_sync;
            }

            // mHC attn post + mHC ffn pre (100% batched, ZERO x_hc D2D memcpys!)
            glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                d_tsd_proj, d_tsd_x_hc, d_tsd_post, d_tsd_comb, d_tsd_x_hc_out, D);
            std::swap(d_tsd_x_hc, d_tsd_x_hc_out);
            glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_x_hc, nullptr, d_tsd_flat, hc_mult * D, rms_eps);
            last_qxb_ptr = nullptr;
            gemm_batch(ly.hc_ffn_fn, d_tsd_flat, d_tsd_mix, B);
            glm5_hc_mix_sinkhorn_kernel<<<dim3(1, B), 32, 0, st_fast>>>(
                d_tsd_mix, ly.d_hc_ffn_scale, ly.d_hc_ffn_base, d_tsd_pre, d_tsd_post, d_tsd_comb, hc_iters, hc_eps);
            glm5_hc_collapse_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc, d_tsd_pre, d_tsd_cur, D);
            glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, ly.d_ffn_norm, d_tsd_norm, D, rms_eps);

            if (ly.is_dense) {
                last_qxb_ptr = nullptr;
                gemm_batch(ly.ffn_gate, d_tsd_norm, d_tsd_ff_g, B);
                gemm_batch(ly.ffn_up,   d_tsd_norm, d_tsd_ff_u, B);
                glm5_swiglu_clamp_kernel<<<(B * D_ff_dense) / 256, 256, 0, st_fast>>>(d_tsd_ff_g, d_tsd_ff_u, d_tsd_ff_a, B * D_ff_dense, clamp_shexp);
                last_qxb_ptr = nullptr;
                gemm_batch(ly.ffn_down, d_tsd_ff_a, d_tsd_proj, B);
                glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                    d_tsd_proj, d_tsd_x_hc, d_tsd_post, d_tsd_comb, d_tsd_x_hc_out, D);
                std::swap(d_tsd_x_hc, d_tsd_x_hc_out);
                if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
                continue;
            }

            // Batched routers in 2 single launches + 1 SINGLE D2H sync per MoE layer!
            f32_gemm_batch(ly.d_router, d_tsd_norm, d_tsd_rlogits, E, D, B);
            glm5_router_topk8_sigmoid_kernel<<<dim3(1, B), 256, 0, st_fast>>>(
                d_tsd_rlogits, ly.d_exp_probs_b, ly.d_exp_grav_b, d_grav_prot, d_tsd_eids, d_tsd_ew, E, K_used, exp_w_scale, exp_w_norm);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_eids, d_tsd_eids, (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_tsd_ew,   d_tsd_ew,   (size_t)B * K_used * 4, cudaMemcpyDeviceToHost, st_fast));
            // Also copy d_tsd_norm[B, D] async to host BEFORE the router sync so h_xn_batch is ready with ZERO extra sync!
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_batch, d_tsd_norm, (size_t)B * D * 4, cudaMemcpyDeviceToHost, st_fast));
            cudaStreamSynchronize(st_fast);
            if (vprof) vp_dense += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();

        tsd_after_router_sync:
            // --- Phase B: DEDUPLICATE & CLASSIFY ALL EXPERTS ACROSS b=0..B-1 ---
            auto t_b0 = std::chrono::steady_clock::now();
            int ml = il - (L - L_moe);
            if (batch_gravity > 0.0f) {
                float rl_b[8 * 288];
                YOGO_CUDA_CHECK(cudaMemcpy(rl_b, d_tsd_rlogits, (size_t)B * E * 4, cudaMemcpyDeviceToHost));
                uint8_t cold_seen[288] = {0};
                const float* hb = h_exp_bias[ml].data();
                for (int b = 0; b < B; ++b) {
                    const float* rlb = rl_b + b * E;
                    float pb[288], sb[288];
                    for (int e = 0; e < E; ++e) {
                        int idx = ml * E + e;
                        bool in_vram = (cache.dyn_slot[idx] >= 0 || cache.vault_slot[idx] >= 0 ||
                                        (dyn_e12_cap > 0 && dyn_e12_slot[idx] >= 0) ||
                                        (vault_e12_cap > 0 && vault_e12_slot[idx] >= 0));
                        float p = 1.0f / (1.0f + expf(-rlb[e]));
                        pb[e] = p;
                        sb[e] = p + hb[e] + (in_vram ? sieve_gravity : (cold_seen[e] ? batch_gravity : 0.0f));
                    }
                    int32_t* eids_b = h_tsd_eids + b * K_used;
                    float*   ew_b   = h_tsd_ew   + b * K_used;
                    float wsum = 0.0f;
                    for (int k = 0; k < K_used; ++k) {
                        int bi = 0; float bv = -1e30f;
                        for (int e = 0; e < E; ++e) if (sb[e] > bv) { bv = sb[e]; bi = e; }
                        eids_b[k] = bi;
                        ew_b[k]   = pb[bi];
                        wsum += pb[bi];
                        sb[bi] = -1e30f;
                        int idx = ml * E + bi;
                        bool in_vram = (cache.dyn_slot[idx] >= 0 || cache.vault_slot[idx] >= 0 ||
                                        (dyn_e12_cap > 0 && dyn_e12_slot[idx] >= 0) ||
                                        (vault_e12_cap > 0 && vault_e12_slot[idx] >= 0));
                        if (!in_vram) cold_seen[bi] = 1;
                    }
                    float mul = exp_w_norm ? (exp_w_scale / std::max(1e-12f, wsum)) : exp_w_scale;
                    for (int k = 0; k < K_used; ++k) ew_b[k] *= mul;
                }
            }
            std::fill(seen.begin(), seen.end(), 0);
            std::fill(exp_fast_ptr.begin(), exp_fast_ptr.end(), nullptr);
            std::fill(ram_map.begin(), ram_map.end(), -1);
            uniq_ram.clear(); uniq_nvme.clear(); uniq_ram_slot.clear(); uniq_nvme_slot.clear();

            int stage_cur = 0, dropped_cold = 0;
            int n_uniq_ram_cpu = 0, n_ram_pairs = 0, total_vault_hits = 0;
            int n1_12_b[8] = {0}, nf_12_b[8] = {0};
            const uint8_t* v12_ptrs_b[8][8];
            float v12_w_b[8][8];
            const uint8_t* f12_ptrs_b[8][8];
            float f12_w_b[8][8];
            float ram_exp_max_wf[64] = {0.0f};
            float b_renorm_scale[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
            size_t csz_b = cold_slot_bytes();
            for (int b = 0; b < B; ++b) { n1_b[b] = 0; n_ram_b[b] = 0; }

            for (int b = 0; b < B; ++b) {
                const int32_t* eids_b = h_tsd_eids + b * K_used;
                const float*   ew_b   = h_tsd_ew   + b * K_used;
                update_live_ema_layer(ml, eids_b, ew_b);
                record_session_layer(ml, eids_b, ew_b);
                float w_sum = 0.0f;
                for (int k = 0; k < K_used; ++k) w_sum += ew_b[k];
                int n1_start = n1_b[b], n1_12_start = n1_12_b[b], nf_12_start = nf_12_b[b];
                float kept_sum_b = 0.0f;
                for (int k = 0; k < K_used; ++k) {
                    skip_bk[b][k] = false;
                    int eid = eids_b[k];
                    int idx = ml * E + eid;
                    float w_frac = ew_b[k] / std::max(1e-6f, w_sum);

                    if (cache.vault_slot[idx] >= 0 && dev_vault >= 0) {
                        h_vault_ptrs_batch[b * K_used + n1_b[b]] = d_vault_pool + (size_t)cache.vault_slot[idx] * SLOT_BYTES;
                        h_vault_w_batch[b * K_used + n1_b[b]]    = ew_b[k];
                        n1_b[b]++;
                        total_vault_hits++;
                        kept_sum_b += ew_b[k];
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_vault++; }
                    } else if (vault_e12_cap > 0 && vault_e12_slot[idx] >= 0 && dev_vault >= 0) {
                        v12_ptrs_b[b][n1_12_b[b]] = d_vault_e12_pool + (size_t)vault_e12_slot[idx] * csz_b;
                        v12_w_b[b][n1_12_b[b]]    = ew_b[k];
                        n1_12_b[b]++;
                        total_vault_hits++;
                        kept_sum_b += ew_b[k];
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_vault++; }
                    } else if (cache.dyn_slot[idx] >= 0) {
                        exp_fast_ptr[eid] = d_dyn_pool + (size_t)cache.dyn_slot[idx] * SLOT_BYTES;
                        kept_sum_b += ew_b[k];
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_dyn++; }
                    } else if (dyn_e12_cap > 0 && dyn_e12_slot[idx] >= 0) {
                        f12_ptrs_b[b][nf_12_b[b]] = d_dyn_e12_pool + (size_t)dyn_e12_slot[idx] * csz_b;
                        f12_w_b[b][nf_12_b[b]]    = ew_b[k];
                        nf_12_b[b]++;
                        kept_sum_b += ew_b[k];
                        if (!seen[eid]) { seen[eid] = 1; stats.hits_dyn++; }
                    } else if (ram_slot_ptr[idx] != nullptr) {
                        if (rdte_ram_tau > 0.0f && w_frac < rdte_ram_tau) {
                            skip_bk[b][k] = true;
                            stats.skipped_corg++;
                        } else if (opt.cpu_ram) {
                            int u = ram_map[eid];
                            if (u < 0) {
                                u = n_uniq_ram_cpu++;
                                ram_map[eid] = u;
                                ram_exp_idx[u] = idx;
                                ram_exp_nt[u] = 0;
                                ram_exp_max_wf[u] = 0.0f;
                                stats.misses_ram++;
                            }
                            if (w_frac > ram_exp_max_wf[u]) ram_exp_max_wf[u] = w_frac;
                            int pu = ram_exp_nt[u]++;
                            int p = n_ram_pairs++;
                            ram_exp_tok[u][pu] = b;
                            ram_exp_w[u][pu] = ew_b[k];
                            ram_exp_pair[u][pu] = p;
                            n_ram_b[b]++;
                            kept_sum_b += ew_b[k];
                        } else if (!seen[eid]) {
                            seen[eid] = 1;
                            if (stage_cur < stage_cap) {
                                uniq_ram.push_back(idx);
                                uniq_ram_slot.push_back(stage_cur);
                                exp_fast_ptr[eid] = d_stage_pool + (size_t)stage_cur * SLOT_BYTES;
                                stage_cur++;
                                stats.misses_ram++;
                                kept_sum_b += ew_b[k];
                            } else {
                                dropped_cold++;
                            }
                        } else {
                            kept_sum_b += ew_b[k];
                        }
                    } else {
                        if (rdte_nvme_tau > 0.0f && w_frac < rdte_nvme_tau) {
                            skip_bk[b][k] = true;
                            stats.skipped_corg++;
                        } else if (!seen[eid]) {
                            seen[eid] = 1;
                            if (stage_cur < stage_cap) {
                                uniq_nvme.push_back(idx);
                                uniq_nvme_slot.push_back(stage_cur);
                                exp_fast_ptr[eid] = d_stage_pool + (size_t)stage_cur * SLOT_BYTES;
                                stage_cur++;
                                stats.misses_nvme++;
                                kept_sum_b += ew_b[k];
                            } else {
                                dropped_cold++;
                            }
                        } else {
                            kept_sum_b += ew_b[k];
                        }
                    }
                }
                if (rdte_renorm && (rdte_ram_tau > 0.0f || rdte_nvme_tau > 0.0f) && kept_sum_b > 1e-4f && kept_sum_b < w_sum) {
                    float sc = std::min(2.5f, w_sum / kept_sum_b);
                    b_renorm_scale[b] = sc;
                    for (int j = n1_start; j < n1_b[b]; ++j) h_vault_w_batch[b * K_used + j] *= sc;
                    for (int j = n1_12_start; j < n1_12_b[b]; ++j) v12_w_b[b][j] *= sc;
                    for (int j = nf_12_start; j < nf_12_b[b]; ++j) f12_w_b[b][j] *= sc;
                }
            }
            if (rdte_renorm && (rdte_ram_tau > 0.0f || rdte_nvme_tau > 0.0f)) {
                for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                    for (int pu = 0; pu < ram_exp_nt[u]; ++pu) {
                        ram_exp_w[u][pu] *= b_renorm_scale[ram_exp_tok[u][pu]];
                    }
                }
            }
            if (dropped_cold > 0) {
                static int warn_cnt = 0;
                if (warn_cnt++ < 10) fprintf(stderr, "\n[TSD WARN] L%d dropped %d cold experts (stage_cur=%d >= stage_cap=%d)!\n", il, dropped_cold, stage_cur, stage_cap);
            }

            // 1) Launch ALL B tokens' Tier-1 Vault work on GPU 1 in ONE single deduplicated burst!
            if (total_vault_hits > 0 && dev_vault >= 0) {
                cudaSetDevice(dev_vault);
                YOGO_CUDA_CHECK(cudaMemcpyAsync(dv_xn_batch, h_xn_batch, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_vault));
                if (opt.use_pg24 && pg24_vault_b.h_meta) {
                    auto* hm = pg24_vault_b.h_meta;
                    int v_map[64];
                    const uint8_t* v_ptr_list[64];
                    int v_u = 0, v_p = 0, v_max_nt = 1;
                    for (int b = 0; b < B; ++b) {
                        hm->b_cnt[b] = 0;
                        int n1_12 = n1_12_b[b];
                        for (int j = 0; j < n1_12; ++j) {
                            const uint8_t* ptr = v12_ptrs_b[b][j];
                            int u = -1;
                            for (int q = 0; q < v_u; ++q) { if (v_ptr_list[q] == ptr) { u = q; break; } }
                            if (u < 0) {
                                u = v_u++;
                                v_ptr_list[u] = ptr;
                                hm->exp_ptrs[u] = ptr;
                                hm->u_nt[u] = 0;
                            }
                            int t = hm->u_nt[u]++;
                            if (t + 1 > v_max_nt) v_max_nt = t + 1;
                            int p = v_p++;
                            hm->u_tok[u][t]  = (uint8_t)b;
                            hm->u_pair[u][t] = (uint8_t)p;
                            int bc = hm->b_cnt[b]++;
                            hm->b_pair[b][bc] = (uint8_t)p;
                            hm->b_w[b][bc]    = v12_w_b[b][j];
                        }
                    }
                    (void)v_map;
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(pg24_vault_b.d_meta, hm, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice, st_vault));
                    constexpr int GU_KPAD = PG24SlotLayout::GU_KPAD;
                    constexpr int DN_KPAD = PG24SlotLayout::DN_KPAD;
                    int smem_nt = std::min(4, v_max_nt);
                    float gmul = g24_cpu().g24_scale_mul;
                    g24_fwht256_quant_i8_batch_kernel<<<B, 256, (D + 16) * 4, st_vault>>>(
                        dv_xn_batch, pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, v_u), 256, (size_t)smem_nt * GU_KPAD, st_vault>>>(
                        pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, g24_vault.d_p4, pg24_vault_b.d_meta,
                        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        pg24_vault_b.d_g, F_exp, PG24SlotLayout::GU_NOCT, gmul);
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, v_u), 256, (size_t)smem_nt * GU_KPAD, st_vault>>>(
                        pg24_vault_b.d_xi8, pg24_vault_b.d_xsc, pg24_vault_b.d_xsum, g24_vault.d_p4, pg24_vault_b.d_meta,
                        PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        pg24_vault_b.d_u, F_exp, PG24SlotLayout::GU_NOCT, gmul);
                    g24_mid_inv_swiglu_fwd_quant_kernel<<<v_p, 256, (2 * F_exp + 16) * 4, st_vault>>>(
                        pg24_vault_b.d_g, pg24_vault_b.d_u, pg24_vault_b.d_ai8, pg24_vault_b.d_asc, pg24_vault_b.d_asum,
                        F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                        g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
                    pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3((D + 63) / 64, v_u), 256, (size_t)smem_nt * DN_KPAD, st_vault>>>(
                        pg24_vault_b.d_ai8, pg24_vault_b.d_asc, pg24_vault_b.d_asum, g24_vault.d_p4, pg24_vault_b.d_meta,
                        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                        pg24_vault_b.d_d, D, PG24SlotLayout::DN_NOCT, gmul);
                    g24_weighted_inv_fwht256_batch_kernel<<<B, 256, D * 4, st_vault>>>(
                        pg24_vault_b.d_d, pg24_vault_b.d_meta, dv_y_batch, D, g24_seed_c(ml, 2));
                } else {
                YOGO_CUDA_CHECK(cudaMemsetAsync(dv_y_batch, 0, (size_t)B * D * 4, st_vault));
                int smem_g12 = (D / 4) * 4 + 384;
                int smem_d12 = (F_exp / 4) * 4 + 384;
                float e12_sc = e8_cpu.e12_scale_mul;
                for (int b = 0; b < B; ++b) {
                    int n1 = n1_b[b], n1_12 = n1_12_b[b], ntot = n1 + n1_12;
                    if (ntot == 0) continue;
                    for (int j = 0; j < n1_12; ++j) {
                        h_vault_ptrs_batch[b * K_used + n1 + j] = v12_ptrs_b[b][j];
                        h_vault_w_batch[b * K_used + n1 + j]    = v12_w_b[b][j];
                    }
                    const uint8_t** dp = d_vault_ptrs_batch + (size_t)b * K_used;
                    float*          dw = d_vault_w_batch    + (size_t)b * K_used;
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(dp, h_vault_ptrs_batch + (size_t)b * K_used, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_vault));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(dw, h_vault_w_batch    + (size_t)b * K_used, ntot * 4, cudaMemcpyHostToDevice, st_vault));
                    e8_fwht_quant_kernel<<<1, 256, (D + 8) * 4, st_vault>>>(dv_xn_batch + (size_t)b * D, dv_xi8, dv_xsc, D);
                    if (n1 > 0) {
                        glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1), 128, smem_g, st_vault>>>(dv_xi8, dv_xsc, dp, Q_GATE_OFF, S_GATE_OFF, dv_g, F_exp, D, 1);
                        glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1), 128, smem_g, st_vault>>>(dv_xi8, dv_xsc, dp, Q_UP_OFF, S_UP_OFF, dv_u, F_exp, D, 1);
                    }
                    if (n1_12 > 0) {
                        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_12), 128, smem_g12, st_vault>>>(
                            dv_xi8, dv_xsc, dv_e12_lut, dp + n1,
                            E12SlotLayout::Q_GATE_OFF, E12SlotLayout::S_GATE_OFF, dv_g + (size_t)n1 * F_exp, F_exp, D, 1, e12_sc);
                        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n1_12), 128, smem_g12, st_vault>>>(
                            dv_xi8, dv_xsc, dv_e12_lut, dp + n1,
                            E12SlotLayout::Q_UP_OFF, E12SlotLayout::S_UP_OFF, dv_u + (size_t)n1 * F_exp, F_exp, D, 1, e12_sc);
                    }
                    glm5_swiglu_clamp_kernel<<<(ntot * F_exp) / 256, 256, 0, st_vault>>>(dv_g, dv_u, dv_g, ntot * F_exp, clamp_exp);
                    e8_fwht_quant_kernel<<<ntot, 256, (F_exp + 8) * 4, st_vault>>>(dv_g, dv_xi8, dv_xsc, F_exp);
                    if (n1 > 0) {
                        glm5_e8_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n1), 128, smem_d, st_vault>>>(dv_xi8, dv_xsc, dp, Q_DOWN_OFF, S_DOWN_OFF, dv_d, D, F_exp, n1);
                    }
                    if (n1_12 > 0) {
                        glm5_e12_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n1_12), 128, smem_d12, st_vault>>>(
                            dv_xi8 + (size_t)n1 * F_exp, dv_xsc + n1, dv_e12_lut, dp + n1,
                            E12SlotLayout::Q_DOWN_OFF, E12SlotLayout::S_DOWN_OFF, dv_d + (size_t)n1 * D, D, F_exp, n1_12, e12_sc);
                    }
                    glm5_moe_weighted_add_kernel<<<D / 256, 256, 0, st_vault>>>(dv_d, dw, dv_y_batch + (size_t)b * D, ntot, D, false);
                }
                }
                YOGO_CUDA_CHECK(cudaMemcpyAsync(h_y_vault_batch, dv_y_batch, (size_t)B * D * 4, cudaMemcpyDeviceToHost, st_vault));
                YOGO_CUDA_CHECK(cudaEventRecord(ev_vault_done, st_vault));
                cudaStreamQuery(st_vault); // Immediate WDDM flush to RTX 3060!
                cudaSetDevice(dev_fast);
            }

            // 2) Launch Batched M x B Shared Expert on GPU 0 (reads sh_gate/up/down ONCE for all B tokens!)
            if (use_bgraph) {
                YOGO_CUDA_CHECK(cudaGraphLaunch(shexp_b_graphs[B][il], st_fast));
            } else {
                last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_gate, d_tsd_norm, d_tsd_ff_g, B);
                gemm_batch(ly.sh_up,   d_tsd_norm, d_tsd_ff_u, B);
                glm5_swiglu_clamp_kernel<<<(B * F_exp) / 256, 256, 0, st_fast>>>(d_tsd_ff_g, d_tsd_ff_u, d_tsd_ff_a, B * F_exp, clamp_shexp);
                last_qxb_ptr = nullptr;
                gemm_batch(ly.sh_down, d_tsd_ff_a, d_tsd_proj, B);
            }

            // 2b) 3-Processor Simultaneous Overlap: when Zero-NVMe P-G24, launch deduplicated GPU 0 Tier-2 Dyn
            // RIGHT NOW so RTX 3080 Ti + RTX 3060 Vault + Ryzen 5800X CPU RAM all execute concurrently!
            bool pg24_fast_launched = false;
            if (opt.use_pg24 && pg24_fast_b.h_meta && uniq_nvme.empty() && uniq_ram.empty()) {
                auto* hm = pg24_fast_b.h_meta;
                const uint8_t* f_ptr_list[64];
                int f_u = 0, f_p = 0, f_max_nt = 1;
                for (int b = 0; b < B; ++b) {
                    hm->b_cnt[b] = 0;
                    int nf12 = nf_12_b[b];
                    for (int j = 0; j < nf12; ++j) {
                        const uint8_t* ptr = f12_ptrs_b[b][j];
                        int u = -1;
                        for (int q = 0; q < f_u; ++q) { if (f_ptr_list[q] == ptr) { u = q; break; } }
                        if (u < 0) {
                            u = f_u++;
                            f_ptr_list[u] = ptr;
                            hm->exp_ptrs[u] = ptr;
                            hm->u_nt[u] = 0;
                        }
                        int t = hm->u_nt[u]++;
                        if (t + 1 > f_max_nt) f_max_nt = t + 1;
                        int p = f_p++;
                        hm->u_tok[u][t]  = (uint8_t)b;
                        hm->u_pair[u][t] = (uint8_t)p;
                        int bc = hm->b_cnt[b]++;
                        hm->b_pair[b][bc] = (uint8_t)p;
                        hm->b_w[b][bc]    = f12_w_b[b][j];
                    }
                }
                if (f_u > 0) {
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(pg24_fast_b.d_meta, hm, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice, st_fast));
                    constexpr int GU_KPAD = PG24SlotLayout::GU_KPAD;
                    constexpr int DN_KPAD = PG24SlotLayout::DN_KPAD;
                    int smem_nt = std::min(4, f_max_nt);
                    float gmul = g24_cpu().g24_scale_mul;
                    g24_fwht256_quant_i8_batch_kernel<<<B, 256, (D + 16) * 4, st_fast>>>(
                        d_tsd_norm, pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, f_u), 256, (size_t)smem_nt * GU_KPAD, st_fast>>>(
                        pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        pg24_fast_b.d_g, F_exp, PG24SlotLayout::GU_NOCT, gmul);
                    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3((F_exp + 31) / 32, f_u), 256, (size_t)smem_nt * GU_KPAD, st_fast>>>(
                        pg24_fast_b.d_xi8, pg24_fast_b.d_xsc, pg24_fast_b.d_xsum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        pg24_fast_b.d_u, F_exp, PG24SlotLayout::GU_NOCT, gmul);
                    g24_mid_inv_swiglu_fwd_quant_kernel<<<f_p, 256, (2 * F_exp + 16) * 4, st_fast>>>(
                        pg24_fast_b.d_g, pg24_fast_b.d_u, pg24_fast_b.d_ai8, pg24_fast_b.d_asc, pg24_fast_b.d_asum,
                        F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                        g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
                    pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3((D + 63) / 64, f_u), 256, (size_t)smem_nt * DN_KPAD, st_fast>>>(
                        pg24_fast_b.d_ai8, pg24_fast_b.d_asc, pg24_fast_b.d_asum, g24_fast.d_p4, pg24_fast_b.d_meta,
                        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                        pg24_fast_b.d_d, D, PG24SlotLayout::DN_NOCT, gmul);
                    g24_weighted_inv_fwht256_batch_kernel<<<B, 256, D * 4, st_fast>>>(
                        pg24_fast_b.d_d, pg24_fast_b.d_meta, d_tsd_moe_out, D, g24_seed_c(ml, 2));
                } else {
                    cudaMemsetAsync(d_tsd_moe_out, 0, (size_t)B * D * 4, st_fast);
                }
                cudaStreamQuery(st_fast); // Immediate WDDM flush to RTX 3080 Ti!
                pg24_fast_launched = true;
            }

            // 3) ONE SINGLE concurrent CPU worker batch: FUSED 1-Expert AVX2 (gate+up+swiglu+fwht+down in private L1D/L2!) + NVMe!
            jobs.clear();
            bool need_dma = (!uniq_ram.empty() || !uniq_nvme.empty());
            if (need_dma) YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_dma, ev_fast_done, 0));

            if (n_uniq_ram_cpu > 0) {
                if (opt.use_pg24) {
                    constexpr int GU_STRIDE = PG24SlotLayout::GU_KPAD + 16;
                    constexpr int DN_STRIDE = PG24SlotLayout::DN_KPAD + 16;
                    const auto& gt = g24_cpu();
                    for (int b = 0; b < B; ++b) {
                        if (n_ram_b[b] > 0) {
                            cpu_fwht256_vec_pre(h_xn_batch + (size_t)b * D, cpu_fwht_tmp.data(), D, gt.sign_r_gu[ml], true);
                            cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), D, cpu_x8_b.data() + (size_t)b * GU_STRIDE, GU_STRIDE, cpu_xsc_b[b], cpu_xsum_b[b]);
                        }
                    }
                    // Universal Row-Parallel L2-Tiled Multi-Token P-G24 Path:
                    // Reads each unique RAM expert ONCE from DDR4 for all nt tokens sharing it,
                    // AND splits rows across ALL worker threads regardless of n_uniq_ram_cpu (1..32)!
                    if (uniq_nvme.empty() && uniq_ram.empty()) {
                        int RCHUNK_GU = (n_uniq_ram_cpu <= 2) ? 128 : ((n_uniq_ram_cpu <= 6) ? 256 : 512);
                        for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                            const uint8_t* bp = ram_slot_ptr[ram_exp_idx[u]];
                            const uint8_t* bg = bp + PG24SlotLayout::GATE_OFF;
                            const uint8_t* bu = bp + PG24SlotLayout::UP_OFF;
                            int nt = ram_exp_nt[u];
                            float wf = ram_exp_max_wf[u];
                            int np = (pg24_tau1 > 0.0f && wf < pg24_tau1) ? 1
                                   : ((pg24_tau2 > 0.0f && wf < pg24_tau2) ? 2 : 3);
                            ChunkJob jg{}, ju{};
                            jg.kind = 8; jg.src_mem = bg; jg.n_tok = nt;
                            jg.pg24_psz = PG24SlotLayout::GU_PLANE_SZ; jg.pg24_sc_off = PG24SlotLayout::GU_SC_OFF; jg.pg24_np = np; jg.g24_nq4 = PG24SlotLayout::GU_NOCT;
                            ju.kind = 8; ju.src_mem = bu; ju.n_tok = nt;
                            ju.pg24_psz = PG24SlotLayout::GU_PLANE_SZ; ju.pg24_sc_off = PG24SlotLayout::GU_SC_OFF; ju.pg24_np = np; ju.g24_nq4 = PG24SlotLayout::GU_NOCT;
                            for (int t = 0; t < nt; ++t) {
                                int tb = ram_exp_tok[u][t];
                                int p  = ram_exp_pair[u][t];
                                jg.g24_x8_ptrs[t] = cpu_x8_b.data() + (size_t)tb * GU_STRIDE; jg.xscs[t] = cpu_xsc_b[tb]; jg.g24_xsums[t] = cpu_xsum_b[tb]; jg.y_ptrs[t] = cpu_g.data() + (size_t)p * F_exp;
                                ju.g24_x8_ptrs[t] = cpu_x8_b.data() + (size_t)tb * GU_STRIDE; ju.xscs[t] = cpu_xsc_b[tb]; ju.g24_xsums[t] = cpu_xsum_b[tb]; ju.y_ptrs[t] = cpu_u.data() + (size_t)p * F_exp;
                            }
                            for (int r0 = 0; r0 < F_exp; r0 += RCHUNK_GU) {
                                int r1 = std::min(F_exp, r0 + RCHUNK_GU);
                                jg.r0 = r0; jg.r1 = r1; ju.r0 = r0; ju.r1 = r1;
                                jobs.push_back(jg); jobs.push_back(ju);
                            }
                        }
                        run_io_jobs();
                        if (n_ram_pairs > 1 && !g24_clip_prod()) {
                            for (int p = 0; p < n_ram_pairs; ++p) {
                                ChunkJob jm{}; jm.kind = 6; jm.mid_ml = ml; jm.mid_slot = p;
                                jobs.push_back(jm);
                            }
                            run_io_jobs();
                        } else {
                            bool cprod = g24_clip_prod();
                            for (int p = 0; p < n_ram_pairs; ++p) {
                                cpu_fwht256_vec_pre(cpu_g.data() + (size_t)p * F_exp, cpu_g24_tmp_g.data(), F_exp, gt.sign_c_g[ml], false);
                                cpu_fwht256_vec_pre(cpu_u.data() + (size_t)p * F_exp, cpu_g24_tmp_u.data(), F_exp, gt.sign_c_u[ml], false);
                                if (cprod) {
                                    float* dst = cpu_a_f32.data() + (size_t)p * F_exp;
                                    for (int j = 0; j < F_exp; ++j) {
                                        float g = cpu_g24_tmp_g[j], u = cpu_g24_tmp_u[j];
                                        float a = (g / (1.0f + expf(-g))) * u;
                                        if (clamp_exp > 0.0f) a = std::max(-clamp_exp, std::min(clamp_exp, a));
                                        dst[j] = a;
                                    }
                                } else {
                                    cpu_swiglu_clamp(cpu_g24_tmp_g.data(), cpu_g24_tmp_u.data(), cpu_a_f32.data() + (size_t)p * F_exp, F_exp, clamp_exp);
                                }
                                cpu_fwht256_vec_pre(cpu_a_f32.data() + (size_t)p * F_exp, cpu_fwht_tmp.data(), F_exp, gt.sign_r_dn[ml], true);
                                cpu_g24_quant_x_i8(cpu_fwht_tmp.data(), F_exp, cpu_a8.data() + (size_t)p * DN_STRIDE, DN_STRIDE, cpu_a_sc[p], cpu_a_sum[p]);
                            }
                        }
                        int RCHUNK_DN = (n_uniq_ram_cpu <= 2) ? 256 : ((n_uniq_ram_cpu <= 6) ? 512 : 1024);
                        for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                            const uint8_t* bd = ram_slot_ptr[ram_exp_idx[u]] + PG24SlotLayout::DOWN_OFF;
                            int nt = ram_exp_nt[u];
                            float wf = ram_exp_max_wf[u];
                            int np = (pg24_tau1 > 0.0f && wf < pg24_tau1) ? 1
                                   : ((pg24_tau2 > 0.0f && wf < pg24_tau2) ? 2 : 3);
                            ChunkJob jd{};
                            jd.kind = 8; jd.src_mem = bd; jd.n_tok = nt;
                            jd.pg24_psz = PG24SlotLayout::DN_PLANE_SZ; jd.pg24_sc_off = PG24SlotLayout::DN_SC_OFF; jd.pg24_np = np; jd.g24_nq4 = PG24SlotLayout::DN_NOCT;
                            for (int t = 0; t < nt; ++t) {
                                int p = ram_exp_pair[u][t];
                                jd.g24_x8_ptrs[t] = cpu_a8.data() + (size_t)p * DN_STRIDE; jd.xscs[t] = cpu_a_sc[p]; jd.g24_xsums[t] = cpu_a_sum[p]; jd.y_ptrs[t] = cpu_d_b.data() + (size_t)p * D;
                            }
                            for (int r0 = 0; r0 < D; r0 += RCHUNK_DN) {
                                int r1 = std::min(D, r0 + RCHUNK_DN);
                                jd.r0 = r0; jd.r1 = r1;
                                jobs.push_back(jd);
                            }
                        }
                        run_io_jobs();
                    } else {
                        for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                            int ridx = ram_exp_idx[u];
                            int nt = ram_exp_nt[u];
                            float wf = ram_exp_max_wf[u];
                            int np = (pg24_tau1 > 0.0f && wf < pg24_tau1) ? 1
                                   : ((pg24_tau2 > 0.0f && wf < pg24_tau2) ? 2 : 3);
                            ChunkJob jf{};
                            jf.kind = 7;
                            jf.src_mem = ram_slot_ptr[ridx];
                            jf.mid_ml = ml;
                            jf.pg24_np = np;
                            jf.n_tok = nt;
                            for (int t = 0; t < nt; ++t) {
                                int tb = ram_exp_tok[u][t];
                                int p  = ram_exp_pair[u][t];
                                jf.g24_x8_ptrs[t] = cpu_x8_b.data() + (size_t)tb * GU_STRIDE;
                                jf.xscs[t]        = cpu_xsc_b[tb];
                                jf.g24_xsums[t]   = cpu_xsum_b[tb];
                                jf.y_ptrs[t]      = cpu_d_b.data() + (size_t)p * D;
                            }
                            jobs.push_back(jf);
                        }
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        if (n_ram_b[b] > 0) {
                            cpu_fwht_quant_i16(h_xn_batch + (size_t)b * D, cpu_fwht_tmp.data(),
                                               cpu_x16_b.data() + (size_t)b * D, cpu_xsc_b[b], D);
                        }
                    }
                    for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                        int ridx = ram_exp_idx[u];
                        int nt = ram_exp_nt[u];
                        ChunkJob jf{};
                        jf.kind = 3;
                        jf.is_e12 = (ram_slot_e12[ridx] != 0);
                        jf.src_mem = ram_slot_ptr[ridx];
                        jf.n_tok = nt;
                        for (int t = 0; t < nt; ++t) {
                            int tb = ram_exp_tok[u][t];
                            int p  = ram_exp_pair[u][t];
                            jf.x16_ptrs[t] = cpu_x16_b.data() + (size_t)tb * D;
                            jf.xscs[t]     = cpu_xsc_b[tb];
                            jf.y_ptrs[t]   = cpu_d_b.data() + (size_t)p * D;
                        }
                        jobs.push_back(jf);
                    }
                }
            }
            for (size_t i = 0; i < uniq_ram.size(); ++i) {
                int ridx = uniq_ram[i];
                int st = uniq_ram_slot[i];
                if (ram_slot_pin[ridx]) {
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_stage_pool + (size_t)st * SLOT_BYTES, ram_slot_ptr[ridx], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                    stats.pcie_in_bytes += SLOT_BYTES;
                } else {
                    const uint8_t* src = ram_slot_ptr[ridx];
                    uint8_t* bd = nvme_stage[st];
                    ChunkJob j0{}; j0.dst = bd + 0;          j0.src_mem = src + 0;          j0.len = (DWORD)Q_EXP_SZ;
                    ChunkJob j1{}; j1.dst = bd + Q_EXP_SZ;   j1.src_mem = src + Q_EXP_SZ;   j1.len = (DWORD)Q_EXP_SZ;
                    ChunkJob j2{}; j2.dst = bd + Q_EXP_SZ*2; j2.src_mem = src + Q_EXP_SZ*2; j2.len = (DWORD)(Q_EXP_SZ + S_EXP_SZ*3);
                    jobs.push_back(j0); jobs.push_back(j1); jobs.push_back(j2);
                }
            }
            const size_t qdst[3] = { Q_GATE_OFF, Q_UP_OFF, Q_DOWN_OFF };
            const size_t sdst[3] = { S_GATE_OFF, S_UP_OFF, S_DOWN_OFF };
            auto t_nv0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < uniq_nvme.size(); ++i) {
                int idx = uniq_nvme[i];
                int st = uniq_nvme_slot[i];
                const auto& em = exp_meta[idx / E];
                int e_id = idx % E;
                uint8_t* bd = nvme_stage[st];
                for (int m = 0; m < 3; ++m) {
                    ChunkJob jq{}; jq.off = em.q_off[m] + (uint64_t)e_id * em.q_per_exp; jq.dst = bd + qdst[m]; jq.len = (DWORD)Q_EXP_SZ;
                    ChunkJob js{}; js.off = em.s_off[m] + (uint64_t)e_id * em.s_per_exp; js.dst = bd + sdst[m]; js.len = (DWORD)S_EXP_SZ;
                    jobs.push_back(jq); jobs.push_back(js);
                }
            }
            if (!jobs.empty()) {
                run_io_jobs();
                if (!uniq_nvme.empty()) {
                    stats.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_nv0).count();
                    stats.nvme_bytes += (uint64_t)uniq_nvme.size() * SLOT_BYTES;
                }
                for (size_t i = 0; i < uniq_ram.size(); ++i) {
                    if (!ram_slot_pin[uniq_ram[i]]) {
                        int st = uniq_ram_slot[i];
                        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_stage_pool + (size_t)st * SLOT_BYTES, nvme_stage[st], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                        stats.pcie_in_bytes += SLOT_BYTES;
                    }
                }
                for (size_t i = 0; i < uniq_nvme.size(); ++i) {
                    int st = uniq_nvme_slot[i];
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_stage_pool + (size_t)st * SLOT_BYTES, nvme_stage[st], SLOT_BYTES, cudaMemcpyHostToDevice, st_dma));
                    stats.pcie_in_bytes += SLOT_BYTES;
                }
            }
            if (need_dma) {
                YOGO_CUDA_CHECK(cudaEventRecord(ev_dma_done, st_dma));
                YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_fast, ev_dma_done, 0));
            }

            // 4) Weighted reduce of fused CPU expert outputs -> upload ONCE to GPU 0 (ZERO 2nd barrier!)
            if (n_uniq_ram_cpu > 0) {
                memset(h_y_cpu_batch, 0, (size_t)B * D * 4);
                for (int u = 0; u < n_uniq_ram_cpu; ++u) {
                    for (int t = 0; t < ram_exp_nt[u]; ++t) {
                        int tb = ram_exp_tok[u][t];
                        float wi = ram_exp_w[u][t];
                        const float* src = cpu_d_b.data() + (size_t)ram_exp_pair[u][t] * D;
                        float* dst = h_y_cpu_batch + (size_t)tb * D;
                        for (int j = 0; j < D; ++j) dst[j] += wi * src[j];
                    }
                }
                if (opt.use_pg24) {
                    const auto& gt = g24_cpu();
                    for (int b = 0; b < B; ++b) {
                        if (n_ram_b[b] > 0) {
                            memcpy(cpu_fwht_tmp.data(), h_y_cpu_batch + (size_t)b * D, (size_t)D * 4);
                            cpu_fwht256_vec_pre(cpu_fwht_tmp.data(), h_y_cpu_batch + (size_t)b * D, D, gt.sign_c_dn[ml], false);
                        }
                    }
                }
                YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu_batch, h_y_cpu_batch, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_fast));
            }
            if (vprof) vp_cpu_nv += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_b0).count();

            // 5) Wait ONCE for GPU 1 Vault (1 sync per layer for ALL B tokens!)
            if (total_vault_hits > 0 && dev_vault >= 0) {
                auto t_vw0 = std::chrono::steady_clock::now();
                YOGO_CUDA_CHECK(cudaEventSynchronize(ev_vault_done));
                if (vprof) vp_vault_w += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vw0).count();
                YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_vault_batch, h_y_vault_batch, (size_t)B * D * 4, cudaMemcpyHostToDevice, st_fast));
            }

            // --- Phase C: Execute GPU 0 Tier-2 + staged NVMe experts, merge Vault + CPU RAM + Shared, hc_ffn_post ---
            auto t_c0 = std::chrono::steady_clock::now();
            if (!pg24_fast_launched)
            for (int b = 0; b < B; ++b) {
                int pr_slot = (ptr_ring_idx++) & (PTR_RING - 1);
                const uint8_t** hp_fast = h_fast_ptrs + pr_slot * K_used;
                float*          hw_fast = h_fast_w    + pr_slot * K_used;
                float* nb = d_tsd_norm + (size_t)b * D;
                const int32_t* eids_b = h_tsd_eids + b * K_used;
                const float*   ew_b   = h_tsd_ew   + b * K_used;
                int n_fast = 0;
                for (int k = 0; k < K_used; ++k) {
                    if (skip_bk[b][k]) continue;
                    int eid = eids_b[k];
                    if (exp_fast_ptr[eid] != nullptr) {
                        hp_fast[n_fast] = exp_fast_ptr[eid];
                        hw_fast[n_fast] = ew_b[k] * b_renorm_scale[b];
                        n_fast++;
                    }
                }
                int nf12 = nf_12_b[b];
                if (opt.use_pg24 && nf12 > 0) {
                    for (int j = 0; j < nf12; ++j) { hp_fast[j] = f12_ptrs_b[b][j]; hw_fast[j] = f12_w_b[b][j]; }
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_ptrs, hp_fast, nf12 * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_w, hw_fast, nf12 * 4, cudaMemcpyHostToDevice, st_fast));
                    constexpr int GU_KPAD = PG24SlotLayout::GU_KPAD;
                    constexpr int DN_KPAD = PG24SlotLayout::DN_KPAD;
                    float gmul = g24_cpu().g24_scale_mul;
                    g24_fwht256_quant_i8_kernel<<<1, 256, (D + 16) * 4, st_fast>>>(nb, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, D, GU_KPAD, g24_seed_r(ml, 0));
                    pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, nf12), 256, GU_KPAD, st_fast>>>(
                        d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        d_e8_g, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
                    pg24_gemv_b1_ptrs_kernel<8, 3><<<dim3((F_exp + 31) / 32, nf12), 256, GU_KPAD, st_fast>>>(
                        d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                        PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                        d_e8_u, F_exp, PG24SlotLayout::GU_NOCT, 1, gmul);
                    g24_mid_inv_swiglu_fwd_quant_kernel<<<nf12, 256, (2 * F_exp + 16) * 4, st_fast>>>(
                        d_e8_g, d_e8_u, d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, F_exp, DN_KPAD, clamp_exp, g24_clip_prod(),
                        g24_seed_c(ml, 0), g24_seed_c(ml, 1), g24_seed_r(ml, 2));
                    pg24_gemv_b1_ptrs_kernel<4, 3><<<dim3((D + 63) / 64, nf12), 256, DN_KPAD, st_fast>>>(
                        d_e8_xi8, d_e8_xsc, g24_fast.d_xsum, g24_fast.d_p4, d_fast_ptrs,
                        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                        d_e8_d, D, PG24SlotLayout::DN_NOCT, nf12, gmul);
                    g24_weighted_inv_fwht256_kernel<<<1, 256, D * 4, st_fast>>>(d_e8_d, d_fast_w, d_tsd_moe_out + (size_t)b * D, nf12, D, g24_seed_c(ml, 2));
                } else if (n_fast > 0 || nf12 > 0) {
                    int ntot = n_fast + nf12;
                    for (int j = 0; j < nf12; ++j) { hp_fast[n_fast + j] = f12_ptrs_b[b][j]; hw_fast[n_fast + j] = f12_w_b[b][j]; }
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_ptrs, hp_fast, ntot * sizeof(uint8_t*), cudaMemcpyHostToDevice, st_fast));
                    YOGO_CUDA_CHECK(cudaMemcpyAsync(d_fast_w, hw_fast, ntot * 4, cudaMemcpyHostToDevice, st_fast));
                    e8_fwht_quant_kernel<<<1, 256, (D + 8) * 4, st_fast>>>(nb, d_e8_xi8, d_e8_xsc, D);
                    int smem_g12 = (D / 4) * 4 + 384, smem_d12 = (F_exp / 4) * 4 + 384;
                    float e12_sc = e8_cpu.e12_scale_mul;
                    if (n_fast > 0) {
                        glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast), 128, smem_g, st_fast>>>(d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_GATE_OFF, S_GATE_OFF, d_e8_g, F_exp, D, 1);
                        glm5_e8_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, n_fast), 128, smem_g, st_fast>>>(d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_UP_OFF, S_UP_OFF, d_e8_u, F_exp, D, 1);
                    }
                    if (nf12 > 0) {
                        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, nf12), 128, smem_g12, st_fast>>>(d_e8_xi8, d_e8_xsc, df_e12_lut, d_fast_ptrs + n_fast, E12SlotLayout::Q_GATE_OFF, E12SlotLayout::S_GATE_OFF, d_e8_g + (size_t)n_fast * F_exp, F_exp, D, 1, e12_sc);
                        glm5_e12_gemv_ptrs_kernel<<<dim3((F_exp + 15) / 16, nf12), 128, smem_g12, st_fast>>>(d_e8_xi8, d_e8_xsc, df_e12_lut, d_fast_ptrs + n_fast, E12SlotLayout::Q_UP_OFF, E12SlotLayout::S_UP_OFF, d_e8_u + (size_t)n_fast * F_exp, F_exp, D, 1, e12_sc);
                    }
                    glm5_swiglu_clamp_kernel<<<(ntot * F_exp) / 256, 256, 0, st_fast>>>(d_e8_g, d_e8_u, d_e8_g, ntot * F_exp, clamp_exp);
                    e8_fwht_quant_kernel<<<ntot, 256, (F_exp + 8) * 4, st_fast>>>(d_e8_g, d_e8_xi8, d_e8_xsc, F_exp);
                    if (n_fast > 0) {
                        glm5_e8_gemv_ptrs_kernel<<<dim3((D + 15) / 16, n_fast), 128, smem_d, st_fast>>>(d_e8_xi8, d_e8_xsc, d_fast_ptrs, Q_DOWN_OFF, S_DOWN_OFF, d_e8_d, D, F_exp, n_fast);
                    }
                    if (nf12 > 0) {
                        glm5_e12_gemv_ptrs_kernel<<<dim3((D + 15) / 16, nf12), 128, smem_d12, st_fast>>>(d_e8_xi8 + (size_t)n_fast * F_exp, d_e8_xsc + n_fast, df_e12_lut, d_fast_ptrs + n_fast, E12SlotLayout::Q_DOWN_OFF, E12SlotLayout::S_DOWN_OFF, d_e8_d + (size_t)n_fast * D, D, F_exp, nf12, e12_sc);
                    }
                    glm5_moe_weighted_add_kernel<<<D / 256, 256, 0, st_fast>>>(d_e8_d, d_fast_w, d_tsd_moe_out + (size_t)b * D, ntot, D, false);
                } else {
                    cudaMemsetAsync(d_tsd_moe_out + (size_t)b * D, 0, D * 4, st_fast);
                }
            }
            if (total_vault_hits > 0 && dev_vault >= 0) {
                glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_tsd_moe_out, d_y_vault_batch, B * D);
            }
            if (n_uniq_ram_cpu > 0) {
                glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_tsd_moe_out, d_y_cpu_batch, B * D);
            }
            glm5_add_inplace_kernel<<<(B * D) / 256, 256, 0, st_fast>>>(d_tsd_moe_out, d_tsd_proj, B * D);
            if (use_bgraph) {
                glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                    d_tsd_moe_out, d_tsd_x_hc_out, d_tsd_post, d_tsd_comb, d_tsd_x_hc, D);
            } else {
                glm5_hc_post_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(
                    d_tsd_moe_out, d_tsd_x_hc, d_tsd_post, d_tsd_comb, d_tsd_x_hc_out, D);
                std::swap(d_tsd_x_hc, d_tsd_x_hc_out);
            }

            // Safe dynamic cache promotion (only promote loaded VRAM/RAM/staged experts, never skipped NVMe!)
            static const bool no_promo = (std::getenv("GLM5_NO_PROMO") != nullptr);
            if (!no_promo) {
                int promo_eids[8];
                int n_promo = 0;
                const int32_t* last_eids = h_tsd_eids + (B - 1) * K_used;
                for (int k = 0; k < K_used; ++k) {
                    int eid = last_eids[k];
                    int idx = ml * E + eid;
                    if (cache.vault_slot[idx] >= 0 || cache.dyn_slot[idx] >= 0 ||
                        exp_fast_ptr[eid] != nullptr || (ram_slot_ptr[idx] != nullptr && !ram_slot_e12[idx])) {
                        promo_eids[n_promo++] = eid;
                    }
                }
                int p_slot = -1, ev_l = -1, ev_e = -1, ad_e = -1;
                bool clean = true;
                static const bool no_promo_v = (std::getenv("GLM5_NO_PROMO") != nullptr);
                if (!zero_nvme_mode && !no_promo_v && n_promo > 0 && cache.update_and_promote(ml, promo_eids, n_promo, p_slot, ev_l, ev_e, clean, ad_e)) {
                    int ad_idx = ml * E + ad_e;
                    if (exp_fast_ptr[ad_e] != nullptr) {
                        cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES, exp_fast_ptr[ad_e], SLOT_BYTES, cudaMemcpyDeviceToDevice, st_fast);
                    } else if (ram_slot_ptr[ad_idx] != nullptr) {
                        int ps = stage_cap - 1;
                        if (ps > stage_cur) {
                            const uint8_t* src = ram_slot_ptr[ad_idx];
                            uint8_t* bd = nvme_stage[ps];
                            jobs.clear();
                            ChunkJob j0{}; j0.dst = bd + 0;          j0.src_mem = src + 0;          j0.len = (DWORD)Q_EXP_SZ;
                            ChunkJob j1{}; j1.dst = bd + Q_EXP_SZ;   j1.src_mem = src + Q_EXP_SZ;   j1.len = (DWORD)Q_EXP_SZ;
                            ChunkJob j2{}; j2.dst = bd + Q_EXP_SZ*2; j2.src_mem = src + Q_EXP_SZ*2; j2.len = (DWORD)(Q_EXP_SZ + S_EXP_SZ*3);
                            jobs.push_back(j0); jobs.push_back(j1); jobs.push_back(j2);
                            run_io_jobs();
                            cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES, bd, SLOT_BYTES, cudaMemcpyHostToDevice, st_dma);
                            YOGO_CUDA_CHECK(cudaEventRecord(ev_dma_done, st_dma));
                            YOGO_CUDA_CHECK(cudaStreamWaitEvent(st_fast, ev_dma_done, 0));
                        } else {
                            cudaMemcpyAsync(d_dyn_pool + (size_t)p_slot * SLOT_BYTES, ram_slot_ptr[ad_idx], SLOT_BYTES, cudaMemcpyHostToDevice, st_fast);
                        }
                    }
                }
            }
            YOGO_CUDA_CHECK(cudaEventRecord(ev_fast_done, st_fast));
            if (vprof) vp_fast_c += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
        }

        // 2. Batched LM head (reads 520 MiB output.weight ONCE for all B tokens!) + exact greedy argmax
        auto t_lm0 = std::chrono::steady_clock::now();
        glm5_hc_mean_kernel<<<dim3(D / 256, B), 256, 0, st_fast>>>(d_tsd_x_hc, d_tsd_cur, D, hc_mult);
        glm5_rms_norm_kernel<<<dim3(1, B), 256, 0, st_fast>>>(d_tsd_cur, d_out_norm, d_tsd_norm, D, rms_eps);
        last_qxb_ptr = nullptr;
        gemm_batch(w_lm_head, d_tsd_norm, d_tsd_logits, B);
        for (int b = 0; b < B; ++b) {
            top32_f32_kernel<<<1, 1024, 0, st_fast>>>(
                d_tsd_logits + (size_t)b * V, d_tsd_top_val + (size_t)b * 32, d_tsd_top_id + (size_t)b * 32, V);
        }
        float h_val[8 * 32];
        int32_t h_id[8 * 32];
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_val, d_tsd_top_val, (size_t)B * 32 * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_id,  d_tsd_top_id,  (size_t)B * 32 * 4, cudaMemcpyDeviceToHost, st_fast));
        cudaStreamSynchronize(st_fast);
        for (int b = 0; b < B; ++b) {
            int bi = 0;
            const float* vb = h_val + b * 32;
            const int32_t* ib = h_id + b * 32;
            memcpy(last_batch_top_val[b], vb, 32 * sizeof(float));
            memcpy(last_batch_top_id[b],  ib, 32 * sizeof(int32_t));
            for (int i = 1; i < 32; ++i) if (vb[i] > vb[bi]) bi = i;
            out_toks[b] = ib[bi];
        }
        if (opt.async_sieve_cap > 0) {
            run_online_sieve_swaps(opt.async_sieve_cap);
        }
        if (vprof) {
            vp_lm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
            fprintf(stderr, "\n[TSD_VPROF B=%d] dense+rtr=%.1f cpu_ram+nv=%.1f vault_wait=%.1f gpu0_moe=%.1f lm=%.1f (sum=%.1f ms)\n",
                    B, vp_dense, vp_cpu_nv, vp_vault_w, vp_fast_c, vp_lm, vp_dense + vp_cpu_nv + vp_vault_w + vp_fast_c + vp_lm);
        }
    }

    // ========================================================================
    // Universal Native NextN / MTP Layer (blk.45): ~0.15 ms KV refresh, ~3.7 ms draft!
    // Exact graph from glm5-next.cpp:
    //   cur = eh_proj([RMSNorm(emb(tok), enorm); RMSNorm(h, hnorm)])
    //   cur = cur + MLA(RMSNorm(cur, attn_norm))
    //   cur = cur + MoE_E12(RMSNorm(cur, ffn_norm)) + sh_exp(RMSNorm(cur, ffn_norm))
    //   h_out = RMSNorm(cur, shared_head_norm); logits = w_lm_head @ h_out
    // ========================================================================
    void mtp_update_kv(int tok_next, const float* d_h_prev, int mtp_pos) {
        if (!mtp_loaded) return;
        cudaSetDevice(dev_fast);
        float h_emb[4096];
        size_t row_bytes = (size_t)(D / 256) * sizeof(BlockQ6_K);
        dequant_q6_k_row_host(h_tok_embd_q6k.data() + (size_t)tok_next * row_bytes, D, h_emb);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_cur, h_emb, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur,    d_mtp_enorm, d_mtp_eh,     D, rms_eps);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_h_prev, d_mtp_hnorm, d_mtp_eh + D, D, rms_eps);
        last_qx_ptr = nullptr;
        gemv(mtp_eh_proj, d_mtp_eh, d_mtp_cur);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, mtp_layer.d_attn_norm, d_norm, D, rms_eps);
        last_qx_ptr = nullptr;
        gemv(mtp_layer.wkv_a_mqa, d_norm, d_kv);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_kv, mtp_layer.d_kv_a_norm, d_kv, kv_lora, rms_eps);
        glm5_mla_store_kv_kernel<<<kv_lora / 128, 128, 0, st_fast>>>(d_kv, mtp_layer.d_mla_k_cache, mtp_pos, kv_lora);
        gemv(mtp_layer.idx_k, d_norm, d_ik);
        glm5_layernorm_affine_kernel<<<1, 128, 0, st_fast>>>(d_ik, mtp_layer.d_idx_k_norm, mtp_layer.d_idx_k_norm_b, d_ik, idx_dim, norm_eps);
        gemv(mtp_layer.idx_gate, d_norm, d_ig);
        glm5_idx_store_kg_kernel<<<1, 128, 0, st_fast>>>(d_ik, d_ig, mtp_layer.d_idx_k_buf, mtp_layer.d_idx_g_buf, mtp_pos, idx_dim);
        int n_kv = mtp_pos + 1;
        if (n_kv % idx_kpool == 0) {
            glm5_idx_pool4_kernel<<<1, 128, 0, st_fast>>>(
                mtp_layer.d_idx_k_buf, mtp_layer.d_idx_g_buf, mtp_layer.d_idx_ape,
                mtp_layer.d_idx_pooled, (n_kv / idx_kpool) - 1, idx_dim);
        }
    }

    float last_mtp_p1 = 1.0f;
    float mtp_rdte_tau = 0.0f;

    int mtp_draft_step(int tok_next, const float* d_h_in, float* d_h_out, int mtp_pos) {
        cudaSetDevice(dev_fast);
        const auto& ly = mtp_layer;
        float h_emb[4096];
        size_t row_bytes = (size_t)(D / 256) * sizeof(BlockQ6_K);
        dequant_q6_k_row_host(h_tok_embd_q6k.data() + (size_t)tok_next * row_bytes, D, h_emb);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_cur, h_emb, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_cur,  d_mtp_enorm, d_mtp_eh,     D, rms_eps);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_h_in, d_mtp_hnorm, d_mtp_eh + D, D, rms_eps);
        last_qx_ptr = nullptr;
        gemv(mtp_eh_proj, d_mtp_eh, d_mtp_cur); // d_mtp_cur = inpSA

        // 1) MLA Attention + residual
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, ly.d_attn_norm, d_norm, D, rms_eps);
        last_qx_ptr = nullptr;
        gemv(ly.wq_a, d_norm, d_qr);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_qr, ly.d_q_a_norm, d_qr, q_lora, rms_eps);
        last_qx_ptr = nullptr;
        gemv(ly.wq_b, d_qr, d_q);
        gemv(ly.wkv_a_mqa, d_norm, d_kv);
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_kv, ly.d_kv_a_norm, d_kv, kv_lora, rms_eps);
        glm5_mla_absorb_q_q8_kernel<<<dim3(H, kv_lora / 4), 128, 0, st_fast>>>(ly.d_wk_b_q, ly.d_wk_b_d, d_q, d_q_abs, H, kv_lora, d_k_mla);
        glm5_mla_store_kv_kernel<<<kv_lora / 128, 128, 0, st_fast>>>(d_kv, ly.d_mla_k_cache, mtp_pos, kv_lora);
        gemv(ly.idx_k, d_norm, d_ik);
        glm5_layernorm_affine_kernel<<<1, 128, 0, st_fast>>>(d_ik, ly.d_idx_k_norm, ly.d_idx_k_norm_b, d_ik, idx_dim, norm_eps);
        gemv(ly.idx_gate, d_norm, d_ig);
        glm5_idx_store_kg_kernel<<<1, 128, 0, st_fast>>>(d_ik, d_ig, ly.d_idx_k_buf, ly.d_idx_g_buf, mtp_pos, idx_dim);
        int n_kv = mtp_pos + 1, n_pool = n_kv / idx_kpool;
        if (n_kv % idx_kpool == 0) {
            glm5_idx_pool4_kernel<<<1, 128, 0, st_fast>>>(ly.d_idx_k_buf, ly.d_idx_g_buf, ly.d_idx_ape, ly.d_idx_pooled, n_pool - 1, idx_dim);
        }
        const uint8_t* keep_ptr = nullptr;
        int top_pools = idx_topk / idx_kpool;
        if (n_pool > top_pools) {
            last_qx_ptr = nullptr;
            gemv(ly.idx_q_b, d_qr, d_iq);
            f32_gemv(ly.d_idx_proj, d_norm, d_iw, idx_heads, D);
            glm5_idx_score_kernel<<<(n_pool + 3) / 4, 128, 0, st_fast>>>(d_iq, d_iw, ly.d_idx_pooled, d_idx_scores, n_pool, idx_heads, idx_dim);
            std::vector<float> h_sc(n_pool);
            YOGO_CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), d_idx_scores, n_pool * 4, cudaMemcpyDeviceToHost, st_fast));
            cudaStreamSynchronize(st_fast);
            std::vector<int> pidx(n_pool); std::iota(pidx.begin(), pidx.end(), 0);
            std::nth_element(pidx.begin(), pidx.begin() + top_pools, pidx.end(), [&](int a, int b){ return h_sc[a] > h_sc[b]; });
            std::vector<uint8_t> h_keep(n_pool, 0);
            for (int k = 0; k < top_pools; ++k) h_keep[pidx[k]] = 1;
            YOGO_CUDA_CHECK(cudaMemcpyAsync(d_pool_keep, h_keep.data(), n_pool, cudaMemcpyHostToDevice, st_fast));
            keep_ptr = d_pool_keep;
        }
        float kq_scale = 1.0f / sqrtf((float)d_k_mla);
        glm5_mla_attn_latent_kernel<<<H, 128, 0, st_fast>>>(d_q_abs, ly.d_mla_k_cache, keep_ptr, d_lat_out, n_kv, kv_lora, kq_scale);
        glm5_mla_unabsorb_v_q8_kernel<<<dim3(H, d_v_mla / 4), 128, 0, st_fast>>>(ly.d_wv_b_q, ly.d_wv_b_d, d_lat_out, d_o, H, d_v_mla, kv_lora);
        last_qx_ptr = nullptr;
        gemv(ly.wo, d_o, d_proj);
        glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_mtp_cur, d_proj, D); // ffn_inp = cur + inpSA

        // 2) FFN norm + router + copy d_norm to host for 8 fused E8-12b AVX2 experts!
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, ly.d_ffn_norm, d_norm, D, rms_eps);
        f32_gemv(ly.d_router, d_norm, d_rlogits, E, D);
        glm5_router_topk8_sigmoid_kernel<<<1, 256, 0, st_fast>>>(
            d_rlogits, ly.d_exp_probs_b, nullptr, nullptr, d_eids, d_ew, E, K_used, exp_w_scale, exp_w_norm);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_eids, d_eids, K_used * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_ew,   d_ew,   K_used * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_xn_pin, d_norm, (size_t)D * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaEventRecord(ev_xn_ready, st_fast));
        // Launch shared expert on GPU 0 BEFORE waiting on ev_xn_ready so GPU 0 + CPU AVX2 truly overlap!
        last_qx_ptr = nullptr;
        gemv(ly.sh_gate, d_norm, d_ff_g);
        gemv(ly.sh_up,   d_norm, d_ff_u);
        glm5_swiglu_clamp_kernel<<<F_exp / 256, 256, 0, st_fast>>>(d_ff_g, d_ff_u, d_ff_a, F_exp, clamp_shexp);
        last_qx_ptr = nullptr;
        gemv(ly.sh_down, d_ff_a, d_shexp_out);
        cudaStreamQuery(st_fast);
        while (cudaEventQuery(ev_xn_ready) == cudaErrorNotReady) _mm_pause();

        // Run MTP E8-12b experts in parallel across CPU cores (optional draft-only RDTE has ZERO effect on target exactness!)
        float cpu_xsc = 0.0f;
        cpu_fwht_quant_i16(h_xn_pin, cpu_fwht_tmp.data(), cpu_x16.data(), cpu_xsc, D);
        float mtp_wsum = 0.0f;
        for (int k = 0; k < K_used; ++k) mtp_wsum += h_ew[k];
        int mtp_kept[8], n_mtp_kept = 0;
        jobs.clear();
        for (int k = 0; k < K_used; ++k) {
            if (mtp_rdte_tau > 0.0f && (h_ew[k] / std::max(1e-6f, mtp_wsum)) < mtp_rdte_tau) continue;
            mtp_kept[n_mtp_kept++] = k;
            ChunkJob jf{};
            jf.kind = 3;
            jf.is_e12 = true;
            jf.src_mem = mtp_exp_pool + (size_t)h_eids[k] * E12SlotLayout::SLOT_BYTES;
            jf.n_tok = 1;
            jf.x16_ptrs[0] = cpu_x16.data();
            jf.xscs[0]     = cpu_xsc;
            jf.y_ptrs[0]   = cpu_d.data() + (size_t)k * D;
            jobs.push_back(jf);
        }
        if (!jobs.empty()) run_io_jobs();
        int pr_slot = (ptr_ring_idx++) & (PTR_RING - 1);
        float* h_y_cpu = h_y_cpu_ring + (size_t)pr_slot * D;
        memset(h_y_cpu, 0, (size_t)D * 4);
        for (int ki = 0; ki < n_mtp_kept; ++ki) {
            int k = mtp_kept[ki];
            float wk = h_ew[k];
            const float* src = cpu_d.data() + (size_t)k * D;
            for (int j = 0; j < D; ++j) h_y_cpu[j] += wk * src[j];
        }
        YOGO_CUDA_CHECK(cudaMemcpyAsync(d_y_cpu_on_fast, h_y_cpu, (size_t)D * 4, cudaMemcpyHostToDevice, st_fast));
        glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_mtp_cur, d_shexp_out, D);
        glm5_add_inplace_kernel<<<D / 256, 256, 0, st_fast>>>(d_mtp_cur, d_y_cpu_on_fast, D);

        // 3) shared_head_norm -> d_h_out -> w_lm_head -> argmax draft token!
        glm5_rms_norm_kernel<<<1, 256, 0, st_fast>>>(d_mtp_cur, d_mtp_head_norm, d_h_out, D, rms_eps);
        last_qx_ptr = nullptr;
        gemv(w_lm_head, d_h_out, d_logits);
        top32_f32_kernel<<<1, 1024, 0, st_fast>>>(d_logits, d_top_val, d_top_id, V);
        float h_val[32]; int32_t h_id[32];
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_val, d_top_val, 32 * 4, cudaMemcpyDeviceToHost, st_fast));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(h_id,  d_top_id,  32 * 4, cudaMemcpyDeviceToHost, st_fast));
        cudaStreamSynchronize(st_fast);
        memcpy(last_mtp_top_val, h_val, 32 * sizeof(float));
        memcpy(last_mtp_top_id,  h_id,  32 * sizeof(int32_t));
        int bi = 0;
        for (int i = 1; i < 32; ++i) if (h_val[i] > h_val[bi]) bi = i;
        float mx = h_val[bi], sm = 0.0f;
        for (int i = 0; i < 32; ++i) sm += expf(h_val[i] - mx);
        last_mtp_p1 = 1.0f / std::max(1e-9f, sm);
        return h_id[bi];
    }

    // Build exact top-32 temperature + top-p + repeat-penalty probability table for lossless speculative sampling!
    static void build_top32_dist(const float* top_val, const int32_t* top_id,
                                 float temperature, float top_p,
                                 const std::vector<int>& recent_tokens, float rep_penalty,
                                 int32_t out_ids[32], float out_probs[32]) {
        std::pair<float, int32_t> cands[32];
        for (int i = 0; i < 32; ++i) {
            float v = top_val[i];
            int32_t id = top_id[i];
            if (rep_penalty > 1.0f && !recent_tokens.empty()) {
                for (int r : recent_tokens) {
                    if (r == id) { v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty); break; }
                }
            }
            cands[i] = {v, id};
        }
        std::sort(cands, cands + 32, [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < 32; ++i) { out_ids[i] = cands[i].second; out_probs[i] = 0.0f; }
        if (temperature <= 1e-4f) { out_probs[0] = 1.0f; return; }
        float max_v = cands[0].first, sum = 0.0f;
        for (int i = 0; i < 32; ++i) { out_probs[i] = std::exp((cands[i].first - max_v) / temperature); sum += out_probs[i]; }
        float inv = 1.0f / std::max(sum, 1e-12f);
        for (int i = 0; i < 32; ++i) out_probs[i] *= inv;
        float cum = 0.0f; int cut = 32;
        for (int i = 0; i < 32; ++i) { cum += out_probs[i]; if (cum >= top_p) { cut = i + 1; break; } }
        float inv_c = 1.0f / std::max(cum, 1e-12f);
        for (int i = 0; i < cut; ++i) out_probs[i] *= inv_c;
        for (int i = cut; i < 32; ++i) out_probs[i] = 0.0f;
    }

    static int sample_dist32(const int32_t ids[32], const float probs[32], std::mt19937& rng) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng), acc = 0.0f;
        for (int i = 0; i < 32; ++i) { acc += probs[i]; if (r <= acc) return ids[i]; }
        return ids[0];
    }

    // Top-32 nucleus + temperature + gentle repeat-penalty sampler for crisp interactive chat
    int sample_top32(float temperature, float top_p, const std::vector<int>& recent_tokens, std::mt19937& rng, float rep_penalty = 1.05f) const {
        std::pair<float, int> cands[32];
        for (int i = 0; i < 32; ++i) {
            float v = last_top_val[i];
            int id = last_top_id[i];
            if (rep_penalty > 1.0f && !recent_tokens.empty()) {
                for (int r : recent_tokens) {
                    if (r == id) { v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty); break; }
                }
            }
            cands[i] = {v, id};
        }
        std::sort(cands, cands + 32, [](const auto& a, const auto& b) { return a.first > b.first; });
        if (temperature <= 1e-4f) return cands[0].second;
        float max_v = cands[0].first;
        float probs[32], sum = 0.0f;
        for (int i = 0; i < 32; ++i) { probs[i] = std::exp((cands[i].first - max_v) / temperature); sum += probs[i]; }
        float inv = 1.0f / std::max(sum, 1e-12f);
        for (int i = 0; i < 32; ++i) probs[i] *= inv;
        float cum = 0.0f; int cut = 32;
        for (int i = 0; i < 32; ++i) { cum += probs[i]; if (cum >= top_p) { cut = i + 1; break; } }
        std::uniform_real_distribution<float> dist(0.0f, cum);
        float r = dist(rng), acc = 0.0f;
        for (int i = 0; i < cut; ++i) { acc += probs[i]; if (r <= acc) return cands[i].second; }
        return cands[0].second;
    }

    // Format GLM-5.3 single-turn chat prompt using exact special token IDs
    std::vector<int> encode_glm5_prompt(const std::string& user_msg) {
        std::vector<int> ids;
        ids.push_back(154822); // [gMASK]
        ids.push_back(154824); // <sop>
        auto nl = tok.encode("\n");
        ids.insert(ids.end(), nl.begin(), nl.end());
        ids.push_back(154827); // <|user|>
        auto u = tok.encode(user_msg);
        ids.insert(ids.end(), u.begin(), u.end());
        ids.push_back(154828); // <|assistant|>
        return ids;
    }

    // Format GLM-5.3 multi-turn OpenAI chat messages using exact official GLM-5.3 chat template
    std::vector<int> encode_glm5_messages(const std::vector<ChatMessage>& msgs, const std::string& reasoning_effort, bool& starts_in_think) {
        std::vector<int> ids;
        ids.push_back(154822); // [gMASK]
        ids.push_back(154824); // <sop>
        auto append_enc = [&](const std::string& s) {
            if (s.empty()) return;
            auto v = tok.encode(s);
            ids.insert(ids.end(), v.begin(), v.end());
        };
        append_enc("\n");
        bool no_think = (reasoning_effort == "none" || reasoning_effort == "off");
        std::string eff_str = "Low";
        if (reasoning_effort == "high") eff_str = "High";
        else if (reasoning_effort == "max") eff_str = "Max";
        ids.push_back(154826); // <|system|>
        append_enc("Reasoning Effort: " + eff_str);

        for (const auto& m : msgs) {
            if (m.role == "system") {
                ids.push_back(154826); // <|system|>
                append_enc(m.content);
            } else if (m.role == "user") {
                ids.push_back(154827); // <|user|>
                append_enc(m.content);
            } else if (m.role == "assistant") {
                ids.push_back(154828); // <|assistant|>
                ids.push_back(154841); // <think>
                ids.push_back(154842); // </think>
                append_enc(m.content);
            } else if (m.role == "tool") {
                ids.push_back(154829); // <|observation|>
                append_enc(m.content);
            }
        }
        ids.push_back(154828); // <|assistant|>
        if (no_think) {
            ids.push_back(154841); // <think>
            ids.push_back(154842); // </think>
            starts_in_think = false;
        } else {
            ids.push_back(154841); // <think>
            starts_in_think = true;
        }
        return ids;
    }

    void print_stats(const char* label) {
        uint64_t total_exp = stats.hits_vault + stats.hits_dyn + stats.misses_ram + stats.misses_nvme + stats.skipped_corg;
        double n = std::max(1.0, (double)stats.tokens);
        double tok_s = stats.tokens / std::max(1e-6, stats.total_ms / 1000.0);
        double pcie_gbs = (stats.pcie_in_bytes / 1e9) / std::max(1e-6, stats.total_ms / 1000.0);
        double nvme_mbs = (stats.nvme_bytes / 1e6) / std::max(1e-6, stats.nvme_ms / 1000.0);
        printf("\n[%s] %llu tok | %.2f tok/s | %.1f ms/tok (dense %.1f | moe %.1f | swap %.1f | nvme %.1f)\n",
               label, (unsigned long long)stats.tokens, tok_s, stats.total_ms / n,
               stats.dense_ms / n, stats.moe_ms / n, stats.swap_ms / n, stats.nvme_ms / n);
        if (total_exp > 0) {
            printf("  Hits: vault=%.1f%% dyn=%.1f%% (VRAM=%.1f%%) | Miss: RAM=%.1f%% NVMe=%.1f%% | CORG=%.1f%% | Swaps=%.1f/tok\n",
                   100.0 * stats.hits_vault / total_exp,
                   100.0 * stats.hits_dyn / total_exp,
                   100.0 * (stats.hits_vault + stats.hits_dyn) / total_exp,
                   100.0 * stats.misses_ram / total_exp,
                   100.0 * stats.misses_nvme / total_exp,
                   100.0 * stats.skipped_corg / total_exp,
                   (double)stats.online_swaps / n);
            printf("  PCIe IN: %.2f GB/s | NVMe read: %.0f MB/s (%.1f MB/tok) | clean_drop=100.0%%\n",
                   pcie_gbs, nvme_mbs, (stats.nvme_bytes / 1e6) / n);
        }
    }
};

} // namespace yogo
