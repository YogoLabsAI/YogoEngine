// YogoEngine — Standalone Pure-CUDA Dual-GPU Inference Engine for Mistral 5 (NemoChonk-Nano-95B) + YogoLattice E8-16bit
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Features:
//  - Zero llama.cpp / ggml runtime dependency (direct GGUF v3 + YogoLattice E8-16bit loader)
//  - Native 128x64 Gated DeltaProduct (GDP) linear attention (2x less state than llama.cpp)
//  - Fused YogoLattice E8-16bit SWAR __dp4a MoE super-kernels (84 fewer launches/token, 10x less iFWHT)
//  - True Concurrent Dual-Stream / Dual-GPU Shortcut MoE (overlaps routed E8 MoE with GDP/Attention!)
//  - Zero-Split PCIe 4.0 Mapped Pinned-RAM streaming for spilled E8 tensors

#include "server.hpp"
#include "kernels_dense.cuh"
#include "kernels_e8_moe.cuh"
#include "kernels_batch.cuh"
#include "moe_transformer.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace yogo {

struct DeviceTensor {
    void* ptr = nullptr;
    void* ptr_s = nullptr; // for Q8_0 / Q4_0 SoA scales (half*)
    int dev = -1;
    uint32_t type = 0;
    bool is_q4 = false;
    int64_t ne0 = 0, ne1 = 0;
};

struct E8Tensor {
    uint4* d_q0 = nullptr;
    half*  d_s256 = nullptr;
    int dev = -1;
    bool in_pcie = false;
    int M = 0, K = 0, E = 0;
};

struct LayerWeights {
    int dev = 0; // GPU owning non-MoE weights for this layer
    bool is_gdp = true;
    bool is_dense_ffn = false;
    bool is_moe = false;

    // Wide residual & norms
    DeviceTensor attn_norm, attn_wr_read, attn_wr_write, attn_wr_ret;
    DeviceTensor ffn_norm,  ffn_wr_read,  ffn_wr_write,  ffn_wr_ret;

    // GDP or MQA mixer
    DeviceTensor wq, wk, wv, wo;
    DeviceTensor wqkv_gate, ssm_alpha, ssm_beta, ssm_conv1d, ssm_a, ssm_dt, ssm_norm, ssm_out;

    // Dense FFN
    DeviceTensor ffn_up, ffn_down;

    // Latent Shortcut MoE
    DeviceTensor ffn_sc_norm, ffn_sc_wr_read;
    DeviceTensor ffn_gate_inp, exp_probs_b, ffn_routed_down, ffn_routed_norm, ffn_routed_up;
    DeviceTensor ffn_up_shexp, ffn_down_shexp;
    E8Tensor up_exps, down_exps;

    // Runtime states + 40-us VRAM speculative checkpoint buffers (allocated on `dev`)
    float* d_conv_state = nullptr; // [3, 16896]
    float* d_ssm_state  = nullptr; // [24, 128, 64]
    float* d_conv_ckpt  = nullptr; // [3, 16896] (VRAM checkpoint for YogoSpec-E8!)
    float* d_ssm_ckpt   = nullptr; // [24, 128, 64]
    half*  d_k_cache    = nullptr; // [max_ctx, 256]
    half*  d_v_cache    = nullptr; // [max_ctx, 256]
};

struct GpuScratch {
    int dev = 0;
    cudaStream_t s_main = nullptr;
    cudaStream_t s_moe  = nullptr;
    cudaEvent_t  ev_pre = nullptr;
    cudaEvent_t  ev_moe_done = nullptr;
    cudaEvent_t  ev_p2p = nullptr; // Dedicated cross-GPU sync event (NEVER shared with CUDA Graph internal events!)

    float*  d_streams_a = nullptr; // [3, 3072]
    float*  d_streams_b = nullptr; // [3, 3072]
    float*  d_x_mix     = nullptr; // [3072]
    float*  d_u_mix     = nullptr; // [3072]
    float*  d_x_ffn     = nullptr; // [3072]
    float*  d_u_shared  = nullptr; // [3072]
    float*  d_x_sc      = nullptr; // [3072]
    float*  d_u_routed  = nullptr; // [3072]
    float*  d_ffn_mid   = nullptr; // [12288]

    // Quantized activation scratch for Q8_0 / Q4_0 GEMV (up to K=12288)
    int8_t*  d_xq_main   = nullptr; // [12288]
    float*   d_xs_main   = nullptr; // [384]
    int32_t* d_xsum_main = nullptr; // [384]
    int8_t*  d_xq_moe    = nullptr; // [4096]
    float*   d_xs_moe    = nullptr; // [128]
    int32_t* d_xsum_moe  = nullptr; // [128]

    // GDP scratch
    float*  d_qkv       = nullptr; // [16896]
    float*  d_conv_out  = nullptr; // [16896]
    float*  d_alpha     = nullptr; // [24]
    float*  d_beta      = nullptr; // [72]
    float*  d_z_gate    = nullptr; // [1536]
    float*  d_gdp_u     = nullptr; // [1536]

    // MQA scratch
    float*  d_q_mqa     = nullptr; // [4096]
    float*  d_k_mqa     = nullptr; // [256]
    float*  d_v_mqa     = nullptr; // [256]
    float*  d_attn_out  = nullptr; // [4096]

    // E8 MoE scratch
    float*   d_router_logits = nullptr; // [512]
    // E8 MoE scratch (sized for MAX_BATCH = 16) + unique-expert grouping buffers
    int32_t* d_exp_ids       = nullptr; // [MAX_BATCH * 10]
    float*   d_exp_weights   = nullptr; // [MAX_BATCH * 10]
    float*   d_z_in          = nullptr; // [MAX_BATCH * 768]
    int8_t*  d_e8_xi8        = nullptr; // [MAX_BATCH * 10 * 4096]
    float*   d_e8_xsc        = nullptr; // [MAX_BATCH * 10]
    float*   d_e8_up_rot     = nullptr; // [MAX_BATCH * 10 * 4096]
    float*   d_e8_down_rot   = nullptr; // [MAX_BATCH * 10 * 768]
    float*   d_z_out         = nullptr; // [MAX_BATCH * 768]
    int32_t* d_unique_eids   = nullptr; // [MAX_BATCH * 10]
    int32_t* d_group_off     = nullptr; // [MAX_BATCH * 10 + 1]
    int32_t* d_group_pairs   = nullptr; // [MAX_BATCH * 10]
    int32_t* d_n_unique      = nullptr; // [1]

    // LM head logits (only on GPU0) + Top-32 sampler + graph/batch step inputs
    float*   d_logits        = nullptr; // [MAX_BATCH * 262144]
    int*     d_argmax        = nullptr; // [1]
    int*     h_argmax        = nullptr; // pinned [1]
    float*   d_top_vals      = nullptr; // [32]
    int*     d_top_ids       = nullptr; // [32]
    float*   h_top_vals      = nullptr; // pinned [32]
    int*     h_top_ids       = nullptr; // pinned [32]
    int*     d_step_tok      = nullptr; // [MAX_BATCH]
    int*     d_step_pos      = nullptr; // [1]
    int*     h_step_tok      = nullptr; // pinned [MAX_BATCH]
    int*     h_step_pos      = nullptr; // pinned [1]
    int*     d_batch_argmax  = nullptr; // [MAX_BATCH]
    int*     h_batch_argmax  = nullptr; // pinned [MAX_BATCH]

    void init(int d, int max_vocab, bool alloc_logits) {
        dev = d;
        YOGO_CUDA_CHECK(cudaSetDevice(dev));
        YOGO_CUDA_CHECK(cudaMemcpyToSymbol(c_yogo_e8_u8, YOGO_E8_U8_HOST, sizeof(YOGO_E8_U8_HOST)));
        YOGO_CUDA_CHECK(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking));
        YOGO_CUDA_CHECK(cudaStreamCreateWithFlags(&s_moe,  cudaStreamNonBlocking));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pre, cudaEventDisableTiming));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming));
        YOGO_CUDA_CHECK(cudaEventCreateWithFlags(&ev_p2p, cudaEventDisableTiming));

        auto alloc_f = [](float** p, size_t n) { YOGO_CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        const size_t B = MAX_BATCH;
        alloc_f(&d_streams_a, B * 3 * 3072);
        alloc_f(&d_streams_b, B * 3 * 3072);
        alloc_f(&d_x_mix, B * 3072);
        alloc_f(&d_u_mix, B * 3072);
        alloc_f(&d_x_ffn, B * 3072);
        alloc_f(&d_u_shared, B * 3072);
        alloc_f(&d_x_sc, B * 3072);
        alloc_f(&d_u_routed, B * 3072);
        alloc_f(&d_ffn_mid, B * 12288);

        YOGO_CUDA_CHECK(cudaMalloc(&d_xq_main, B * 12288));
        alloc_f(&d_xs_main, B * 512);
        YOGO_CUDA_CHECK(cudaMalloc(&d_xsum_main, B * 512 * sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_xq_moe, B * 4096));
        alloc_f(&d_xs_moe, B * 128);
        YOGO_CUDA_CHECK(cudaMalloc(&d_xsum_moe, B * 128 * sizeof(int32_t)));

        alloc_f(&d_qkv, B * 16896);
        alloc_f(&d_conv_out, B * 16896);
        alloc_f(&d_alpha, B * 24);
        alloc_f(&d_beta, B * 72);
        alloc_f(&d_z_gate, B * 1536);
        alloc_f(&d_gdp_u, B * 1536);

        alloc_f(&d_q_mqa, B * 4096);
        alloc_f(&d_k_mqa, B * 256);
        alloc_f(&d_v_mqa, B * 256);
        alloc_f(&d_attn_out, B * 4096);

        alloc_f(&d_router_logits, B * 512);
        YOGO_CUDA_CHECK(cudaMalloc(&d_exp_ids, B * 16 * sizeof(int32_t)));
        alloc_f(&d_exp_weights, B * 16);
        alloc_f(&d_z_in, B * 768);
        YOGO_CUDA_CHECK(cudaMalloc(&d_e8_xi8, B * 10 * 4096));
        alloc_f(&d_e8_xsc, B * 16);
        alloc_f(&d_e8_up_rot, B * 10 * 4096);
        alloc_f(&d_e8_down_rot, B * 10 * 768);
        alloc_f(&d_z_out, B * 768);
        YOGO_CUDA_CHECK(cudaMalloc(&d_unique_eids, B * 10 * sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_group_off,   (B * 10 + 1) * sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_group_pairs, B * 10 * sizeof(int32_t)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_n_unique,    sizeof(int32_t)));

        YOGO_CUDA_CHECK(cudaMalloc(&d_step_tok, B * sizeof(int)));
        YOGO_CUDA_CHECK(cudaMalloc(&d_step_pos, sizeof(int)));
        YOGO_CUDA_CHECK(cudaHostAlloc(&h_step_tok, B * sizeof(int), cudaHostAllocDefault));
        YOGO_CUDA_CHECK(cudaHostAlloc(&h_step_pos, sizeof(int), cudaHostAllocDefault));
        if (alloc_logits) {
            alloc_f(&d_logits, B * (size_t)max_vocab);
            YOGO_CUDA_CHECK(cudaMalloc(&d_argmax, sizeof(int)));
            YOGO_CUDA_CHECK(cudaHostAlloc(&h_argmax, sizeof(int), cudaHostAllocDefault));
            alloc_f(&d_top_vals, 32);
            YOGO_CUDA_CHECK(cudaMalloc(&d_top_ids, 32 * sizeof(int)));
            YOGO_CUDA_CHECK(cudaHostAlloc(&h_top_vals, 32 * sizeof(float), cudaHostAllocDefault));
            YOGO_CUDA_CHECK(cudaHostAlloc(&h_top_ids,  32 * sizeof(int),   cudaHostAllocDefault));
            YOGO_CUDA_CHECK(cudaMalloc(&d_batch_argmax, B * sizeof(int)));
            YOGO_CUDA_CHECK(cudaHostAlloc(&h_batch_argmax, B * sizeof(int), cudaHostAllocDefault));
        }
    }
};

struct YogoEngine {
    GGUFModel model;
    int n_gpus = 0;
    int max_ctx = 2048;
    int g1_start = 16; // Contiguous GPU1 (RTX 3060) 100%-VRAM block: [g1_start .. g1_end]
    int g1_end   = 29; // GPU0 (RTX 3080 Ti) owns [0 .. g1_start-1] (VRAM) + [g1_end+1 .. 39] (PCIe 4.0 + dense + LM head)

    GpuScratch sc[2];
    DeviceTensor tok_embd, output_norm, output_w, wide_res_readout;
    std::vector<LayerWeights> layers;

    int vram_e8_count = 0, pcie_e8_count = 0;
    size_t vram_e8_bytes = 0, pcie_e8_bytes = 0;
    cudaGraphExec_t g_part1 = nullptr; // GPU0: embed + layers [0 .. g1_start-1]
    cudaGraphExec_t g_part2 = nullptr; // GPU1: layers [g1_start .. g1_end] (100% VRAM)
    cudaGraphExec_t g_part3 = nullptr; // GPU0: layers [g1_end+1 .. 39] + readout + LM head + argmax
    bool use_cuda_graph = true;
    bool profile_mode = false;
    bool dense_q4 = true; // Quantize Q8_0 dense weights -> Q4_0 SoA on load (-47% VRAM, +3 MoE layers in VRAM, 1.89x faster dense!)
    bool alloc_spec_ring = false; // Only allocate 250 MB 8-slot VRAM SSM ring in --bench-spec mode!
    double prof_p1_ms = 0, prof_p2p1_ms = 0, prof_p2_ms = 0, prof_p2p2_ms = 0, prof_p3_ms = 0;
    int prof_steps = 0;

    DeviceTensor upload_tensor(const std::string& name, int dev, bool pinned_fallback = false, bool allow_q4 = true) {
        DeviceTensor dt;
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) return dt;
        const auto& ti = it->second;
        std::vector<uint8_t> buf;
        if (!model.read_tensor_host(name, buf)) {
            fprintf(stderr, "[YogoEngine] Failed reading tensor %s\n", name.c_str());
            exit(1);
        }
        YOGO_CUDA_CHECK(cudaSetDevice(dev));
        if (ti.type == GGML_Q8_0 && !pinned_fallback && dense_q4 && allow_q4) {
            // Ultra-fast GPU Repack: Q8_0 (34B) -> Symmetric Q4_0 SoA (16B uint4 + 2B FP16 scale = 4.5 bpw!)
            size_t n_blk = buf.size() / 34;
            void* d_tmp = nullptr;
            YOGO_CUDA_CHECK(cudaMalloc(&d_tmp, buf.size()));
            YOGO_CUDA_CHECK(cudaMemcpy(d_tmp, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr, n_blk * 16));
            YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr_s, n_blk * 2));
            repack_q8_to_q4_soa_kernel<<<(unsigned int)((n_blk + 255) / 256), 256>>>(
                (const BlockQ8_0*)d_tmp, (uint4*)dt.ptr, (half*)dt.ptr_s, n_blk);
            YOGO_CUDA_CHECK(cudaDeviceSynchronize());
            YOGO_CUDA_CHECK(cudaFree(d_tmp));
            dt.is_q4 = true;
        } else if (ti.type == GGML_Q8_0 && !pinned_fallback) {
            // Repack Q8_0 (34B interleaved) -> 128-bit aligned SoA (qs[N] + half d[N/32]) for LDG.E.128!
            size_t n_blk = buf.size() / 34;
            std::vector<uint8_t> h_q(n_blk * 32);
            std::vector<uint16_t> h_d(n_blk);
            const uint8_t* src = buf.data();
            for (size_t b = 0; b < n_blk; ++b) {
                memcpy(&h_d[b], src + b * 34, 2);
                memcpy(h_q.data() + b * 32, src + b * 34 + 2, 32);
            }
            YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr, h_q.size()));
            YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr_s, h_d.size() * 2));
            YOGO_CUDA_CHECK(cudaMemcpy(dt.ptr, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
            YOGO_CUDA_CHECK(cudaMemcpy(dt.ptr_s, h_d.data(), h_d.size() * 2, cudaMemcpyHostToDevice));
        } else if (pinned_fallback) {
            void* hp = nullptr;
            YOGO_CUDA_CHECK(cudaHostAlloc(&hp, buf.size(), cudaHostAllocMapped));
            memcpy(hp, buf.data(), buf.size());
            YOGO_CUDA_CHECK(cudaHostGetDevicePointer(&dt.ptr, hp, 0));
        } else {
            YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr, buf.size()));
            YOGO_CUDA_CHECK(cudaMemcpy(dt.ptr, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        }
        dt.dev = dev;
        dt.type = ti.type;
        dt.ne0 = ti.dims[0];
        dt.ne1 = ti.dims[1];
        return dt;
    }

    DeviceTensor upload_f32_as_f16(const std::string& name, int dev) {
        DeviceTensor dt;
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) return dt;
        const auto& ti = it->second;
        std::vector<uint8_t> buf;
        if (!model.read_tensor_host(name, buf)) {
            fprintf(stderr, "[YogoEngine] Failed reading tensor %s\n", name.c_str());
            exit(1);
        }
        size_t n = buf.size() / 4;
        const float* src = reinterpret_cast<const float*>(buf.data());
        std::vector<half> h16(n);
        for (size_t i = 0; i < n; ++i) h16[i] = __float2half(src[i]);
        YOGO_CUDA_CHECK(cudaSetDevice(dev));
        YOGO_CUDA_CHECK(cudaMalloc(&dt.ptr, n * sizeof(half)));
        YOGO_CUDA_CHECK(cudaMemcpy(dt.ptr, h16.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        dt.dev = dev; dt.type = GGML_F16; dt.ne0 = ti.dims[0]; dt.ne1 = ti.dims[1];
        return dt;
    }

    void load_e8_pair(const std::string& up_name, const std::string& dn_name, int prefer_dev, E8Tensor& up, E8Tensor& dn) {
        auto it1 = model.e8_manifest.find(up_name);
        auto it2 = model.e8_manifest.find(dn_name);
        if (it1 == model.e8_manifest.end() || it2 == model.e8_manifest.end()) {
            fprintf(stderr, "[YogoEngine] Missing E8 pair %s / %s\n", up_name.c_str(), dn_name.c_str());
            exit(1);
        }
        const auto& m1 = it1->second;
        const auto& m2 = it2->second;
        size_t need = (m1.qbytes + m1.sbytes) + (m2.qbytes + m2.sbytes);
        const size_t margin = 128ULL * 1024ULL * 1024ULL; // Keep >=128 MiB free so Windows WDDM never pages VRAM!

        // Strictly co-locate E8 pair on `prefer_dev` (VRAM if it fits, else PCIe 4.0 pinned RAM on `prefer_dev`)
        // This guarantees ZERO cross-GPU P2P copies inside any layer and 100% single-GPU CUDA Graph capture!
        size_t fr = 0, tot = 0;
        YOGO_CUDA_CHECK(cudaSetDevice(prefer_dev));
        YOGO_CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        bool fits_vram = (fr > need + margin);

        auto load_one = [&](const E8ManifestEntry& m, E8Tensor& et, int dev, bool pcie) {
            et.K = m.cols; et.M = m.rows; et.E = m.ne; et.dev = dev; et.in_pcie = pcie;
            YOGO_CUDA_CHECK(cudaSetDevice(dev));
            if (!pcie) {
                YOGO_CUDA_CHECK(cudaMalloc(&et.d_q0, m.qbytes));
                YOGO_CUDA_CHECK(cudaMalloc(&et.d_s256, m.sbytes));
                YOGO_CUDA_CHECK(cudaMemcpy(et.d_q0, model.mmap_e8 + m.off0, m.qbytes, cudaMemcpyHostToDevice));
                YOGO_CUDA_CHECK(cudaMemcpy(et.d_s256, model.mmap_e8 + m.off0 + m.qbytes, m.sbytes, cudaMemcpyHostToDevice));
                vram_e8_count++; vram_e8_bytes += (m.qbytes + m.sbytes);
            } else {
                void *hq = nullptr, *hs = nullptr;
                YOGO_CUDA_CHECK(cudaHostAlloc(&hq, m.qbytes, cudaHostAllocMapped));
                YOGO_CUDA_CHECK(cudaHostAlloc(&hs, m.sbytes, cudaHostAllocMapped));
                memcpy(hq, model.mmap_e8 + m.off0, m.qbytes);
                memcpy(hs, model.mmap_e8 + m.off0 + m.qbytes, m.sbytes);
                YOGO_CUDA_CHECK(cudaHostGetDevicePointer(&et.d_q0, hq, 0));
                YOGO_CUDA_CHECK(cudaHostGetDevicePointer(&et.d_s256, hs, 0));
                pcie_e8_count++; pcie_e8_bytes += (m.qbytes + m.sbytes);
            }
        };
        load_one(m1, up, prefer_dev, !fits_vram);
        load_one(m2, dn, prefer_dev, !fits_vram);
    }

    bool init(const std::string& gguf_path, const std::string& e8_dir, int ctx_len = 2048) {
        max_ctx = ctx_len;
        YOGO_CUDA_CHECK(cudaGetDeviceCount(&n_gpus));
        n_gpus = std::min(n_gpus, 2);
        for (int d = 0; d < n_gpus; ++d) {
            cudaDeviceProp prop{};
            YOGO_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            printf("[YogoEngine] GPU%d: %s (%.2f GiB, sm_%d%d)\n",
                   d, prop.name, prop.totalGlobalMem / (1024.0*1024.0*1024.0), prop.major, prop.minor);
        }
        // Enable P2P if supported
        if (n_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01) { cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); }
            if (can10) { cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); }
        }

        if (!model.load_gguf(gguf_path)) return false;
        if (!model.load_e8_dir(e8_dir)) return false;

        for (int d = 0; d < n_gpus; ++d) {
            sc[d].init(d, model.cfg.n_vocab, d == 0);
        }

        // Load embeddings (pinned RAM -> 0 VRAM wasted, 1-row lookup is 3 KB!) and output head on GPU0!
        tok_embd         = upload_tensor("token_embd.weight", 0, true);
        output_norm      = upload_tensor("output_norm.weight", 0);
        output_w         = upload_tensor("output.weight", 0, false, false); // Keep 262K LM head at Q8_0 for crisp logits!
        wide_res_readout = upload_tensor("wide_res_readout.weight", 0);

        const auto& c = model.cfg;
        layers.resize(c.n_layer);

        // Dynamically pick contiguous GPU1 (RTX 3060) block [g1_start..g1_end] so GPU1 is 100% VRAM and GPU0 fills VRAM + PCIe 4.0 x16!
        if (n_gpus == 2) {
            int g0_vram_target = dense_q4 ? 10 : 10; // Q8_0 Attention/GDP/LMHead + Q4_0 MLPs
            int g1_vram_target = (max_ctx >= 65536) ? 11 : 12; // At 64K-128K KV cache, 11 MoE on GPU1 = 100% VRAM (0 slow PCIe 3.0!)
            int moe_seen = 0;
            g1_start = c.n_layer; g1_end = -1;
            for (int il = 0; il < c.n_layer; ++il) {
                if (c.n_ff_exp[il] > 0) {
                    moe_seen++;
                    if (moe_seen == g0_vram_target + 1 && g1_start == c.n_layer) g1_start = il;
                    if (moe_seen <= g0_vram_target + g1_vram_target) g1_end = il;
                }
            }
        } else {
            g1_start = c.n_layer; g1_end = -1;
        }

        // Pass 1: Load ALL non-MoE dense weights & allocate states first so E8 MoE fills exact remaining VRAM!
        printf("[YogoEngine] Loading non-MoE weights (%s) across %d GPUs (GPU1 100%%-VRAM block: layers %d..%d)...\n",
               dense_q4 ? "Q4_0 SoA 4.5bpw" : "Q8_0 SoA 8.5bpw", n_gpus, g1_start, g1_end);
        for (int il = 0; il < c.n_layer; ++il) {
            auto& L = layers[il];
            int d = (n_gpus == 2 && il >= g1_start && il <= g1_end) ? 1 : 0;
            L.dev = d;
            L.is_gdp = (c.n_head_kv[il] == 0);
            L.is_dense_ffn = (c.n_ff_dense[il] > 0);
            L.is_moe = (c.n_ff_exp[il] > 0);

            std::string p = "blk." + std::to_string(il) + ".";
            L.attn_norm    = upload_tensor(p + "attn_norm.weight", d);
            L.attn_wr_read = upload_tensor(p + "attn_wide_res_read.weight", d);
            L.attn_wr_write= upload_tensor(p + "attn_wide_res_write.weight", d);
            L.attn_wr_ret  = upload_tensor(p + "attn_wide_res_retention.weight", d);

            YOGO_CUDA_CHECK(cudaSetDevice(d));
            if (L.is_gdp) {
                L.wq         = upload_tensor(p + "attn_q.weight", d, false, false);
                L.wk         = upload_tensor(p + "attn_k.weight", d, false, false);
                L.wv         = upload_tensor(p + "attn_v.weight", d, false, false);
                L.wqkv_gate  = upload_tensor(p + "attn_gate.weight", d, false, false);
                L.ssm_alpha  = upload_tensor(p + "ssm_alpha.weight", d);
                L.ssm_beta   = upload_tensor(p + "ssm_beta.weight", d);
                L.ssm_conv1d = upload_tensor(p + "ssm_conv1d.weight", d);
                L.ssm_a      = upload_tensor(p + "ssm_a", d);
                L.ssm_dt     = upload_tensor(p + "ssm_dt.bias", d);
                L.ssm_norm   = upload_tensor(p + "ssm_norm.weight", d);
                L.ssm_out    = upload_tensor(p + "ssm_out.weight", d, false, false); // Keep GDP readout at Q8_0!
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_conv_state, 3 * 16896 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_ssm_state,  24 * 128 * 64 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMemset(L.d_conv_state, 0, 3 * 16896 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMemset(L.d_ssm_state,  0, 24 * 128 * 64 * sizeof(float)));
            } else {
                L.wq = upload_tensor(p + "attn_q.weight", d, false, false);
                L.wk = upload_tensor(p + "attn_k.weight", d, false, false);
                L.wv = upload_tensor(p + "attn_v.weight", d, false, false);
                L.wo = upload_tensor(p + "attn_output.weight", d, false, false);
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_k_cache, (size_t)max_ctx * 256 * sizeof(half)));
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_v_cache, (size_t)max_ctx * 256 * sizeof(half)));
            }

            if (L.is_dense_ffn) {
                L.ffn_norm     = upload_tensor(p + "ffn_norm.weight", d);
                L.ffn_wr_read  = upload_tensor(p + "ffn_wide_res_read.weight", d);
                L.ffn_wr_write = upload_tensor(p + "ffn_wide_res_write.weight", d);
                L.ffn_wr_ret   = upload_tensor(p + "ffn_wide_res_retention.weight", d);
                L.ffn_up       = upload_tensor(p + "ffn_up.weight", d);
                L.ffn_down     = upload_tensor(p + "ffn_down.weight", d);
            } else if (L.is_moe) {
                L.ffn_norm        = upload_tensor(p + "ffn_norm.weight", d);
                L.ffn_wr_read     = upload_tensor(p + "ffn_wide_res_read.weight", d);
                L.ffn_wr_write    = upload_tensor(p + "ffn_wide_res_write.weight", d);
                L.ffn_wr_ret      = upload_tensor(p + "ffn_wide_res_retention.weight", d);
                L.ffn_sc_norm     = upload_tensor(p + "ffn_shortcut_norm.weight", d);
                L.ffn_sc_wr_read  = upload_tensor(p + "ffn_shortcut_wide_res_read.weight", d);
                L.ffn_gate_inp    = upload_f32_as_f16(p + "ffn_gate_inp.weight", d);
                L.exp_probs_b     = upload_tensor(p + "exp_probs_b.bias", d);
                L.ffn_routed_down = upload_tensor(p + "ffn_routed_down.weight", d, false, false); // Keep latent MoE bottleneck at Q8_0!
                L.ffn_routed_norm = upload_tensor(p + "ffn_routed_norm.weight", d);
                L.ffn_routed_up   = upload_tensor(p + "ffn_routed_up.weight", d, false, false);
                L.ffn_up_shexp    = upload_tensor(p + "ffn_up_shexp.weight", d);
                L.ffn_down_shexp  = upload_tensor(p + "ffn_down_shexp.weight", d);
            }
        }

        // Pass 2: Load all 56 YogoLattice E8-16bit MoE tensors (prefer co-locating with layer's GPU!)
        printf("[YogoEngine] Loading 56 YogoLattice E8-16bit MoE tensors...\n");
        int g0_vram = 0, g0_pcie = 0, g1_vram = 0, g1_pcie = 0;
        for (int il = 0; il < c.n_layer; ++il) {
            auto& L = layers[il];
            if (!L.is_moe) continue;
            std::string p = "blk." + std::to_string(il) + ".";
            load_e8_pair(p + "ffn_up_exps.weight", p + "ffn_down_exps.weight", L.dev, L.up_exps, L.down_exps);
            if (L.up_exps.dev == 0) { if (L.up_exps.in_pcie) g0_pcie += 2; else g0_vram += 2; }
            else                    { if (L.up_exps.in_pcie) g1_pcie += 2; else g1_vram += 2; }
        }

        printf("[YogoEngine] READY! E8 MoE: %d/56 in VRAM (%.2f GiB) | %d/56 in PCIe RAM (%.2f GiB) [GPU0: %dv/%dp | GPU1: %dv/%dp]\n",
               vram_e8_count, vram_e8_bytes / (1024.0*1024.0*1024.0),
               pcie_e8_count, pcie_e8_bytes / (1024.0*1024.0*1024.0),
               g0_vram, g0_pcie, g1_vram, g1_pcie);
        // Pass 3: Allocate 8-slot Zero-Recompute VRAM GDP-SSM State Rings ONLY when --bench-spec is enabled (saves 250 MB VRAM for 64K-128K KV cache!)
        if (alloc_spec_ring) {
            for (int il = 0; il < c.n_layer; ++il) {
                auto& L = layers[il];
                if (!L.is_gdp) continue;
                cudaSetDevice(L.dev);
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_conv_ckpt, 8ULL * 3 * 16896 * sizeof(float)));
                YOGO_CUDA_CHECK(cudaMalloc(&L.d_ssm_ckpt,  8ULL * 24 * 128 * 64 * sizeof(float)));
            }
        }

        for (int d = 0; d < n_gpus; ++d) {
            size_t fr = 0, tot = 0;
            cudaSetDevice(d); cudaMemGetInfo(&fr, &tot);
            printf("[YogoEngine] GPU%d free VRAM after full load: %.2f GiB / %.2f GiB\n",
                   d, fr / (1024.0*1024.0*1024.0), tot / (1024.0*1024.0*1024.0));
        }
        return true;
    }

    struct StateSnapshot {
        std::vector<int> tokens;
        std::vector<std::vector<float>> conv_states;
        std::vector<std::vector<float>> ssm_states;
    };

    void save_state(StateSnapshot& snap, const std::vector<int>& toks) {
        snap.tokens = toks;
        snap.conv_states.resize(layers.size());
        snap.ssm_states.resize(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            auto& L = layers[il];
            if (!L.is_gdp) continue;
            cudaSetDevice(L.dev);
            snap.conv_states[il].resize(3 * 16896);
            snap.ssm_states[il].resize(24 * 128 * 64);
            cudaMemcpy(snap.conv_states[il].data(), L.d_conv_state, snap.conv_states[il].size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(snap.ssm_states[il].data(),  L.d_ssm_state,  snap.ssm_states[il].size()  * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    void restore_state(const StateSnapshot& snap) {
        for (size_t il = 0; il < layers.size(); ++il) {
            auto& L = layers[il];
            if (!L.is_gdp) continue;
            cudaSetDevice(L.dev);
            cudaMemcpy(L.d_conv_state, snap.conv_states[il].data(), snap.conv_states[il].size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(L.d_ssm_state,  snap.ssm_states[il].data(),  snap.ssm_states[il].size()  * sizeof(float), cudaMemcpyHostToDevice);
        }
    }

    // Ultra-fast 40-us ZERO-RECOMPUTE VRAM Ring Rollback to exact post-step `slot` in [0..7]!
    void restore_vram_ring(int slot) {
        for (size_t il = 0; il < layers.size(); ++il) {
            auto& L = layers[il];
            if (!L.is_gdp || !L.d_ssm_ckpt) continue;
            cudaSetDevice(L.dev);
            cudaMemcpyAsync(L.d_conv_state, L.d_conv_ckpt + (size_t)slot * 3 * 16896,
                            3 * 16896 * sizeof(float), cudaMemcpyDeviceToDevice, sc[L.dev].s_main);
            cudaMemcpyAsync(L.d_ssm_state,  L.d_ssm_ckpt  + (size_t)slot * 24 * 128 * 64,
                            24 * 128 * 64 * sizeof(float), cudaMemcpyDeviceToDevice, sc[L.dev].s_main);
        }
    }

    // Fast batched prefill (processes prompt in B=16 chunks -> 3.3x faster TTFT!)
    int prefill_batched(const std::vector<int>& toks, int start_pos, bool compute_last_logits = true) {
        int n = (int)toks.size();
        int last_tok = 0;
        for (int i = start_pos; i < n; ) {
            int rem = n - i;
            int chunk = std::min(rem, MAX_BATCH);
            bool is_last = (i + chunk == n);
            if (chunk == 1) {
                last_tok = forward_token(toks[i], i, is_last && compute_last_logits);
            } else {
                last_tok = forward_batch(toks.data() + i, chunk, i, nullptr, false, is_last && compute_last_logits);
            }
            i += chunk;
        }
        return last_tok;
    }

    // Zero-VRAM Prompt-Lookup / Context N-Gram Drafter (proposes up to K draft tokens in < 10 us!)
    static int propose_ngram_draft(const std::vector<int>& history, int max_k, int* out_draft) {
        int n = (int)history.size();
        if (n < 4) return 0;
        // Search longest matching n-gram (5, 4, 3 tokens) scanning backwards for most recent match!
        for (int ng = 5; ng >= 3; --ng) {
            if (n < ng + 1) continue;
            for (int pos = n - ng - 1; pos >= 0; --pos) {
                bool match = true;
                for (int j = 0; j < ng; ++j) {
                    if (history[pos + j] != history[n - ng + j]) { match = false; break; }
                }
                if (match) {
                    int k = 0;
                    while (k < max_k && pos + ng + k < n) {
                        out_draft[k] = history[pos + ng + k];
                        k++;
                    }
                    if (k >= 3) return k; // Only speculate when >= 3 high-confidence draft tokens exist!
                }
            }
        }
        return 0;
    }

    void reset_state() {
        for (auto& L : layers) {
            if (L.is_gdp) {
                cudaSetDevice(L.dev);
                cudaMemset(L.d_conv_state, 0, 3 * 16896 * sizeof(float));
                cudaMemset(L.d_ssm_state,  0, 24 * 128 * 64 * sizeof(float));
            }
        }
    }

    static void run_q8_gemv(const DeviceTensor& W, const float* d_x, int8_t* d_xq, float* d_xs, int32_t* d_xsum, float* d_y, cudaStream_t st) {
        int K = (int)W.ne0, M = (int)W.ne1;
        quant_x_q8_32_kernel<<<K / 32, 32, 0, st>>>(d_x, d_xq, d_xs, W.is_q4 ? d_xsum : nullptr, K);
        if (W.is_q4) {
            gemv_q4_0_soa_kernel<<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_xsum, d_y, M, K);
        } else {
            gemv_q8_0_soa_kernel<<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_y, M, K);
        }
    }

    static void run_q8_gemv_prequant(const DeviceTensor& W, const int8_t* d_xq, const float* d_xs, const int32_t* d_xsum, float* d_y, cudaStream_t st) {
        int K = (int)W.ne0, M = (int)W.ne1;
        if (W.is_q4) {
            gemv_q4_0_soa_kernel<<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_xsum, d_y, M, K);
        } else {
            gemv_q8_0_soa_kernel<<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_y, M, K);
        }
    }

    void launch_segment(int dev, int l_begin, int l_end, bool do_embed, bool do_lmhead) {
        const auto& c = model.cfg;
        const int D = c.n_embd; // 3072
        cudaSetDevice(dev);
        auto& S = sc[dev];
        cudaStream_t sm = S.s_main;
        cudaStream_t se = S.s_moe;

        if (do_embed) {
            embed_init_streams_q8_0_kernel<<<(D + 255) / 256, 256, 0, sm>>>(
                (const BlockQ8_0*)tok_embd.ptr, S.d_streams_a, S.d_step_tok, D, c.n_streams);
        }

        for (int il = l_begin; il <= l_end; ++il) {
            const auto& L = layers[il];

            // ---- CONCURRENT BRANCH: Launch Routed YogoLattice E8 MoE on s_moe from streams_pre! ----
            if (L.is_moe) {
                // Record event on s_main so s_moe knows streams_a (streams_pre) is ready!
                cudaEventRecord(S.ev_pre, sm);
                cudaStreamWaitEvent(se, S.ev_pre, 0);

                // Read pre-mixer shortcut x_sc on layer's GPU `dev` (s_moe)
                wide_read_rmsnorm_kernel<<<1, 256, 0, se>>>(
                    S.d_streams_a, (const float*)L.ffn_sc_wr_read.ptr, (const float*)L.ffn_sc_norm.ptr,
                    S.d_x_sc, D, c.n_streams, c.rms_eps);

                // Router logits (FP16) + routed_down
                gemv_f16_kernel<<<(c.n_expert + 3) / 4, 128, 0, se>>>((const half*)L.ffn_gate_inp.ptr, S.d_x_sc, S.d_router_logits, c.n_expert, D);
                run_q8_gemv(L.ffn_routed_down, S.d_x_sc, S.d_xq_moe, S.d_xs_moe, S.d_xsum_moe, S.d_z_in, se);
                router_topk10_sigmoid_kernel<<<1, 256, 0, se>>>(
                    S.d_router_logits, (const float*)L.exp_probs_b.ptr, S.d_exp_ids, S.d_exp_weights,
                    c.n_expert, c.n_expert_used, c.expert_weights_scale, c.expert_weights_norm);

                // Co-located E8 MoE on SAME GPU `dev` (VRAM or GPU0 PCIe 4.0 x16)!
                e8_fwht_quant_kernel<<<1, 256, (768 + 8) * sizeof(float), se>>>(
                    S.d_z_in, S.d_e8_xi8, S.d_e8_xsc, 768);
                size_t smem_up = (768 / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
                e8_gemv_shared_kernel<<<dim3((4096 + 15) / 16, 10), 128, smem_up, se>>>(
                    S.d_e8_xi8, S.d_e8_xsc, L.up_exps.d_q0, L.up_exps.d_s256,
                    S.d_exp_ids, S.d_e8_up_rot, 4096, 768, 1);
                e8_ifwht_relu2_fwht_quant_fused_kernel<<<10, 256, (4096 + 8) * sizeof(float), se>>>(
                    S.d_e8_up_rot, S.d_e8_xi8, S.d_e8_xsc, 4096);
                size_t smem_dn = (4096 / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
                e8_gemv_shared_kernel<<<dim3((768 + 15) / 16, 10), 128, smem_dn, se>>>(
                    S.d_e8_xi8, S.d_e8_xsc, L.down_exps.d_q0, L.down_exps.d_s256,
                    S.d_exp_ids, S.d_e8_down_rot, 768, 4096, 10);
                e8_weighted_reduce_ifwht_rmsnorm_fused_kernel<<<1, 256, (768 + 8) * sizeof(float), se>>>(
                    S.d_e8_down_rot, S.d_exp_weights, (const float*)L.ffn_routed_norm.ptr,
                    S.d_z_out, 10, 768, c.rms_eps);

                // Up-project z_out [768] -> u_routed [3072] on s_moe!
                run_q8_gemv(L.ffn_routed_up, S.d_z_out, S.d_xq_moe, S.d_xs_moe, S.d_xsum_moe, S.d_u_routed, se);
                cudaEventRecord(S.ev_moe_done, se);
            }

            // ---- MAIN STREAM (s_main): Runs Mixer (GDP or NoPE MQA) + Shared Expert CONCURRENTLY! ----
            wide_read_rmsnorm_kernel<<<1, 256, 0, sm>>>(
                S.d_streams_a, (const float*)L.attn_wr_read.ptr, (const float*)L.attn_norm.ptr,
                S.d_x_mix, D, c.n_streams, c.rms_eps);

            quant_x_q8_32_kernel<<<D / 32, 32, 0, sm>>>(S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, D);

            if (L.is_gdp) {
                // Q [3072], K [9216], V [4608] directly into contiguous S.d_qkv [16896]!
                run_q8_gemv_prequant(L.wq, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv, sm);
                run_q8_gemv_prequant(L.wk, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072, sm);
                run_q8_gemv_prequant(L.wv, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072 + 9216, sm);
                run_q8_gemv_prequant(L.wqkv_gate, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_z_gate, sm);

                gemv_bf16_kernel<<<(24 + 3) / 4, 128, 0, sm>>>((const __nv_bfloat16*)L.ssm_alpha.ptr, S.d_x_mix, S.d_alpha, 24, D);
                gemv_bf16_kernel<<<(72 + 3) / 4, 128, 0, sm>>>((const __nv_bfloat16*)L.ssm_beta.ptr,  S.d_x_mix, S.d_beta,  72, D);

                gdp_conv_silu_kernel<<<(16896 + 255) / 256, 256, 0, sm>>>(
                    S.d_qkv, L.d_conv_state, (const float*)L.ssm_conv1d.ptr, S.d_conv_out, 16896);

                gdp_householder_step_kernel<<<24, 64, 0, sm>>>(
                    S.d_conv_out, S.d_alpha, S.d_beta,
                    (const float*)L.ssm_a.ptr, (const float*)L.ssm_dt.ptr,
                    S.d_z_gate, (const float*)L.ssm_norm.ptr,
                    L.d_ssm_state, S.d_gdp_u, 24, 128, 64, 3, c.rms_eps);

                run_q8_gemv(L.ssm_out, S.d_gdp_u, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_mix, sm);
            } else {
                // NoPE MQA (16 Q heads, 1 KV head, D=256)
                run_q8_gemv_prequant(L.wq, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_q_mqa, sm);
                run_q8_gemv_prequant(L.wk, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_k_mqa, sm);
                run_q8_gemv_prequant(L.wv, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_v_mqa, sm);
                kv_store_f16_kernel<<<1, 256, 0, sm>>>(S.d_k_mqa, S.d_v_mqa, L.d_k_cache, L.d_v_cache, S.d_step_pos, 256);
                nope_mqa_decode_kernel<<<16, 256, 0, sm>>>(
                    S.d_q_mqa, L.d_k_cache, L.d_v_cache, S.d_attn_out, S.d_step_pos, 1.0f / 16.0f);
                run_q8_gemv(L.wo, S.d_attn_out, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_mix, sm);
            }

            // Write mixer update -> streams_mid (d_streams_b)
            wide_write_kernel<<<(D + 255) / 256, 256, 0, sm>>>(
                S.d_streams_a, S.d_u_mix,
                (const float*)L.attn_wr_write.ptr, (const float*)L.attn_wr_ret.ptr,
                S.d_streams_b, D, c.n_streams, c.max_forget);

            if (L.is_dense_ffn) {
                wide_read_rmsnorm_kernel<<<1, 256, 0, sm>>>(
                    S.d_streams_b, (const float*)L.ffn_wr_read.ptr, (const float*)L.ffn_norm.ptr,
                    S.d_x_ffn, D, c.n_streams, c.rms_eps);
                run_q8_gemv(L.ffn_up, S.d_x_ffn, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_ffn_mid, sm);
                clamped_relu2_kernel<<<(12288 + 255) / 256, 256, 0, sm>>>(S.d_ffn_mid, 12288, c.relu_sqr_clamp);
                run_q8_gemv(L.ffn_down, S.d_ffn_mid, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_shared, sm);
                wide_write_kernel<<<(D + 255) / 256, 256, 0, sm>>>(
                    S.d_streams_b, S.d_u_shared,
                    (const float*)L.ffn_wr_write.ptr, (const float*)L.ffn_wr_ret.ptr,
                    S.d_streams_a, D, c.n_streams, c.max_forget);
            } else if (L.is_moe) {
                // Shared expert on post-mixer stream (runs while s_moe finishes E8 routed MoE!)
                wide_read_rmsnorm_kernel<<<1, 256, 0, sm>>>(
                    S.d_streams_b, (const float*)L.ffn_wr_read.ptr, (const float*)L.ffn_norm.ptr,
                    S.d_x_ffn, D, c.n_streams, c.rms_eps);
                run_q8_gemv(L.ffn_up_shexp, S.d_x_ffn, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_ffn_mid, sm);
                clamped_relu2_kernel<<<(4096 + 255) / 256, 256, 0, sm>>>(S.d_ffn_mid, 4096, c.relu_sqr_clamp);
                run_q8_gemv(L.ffn_down_shexp, S.d_ffn_mid, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_shared, sm);

                // JOIN concurrent E8 MoE stream!
                cudaStreamWaitEvent(sm, S.ev_moe_done, 0);
                vec_add_kernel<<<(D + 255) / 256, 256, 0, sm>>>(S.d_u_shared, S.d_u_routed, S.d_u_shared, D);
                wide_write_kernel<<<(D + 255) / 256, 256, 0, sm>>>(
                    S.d_streams_b, S.d_u_shared,
                    (const float*)L.ffn_wr_write.ptr, (const float*)L.ffn_wr_ret.ptr,
                    S.d_streams_a, D, c.n_streams, c.max_forget);
            } else {
                // Mixer-only block: swap streams_b -> streams_a
                cudaMemcpyAsync(S.d_streams_a, S.d_streams_b, (size_t)c.n_streams * D * sizeof(float), cudaMemcpyDeviceToDevice, sm);
            }
        }

        if (do_lmhead) {
            wide_read_rmsnorm_kernel<<<1, 256, 0, sm>>>(
                S.d_streams_a, (const float*)wide_res_readout.ptr, (const float*)output_norm.ptr,
                S.d_x_mix, D, c.n_streams, c.rms_eps);
            run_q8_gemv(output_w, S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_logits, sm);
            top32_f32_kernel<<<1, 1024, 0, sm>>>(S.d_logits, S.d_top_vals, S.d_top_ids, c.n_vocab);
        }
    }

    cudaGraphExec_t capture_single_gpu_graph(int dev, int l_begin, int l_end, bool do_embed, bool do_lmhead) {
        cudaSetDevice(dev);
        cudaStreamSynchronize(sc[dev].s_main);
        cudaStreamSynchronize(sc[dev].s_moe);
        cudaGraph_t g = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(sc[dev].s_main, cudaStreamCaptureModeRelaxed);
        if (ce != cudaSuccess) return nullptr;
        launch_segment(dev, l_begin, l_end, do_embed, do_lmhead);
        ce = cudaStreamEndCapture(sc[dev].s_main, &g);
        if (ce != cudaSuccess || g == nullptr) {
            printf("[YogoEngine] GPU%d graph capture failed (%s)\n", dev, cudaGetErrorString(ce));
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
        YOGO_CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        cudaGraphDestroy(g);
        return exec;
    }

    // Micro-profile a single VRAM layer (il=5 on GPU0) + LM Head (output_w) to the microsecond!
    void micro_profile_layer(int il) {
        const auto& c = model.cfg;
        const int D = c.n_embd;
        const auto& L = layers[il];
        int d = L.dev;
        cudaSetDevice(d);
        auto& S = sc[d];
        cudaStream_t sm = S.s_main;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto time_us = [&](auto fn, int iters = 20) -> float {
            for (int i = 0; i < 3; ++i) fn();
            cudaStreamSynchronize(sm);
            cudaEventRecord(e0, sm);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, sm);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            return (ms * 1000.0f) / iters;
        };

        float t_qkv = time_us([&]() {
            quant_x_q8_32_kernel<<<D / 32, 32, 0, sm>>>(S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, D);
            run_q8_gemv_prequant(L.wq, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv, sm);
            run_q8_gemv_prequant(L.wk, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072, sm);
            run_q8_gemv_prequant(L.wv, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072 + 9216, sm);
            run_q8_gemv_prequant(L.wqkv_gate, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_z_gate, sm);
        });
        float t_gdp = time_us([&]() {
            gdp_conv_silu_kernel<<<(16896 + 255) / 256, 256, 0, sm>>>(S.d_qkv, L.d_conv_state, (const float*)L.ssm_conv1d.ptr, S.d_conv_out, 16896);
            gdp_householder_step_kernel<<<24, 64, 0, sm>>>(S.d_conv_out, S.d_alpha, S.d_beta, (const float*)L.ssm_a.ptr, (const float*)L.ssm_dt.ptr, S.d_z_gate, (const float*)L.ssm_norm.ptr, L.d_ssm_state, S.d_gdp_u, 24, 128, 64, 3, c.rms_eps);
            run_q8_gemv(L.ssm_out, S.d_gdp_u, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_mix, sm);
        });
        float t_shexp = time_us([&]() {
            run_q8_gemv(L.ffn_up_shexp, S.d_x_ffn, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_ffn_mid, sm);
            clamped_relu2_kernel<<<(4096 + 255) / 256, 256, 0, sm>>>(S.d_ffn_mid, 4096, c.relu_sqr_clamp);
            run_q8_gemv(L.ffn_down_shexp, S.d_ffn_mid, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_shared, sm);
        });
        float t_router = time_us([&]() {
            gemv_f16_kernel<<<(c.n_expert + 3) / 4, 128, 0, sm>>>((const half*)L.ffn_gate_inp.ptr, S.d_x_sc, S.d_router_logits, c.n_expert, D);
            run_q8_gemv(L.ffn_routed_down, S.d_x_sc, S.d_xq_moe, S.d_xs_moe, S.d_xsum_moe, S.d_z_in, sm);
            router_topk10_sigmoid_kernel<<<1, 256, 0, sm>>>(S.d_router_logits, (const float*)L.exp_probs_b.ptr, S.d_exp_ids, S.d_exp_weights, c.n_expert, c.n_expert_used, c.expert_weights_scale, c.expert_weights_norm);
        });
        float t_e8_up = time_us([&]() {
            size_t smem_up = (768 / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
            e8_gemv_shared_kernel<<<dim3((4096 + 15) / 16, 10), 128, smem_up, sm>>>(S.d_e8_xi8, S.d_e8_xsc, L.up_exps.d_q0, L.up_exps.d_s256, S.d_exp_ids, S.d_e8_up_rot, 4096, 768, 1);
        });
        float t_e8_act = time_us([&]() {
            e8_ifwht_relu2_fwht_quant_fused_kernel<<<10, 256, (4096 + 8) * sizeof(float), sm>>>(S.d_e8_up_rot, S.d_e8_xi8, S.d_e8_xsc, 4096);
        });
        float t_e8_dn = time_us([&]() {
            size_t smem_dn = (4096 / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
            e8_gemv_shared_kernel<<<dim3((768 + 15) / 16, 10), 128, smem_dn, sm>>>(S.d_e8_xi8, S.d_e8_xsc, L.down_exps.d_q0, L.down_exps.d_s256, S.d_exp_ids, S.d_e8_down_rot, 768, 4096, 10);
        });
        float t_lm = 0.0f;
        if (d == 0) {
            t_lm = time_us([&]() {
                run_q8_gemv(output_w, S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_logits, sm);
                argmax_f32_kernel<<<1, 1024, 0, sm>>>(S.d_logits, S.d_argmax, c.n_vocab);
            });
        }
        printf("[MicroProfile L%d GPU%d] QKV+G: %.0f us | GDP+Out: %.0f us | ShExp: %.0f us | Router: %.0f us | E8_up: %.0f us | E8_act: %.0f us | E8_dn: %.0f us | LMHead: %.0f us\n",
               il, d, t_qkv, t_gdp, t_shexp, t_router, t_e8_up, t_e8_act, t_e8_dn, t_lm);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // Forward 1 token at position `pos` -> returns argmax next token ID (with 3 Single-GPU CUDA Graphs!)
    int forward_token(int token_id, int pos, bool compute_logits = true) {
        (void)compute_logits;
        const auto& c = model.cfg;
        const size_t stream_bytes = (size_t)c.n_streams * c.n_embd * sizeof(float);
        for (int d = 0; d < n_gpus; ++d) {
            *sc[d].h_step_tok = token_id;
            *sc[d].h_step_pos = pos;
            cudaSetDevice(d);
            cudaMemcpyAsync(sc[d].d_step_tok, sc[d].h_step_tok, sizeof(int), cudaMemcpyHostToDevice, sc[d].s_main);
            cudaMemcpyAsync(sc[d].d_step_pos, sc[d].h_step_pos, sizeof(int), cudaMemcpyHostToDevice, sc[d].s_main);
        }

        if (use_cuda_graph && g_part1 == nullptr && pos >= 1) {
            if (n_gpus == 2 && g1_start <= g1_end) {
                g_part1 = capture_single_gpu_graph(0, 0, g1_start - 1, true, false);
                g_part2 = capture_single_gpu_graph(1, g1_start, g1_end, false, false);
                g_part3 = capture_single_gpu_graph(0, g1_end + 1, c.n_layer - 1, false, true);
                if (g_part1 && g_part2 && g_part3) {
                    printf("[YogoEngine] Captured 3 Single-GPU CUDA Graphs (GPU0[0..%d] + GPU1[%d..%d] + GPU0[%d..39+LM])!\n",
                           g1_start - 1, g1_start, g1_end, g1_end + 1);
                } else {
                    use_cuda_graph = false;
                }
            } else {
                g_part1 = capture_single_gpu_graph(0, 0, c.n_layer - 1, true, true);
                if (g_part1) printf("[YogoEngine] Captured Single-GPU 40-Layer CUDA Graph!\n");
                else use_cuda_graph = false;
            }
        }

        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms_since = [](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };

        auto t0 = now();
        if (n_gpus == 2 && g1_start <= g1_end) {
            // Part 1: GPU0 layers [0 .. g1_start-1]
            cudaSetDevice(0);
            if (g_part1) cudaGraphLaunch(g_part1, sc[0].s_main);
            else launch_segment(0, 0, g1_start - 1, true, false);
            if (profile_mode) { cudaStreamSynchronize(sc[0].s_main); prof_p1_ms += ms_since(t0); t0 = now(); }

            // Transfer 36 KB wide-residual streams GPU0 -> GPU1 (using dedicated ev_p2p!)
            cudaEventRecord(sc[0].ev_p2p, sc[0].s_main);
            cudaSetDevice(1);
            cudaStreamWaitEvent(sc[1].s_main, sc[0].ev_p2p, 0);
            cudaMemcpyPeerAsync(sc[1].d_streams_a, 1, sc[0].d_streams_a, 0, stream_bytes, sc[1].s_main);
            if (profile_mode) { cudaStreamSynchronize(sc[1].s_main); prof_p2p1_ms += ms_since(t0); t0 = now(); }

            // Part 2: GPU1 layers [g1_start .. g1_end] (100% VRAM!)
            if (g_part2) cudaGraphLaunch(g_part2, sc[1].s_main);
            else launch_segment(1, g1_start, g1_end, false, false);
            if (profile_mode) { cudaStreamSynchronize(sc[1].s_main); prof_p2_ms += ms_since(t0); t0 = now(); }

            // Transfer 36 KB wide-residual streams GPU1 -> GPU0 (using dedicated ev_p2p!)
            cudaEventRecord(sc[1].ev_p2p, sc[1].s_main);
            cudaSetDevice(0);
            cudaStreamWaitEvent(sc[0].s_main, sc[1].ev_p2p, 0);
            cudaMemcpyPeerAsync(sc[0].d_streams_a, 0, sc[1].d_streams_a, 1, stream_bytes, sc[0].s_main);
            if (profile_mode) { cudaStreamSynchronize(sc[0].s_main); prof_p2p2_ms += ms_since(t0); t0 = now(); }

            // Part 3: GPU0 layers [g1_end+1 .. 39] + LM Head + Argmax
            if (g_part3) cudaGraphLaunch(g_part3, sc[0].s_main);
            else launch_segment(0, g1_end + 1, c.n_layer - 1, false, true);
            if (profile_mode) { cudaStreamSynchronize(sc[0].s_main); prof_p3_ms += ms_since(t0); prof_steps++; }
        } else {
            cudaSetDevice(0);
            if (g_part1) cudaGraphLaunch(g_part1, sc[0].s_main);
            else launch_segment(0, 0, c.n_layer - 1, true, true);
        }

        cudaSetDevice(0);
        YOGO_CUDA_CHECK(cudaMemcpyAsync(sc[0].h_top_vals, sc[0].d_top_vals, 32 * sizeof(float), cudaMemcpyDeviceToHost, sc[0].s_main));
        YOGO_CUDA_CHECK(cudaMemcpyAsync(sc[0].h_top_ids,  sc[0].d_top_ids,  32 * sizeof(int),   cudaMemcpyDeviceToHost, sc[0].s_main));
        YOGO_CUDA_CHECK(cudaStreamSynchronize(sc[0].s_main));

        // Return exact argmax by default; callers wanting temp/top-p use sample_top32()!
        int best = 0;
        for (int i = 1; i < 32; ++i) {
            if (sc[0].h_top_vals[i] > sc[0].h_top_vals[best]) best = i;
        }
        return sc[0].h_top_ids[best];
    }

    static void run_gemm_batch_prequant(const DeviceTensor& W, const int8_t* d_xq, const float* d_xs, const int32_t* d_xsum, float* d_y, int B, int stride_y, cudaStream_t st) {
        int K = (int)W.ne0, M = (int)W.ne1;
        if (W.is_q4) {
            if (B <= 4)      gemm_q4_0_soa_batch_kernel<4> <<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_xsum, d_y, M, K, B, stride_y);
            else if (B <= 8) gemm_q4_0_soa_batch_kernel<8> <<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_xsum, d_y, M, K, B, stride_y);
            else             gemm_q4_0_soa_batch_kernel<16><<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_xsum, d_y, M, K, B, stride_y);
        } else {
            if (B <= 4)      gemm_q8_0_soa_batch_kernel<4> <<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_y, M, K, B, stride_y);
            else if (B <= 8) gemm_q8_0_soa_batch_kernel<8> <<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_y, M, K, B, stride_y);
            else             gemm_q8_0_soa_batch_kernel<16><<<(M + 3) / 4, 128, 0, st>>>((const uint4*)W.ptr, (const half*)W.ptr_s, d_xq, d_xs, d_y, M, K, B, stride_y);
        }
    }

    static void run_gemm_batch(const DeviceTensor& W, const float* d_x, int8_t* d_xq, float* d_xs, int32_t* d_xsum, float* d_y, int B, cudaStream_t st) {
        int K = (int)W.ne0, M = (int)W.ne1;
        quant_x_q8_32_batch_kernel<<<dim3(K / 32, B), 32, 0, st>>>(d_x, d_xq, d_xs, W.is_q4 ? d_xsum : nullptr, K);
        run_gemm_batch_prequant(W, d_xq, d_xs, d_xsum, d_y, B, M, st);
    }

    void launch_segment_batch(int dev, int l_begin, int l_end, int B, int pos0, bool do_embed, bool do_lmhead, bool all_logits, bool save_ring) {
        const auto& c = model.cfg;
        const int D = c.n_embd;
        cudaSetDevice(dev);
        auto& S = sc[dev];
        cudaStream_t sm = S.s_main;
        cudaStream_t se = S.s_moe;

        if (do_embed) {
            embed_init_streams_batch_kernel<<<dim3((D + 255) / 256, B), 256, 0, sm>>>(
                (const BlockQ8_0*)tok_embd.ptr, S.d_streams_a, S.d_step_tok, D, c.n_streams);
        }

        for (int il = l_begin; il <= l_end; ++il) {
            const auto& L = layers[il];

            if (L.is_moe) {
                cudaEventRecord(S.ev_pre, sm);
                cudaStreamWaitEvent(se, S.ev_pre, 0);

                wide_read_rmsnorm_batch_kernel<<<B, 256, 0, se>>>(
                    S.d_streams_a, (const float*)L.ffn_sc_wr_read.ptr, (const float*)L.ffn_sc_norm.ptr,
                    S.d_x_sc, D, c.n_streams, c.rms_eps);

                gemm_f16_batch_kernel<<<(c.n_expert + 3) / 4, 128, 0, se>>>((const half*)L.ffn_gate_inp.ptr, S.d_x_sc, S.d_router_logits, c.n_expert, D, B);
                run_gemm_batch(L.ffn_routed_down, S.d_x_sc, S.d_xq_moe, S.d_xs_moe, S.d_xsum_moe, S.d_z_in, B, se);
                router_topk10_batch_kernel<<<B, 256, 0, se>>>(
                    S.d_router_logits, (const float*)L.exp_probs_b.ptr, S.d_exp_ids, S.d_exp_weights,
                    c.n_expert, c.n_expert_used, c.expert_weights_scale, c.expert_weights_norm);

                // Group B * 10 (tok, slot) pairs by unique expert ID on GPU!
                e8_build_expert_groups_kernel<<<1, 1, 0, se>>>(
                    S.d_exp_ids, S.d_unique_eids, S.d_group_off, S.d_group_pairs, S.d_n_unique, B * 10);

                e8_fwht_quant_kernel<<<B, 256, (768 + 8) * sizeof(float), se>>>(
                    S.d_z_in, S.d_e8_xi8, S.d_e8_xsc, 768);
                e8_gemm_grouped_shared_kernel<<<dim3((4096 + 15) / 16, B * 10), 128, 0, se>>>(
                    S.d_e8_xi8, S.d_e8_xsc, L.up_exps.d_q0, L.up_exps.d_s256,
                    S.d_unique_eids, S.d_group_off, S.d_group_pairs, S.d_n_unique, S.d_e8_up_rot, 4096, 768, true);
                e8_ifwht_relu2_fwht_quant_fused_kernel<<<B * 10, 256, (4096 + 8) * sizeof(float), se>>>(
                    S.d_e8_up_rot, S.d_e8_xi8, S.d_e8_xsc, 4096);
                e8_gemm_grouped_shared_kernel<<<dim3((768 + 15) / 16, B * 10), 128, 0, se>>>(
                    S.d_e8_xi8, S.d_e8_xsc, L.down_exps.d_q0, L.down_exps.d_s256,
                    S.d_unique_eids, S.d_group_off, S.d_group_pairs, S.d_n_unique, S.d_e8_down_rot, 768, 4096, false);
                e8_weighted_reduce_batch_kernel<<<B, 256, (768 + 8) * sizeof(float), se>>>(
                    S.d_e8_down_rot, S.d_exp_weights, (const float*)L.ffn_routed_norm.ptr,
                    S.d_z_out, 10, 768, c.rms_eps);
                run_gemm_batch(L.ffn_routed_up, S.d_z_out, S.d_xq_moe, S.d_xs_moe, S.d_xsum_moe, S.d_u_routed, B, se);
                cudaEventRecord(S.ev_moe_done, se);
            }

            wide_read_rmsnorm_batch_kernel<<<B, 256, 0, sm>>>(
                S.d_streams_a, (const float*)L.attn_wr_read.ptr, (const float*)L.attn_norm.ptr,
                S.d_x_mix, D, c.n_streams, c.rms_eps);
            quant_x_q8_32_batch_kernel<<<dim3(D / 32, B), 32, 0, sm>>>(S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, D);

            if (L.is_gdp) {
                run_gemm_batch_prequant(L.wq, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv,                B, 16896, sm);
                run_gemm_batch_prequant(L.wk, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072,         B, 16896, sm);
                run_gemm_batch_prequant(L.wv, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_qkv + 3072 + 9216,  B, 16896, sm);
                run_gemm_batch_prequant(L.wqkv_gate, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_z_gate,      B, 1536,  sm);

                gemm_bf16_batch_kernel<<<(24 + 3) / 4, 128, 0, sm>>>((const __nv_bfloat16*)L.ssm_alpha.ptr, S.d_x_mix, S.d_alpha, 24, D, B);
                gemm_bf16_batch_kernel<<<(72 + 3) / 4, 128, 0, sm>>>((const __nv_bfloat16*)L.ssm_beta.ptr,  S.d_x_mix, S.d_beta,  72, D, B);

                gdp_conv_silu_batch_kernel<<<(16896 + 255) / 256, 256, 0, sm>>>(
                    S.d_qkv, L.d_conv_state, (const float*)L.ssm_conv1d.ptr, S.d_conv_out,
                    save_ring ? L.d_conv_ckpt : nullptr, 16896, B);
                gdp_householder_batch_kernel<<<24, 64, 0, sm>>>(
                    S.d_conv_out, S.d_alpha, S.d_beta,
                    (const float*)L.ssm_a.ptr, (const float*)L.ssm_dt.ptr,
                    S.d_z_gate, (const float*)L.ssm_norm.ptr,
                    L.d_ssm_state, S.d_gdp_u,
                    save_ring ? L.d_ssm_ckpt : nullptr, 24, 128, 64, 3, c.rms_eps, B);
                run_gemm_batch(L.ssm_out, S.d_gdp_u, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_mix, B, sm);
            } else {
                run_gemm_batch_prequant(L.wq, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_q_mqa, B, 4096, sm);
                run_gemm_batch_prequant(L.wk, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_k_mqa, B, 256,  sm);
                run_gemm_batch_prequant(L.wv, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_v_mqa, B, 256,  sm);
                kv_store_f16_batch_kernel<<<B, 256, 0, sm>>>(S.d_k_mqa, S.d_v_mqa, L.d_k_cache, L.d_v_cache, pos0, 256);
                nope_mqa_batch_kernel<<<dim3(16, B), 256, 0, sm>>>(S.d_q_mqa, L.d_k_cache, L.d_v_cache, S.d_attn_out, pos0, 1.0f / 16.0f);
                run_gemm_batch(L.wo, S.d_attn_out, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_mix, B, sm);
            }

            wide_write_batch_kernel<<<dim3((D + 255) / 256, B), 256, 0, sm>>>(
                S.d_streams_a, S.d_u_mix,
                (const float*)L.attn_wr_write.ptr, (const float*)L.attn_wr_ret.ptr,
                S.d_streams_b, D, c.n_streams, c.max_forget);

            if (L.is_dense_ffn) {
                wide_read_rmsnorm_batch_kernel<<<B, 256, 0, sm>>>(
                    S.d_streams_b, (const float*)L.ffn_wr_read.ptr, (const float*)L.ffn_norm.ptr,
                    S.d_x_ffn, D, c.n_streams, c.rms_eps);
                run_gemm_batch(L.ffn_up, S.d_x_ffn, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_ffn_mid, B, sm);
                clamped_relu2_kernel<<<(B * 12288 + 255) / 256, 256, 0, sm>>>(S.d_ffn_mid, B * 12288, c.relu_sqr_clamp);
                run_gemm_batch(L.ffn_down, S.d_ffn_mid, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_shared, B, sm);
                wide_write_batch_kernel<<<dim3((D + 255) / 256, B), 256, 0, sm>>>(
                    S.d_streams_b, S.d_u_shared,
                    (const float*)L.ffn_wr_write.ptr, (const float*)L.ffn_wr_ret.ptr,
                    S.d_streams_a, D, c.n_streams, c.max_forget);
            } else if (L.is_moe) {
                wide_read_rmsnorm_batch_kernel<<<B, 256, 0, sm>>>(
                    S.d_streams_b, (const float*)L.ffn_wr_read.ptr, (const float*)L.ffn_norm.ptr,
                    S.d_x_ffn, D, c.n_streams, c.rms_eps);
                run_gemm_batch(L.ffn_up_shexp, S.d_x_ffn, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_ffn_mid, B, sm);
                clamped_relu2_kernel<<<(B * 4096 + 255) / 256, 256, 0, sm>>>(S.d_ffn_mid, B * 4096, c.relu_sqr_clamp);
                run_gemm_batch(L.ffn_down_shexp, S.d_ffn_mid, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_u_shared, B, sm);

                cudaStreamWaitEvent(sm, S.ev_moe_done, 0);
                vec_add_kernel<<<(B * D + 255) / 256, 256, 0, sm>>>(S.d_u_shared, S.d_u_routed, S.d_u_shared, B * D);
                wide_write_batch_kernel<<<dim3((D + 255) / 256, B), 256, 0, sm>>>(
                    S.d_streams_b, S.d_u_shared,
                    (const float*)L.ffn_wr_write.ptr, (const float*)L.ffn_wr_ret.ptr,
                    S.d_streams_a, D, c.n_streams, c.max_forget);
            } else {
                cudaMemcpyAsync(S.d_streams_a, S.d_streams_b, (size_t)B * c.n_streams * D * sizeof(float), cudaMemcpyDeviceToDevice, sm);
            }
        }

        if (do_lmhead) {
            if (all_logits) {
                wide_read_rmsnorm_batch_kernel<<<B, 256, 0, sm>>>(
                    S.d_streams_a, (const float*)wide_res_readout.ptr, (const float*)output_norm.ptr,
                    S.d_x_mix, D, c.n_streams, c.rms_eps);
                run_gemm_batch(output_w, S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_logits, B, sm);
                argmax_batch_f32_kernel<<<B, 1024, 0, sm>>>(S.d_logits, S.d_batch_argmax, c.n_vocab);
            } else {
                // Only compute logits + top32 for the LAST token (B-1) — ideal for fast batched prefill!
                const float* last_stream = S.d_streams_a + (size_t)(B - 1) * c.n_streams * D;
                wide_read_rmsnorm_kernel<<<1, 256, 0, sm>>>(
                    last_stream, (const float*)wide_res_readout.ptr, (const float*)output_norm.ptr,
                    S.d_x_mix, D, c.n_streams, c.rms_eps);
                run_q8_gemv(output_w, S.d_x_mix, S.d_xq_main, S.d_xs_main, S.d_xsum_main, S.d_logits, sm);
                top32_f32_kernel<<<1, 1024, 0, sm>>>(S.d_logits, S.d_top_vals, S.d_top_ids, c.n_vocab);
            }
        }
    }

    // Forward B tokens [pos0 .. pos0 + B - 1] simultaneously with Unique-Expert-Grouped E8-16bit!
    // If all_logits=true, fills out_argmax[0..B-1] (for speculative verification!).
    // If all_logits=false & compute_last_logits=true, computes top32 for token B-1 (for fast prefill!).
    int forward_batch(const int* toks, int B, int pos0, int* out_argmax = nullptr, bool all_logits = false, bool compute_last_logits = true) {
        if (B == 1 && !all_logits) {
            int r = forward_token(toks[0], pos0, compute_last_logits);
            if (out_argmax) out_argmax[0] = r;
            return r;
        }
        const auto& c = model.cfg;
        const size_t stream_bytes = (size_t)B * c.n_streams * c.n_embd * sizeof(float);
        memcpy(sc[0].h_step_tok, toks, (size_t)B * sizeof(int));
        cudaSetDevice(0);
        cudaMemcpyAsync(sc[0].d_step_tok, sc[0].h_step_tok, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, sc[0].s_main);

        bool do_lm = all_logits || compute_last_logits;
        bool save_ring = all_logits; // Snapshot all 32 GDP layers' 8-slot VRAM rings on speculative verify passes!
        if (n_gpus == 2 && g1_start <= g1_end) {
            launch_segment_batch(0, 0, g1_start - 1, B, pos0, true, false, false, save_ring);
            cudaEventRecord(sc[0].ev_p2p, sc[0].s_main);
            cudaSetDevice(1);
            cudaStreamWaitEvent(sc[1].s_main, sc[0].ev_p2p, 0);
            cudaMemcpyPeerAsync(sc[1].d_streams_a, 1, sc[0].d_streams_a, 0, stream_bytes, sc[1].s_main);
            launch_segment_batch(1, g1_start, g1_end, B, pos0, false, false, false, save_ring);
            cudaEventRecord(sc[1].ev_p2p, sc[1].s_main);
            cudaSetDevice(0);
            cudaStreamWaitEvent(sc[0].s_main, sc[1].ev_p2p, 0);
            cudaMemcpyPeerAsync(sc[0].d_streams_a, 0, sc[1].d_streams_a, 1, stream_bytes, sc[0].s_main);
            launch_segment_batch(0, g1_end + 1, c.n_layer - 1, B, pos0, false, do_lm, all_logits, save_ring);
        } else {
            launch_segment_batch(0, 0, c.n_layer - 1, B, pos0, true, do_lm, all_logits, save_ring);
        }

        cudaSetDevice(0);
        if (all_logits) {
            YOGO_CUDA_CHECK(cudaMemcpyAsync(sc[0].h_batch_argmax, sc[0].d_batch_argmax, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, sc[0].s_main));
            YOGO_CUDA_CHECK(cudaStreamSynchronize(sc[0].s_main));
            if (out_argmax) memcpy(out_argmax, sc[0].h_batch_argmax, (size_t)B * sizeof(int));
            return sc[0].h_batch_argmax[B - 1];
        } else if (compute_last_logits) {
            YOGO_CUDA_CHECK(cudaMemcpyAsync(sc[0].h_top_vals, sc[0].d_top_vals, 32 * sizeof(float), cudaMemcpyDeviceToHost, sc[0].s_main));
            YOGO_CUDA_CHECK(cudaMemcpyAsync(sc[0].h_top_ids,  sc[0].d_top_ids,  32 * sizeof(int),   cudaMemcpyDeviceToHost, sc[0].s_main));
            YOGO_CUDA_CHECK(cudaStreamSynchronize(sc[0].s_main));
            int best = 0;
            for (int i = 1; i < 32; ++i) if (sc[0].h_top_vals[i] > sc[0].h_top_vals[best]) best = i;
            if (out_argmax) out_argmax[0] = sc[0].h_top_ids[best];
            return sc[0].h_top_ids[best];
        } else {
            YOGO_CUDA_CHECK(cudaStreamSynchronize(sc[0].s_main));
            return 0;
        }
    }

    int sample_top32(float temperature, float top_p, const std::vector<int>& recent_tokens, std::mt19937& rng, float rep_penalty = 1.05f) const {
        std::pair<float, int> cands[32];
        for (int i = 0; i < 32; ++i) {
            float v = sc[0].h_top_vals[i];
            int id = sc[0].h_top_ids[i];
            if (rep_penalty > 1.0f && !recent_tokens.empty()) {
                for (int r : recent_tokens) {
                    if (r == id) { v = (v > 0) ? (v / rep_penalty) : (v * rep_penalty); break; }
                }
            }
            cands[i] = {v, id};
        }
        std::sort(cands, cands + 32, [](const auto& a, const auto& b) { return a.first > b.first; });
        if (temperature <= 1e-4f) return cands[0].second;

        float max_v = cands[0].first;
        float probs[32];
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            probs[i] = std::exp((cands[i].first - max_v) / temperature);
            sum += probs[i];
        }
        float inv = 1.0f / std::max(sum, 1e-12f);
        for (int i = 0; i < 32; ++i) probs[i] *= inv;

        // Top-P nucleus cutoff
        float cum = 0.0f;
        int cut = 32;
        for (int i = 0; i < 32; ++i) {
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
        std::uniform_real_distribution<float> dist(0.0f, cum);
        float r = dist(rng);
        float acc = 0.0f;
        for (int i = 0; i < cut; ++i) {
            acc += probs[i];
            if (r <= acc) return cands[i].second;
        }
        return cands[0].second;
    }
};

} // namespace yogo

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: yogo-engine.exe <nemochonk_shard1.gguf> <e8_dir> [--serve PORT] [--ctx N] [--bench N] [--prompt \"text\"] [--effort low|medium|high]\n");
        return 1;
    }
    std::string gguf = argv[1];
    std::string e8   = argv[2];
    int n_gen = 256;
    int serve_port = 0;
    int max_ctx = 4096;
    bool profile = false;
    bool no_graph = false;
    bool dense_q8 = false;
    bool bench_batch = false;
    bool bench_spec = false;
    std::string effort = "low";
    std::string api_key = "";
    bool bind_all = false;
    std::string prompt = "In C, explain what a use-after-free vulnerability is and show a 6-line vulnerable example.";
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--effort") == 0 && i + 1 < argc) effort = argv[++i];
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(argv[i], "--host-all") == 0) bind_all = true;
        else if (strcmp(argv[i], "--profile") == 0) profile = true;
        else if (strcmp(argv[i], "--no-graph") == 0) no_graph = true;
        else if (strcmp(argv[i], "--dense-q8") == 0) dense_q8 = true;
        else if (strcmp(argv[i], "--bench-batch") == 0) bench_batch = true;
        else if (strcmp(argv[i], "--bench-spec") == 0) bench_spec = true;
    }

    // Auto-dispatch Standard Transformer MoE (Qwen3-MoE / OLMoE) vs Hybrid GDP-SSM MoE (Mistral 5 / NemoChonk)
    {
        yogo::GGUFModel probe;
        if (!probe.load_gguf(gguf, false)) return 1;
        if (probe.cfg.arch == "qwen3moe" || probe.cfg.arch == "olmoe") {
            yogo::TransformerMoEEngine moe;
            auto t0 = std::chrono::steady_clock::now();
            if (!moe.init(gguf, e8, max_ctx)) return 1;
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[YogoEngine-MoE] Total load time: %.2fs | Context: %d\n\n", load_s, max_ctx);
            moe.run_bench(n_gen, prompt);
            return 0;
        }
    }

    yogo::YogoEngine eng;
    eng.profile_mode = profile;
    if (no_graph) eng.use_cuda_graph = false;
    if (dense_q8) eng.dense_q4 = false;
    if (bench_spec) eng.alloc_spec_ring = true;
    auto t0 = std::chrono::steady_clock::now();
    if (!eng.init(gguf, e8, max_ctx)) return 1;
    yogo::TekkenTokenizer tok;
    tok.init(&eng.model);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[YogoEngine] Total load time: %.2fs | BPE merges: %zu | Context: %d\n\n",
           load_s, eng.model.merge_ranks.size(), max_ctx);

    if (bench_batch) {
        // 1. Exactness verification: compare B=8 batched forward vs 8 sequential B=1 calls!
        std::vector<yogo::ChatMessage> msgs = {{"user", "In C, explain what a use-after-free vulnerability is and show a 6-line vulnerable example."}};
        std::vector<int> pids = tok.format_chat(msgs, "low");
        int test_B = 8;
        eng.reset_state();
        int seq_out[16] = {0}, bat_out[16] = {0};
        for (int i = 0; i < test_B; ++i) seq_out[i] = eng.forward_token(pids[i], i, true);
        eng.reset_state();
        eng.forward_batch(pids.data(), test_B, 0, bat_out, true, true);
        int matches = 0;
        for (int i = 0; i < test_B; ++i) if (seq_out[i] == bat_out[i]) matches++;
        printf("[YogoBatch Exactness] B=%d argmax match vs B=1 sequential: %d/%d\n", test_B, matches, test_B);

        // 2. Benchmark B = 1, 2, 4, 8, 16 verification (all_logits=true) & prefill (all_logits=false)!
        int bs_list[5] = {1, 2, 4, 8, 16};
        std::vector<int> dummy(128);
        for (int i = 0; i < 128; ++i) dummy[i] = pids[i % pids.size()];
        for (int bi = 0; bi < 5; ++bi) {
            int B = bs_list[bi];
            eng.reset_state();
            // Warmup
            eng.forward_batch(dummy.data(), B, 0, bat_out, true, true);
            eng.forward_batch(dummy.data() + B, B, B, bat_out, true, true);
            int iters = (B == 1) ? 16 : 8;
            auto tb0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                eng.forward_batch(dummy.data() + (it % 4) * B, B, 32 + it * B, bat_out, true, true);
            }
            double sec_v = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            double ms_step_v = (sec_v * 1000.0) / iters;
            double tok_s_v = (iters * B) / sec_v;

            auto tb1 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                eng.forward_batch(dummy.data() + (it % 4) * B, B, 32 + it * B, nullptr, false, false);
            }
            double sec_p = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb1).count();
            double tok_s_p = (iters * B) / sec_p;

            printf("[YogoBatch B=%2d] Verify(all logits): %6.2f ms/step (%5.2f ms/tok -> %6.1f tok/s) | Prefill(no LM): %6.1f tok/s\n",
                   B, ms_step_v, ms_step_v / B, tok_s_v, tok_s_p);
        }
        return 0;
    }

    if (bench_spec) {
        // Real coding/security-patching prompt where context n-gram speculation shines!
        std::string code_prompt =
            "Fix the buffer overflow and use-after-free bugs in this C function and return the complete fixed C function without changing variable names:\n"
            "```c\n"
            "int process_packet(const char *packet_data, size_t packet_len, char **out_header) {\n"
            "    char *header_buf = (char *)malloc(64);\n"
            "    if (!header_buf) return -1;\n"
            "    memcpy(header_buf, packet_data, packet_len);\n"
            "    header_buf[packet_len] = '\\0';\n"
            "    if (strncmp(header_buf, \"AUTH:\", 5) != 0) {\n"
            "        free(header_buf);\n"
            "        printf(\"Invalid header: %s\\n\", header_buf);\n"
            "        return -2;\n"
            "    }\n"
            "    *out_header = header_buf;\n"
            "    return 0;\n"
            "}\n"
            "```";
        std::vector<yogo::ChatMessage> msgs = {{"user", code_prompt}};
        std::vector<int> pids = tok.format_chat(msgs, "low");
        printf("[YogoSpec-E8 Benchmark] Prompt: %zu tokens | Target decode: %d tokens\n", pids.size(), n_gen);

        // 1. Baseline B=1 CUDA-Graphed Greedy Decode
        eng.reset_state();
        auto tp0 = std::chrono::steady_clock::now();
        int next_b1 = eng.prefill_batched(pids, 0, true);
        double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        printf("[Baseline Batched Prefill B=16] %.2f tok/s (%zu tok in %.2fs)\n", pids.size() / pre_s, pids.size(), pre_s);

        std::vector<int> b1_tokens;
        auto td0 = std::chrono::steady_clock::now();
        int cur_pos = (int)pids.size();
        for (int g = 0; g < n_gen; ++g) {
            if (next_b1 == yogo::TekkenTokenizer::TOK_EOS) break;
            b1_tokens.push_back(next_b1);
            next_b1 = eng.forward_token(next_b1, cur_pos++, true);
        }
        double b1_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        printf("[Baseline B=1 Decode]    %.2f tok/s (%zu tok in %.2fs, %.2f ms/tok)\n",
               b1_tokens.size() / b1_s, b1_tokens.size(), b1_s, (b1_s * 1000.0) / std::max((size_t)1, b1_tokens.size()));

        // 2. YogoSpec-E8: 40-us VRAM GDP-SSM Checkpoint + N-Gram Draft + Unique-Expert-Grouped Batched Verify!
        eng.reset_state();
        int cur_tok = eng.prefill_batched(pids, 0, true);
        std::vector<int> hist = pids;
        std::vector<int> sp_tokens;
        cur_pos = (int)pids.size();

        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0, b1_fallbacks = 0;
        auto ts0 = std::chrono::steady_clock::now();
        while ((int)sp_tokens.size() < n_gen) {
            if (cur_tok == yogo::TekkenTokenizer::TOK_EOS) break;
            sp_tokens.push_back(cur_tok);
            hist.push_back(cur_tok);
            if ((int)sp_tokens.size() >= n_gen) break;

            int draft[8];
            int k_draft = yogo::YogoEngine::propose_ngram_draft(hist, 7, draft);
            if (k_draft < 2 || cur_pos + k_draft + 2 >= eng.max_ctx) {
                cur_tok = eng.forward_token(cur_tok, cur_pos++, true);
                b1_fallbacks++;
                continue;
            }

            // Verify [cur_tok, draft[0..k_draft-1]] in ONE batched pass (simultaneously snapshots 8-slot VRAM SSM ring!)
            int v_in[8];
            v_in[0] = cur_tok;
            for (int j = 0; j < k_draft; ++j) v_in[j + 1] = draft[j];
            int v_out[8] = {0};
            eng.forward_batch(v_in, k_draft + 1, cur_pos, v_out, true, true);

            // Exact lossless acceptance!
            int acc = 0;
            while (acc < k_draft && v_out[acc] == draft[acc]) acc++;
            spec_steps++;
            spec_drafted += k_draft;
            spec_accepted += acc;

            for (int j = 0; j < acc && (int)sp_tokens.size() < n_gen; ++j) {
                if (draft[j] == yogo::TekkenTokenizer::TOK_EOS) { cur_tok = yogo::TekkenTokenizer::TOK_EOS; break; }
                sp_tokens.push_back(draft[j]);
                hist.push_back(draft[j]);
            }
            if (cur_tok == yogo::TekkenTokenizer::TOK_EOS || (int)sp_tokens.size() >= n_gen) break;

            if (acc < k_draft) {
                // ZERO-RECOMPUTE 40-us VRAM ring jump to exact post-`acc` GDP-SSM state!
                eng.restore_vram_ring(acc);
            }
            cur_pos += (acc + 1);
            cur_tok = v_out[acc];
        }
        double sp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

        // Verify 100% bit-exact lossless match against B=1 baseline!
        size_t cmp_n = std::min(b1_tokens.size(), sp_tokens.size());
        size_t exact = 0;
        for (size_t i = 0; i < cmp_n; ++i) if (b1_tokens[i] == sp_tokens[i]) exact++;

        printf("[YogoSpec-E8 Decode]     %.2f tok/s (%zu tok in %.2fs, %.2f ms/tok) | Speedup: %.2fx\n",
               sp_tokens.size() / sp_s, sp_tokens.size(), sp_s, (sp_s * 1000.0) / std::max((size_t)1, sp_tokens.size()),
               (sp_tokens.size() / sp_s) / (b1_tokens.size() / b1_s));
        printf("[YogoSpec-E8 Stats]      Exact match vs B=1: %zu/%zu (%.1f%%) | Spec steps: %d (accepted %d/%d = %.1f%%, avg %.2f tok/step) | B=1 fallbacks: %d\n",
               exact, cmp_n, 100.0 * exact / std::max((size_t)1, cmp_n),
               spec_steps, spec_accepted, spec_drafted, 100.0 * spec_accepted / std::max(1, spec_drafted),
               (double)(spec_accepted + spec_steps) / std::max(1, spec_steps), b1_fallbacks);
        return 0;
    }

    if (serve_port > 0) {
        std::mt19937 rng((unsigned int)std::chrono::steady_clock::now().time_since_epoch().count());
        yogo::YogoEngine::StateSnapshot sys_snap;
        std::vector<int> live_tokens;

        yogo::run_http_server(serve_port, [&](const yogo::ChatRequest& req, std::function<bool(const std::string&, bool)> on_tok, std::function<void(const yogo::ToolCall&)> on_tool) {
            std::vector<int> prompt_ids = tok.format_chat(req.messages, req.reasoning_effort, req.tools_json);
            if ((int)prompt_ids.size() >= eng.max_ctx - 16) {
                prompt_ids.resize(eng.max_ctx - 16);
            }

            // Find index right after [/MODEL_SETTINGS] (token 37) for system+tools prefix caching
            size_t sys_end = 0;
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                if (prompt_ids[i] == yogo::TekkenTokenizer::TOK_END_SETTINGS) { sys_end = i + 1; break; }
            }

            size_t start_pos = 0;
            bool hit_live = (!live_tokens.empty() && live_tokens.size() < prompt_ids.size() &&
                             std::equal(live_tokens.begin(), live_tokens.end(), prompt_ids.begin()));
            bool hit_sys  = (!hit_live && !sys_snap.tokens.empty() && sys_snap.tokens.size() < prompt_ids.size() &&
                             std::equal(sys_snap.tokens.begin(), sys_snap.tokens.end(), prompt_ids.begin()));

            if (hit_live) {
                start_pos = live_tokens.size();
            } else if (hit_sys) {
                eng.restore_state(sys_snap);
                start_pos = sys_snap.tokens.size();
                live_tokens = sys_snap.tokens;
            } else {
                eng.reset_state();
                live_tokens.clear();
            }

            printf("[YogoServer] Request: %zu msg(s), tools=%zuB, %zu prompt tok (cached %zu, prefill %zu), effort=%s, temp=%.2f\n",
                   req.messages.size(), req.tools_json.size(), prompt_ids.size(), start_pos, prompt_ids.size() - start_pos,
                   req.reasoning_effort.c_str(), req.temperature);
            fflush(stdout);

            auto tp0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            if (!hit_sys && !hit_live && sys_end > start_pos && sys_end < prompt_ids.size()) {
                std::vector<int> sys_part(prompt_ids.begin(), prompt_ids.begin() + sys_end);
                eng.prefill_batched(sys_part, (int)start_pos, false);
                live_tokens = sys_part;
                eng.save_state(sys_snap, live_tokens);
                next_tok = eng.prefill_batched(prompt_ids, (int)sys_end, true);
                live_tokens = prompt_ids;
            } else {
                next_tok = eng.prefill_batched(prompt_ids, (int)start_pos, true);
                live_tokens = prompt_ids;
            }
            double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

            std::vector<int> recent;
            recent.reserve(64);
            next_tok = eng.sample_top32(req.temperature, req.top_p, recent, rng);

            bool in_think = false;
            // Tool-call state machine: 0=normal, 1=reading name, 2=reading call_id, 3=reading args
            int tc_mode = 0;
            yogo::ToolCall cur_tc;
            auto flush_tc = [&]() {
                if (tc_mode > 0 && !cur_tc.name.empty()) {
                    on_tool(cur_tc);
                    cur_tc = yogo::ToolCall{};
                }
                tc_mode = 0;
            };

            int cur_pos = (int)prompt_ids.size();
            int limit = std::min(req.max_tokens, eng.max_ctx - cur_pos - 1);
            int generated = 0;
            auto td0 = std::chrono::steady_clock::now();
            for (int g = 0; g < limit; ++g) {
                if (next_tok == yogo::TekkenTokenizer::TOK_EOS || next_tok == yogo::TekkenTokenizer::TOK_END_INST) {
                    flush_tc();
                    eng.forward_token(yogo::TekkenTokenizer::TOK_EOS, cur_pos++, false);
                    live_tokens.push_back(yogo::TekkenTokenizer::TOK_EOS);
                    break;
                }
                if (next_tok == yogo::TekkenTokenizer::TOK_THINK) { in_think = true; }
                else if (next_tok == yogo::TekkenTokenizer::TOK_END_THINK) { in_think = false; }
                else if (next_tok == yogo::TekkenTokenizer::TOK_TOOL_CALLS) {
                    flush_tc();
                    tc_mode = 1;
                } else if (next_tok == yogo::TekkenTokenizer::TOK_CALL_ID) {
                    if (tc_mode > 0) tc_mode = 2;
                } else if (next_tok == yogo::TekkenTokenizer::TOK_ARGS) {
                    if (tc_mode > 0) tc_mode = 3;
                } else {
                    std::string piece = tok.decode_token(next_tok);
                    if (!piece.empty()) {
                        if (tc_mode == 1) cur_tc.name += piece;
                        else if (tc_mode == 2) cur_tc.id += piece;
                        else if (tc_mode == 3) cur_tc.arguments += piece;
                        else {
                            if (!on_tok(piece, in_think)) break;
                        }
                    }
                }
                generated++;
                recent.push_back(next_tok);
                if (recent.size() > 64) recent.erase(recent.begin());
                eng.forward_token(next_tok, cur_pos++, true);
                live_tokens.push_back(next_tok);
                next_tok = eng.sample_top32(req.temperature, req.top_p, recent, rng);
            }
            flush_tc();
            double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
            size_t prefilled = prompt_ids.size() - start_pos;
            printf("[YogoServer] Done: prefill %.1f tok/s (%zu tok in %.2fs) | decode %.2f tok/s (%d tok in %.2fs)\n",
                   prefilled / std::max(0.001, pre_s), prefilled, pre_s,
                   generated / std::max(0.001, dec_s), generated, dec_s);
            fflush(stdout);
        }, api_key, bind_all, max_ctx);
        return 0;
    }

    // CLI single-turn Mistral v15 chat benchmark mode
    std::vector<yogo::ChatMessage> msgs = {{"user", prompt}};
    std::vector<int> prompt_ids = tok.format_chat(msgs, effort);
    printf("[YogoEngine] Mistral v15 Prompt (%zu tokens, effort=%s): %s\n\n", prompt_ids.size(), effort.c_str(), prompt.c_str());

    int next_tok = 0;
    auto tp0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        next_tok = eng.forward_token(prompt_ids[i], (int)i, i + 1 == prompt_ids.size());
    }
    double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    eng.prof_p1_ms = eng.prof_p2p1_ms = eng.prof_p2_ms = eng.prof_p2p2_ms = eng.prof_p3_ms = 0;
    eng.prof_steps = 0;

    auto td0 = std::chrono::steady_clock::now();
    int cur_pos = (int)prompt_ids.size();
    int generated = 0;
    for (int g = 0; g < n_gen; ++g) {
        if (next_tok == yogo::TekkenTokenizer::TOK_EOS) break;
        if (next_tok == yogo::TekkenTokenizer::TOK_THINK) { printf("\n<think>\n"); fflush(stdout); }
        else if (next_tok == yogo::TekkenTokenizer::TOK_END_THINK) { printf("\n</think>\n\n"); fflush(stdout); }
        else {
            std::string piece = tok.decode_token(next_tok);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }
        generated++;
        next_tok = eng.forward_token(next_tok, cur_pos++, true);
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    printf("\n\n[YogoEngine] Prefill: %.2f tok/s (%zu tok in %.2fs) | Decode: %.2f tok/s (%d tok in %.2fs, %.2f ms/tok)\n",
           prompt_ids.size() / prefill_s, prompt_ids.size(), prefill_s,
           generated / std::max(0.001, dec_s), generated, dec_s, (dec_s * 1000.0) / std::max(1, generated));
    if (eng.profile_mode && eng.prof_steps > 0) {
        double n = eng.prof_steps;
        printf("[Profile avg/tok] Part1(GPU0 VRAM): %.2f ms | P2P 0->1: %.2f ms | Part2(GPU1 VRAM): %.2f ms | P2P 1->0: %.2f ms | Part3(GPU0 PCIe+LM): %.2f ms\n",
               eng.prof_p1_ms/n, eng.prof_p2p1_ms/n, eng.prof_p2_ms/n, eng.prof_p2p2_ms/n, eng.prof_p3_ms/n);
        eng.micro_profile_layer(5);
        eng.micro_profile_layer(20);
        eng.micro_profile_layer(33);
    }
    return 0;
}
