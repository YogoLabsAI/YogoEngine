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
#include "glm5_next.cuh"
#include "qwen35_next.cuh"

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
    bool glm_interactive = false;
    bool glm_raw = false;
    float glm_temp = 0.0f;
    float glm_rdte_nvme = 0.0f;
    float glm_rdte_ram = 0.0f;
    bool  glm_rdte_renorm = false;
    float glm_cgte_tau = 0.0f;
    int glm_tsd_k = 0;
    int glm_mtp_k = 0;
    float glm_mtp_conf = 0.0f;
    float glm_mtp_rdte = 0.0f;
    float glm_sieve_gravity = 0.0f;
    bool  glm_sieve_prop = false;
    int   glm_sieve_protect = -1;
    float glm_batch_gravity = 0.0f;
    float glm_auto_gravity = 0.0f;
    bool glm_gravity_sweep = false;
    bool glm_no_think = false;
    std::string glm_prompt_file;
    std::string q35_mtp_dense, q35_mtp_pg24;
    bool glm_tsd_gpu0_draft = false;
    bool glm_sieve = false;
    int  glm_sieve_max_nvme = -1;
    std::string glm_ppl_code, glm_ppl_wt2;
    int glm_ppl_chunks = 3;
    int glm_ppl_ctx = 256;
    yogo::Glm5Options gopt;
    gopt.max_ctx = 4096;
    std::string effort = "low";
    std::string api_key = "";
    bool bind_all = false;
    std::string prompt = "In C, explain what a use-after-free vulnerability is and show a 6-line vulnerable example.";
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) { max_ctx = atoi(argv[++i]); gopt.max_ctx = max_ctx; }
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--effort") == 0 && i + 1 < argc) effort = argv[++i];
        else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) api_key = argv[++i];
        else if (strcmp(argv[i], "--host-all") == 0) bind_all = true;
        else if (strcmp(argv[i], "--profile") == 0) profile = true;
        else if (strcmp(argv[i], "--no-graph") == 0) no_graph = true;
        else if (strcmp(argv[i], "--dense-q8") == 0) dense_q8 = true;
        else if (strcmp(argv[i], "--bench-batch") == 0) bench_batch = true;
        else if (strcmp(argv[i], "--bench-spec") == 0) bench_spec = true;
        else if (strcmp(argv[i], "--corg-eps") == 0 && i + 1 < argc) gopt.corg_eps = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ram-gb") == 0 && i + 1 < argc) gopt.ram_gb = atof(argv[++i]);
        else if (strcmp(argv[i], "--vault-gb") == 0 && i + 1 < argc) gopt.vault_gb = atof(argv[++i]);
        else if (strcmp(argv[i], "--dyn-gb") == 0 && i + 1 < argc) gopt.dyn_gb = atof(argv[++i]);
        else if (strcmp(argv[i], "--nvme-threads") == 0 && i + 1 < argc) gopt.nvme_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prior") == 0 && i + 1 < argc) gopt.prior_csv = argv[++i];
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) glm_temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rdte-nvme") == 0 && i + 1 < argc) glm_rdte_nvme = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rdte-ram") == 0 && i + 1 < argc) glm_rdte_ram = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rdte-renorm") == 0) glm_rdte_renorm = true;
        else if (strcmp(argv[i], "--cgte-tau") == 0 && i + 1 < argc) glm_cgte_tau = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--tsd") == 0 && i + 1 < argc) glm_tsd_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) glm_mtp_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-conf") == 0 && i + 1 < argc) glm_mtp_conf = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--mtp-rdte") == 0 && i + 1 < argc) glm_mtp_rdte = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sieve-gravity") == 0 && i + 1 < argc) glm_sieve_gravity = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sieve-prop") == 0) glm_sieve_prop = true;
        else if (strcmp(argv[i], "--sieve-protect") == 0 && i + 1 < argc) glm_sieve_protect = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch-gravity") == 0 && i + 1 < argc) glm_batch_gravity = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--auto-gravity") == 0 && i + 1 < argc) { glm_auto_gravity = (float)atof(argv[++i]); glm_sieve = true; }
        else if (strcmp(argv[i], "--gravity-sweep") == 0 && i + 2 < argc) { glm_gravity_sweep = true; glm_ppl_code = argv[++i]; glm_ppl_wt2 = argv[++i]; }
        else if (strcmp(argv[i], "--no-think") == 0) glm_no_think = true;
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) glm_prompt_file = argv[++i];
        else if (strcmp(argv[i], "--cold-e12") == 0 && i + 1 < argc) gopt.cold_e12_path = argv[++i];
        else if (strcmp(argv[i], "--mtp-e12") == 0 && i + 1 < argc) gopt.mtp_e12_path = argv[++i];
        else if (strcmp(argv[i], "--mtp-dense") == 0 && i + 1 < argc) q35_mtp_dense = argv[++i];
        else if (strcmp(argv[i], "--mtp-pg24") == 0 && i + 1 < argc) q35_mtp_pg24 = argv[++i];
        else if (strcmp(argv[i], "--tsd-gpu0-draft") == 0) glm_tsd_gpu0_draft = true;
        else if (strcmp(argv[i], "--sieve") == 0) glm_sieve = true;
        else if (strcmp(argv[i], "--sieve-max-nvme") == 0 && i + 1 < argc) glm_sieve_max_nvme = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vram-e12") == 0) gopt.vram_e12 = true;
        else if (strcmp(argv[i], "--vram-all-e12") == 0) { gopt.vram_e12 = true; gopt.vram_all_e12 = true; }
        else if (strcmp(argv[i], "--g24") == 0 && i + 1 < argc) { gopt.cold_e12_path = argv[++i]; gopt.vram_e12 = true; gopt.vram_all_e12 = true; gopt.use_g24 = true; }
        else if (strcmp(argv[i], "--pg24") == 0 && i + 1 < argc) { gopt.cold_e12_path = argv[++i]; gopt.vram_e12 = true; gopt.vram_all_e12 = true; gopt.use_pg24 = true; }
        else if (strcmp(argv[i], "--pg24-tau2") == 0 && i + 1 < argc) gopt.pg24_tau2 = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--pg24-tau1") == 0 && i + 1 < argc) gopt.pg24_tau1 = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--async-sieve") == 0 && i + 1 < argc) gopt.async_sieve_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dense-q4") == 0) gopt.dense_q4 = true;
        else if (strcmp(argv[i], "--ppl-sweep") == 0 && i + 2 < argc) { glm_ppl_code = argv[++i]; glm_ppl_wt2 = argv[++i]; }
        else if (strcmp(argv[i], "--ppl-chunks") == 0 && i + 1 < argc) glm_ppl_chunks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppl-ctx") == 0 && i + 1 < argc) glm_ppl_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-vault") == 0) gopt.use_vault = false;
        else if (strcmp(argv[i], "--no-cpu-ram") == 0) gopt.cpu_ram = false;
        else if (strcmp(argv[i], "--no-direct-io") == 0) gopt.direct_io = false;
        else if (strcmp(argv[i], "--interactive") == 0 || strcmp(argv[i], "-i") == 0) glm_interactive = true;
        else if (strcmp(argv[i], "--raw") == 0) glm_raw = true;
    }

    // Auto-dispatch Standard Transformer MoE (Qwen3-MoE / OLMoE), GLM-5-Next, or Hybrid GDP-SSM MoE (Mistral 5 / NemoChonk)
    {
        yogo::GGUFModel probe;
        if (!probe.load_gguf(gguf, false)) return 1;
        if (probe.cfg.arch == "glm5-next") {
            gopt.tsd_k = glm_tsd_k;
            gopt.mtp_k = glm_mtp_k;
            gopt.cgte_tau = glm_cgte_tau;
            auto glm_ptr = std::make_unique<yogo::Glm5NextEngine>();
            yogo::Glm5NextEngine& glm = *glm_ptr;
            if (!glm.load(gguf, e8, gopt)) return 1;
            glm.rdte_nvme_tau = glm_rdte_nvme;
            glm.rdte_ram_tau = glm_rdte_ram;
            glm.rdte_renorm = glm_rdte_renorm;
            glm.pg24_tau2 = gopt.pg24_tau2;
            glm.pg24_tau1 = gopt.pg24_tau1;
            glm.tsd_gpu0_draft = glm_tsd_gpu0_draft;
            glm.enable_sieve = glm_sieve;
            glm.sieve_gravity = glm_sieve_gravity;
            glm.sieve_prop = glm_sieve_prop;
            glm.sieve_protect = (glm_sieve_protect >= 0) ? glm_sieve_protect : ((glm_auto_gravity > 0.0f) ? 2 : 0);
            glm.batch_gravity = glm_batch_gravity;
            if (glm_auto_gravity > 0.0f) {
                glm.auto_gravity = true;
                glm.auto_grav_max = glm_auto_gravity;
                glm.sieve_gravity = 0.0f;
            }
            glm.mtp_rdte_tau  = glm_mtp_rdte;

            auto run_one = [&](const std::string& ptxt, int max_new) {
                glm.reset_state();
                glm.reset_sieve();
                glm.sieve_recording = glm.enable_sieve;
                glm.stats = {};
                std::vector<int> pids;
                if (glm_raw) {
                    pids = glm.tok.encode(ptxt);
                } else if (glm_no_think) {
                    bool st_thk = false;
                    std::vector<yogo::ChatMessage> msgs = {{"user", ptxt}};
                    pids = glm.encode_glm5_messages(msgs, "none", st_thk);
                } else {
                    pids = glm.encode_glm5_prompt(ptxt);
                }
                printf("\n[GLM5] Prompt (%zu tok): %s\n", pids.size(), ptxt.c_str());
                auto t_pf0 = std::chrono::steady_clock::now();
                int next_tok = 0;
                int pos = 0;
                for (size_t i = 0; i < pids.size(); ++i, ++pos) {
                    next_tok = glm.forward_token(pids[i], pos, glm_temp, (i + 1 == pids.size()));
                    if (glm.mtp_loaded && i + 1 < pids.size()) {
                        glm.mtp_update_kv(pids[i + 1], glm.d_h_last, (int)i);
                    }
                }
                glm.sieve_recording = false;
                bool auto_need_self = false;
                if (glm.enable_sieve) {
                    if (glm.auto_gravity) {
                        glm.reset_session_sieve();
                        auto_need_self = glm.apply_auto_sieve((int)pids.size(), false, glm_sieve_max_nvme);
                    } else {
                        glm.apply_prompt_sieve(glm_sieve_max_nvme);
                    }
                }
                double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
                glm.print_stats("Prefill");
                printf("  TTFT: %.1f ms\n\n[Output] ", ttft_ms);
                fflush(stdout);

                glm.stats = {};
                if (glm_mtp_k > 0 && glm.mtp_loaded) {
                    int K = std::min(glm_mtp_k, yogo::Glm5NextEngine::TSD_MAX_K);
                    cudaSetDevice(glm.dev_fast);
                    cudaMemcpyAsync(glm.d_mtp_h0, glm.d_h_last, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                    auto t_gen0 = std::chrono::steady_clock::now();
                    double draft_ms_tot = 0.0, verify_ms_tot = 0.0, replay_ms_tot = 0.0;
                    uint64_t verify_nvme_b = 0, verify_ram_cnt = 0, verify_nvme_cnt = 0, verify_vault_cnt = 0, verify_dyn_cnt = 0;
                    double verify_nvme_ms = 0.0;
                    int emitted = 0, rounds = 0, accepted_drafts = 0, total_drafts = 0;
                    int cur_tok = next_tok;
                    bool tsd_dbg = (std::getenv("GLM5_TSD_DBG") != nullptr);
                    int self_sieve_left = auto_need_self ? 24 : 0;
                    if (self_sieve_left > 0) glm.session_rec_active = true;
                    std::vector<int> cli_rec;
                    cli_rec.reserve(96);
                    while (emitted < max_new && pos < gopt.max_ctx - K - 1) {
                        if (cur_tok == glm.model.cfg.eos_id || cur_tok == 154820 || cur_tok == 154827) break;
                        auto td0 = std::chrono::steady_clock::now();
                        glm.save_kda_ckpt();
                        int vtoks[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        vtoks[0] = cur_tok;
                        float* h_in = glm.d_mtp_h0;
                        float* h_out = glm.d_mtp_h1;
                        int dt = cur_tok;
                        int K_eff = 0;
                        for (int k = 0; k < K; ++k) {
                            dt = glm.mtp_draft_step(dt, h_in, h_out, (pos - 1) + k);
                            vtoks[k + 1] = dt;
                            std::swap(h_in, h_out);
                            K_eff = k + 1;
                            if (glm_mtp_conf > 0.0f && glm.last_mtp_p1 < glm_mtp_conf) break;
                        }
                        auto td1 = std::chrono::steady_clock::now();
                        draft_ms_tot += std::chrono::duration<double, std::milli>(td1 - td0).count();

                        glm.stats = {};
                        int out_v[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        glm.verify_batch_exact(vtoks, K_eff + 1, pos, out_v);
                        auto tv1 = std::chrono::steady_clock::now();
                        verify_ms_tot += std::chrono::duration<double, std::milli>(tv1 - td1).count();
                        verify_nvme_b += glm.stats.nvme_bytes;
                        verify_nvme_ms += glm.stats.nvme_ms;
                        verify_ram_cnt += glm.stats.misses_ram;
                        verify_nvme_cnt += glm.stats.misses_nvme;
                        verify_vault_cnt += glm.stats.hits_vault;
                        verify_dyn_cnt += glm.stats.hits_dyn;

                        int a = 0;
                        while (a < K_eff && out_v[a] == vtoks[a + 1]) a++;
                        auto tr0 = std::chrono::steady_clock::now();
                        if (a < K_eff) glm.replay_kda_to(a, K_eff + 1);
                        for (int j = 1; j <= a; ++j) {
                            glm.mtp_update_kv(vtoks[j], glm.d_tsd_norm + (size_t)(j - 1) * glm.D, pos + j - 1);
                        }
                        cudaMemcpyAsync(glm.d_mtp_h0, glm.d_tsd_norm + (size_t)a * glm.D, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                        replay_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

                        if (tsd_dbg) {
                            fprintf(stderr, "\n[MTP_DBG r=%d pos=%d a=%d/%d]\n  vtoks:", rounds, pos, a, K_eff);
                            for (int j = 0; j <= K_eff; ++j) fprintf(stderr, " %d(%s)", vtoks[j], glm.tok.decode_token(vtoks[j]).c_str());
                            fprintf(stderr, "\n  out_v:");
                            for (int j = 0; j <= K_eff; ++j) fprintf(stderr, " %d(%s)", out_v[j], glm.tok.decode_token(out_v[j]).c_str());
                            fprintf(stderr, "\n");
                        }
                        rounds++;
                        total_drafts += K_eff;
                        accepted_drafts += a;

                        bool hit_eos = false;
                        int emit_now = 0;
                        for (int j = 0; j <= a && emitted < max_new; ++j) {
                            int t_emit = vtoks[j];
                            if (t_emit == glm.model.cfg.eos_id || t_emit == 154820 || t_emit == 154827) { hit_eos = true; break; }
                            if (t_emit == 154841) printf("<think>");
                            else if (t_emit == 154842) printf("</think>\n");
                            else printf("%s", glm.tok.decode_token(t_emit).c_str());
                            fflush(stdout);
                            emitted++; emit_now++;
                            cli_rec.push_back(t_emit);
                            if (cli_rec.size() > 96) cli_rec.erase(cli_rec.begin());
                        }
                        if (hit_eos) break;
                        if (glm.auto_gravity) {
                            if (self_sieve_left > 0) {
                                self_sieve_left -= emit_now;
                                if (self_sieve_left <= 0) {
                                    glm.session_rec_active = false;
                                    glm.apply_auto_sieve(24, true, glm_sieve_max_nvme);
                                }
                            } else if (yogo::Glm5NextEngine::detect_6gram_repeat(cli_rec)) {
                                glm.set_live_gravity(glm.active_gravity * 0.4f);
                            }
                        }
                        pos += (a + 1);
                        cur_tok = out_v[a];
                    }
                    double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
                    uint64_t vt = verify_vault_cnt + verify_dyn_cnt + verify_ram_cnt + verify_nvme_cnt;
                    printf("\n[MTP K=%d] %d tok | %.2f tok/s | %.1f ms/tok | rounds=%d | avg_tok/round=%.2f | draft_accept=%.1f%% (%d/%d)\n",
                           K, emitted, emitted / std::max(1e-6, gen_ms / 1000.0), gen_ms / std::max(1, emitted),
                           rounds, (double)emitted / std::max(1, rounds),
                           100.0 * accepted_drafts / std::max(1, total_drafts), accepted_drafts, total_drafts);
                    printf("  Timing/round: draft=%.1f ms (%.1f ms/draft) | verify=%.1f ms (nvme=%.1f ms, %.1f MB/rd, %.1f MB/tok, %.0f MB/s) | replay+kv=%.2f ms\n",
                           draft_ms_tot / std::max(1, rounds), draft_ms_tot / std::max(1, total_drafts),
                           verify_ms_tot / std::max(1, rounds), verify_nvme_ms / std::max(1, rounds),
                           (verify_nvme_b / 1e6) / std::max(1, rounds), (verify_nvme_b / 1e6) / std::max(1, emitted),
                           (verify_nvme_b / 1e6) / std::max(1e-6, verify_nvme_ms / 1000.0),
                           replay_ms_tot / std::max(1, rounds));
                    printf("  Verify unique experts: vault=%.1f%% dyn=%.1f%% ram=%.1f%% nvme=%.1f%% (%.1f uniq/layer/round)\n",
                           100.0 * verify_vault_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_dyn_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_ram_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_nvme_cnt / std::max<uint64_t>(1, vt),
                           (double)vt / std::max(1, rounds * 42));
                } else if (glm_tsd_k > 0) {
                    int K = std::min(glm_tsd_k, yogo::Glm5NextEngine::TSD_MAX_K);
                    auto t_gen0 = std::chrono::steady_clock::now();
                    double draft_ms_tot = 0.0, verify_ms_tot = 0.0, replay_ms_tot = 0.0;
                    uint64_t verify_nvme_b = 0, verify_ram_cnt = 0, verify_nvme_cnt = 0, verify_vault_cnt = 0, verify_dyn_cnt = 0;
                    double verify_nvme_ms = 0.0;
                    int emitted = 0, rounds = 0, accepted_drafts = 0, total_drafts = 0;
                    int cur_tok = next_tok;
                    bool tsd_dbg = (std::getenv("GLM5_TSD_DBG") != nullptr);
                    while (emitted < max_new && pos < gopt.max_ctx - K - 1) {
                        if (cur_tok == glm.model.cfg.eos_id || cur_tok == 154820 || cur_tok == 154827) break;
                        auto td0 = std::chrono::steady_clock::now();
                        glm.save_kda_ckpt();
                        // Draft K tokens using VRAM-only boundary (0 RAM/NVMe reads!)
                        glm.vram_only_draft = true;
                        glm.vram_only_renorm = false;
                        int vtoks[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        vtoks[0] = cur_tok;
                        int dp = pos;
                        int dt = cur_tok;
                        for (int k = 0; k < K; ++k) {
                            dt = glm.forward_token(dt, dp++, 0.0f, true);
                            vtoks[k + 1] = dt;
                        }
                        auto td1 = std::chrono::steady_clock::now();
                        draft_ms_tot += std::chrono::duration<double, std::milli>(td1 - td0).count();
                        // Rollback and batch-verify ALL B = K+1 tokens with deduplicated cold fetch!
                        glm.vram_only_draft = false;
                        glm.stats = {};
                        glm.restore_kda_ckpt();
                        int out_v[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        glm.verify_batch_exact(vtoks, K + 1, pos, out_v);
                        auto tv1 = std::chrono::steady_clock::now();
                        verify_ms_tot += std::chrono::duration<double, std::milli>(tv1 - td1).count();
                        verify_nvme_b += glm.stats.nvme_bytes;
                        verify_nvme_ms += glm.stats.nvme_ms;
                        verify_ram_cnt += glm.stats.misses_ram;
                        verify_nvme_cnt += glm.stats.misses_nvme;
                        verify_vault_cnt += glm.stats.hits_vault;
                        verify_dyn_cnt += glm.stats.hits_dyn;

                        int a = 0;
                        while (a < K && out_v[a] == vtoks[a + 1]) a++;
                        if (a < K) {
                            auto tr0 = std::chrono::steady_clock::now();
                            glm.replay_kda_to(a, K + 1);
                            replay_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                        }
                        if (tsd_dbg) {
                            fprintf(stderr, "\n[TSD_DBG r=%d pos=%d a=%d/%d]\n  vtoks:", rounds, pos, a, K);
                            for (int j = 0; j <= K; ++j) fprintf(stderr, " %d(%s)", vtoks[j], glm.tok.decode_token(vtoks[j]).c_str());
                            fprintf(stderr, "\n  out_v:");
                            for (int j = 0; j <= K; ++j) fprintf(stderr, " %d(%s)", out_v[j], glm.tok.decode_token(out_v[j]).c_str());
                            fprintf(stderr, "\n");
                        }
                        rounds++;
                        total_drafts += K;
                        accepted_drafts += a;

                        // Emit cur_tok + accepted drafts (a+1 tokens verified exact!)
                        bool hit_eos = false;
                        for (int j = 0; j <= a && emitted < max_new; ++j) {
                            int t_emit = vtoks[j];
                            if (t_emit == glm.model.cfg.eos_id || t_emit == 154820 || t_emit == 154827) { hit_eos = true; break; }
                            if (t_emit == 154841) printf("<think>");
                            else if (t_emit == 154842) printf("</think>\n");
                            else printf("%s", glm.tok.decode_token(t_emit).c_str());
                            fflush(stdout);
                            emitted++;
                        }
                        if (hit_eos) break;
                        pos += (a + 1);
                        cur_tok = out_v[a];
                    }
                    double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
                    uint64_t vt = verify_vault_cnt + verify_dyn_cnt + verify_ram_cnt + verify_nvme_cnt;
                    printf("\n[TSD K=%d] %d tok | %.2f tok/s | %.1f ms/tok | rounds=%d | avg_tok/round=%.2f | draft_accept=%.1f%% (%d/%d)\n",
                           K, emitted, emitted / std::max(1e-6, gen_ms / 1000.0), gen_ms / std::max(1, emitted),
                           rounds, (double)emitted / std::max(1, rounds),
                           100.0 * accepted_drafts / std::max(1, total_drafts), accepted_drafts, total_drafts);
                    printf("  Timing/round: draft=%.1f ms (%.1f ms/draft) | verify=%.1f ms (nvme=%.1f ms, %.1f MB/rd, %.1f MB/tok, %.0f MB/s) | replay=%.2f ms\n",
                           draft_ms_tot / std::max(1, rounds), draft_ms_tot / std::max(1, total_drafts),
                           verify_ms_tot / std::max(1, rounds), verify_nvme_ms / std::max(1, rounds),
                           (verify_nvme_b / 1e6) / std::max(1, rounds), (verify_nvme_b / 1e6) / std::max(1, emitted),
                           (verify_nvme_b / 1e6) / std::max(1e-6, verify_nvme_ms / 1000.0),
                           replay_ms_tot / std::max(1, rounds));
                    printf("  Verify unique experts: vault=%.1f%% dyn=%.1f%% ram=%.1f%% nvme=%.1f%% (%.1f uniq/layer/round)\n",
                           100.0 * verify_vault_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_dyn_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_ram_cnt / std::max<uint64_t>(1, vt),
                           100.0 * verify_nvme_cnt / std::max<uint64_t>(1, vt),
                           (double)vt / std::max(1, rounds * 42));
                } else if (glm_cgte_tau > 0.0f) {
                    // Live Confidence-Gated Tier Escalation (ATE):
                    // Fast VRAM+RAM pass (0 NVMe!) -> escalate to full (or RDTE) ONLY when margin < cgte_tau!
                    auto t_gen0 = std::chrono::steady_clock::now();
                    int emitted = 0, escalated = 0;
                    double fast_ms = 0.0, esc_ms = 0.0;
                    for (int g = 0; g < max_new && pos < gopt.max_ctx; ++g, ++pos) {
                        if (next_tok == glm.model.cfg.eos_id || next_tok == 154820 || next_tok == 154827) break;
                        std::string s = glm.tok.decode_token(next_tok);
                        printf("%s", s.c_str());
                        fflush(stdout);
                        emitted++;
                        int in_tok = next_tok;
                        glm.save_kda_ckpt();
                        glm.rdte_nvme_tau = 1.0f; // Tier B: VRAM + RAM (0 NVMe)
                        auto t0 = std::chrono::steady_clock::now();
                        int cand = glm.forward_token(in_tok, pos, glm_temp, true);
                        double df = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        fast_ms += df;
                        if (glm.last_margin >= glm_cgte_tau) {
                            next_tok = cand;
                        } else {
                            escalated++;
                            glm.restore_kda_ckpt();
                            glm.rdte_nvme_tau = glm_rdte_nvme; // Escalate to full exact (0.0) or RDTE (e.g. 0.10)
                            auto t1 = std::chrono::steady_clock::now();
                            next_tok = glm.forward_token(in_tok, pos, glm_temp, true);
                            esc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                        }
                    }
                    double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
                    printf("\n[CGTE tau=%.2f rdte=%.2f] %d tok | %.2f tok/s | %.1f ms/tok | escalated=%.1f%% (%d/%d) | fast=%.1f ms/tok | esc=%.1f ms/esc\n",
                           glm_cgte_tau, glm_rdte_nvme, emitted,
                           emitted / std::max(1e-6, gen_ms / 1000.0), gen_ms / std::max(1, emitted),
                           100.0 * escalated / std::max(1, emitted), escalated, emitted,
                           fast_ms / std::max(1, emitted),
                           escalated ? esc_ms / escalated : 0.0);
                    glm.print_stats("CGTE-Total-Stats");
                } else {
                    for (int g = 0; g < max_new && pos < gopt.max_ctx; ++g, ++pos) {
                        if (next_tok == glm.model.cfg.eos_id || next_tok == 154820 || next_tok == 154827) break;
                        if (next_tok == 154841) printf("<think>");
                        else if (next_tok == 154842) printf("</think>\n");
                        else {
                            std::string s = glm.tok.decode_token(next_tok);
                            printf("%s", s.c_str());
                        }
                        fflush(stdout);
                        next_tok = glm.forward_token(next_tok, pos, glm_temp, true);
                    }
                    printf("\n");
                    glm.print_stats("Decode");
                }
            };

            if (!glm_ppl_code.empty()) {
                auto load_tok_file = [&](const std::string& path, int max_toks) -> std::vector<int> {
                    std::ifstream ifs(path, std::ios::binary);
                    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    if (s.size() > (size_t)max_toks * 8) s.resize((size_t)max_toks * 8);
                    auto ids = glm.tok.encode(s);
                    if ((int)ids.size() > max_toks) ids.resize(max_toks);
                    return ids;
                };
                int n_chunks = glm_ppl_chunks, C = glm_ppl_ctx, pf_cut = 64;
                auto code_ids = load_tok_file(glm_ppl_code, n_chunks * C + 16);
                auto wt2_ids  = load_tok_file(glm_ppl_wt2,  n_chunks * C + 16);
                printf("\n=== GLM-5.3-Flash 320B EXACT PERPLEXITY & SPEED SWEEP (chunks=%d x ctx=%d, sieve_at=%d, vram_e12=%d) ===\n",
                       n_chunks, C, pf_cut, gopt.vram_e12 ? 1 : 0);
                printf("  Loaded tokens: CODE=%zu | WT2=%zu\n", code_ids.size(), wt2_ids.size());
                fflush(stdout);

                struct PplMode { const char* name; bool sieve; float rdte_ram; float tau2, tau1; float grav; float wh, ws, wp; };
                std::vector<PplMode> modes;
                if (glm_gravity_sweep) {
                    modes = {
                        {"Sieve-2P-Cold+G(0.000)",      true, 0.00f, 1.00f, 0.00f, 0.000f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-2P-Cold+G(0.100)",      true, 0.00f, 1.00f, 0.00f, 0.100f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-2P-Cold+G(0.150)",      true, 0.00f, 1.00f, 0.00f, 0.150f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-2P-Cold+G(0.200)",      true, 0.00f, 1.00f, 0.00f, 0.200f, 0.55f, 0.25f, 0.20f},
                    };
                } else {
                    // Run uncontaminated static-prior No-Sieve controls FIRST before any Sieve swap alters VRAM!
                    modes = {
                        {"NoSieve-Static (rdte=0.00)",  false, 0.00f, 0.00f, 0.00f, 0.0f, 0.55f, 0.25f, 0.20f},
                        {"NoSieve-Static (rdte=0.08)",  false, 0.08f, 0.00f, 0.00f, 0.0f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-ZeroDrop (3P 1.50b)",   true,  0.00f, 0.00f, 0.00f, 0.0f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-Balanced (rdte=0.08)",  true,  0.08f, 0.00f, 0.00f, 0.0f, 0.55f, 0.25f, 0.20f},
                        {"Sieve-Fast     (rdte=0.10)",  true,  0.10f, 0.00f, 0.00f, 0.0f, 0.55f, 0.25f, 0.20f},
                    };
                    if (gopt.use_pg24) {
                        modes.push_back({"Sieve-Prog-HiQ (2P<.12/1P<.08)", true, 0.00f, 0.12f, 0.08f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog-Bal (2P<.15/1P<.10)", true, 0.00f, 0.15f, 0.10f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog-All1P (0% drop!)",    true, 0.00f, 1.00f, 1.00f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog+RDTE(1P<.14 d<.08)",  true, 0.08f, 0.20f, 0.14f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog+RDTE(1P<.16 d<.10)",  true, 0.10f, 0.22f, 0.16f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog+RDTE(1P<.17 d<.12)",  true, 0.12f, 0.22f, 0.17f, 0.0f, 0.55f, 0.25f, 0.20f});
                        modes.push_back({"Sieve-Prog+RDTE(1P<.17 d<.14)",  true, 0.14f, 0.22f, 0.17f, 0.0f, 0.55f, 0.25f, 0.20f});
                    }
                }

                auto eval_domain = [&](const std::vector<int>& ids, const PplMode& pm,
                                       double& out_ppl_post, double& out_ppl_all, double& out_toks, double& out_vram, double& out_corg) {
                    glm.enable_sieve = pm.sieve;
                    glm.rdte_ram_tau = pm.rdte_ram;
                    glm.pg24_tau2 = pm.tau2;
                    glm.pg24_tau1 = pm.tau1;
                    glm.sieve_gravity = pm.grav;
                    double nll_post = 0.0, nll_all = 0.0;
                    int cnt_post = 0, cnt_all = 0;
                    double post_ms = 0.0;
                    uint64_t h_vram = 0, h_tot = 0, h_corg = 0;
                    for (int ch = 0; ch < n_chunks; ++ch) {
                        int base = ch * C;
                        if (base + C > (int)ids.size()) break;
                        glm.reset_state();
                        glm.reset_sieve();
                        glm.sieve_recording = pm.sieve;
                        glm.stats = {};
                        for (int i = 0; i < C - 1; ++i) {
                            if (i == pf_cut) {
                                glm.sieve_recording = false;
                                if (pm.sieve) glm.apply_prompt_sieve(glm_sieve_max_nvme, pm.wh, pm.ws, pm.wp);
                                glm.stats = {};
                            }
                            glm.forward_token(ids[base + i], i, 0.0f, true);
                            double nll = glm.eval_last_nll(ids[base + i + 1]);
                            nll_all += nll; cnt_all++;
                            if (i >= pf_cut) { nll_post += nll; cnt_post++; }
                        }
                        post_ms += glm.stats.total_ms;
                        h_vram += glm.stats.hits_vault + glm.stats.hits_dyn;
                        h_corg += glm.stats.skipped_corg;
                        h_tot  += glm.stats.hits_vault + glm.stats.hits_dyn + glm.stats.misses_ram + glm.stats.misses_nvme + glm.stats.skipped_corg;
                    }
                    out_ppl_post = exp(nll_post / std::max(1, cnt_post));
                    out_ppl_all  = exp(nll_all  / std::max(1, cnt_all));
                    out_toks = cnt_post / std::max(1e-6, post_ms / 1000.0);
                    out_vram = 100.0 * (double)h_vram / std::max<uint64_t>(1, h_tot);
                    out_corg = 100.0 * (double)h_corg / std::max<uint64_t>(1, h_tot);
                };

                for (const auto& m : modes) {
                    double pc_post, pc_all, tc, vc, cc;
                    double pw_post, pw_all, tw, vw, cw;
                    eval_domain(code_ids, m, pc_post, pc_all, tc, vc, cc);
                    eval_domain(wt2_ids,  m, pw_post, pw_all, tw, vw, cw);
                    printf("  %-26s | CODE PPL=%.4f (all=%.4f) @ %5.2f tok/s (VRAM=%4.1f%% drop=%4.1f%%) | WT2 PPL=%.4f (all=%.4f) @ %5.2f tok/s (VRAM=%4.1f%% drop=%4.1f%%)\n",
                           m.name, pc_post, pc_all, tc, vc, cc, pw_post, pw_all, tw, vw, cw);
                    fflush(stdout);
                }
                return 0;
            }

            if (serve_port > 0) {
                std::mt19937 rng((unsigned int)std::chrono::steady_clock::now().time_since_epoch().count());
                std::vector<int> live_tokens;
                std::vector<yogo::ChatMessage> live_msgs;
                std::string live_effort;
                bool sieve_carved = false;
                std::string badge = "GLM-5.3-Flash 320B &middot; Zero-NVMe";
                if (glm.enable_sieve && (glm.auto_gravity || glm.sieve_gravity > 0.0f) && glm_mtp_k > 0 && glm.mtp_loaded)
                    badge = glm.auto_gravity ? "GLM-5.3-Flash 320B &middot; Auto-Gravity + Regime-Flip MTP"
                                             : "GLM-5.3-Flash 320B &middot; Sieve-Gravity + Regime-Flip MTP";
                else if (glm.enable_sieve)
                    badge += " Prompt Sieve";

                yogo::run_http_server(serve_port, [&](const yogo::ChatRequest& req, std::function<bool(const std::string&, bool)> on_tok, std::function<void(const yogo::ToolCall&)> on_tool) {
                    (void)on_tool;
                    bool in_think = false;
                    // Fast exact multi-turn KV/KDA continuation: if req.messages extends live_msgs with same effort,
                    // encode ONLY the newly appended turn tokens and continue from live_tokens.size()!
                    bool msg_prefix_hit = (!live_tokens.empty() && !live_msgs.empty() &&
                                           req.reasoning_effort == live_effort &&
                                           req.messages.size() > live_msgs.size());
                    if (msg_prefix_hit) {
                        for (size_t i = 0; i < live_msgs.size(); ++i) {
                            if (req.messages[i].role != live_msgs[i].role || req.messages[i].content != live_msgs[i].content) {
                                msg_prefix_hit = false;
                                break;
                            }
                        }
                    }

                    std::vector<int> prompt_ids;
                    size_t start_pos = 0;
                    if (msg_prefix_hit) {
                        prompt_ids = live_tokens;
                        start_pos = live_tokens.size();
                        bool no_think = (req.reasoning_effort == "none" || req.reasoning_effort == "off");
                        auto append_enc = [&](const std::string& s) {
                            if (s.empty()) return;
                            auto v = glm.tok.encode(s);
                            prompt_ids.insert(prompt_ids.end(), v.begin(), v.end());
                        };
                        for (size_t i = live_msgs.size(); i < req.messages.size(); ++i) {
                            const auto& m = req.messages[i];
                            if (m.role == "user") { prompt_ids.push_back(154827); append_enc(m.content); }
                            else if (m.role == "system") { prompt_ids.push_back(154826); append_enc(m.content); }
                            else if (m.role == "tool") { prompt_ids.push_back(154829); append_enc(m.content); }
                            else if (m.role == "assistant") { prompt_ids.push_back(154828); prompt_ids.push_back(154841); prompt_ids.push_back(154842); append_enc(m.content); }
                        }
                        prompt_ids.push_back(154828); // <|assistant|>
                        prompt_ids.push_back(154841); // <think>
                        if (no_think) { prompt_ids.push_back(154842); in_think = false; }
                        else { in_think = true; }
                    } else {
                        prompt_ids = glm.encode_glm5_messages(req.messages, req.reasoning_effort, in_think);
                        glm.reset_state();
                        glm.reset_session_sieve();
                        live_tokens.clear();
                        live_msgs.clear();
                        sieve_carved = false;
                    }
                    if ((int)prompt_ids.size() >= gopt.max_ctx - 32) {
                        prompt_ids.resize(gopt.max_ctx - 32);
                    }

                    // Always sieve on Turn 1, and re-sieve on Turn 2+ whenever a new user message (>= 6 tok) arrives
                    // so topic shifts (e.g. "hi" -> "write Python code") immediately re-carve VRAM unbiased!
                    size_t new_pf_toks = prompt_ids.size() - start_pos;
                    bool do_sieve = glm.enable_sieve && (!sieve_carved || new_pf_toks >= 6);
                    if (do_sieve) {
                        glm.reset_sieve();
                        glm.sieve_recording = true;
                    }
                    glm.stats = {};

                    printf("[YogoServer-GLM5] Request: %zu msg(s), %zu prompt tok (cached %zu, prefill %zu), effort=%s, temp=%.2f\n",
                           req.messages.size(), prompt_ids.size(), start_pos, prompt_ids.size() - start_pos,
                           req.reasoning_effort.c_str(), req.temperature);
                    fflush(stdout);

                    auto tp0 = std::chrono::steady_clock::now();
                    if (glm_mtp_k > 0 && glm.mtp_loaded && start_pos > 0 && start_pos < prompt_ids.size()) {
                        glm.mtp_update_kv(prompt_ids[start_pos], glm.d_mtp_h0, (int)start_pos - 1);
                    }
                    for (size_t i = start_pos; i < prompt_ids.size(); ++i) {
                        glm.forward_token(prompt_ids[i], (int)i, 0.0f, (i + 1 == prompt_ids.size()));
                        if (glm_mtp_k > 0 && glm.mtp_loaded && i + 1 < prompt_ids.size()) {
                            glm.mtp_update_kv(prompt_ids[i + 1], glm.d_h_last, (int)i);
                        }
                    }
                    live_tokens = prompt_ids;
                    glm.sieve_recording = false;
                    bool srv_need_self = false;
                    if (do_sieve) {
                        if (glm.auto_gravity) {
                            srv_need_self = glm.apply_auto_sieve((int)new_pf_toks, false, glm_sieve_max_nvme);
                        } else {
                            glm.apply_prompt_sieve(glm_sieve_max_nvme);
                        }
                        sieve_carved = true;
                    }
                    double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

                    std::vector<int> recent;
                    recent.reserve(256);
                    float eff_temp = (glm_temp > 0.0f) ? glm_temp : req.temperature;
                    int next_tok = glm.sample_top32(eff_temp, req.top_p, recent, rng, 1.08f);

                    glm.stats = {};
                    int cur_pos = (int)prompt_ids.size();
                    int limit = std::min(req.max_tokens, gopt.max_ctx - cur_pos - 1);
                    int generated = 0;
                    std::string assistant_visible;
                    int adapt_rec_left = 0;
                    int adapt_cooldown = 0;
                    uint64_t win_vram = 0, win_tot = 0;
                    int win_toks = 0;
                    int mtp_rounds = 0, mtp_acc = 0, mtp_tot = 0;
                    auto td0 = std::chrono::steady_clock::now();

                    if (glm_mtp_k > 0 && glm.mtp_loaded) {
                        int K = std::min(glm_mtp_k, yogo::Glm5NextEngine::TSD_MAX_K);
                        cudaSetDevice(glm.dev_fast);
                        cudaMemcpyAsync(glm.d_mtp_h0, glm.d_h_last, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                        int cur_tok = next_tok;
                        bool stop_gen = false;
                        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                        float srv_rep = 1.08f;
                        int self_sieve_left = (glm.auto_gravity && srv_need_self) ? 24 : 0;
                        bool loop_latched = false;
                        int rep_boost_left = 0;
                        if (self_sieve_left > 0) glm.session_rec_active = true;
                        while (generated < limit && cur_pos < gopt.max_ctx - K - 1 && !stop_gen) {
                            if (cur_tok == glm.model.cfg.eos_id || cur_tok == 154820 || cur_tok == 154827) break;
                            glm.save_kda_ckpt();
                            int vtoks[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                            int32_t q_ids[yogo::Glm5NextEngine::TSD_MAX_K][32];
                            float   q_probs[yogo::Glm5NextEngine::TSD_MAX_K][32];
                            vtoks[0] = cur_tok;
                            std::vector<int> draft_rec = recent;
                            draft_rec.push_back(cur_tok);
                            if (draft_rec.size() > 256) draft_rec.erase(draft_rec.begin());
                            float* h_in = glm.d_mtp_h0;
                            float* h_out = glm.d_mtp_h1;
                            int dt = cur_tok;
                            int K_eff = 0;
                            for (int k = 0; k < K; ++k) {
                                glm.mtp_draft_step(dt, h_in, h_out, (cur_pos - 1) + k);
                                yogo::Glm5NextEngine::build_top32_dist(
                                    glm.last_mtp_top_val, glm.last_mtp_top_id,
                                    eff_temp, req.top_p, draft_rec, srv_rep, q_ids[k], q_probs[k]);
                                dt = yogo::Glm5NextEngine::sample_dist32(q_ids[k], q_probs[k], rng);
                                vtoks[k + 1] = dt;
                                draft_rec.push_back(dt);
                                if (draft_rec.size() > 256) draft_rec.erase(draft_rec.begin());
                                std::swap(h_in, h_out);
                                K_eff = k + 1;
                                if (glm_mtp_conf > 0.0f && glm.last_mtp_p1 < glm_mtp_conf) break;
                            }
                            int out_v[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                            glm.verify_batch_exact(vtoks, K_eff + 1, cur_pos, out_v);

                            // Exact Leviathan et al. speculative rejection sampling with temp + top-p + 256-tok repeat penalty!
                            std::vector<int> ver_rec = recent;
                            ver_rec.push_back(vtoks[0]);
                            if (ver_rec.size() > 256) ver_rec.erase(ver_rec.begin());
                            int a = 0;
                            int next_sampled = out_v[0];
                            for (int b = 0; b < K_eff; ++b) {
                                int32_t p_ids[32]; float p_probs[32];
                                yogo::Glm5NextEngine::build_top32_dist(
                                    glm.last_batch_top_val[b], glm.last_batch_top_id[b],
                                    eff_temp, req.top_p, ver_rec, srv_rep, p_ids, p_probs);
                                int cand = vtoks[b + 1];
                                float pt = 0.0f, qd = 0.0f;
                                for (int i = 0; i < 32; ++i) {
                                    if (p_ids[i] == cand) pt = p_probs[i];
                                    if (q_ids[b][i] == cand) qd = q_probs[b][i];
                                }
                                bool accept = (eff_temp <= 1e-4f)
                                    ? (p_ids[0] == cand)
                                    : (pt >= qd || u01(rng) * std::max(1e-9f, qd) <= pt);
                                if (accept) {
                                    a = b + 1;
                                    ver_rec.push_back(cand);
                                    if (ver_rec.size() > 256) ver_rec.erase(ver_rec.begin());
                                } else {
                                    if (eff_temp <= 1e-4f) {
                                        next_sampled = p_ids[0];
                                    } else {
                                        float res_p[32], rsum = 0.0f;
                                        for (int i = 0; i < 32; ++i) {
                                            float qi = 0.0f;
                                            for (int j = 0; j < 32; ++j) if (q_ids[b][j] == p_ids[i]) { qi = q_probs[b][j]; break; }
                                            res_p[i] = std::max(0.0f, p_probs[i] - qi);
                                            rsum += res_p[i];
                                        }
                                        if (rsum > 1e-9f) {
                                            float invr = 1.0f / rsum;
                                            for (int i = 0; i < 32; ++i) res_p[i] *= invr;
                                            next_sampled = yogo::Glm5NextEngine::sample_dist32(p_ids, res_p, rng);
                                        } else {
                                            next_sampled = yogo::Glm5NextEngine::sample_dist32(p_ids, p_probs, rng);
                                        }
                                    }
                                    break;
                                }
                            }
                            if (a == K_eff) {
                                int32_t p_ids[32]; float p_probs[32];
                                yogo::Glm5NextEngine::build_top32_dist(
                                    glm.last_batch_top_val[K_eff], glm.last_batch_top_id[K_eff],
                                    eff_temp, req.top_p, ver_rec, srv_rep, p_ids, p_probs);
                                next_sampled = yogo::Glm5NextEngine::sample_dist32(p_ids, p_probs, rng);
                            }
                            if (a < K_eff) glm.replay_kda_to(a, K_eff + 1);
                            for (int j = 1; j <= a; ++j) {
                                glm.mtp_update_kv(vtoks[j], glm.d_tsd_norm + (size_t)(j - 1) * glm.D, cur_pos + j - 1);
                            }
                            cudaMemcpyAsync(glm.d_mtp_h0, glm.d_tsd_norm + (size_t)a * glm.D, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                            mtp_rounds++;
                            mtp_tot += K_eff;
                            mtp_acc += a;

                            int emitted_this = 0;
                            for (int j = 0; j <= a && generated < limit; ++j) {
                                int t_emit = vtoks[j];
                                if (t_emit == glm.model.cfg.eos_id || t_emit == 154820 || t_emit == 154827) {
                                    stop_gen = true;
                                    break;
                                }
                                if (t_emit == 154841) {
                                    in_think = true;
                                } else if (t_emit == 154842) {
                                    in_think = false;
                                } else {
                                    std::string piece = glm.tok.decode_token(t_emit);
                                    if (!piece.empty()) {
                                        if (!in_think) assistant_visible += piece;
                                        if (!on_tok(piece, in_think)) { stop_gen = true; break; }
                                    }
                                }
                                live_tokens.push_back(t_emit);
                                recent.push_back(t_emit);
                                if (recent.size() > 256) recent.erase(recent.begin());
                                generated++;
                                emitted_this++;
                            }
                            cur_pos += emitted_this;
                            cur_tok = next_sampled;
                            if (glm.auto_gravity && !stop_gen) {
                                // Instant latched loop breaker: if any 6-gram repeats inside last 256 tokens,
                                // drop gravity to 0.0 for the rest of this reply and boost rep_penalty to 1.16!
                                if (yogo::Glm5NextEngine::detect_6gram_repeat(recent)) {
                                    if (!loop_latched) {
                                        printf("\n[AUTO-GRAV] 6-gram repeat detected -> latching gravity=0.000 & rep_penalty=1.16\n");
                                        fflush(stdout);
                                    }
                                    loop_latched = true;
                                    self_sieve_left = 0;
                                    glm.session_rec_active = false;
                                    glm.set_live_gravity(0.0f);
                                    srv_rep = 1.16f;
                                    rep_boost_left = 64;
                                } else if (rep_boost_left > 0) {
                                    rep_boost_left -= emitted_this;
                                    if (rep_boost_left <= 0) srv_rep = 1.08f;
                                } else if (self_sieve_left > 0 && !loop_latched) {
                                    self_sieve_left -= emitted_this;
                                    if (self_sieve_left <= 0) {
                                        glm.session_rec_active = false;
                                        glm.apply_auto_sieve(24, true, glm_sieve_max_nvme);
                                    }
                                }
                            }
                        }
                    } else {
                    for (int g = 0; g < limit; ++g) {
                        if (next_tok == glm.model.cfg.eos_id || next_tok == 154820 || next_tok == 154827) {
                            break;
                        }
                        if (next_tok == 154841) {
                            in_think = true;
                        } else if (next_tok == 154842) {
                            in_think = false;
                        } else {
                            std::string piece = glm.tok.decode_token(next_tok);
                            if (!piece.empty()) {
                                if (!in_think) assistant_visible += piece;
                                if (!on_tok(piece, in_think)) break;
                            }
                        }
                        generated++;
                        recent.push_back(next_tok);
                        if (recent.size() > 64) recent.erase(recent.begin());

                        // Adaptive Mid-Generation Sieve: if rolling 16-tok VRAM hit drops <40% (topic shift on Turn 2+),
                        // record 8 tokens of router activations and run a ~1s pure-PCIe Sieve refresh!
                        uint64_t b_v = glm.stats.hits_vault + glm.stats.hits_dyn;
                        uint64_t b_t = b_v + glm.stats.misses_ram + glm.stats.misses_nvme + glm.stats.skipped_corg;
                        glm.forward_token(next_tok, cur_pos++, 0.0f, true);
                        uint64_t a_v = glm.stats.hits_vault + glm.stats.hits_dyn;
                        uint64_t a_t = a_v + glm.stats.misses_ram + glm.stats.misses_nvme + glm.stats.skipped_corg;
                        win_vram += (a_v - b_v);
                        win_tot  += (a_t - b_t);
                        win_toks++;
                        if (glm.enable_sieve && gopt.vram_e12) {
                            if (adapt_rec_left > 0) {
                                if (--adapt_rec_left == 0) {
                                    glm.sieve_recording = false;
                                    glm.apply_prompt_sieve(glm_sieve_max_nvme);
                                    adapt_cooldown = 48;
                                    win_vram = 0; win_tot = 0; win_toks = 0;
                                }
                            } else if (adapt_cooldown > 0) {
                                adapt_cooldown--;
                            } else if (win_toks >= 16) {
                                double vr = (double)win_vram / std::max<uint64_t>(1, win_tot);
                                win_vram = 0; win_tot = 0; win_toks = 0;
                                if (vr < 0.40) {
                                    glm.reset_sieve();
                                    glm.sieve_recording = true;
                                    adapt_rec_left = 8;
                                }
                            }
                        }

                        live_tokens.push_back(next_tok);
                        next_tok = glm.sample_top32(eff_temp, req.top_p, recent, rng, 1.05f);
                    }
                    }
                    glm.sieve_recording = false;
                    live_msgs = req.messages;
                    live_msgs.push_back({"assistant", assistant_visible});
                    live_effort = req.reasoning_effort;
                    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                    size_t prefilled = prompt_ids.size() - start_pos;
                    if (mtp_rounds > 0) {
                        printf("[YogoServer-GLM5] Done: prefill %.1f tok/s (%zu tok in %.2fs) | decode %.2f tok/s (%d tok in %.2fs | MTP K=%d accept=%.1f%% avg=%.2f tok/rd)\n",
                               prefilled / std::max(0.001, pre_s), prefilled, pre_s,
                               generated / std::max(0.001, dec_s), generated, dec_s,
                               glm_mtp_k, 100.0 * mtp_acc / std::max(1, mtp_tot), (double)generated / std::max(1, mtp_rounds));
                    } else {
                        printf("[YogoServer-GLM5] Done: prefill %.1f tok/s (%zu tok in %.2fs) | decode %.2f tok/s (%d tok in %.2fs)\n",
                               prefilled / std::max(0.001, pre_s), prefilled, pre_s,
                               generated / std::max(0.001, dec_s), generated, dec_s);
                    }
                    glm.print_stats("Serve-Decode");
                    fflush(stdout);
                }, api_key, bind_all, gopt.max_ctx, "glm-5.3-flash-yogo", badge, "GLM-5.3-Flash 320B");
                return 0;
            }

            if (std::getenv("GLM5_TSD_TEST") != nullptr) {
                auto pids = glm_raw ? glm.tok.encode(prompt) : glm.encode_glm5_prompt(prompt);
                printf("\n=== TIER-SPECULATIVE SELF-DECODING (TSD) ACCEPTANCE TEST ===\n");
                // 1. Full exact reference sequence
                glm.reset_state(); glm.stats = {}; glm.vram_only_draft = false;
                std::vector<int> full_seq = pids;
                int nt = 0, pos = 0;
                for (size_t i = 0; i < pids.size(); ++i, ++pos)
                    nt = glm.forward_token(pids[i], pos, 0.0f, (i + 1 == pids.size()));
                glm.stats = {};
                std::vector<int> ref_gen;
                for (int g = 0; g < n_gen && pos < gopt.max_ctx; ++g, ++pos) {
                    ref_gen.push_back(nt);
                    full_seq.push_back(nt);
                    nt = glm.forward_token(nt, pos, 0.0f, true);
                }
                glm.print_stats("Full Exact");
                printf("[Full Text] ");
                for (int id : ref_gen) printf("%s", glm.tok.decode_token(id).c_str());
                printf("\n");

                // 2. VRAM-only self-draft teacher-forced acceptance rate (renorm=false and renorm=true)
                for (int rn = 0; rn <= 1; ++rn) {
                    glm.reset_state(); glm.stats = {};
                    glm.vram_only_draft = true;
                    glm.vram_only_renorm = (rn == 1);
                    int p = 0;
                    for (size_t i = 0; i < pids.size(); ++i, ++p)
                        nt = glm.forward_token(pids[i], p, 0.0f, (i + 1 == pids.size()));
                    glm.stats = {};
                    int matches = 0, streak_sum = 0, cur_streak = 0, n_streaks = 0;
                    for (size_t g = 0; g < ref_gen.size(); ++g) {
                        bool ok = (nt == ref_gen[g]);
                        if (ok) { matches++; cur_streak++; }
                        else { streak_sum += cur_streak; n_streaks++; cur_streak = 0; }
                        nt = glm.forward_token(ref_gen[g], p++, 0.0f, true);
                    }
                    double alpha = (double)matches / std::max(1, (int)ref_gen.size());
                    double avg_k4 = (1.0 - pow(alpha, 5.0)) / std::max(1e-6, 1.0 - alpha);
                    double avg_k6 = (1.0 - pow(alpha, 7.0)) / std::max(1e-6, 1.0 - alpha);
                    glm.print_stats(rn ? "TSD Draft (renorm=1)" : "TSD Draft (renorm=0)");
                    printf("  Exact Acceptance alpha = %.1f%% (%d/%zu) | Expected tok/verify: K=4 -> %.2fx | K=6 -> %.2fx\n",
                           alpha * 100.0, matches, ref_gen.size(), avg_k4, avg_k6);
                    (void)streak_sum; (void)n_streaks;
                }
                return 0;
            }
            if (std::getenv("GLM5_CGTE_TEST") != nullptr) {
                bool base_ram = (std::getenv("GLM5_CGTE_RAM") != nullptr);
                auto pids = glm_raw ? glm.tok.encode(prompt) : glm.encode_glm5_prompt(prompt);
                printf("\n=== CONFIDENCE-GATED TIER ESCALATION (CGTE) AUROC PROBE (base=%s) ===\n", base_ram ? "VRAM+RAM(0-NVMe)" : "VRAM-only");
                glm.reset_state(); glm.stats = {}; glm.vram_only_draft = false; glm.rdte_nvme_tau = 0.0f;
                int nt = 0, pos = 0;
                for (size_t i = 0; i < pids.size(); ++i, ++pos)
                    nt = glm.forward_token(pids[i], pos, 0.0f, (i + 1 == pids.size()));
                std::vector<int> ref_gen;
                for (int g = 0; g < n_gen && pos < gopt.max_ctx; ++g, ++pos) {
                    ref_gen.push_back(nt);
                    nt = glm.forward_token(nt, pos, 0.0f, true);
                }
                glm.reset_state(); glm.stats = {};
                if (base_ram) { glm.vram_only_draft = false; glm.rdte_nvme_tau = 1.0f; }
                else { glm.vram_only_draft = true; glm.vram_only_renorm = false; glm.rdte_nvme_tau = 0.0f; }
                int p = 0;
                for (size_t i = 0; i < pids.size(); ++i, ++p)
                    nt = glm.forward_token(pids[i], p, 0.0f, (i + 1 == pids.size()));
                struct Row { int ok; float margin, p1, cold_w, nvme_w, nvme_max; };
                std::vector<Row> rows;
                for (size_t g = 0; g < ref_gen.size(); ++g) {
                    int ok = (nt == ref_gen[g]) ? 1 : 0;
                    rows.push_back({ok, glm.last_margin, glm.last_top1_prob, glm.last_cold_w_frac, glm.last_nvme_w_frac, glm.last_nvme_w_max});
                    nt = glm.forward_token(ref_gen[g], p++, 0.0f, true);
                }
                auto auroc = [&](auto fn) {
                    int n1 = 0, n0 = 0; double wins = 0.0;
                    for (const auto& a : rows) if (a.ok) n1++; else n0++;
                    if (n1 == 0 || n0 == 0) return 0.5;
                    for (const auto& a : rows) if (a.ok) {
                        for (const auto& b : rows) if (!b.ok) {
                            float fa = fn(a), fb = fn(b);
                            if (fa > fb) wins += 1.0; else if (fa == fb) wins += 0.5;
                        }
                    }
                    return wins / ((double)n1 * n0);
                };
                int ok_tot = 0; for (auto& r : rows) ok_tot += r.ok;
                printf("Prompt: %s | N=%zu | base_agree=%.1f%% (%d/%zu)\n",
                       prompt.c_str(), rows.size(), 100.0 * ok_tot / rows.size(), ok_tot, rows.size());
                printf("AUROC predicting VRAM==Full:\n");
                printf("  margin(top1-top2) : %.3f\n", auroc([](const Row& r){ return r.margin; }));
                printf("  top1_prob(top32)  : %.3f\n", auroc([](const Row& r){ return r.p1; }));
                printf("  -cold_w_frac      : %.3f\n", auroc([](const Row& r){ return -r.cold_w; }));
                printf("  -nvme_w_frac      : %.3f\n", auroc([](const Row& r){ return -r.nvme_w; }));
                printf("  -nvme_w_max       : %.3f\n", auroc([](const Row& r){ return -r.nvme_max; }));
                printf("Margin gate frontier (skip RAM+NVMe if margin >= tau):\n");
                for (float tau : {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f}) {
                    int skipped = 0, sk_ok = 0;
                    for (auto& r : rows) if (r.margin >= tau) { skipped++; sk_ok += r.ok; }
                    printf("  tau=%3.1f: skip=%5.1f%% (%2d/%2zu) | skipped_exact=%5.1f%% (%2d/%2d) | total_exact=%5.1f%%\n",
                           tau, 100.0 * skipped / rows.size(), skipped, rows.size(),
                           skipped ? 100.0 * sk_ok / skipped : 0.0, sk_ok, skipped,
                           100.0 * (sk_ok + (int)rows.size() - skipped) / rows.size());
                }
                return 0;
            }
            if (glm_interactive) {
                printf("\n[GLM5] Interactive multi-turn chat ready (type 'reset' to clear context, 'exit' to quit).\n");
                std::mt19937 rng((unsigned int)std::chrono::steady_clock::now().time_since_epoch().count());
                std::vector<yogo::ChatMessage> hist;
                std::vector<int> live_tokens;
                bool sieve_carved = false;
                std::string line;
                while (true) {
                    printf("\nYou> ");
                    fflush(stdout);
                    if (!std::getline(std::cin, line) || line == "exit" || line == "quit") break;
                    if (line.empty()) continue;
                    if (line == "reset" || line == "/reset" || line == "clear") {
                        hist.clear(); live_tokens.clear(); sieve_carved = false;
                        glm.reset_state();
                        printf("[GLM5] Context cleared.\n");
                        continue;
                    }
                    hist.push_back({"user", line});
                    bool in_think = false;
                    auto pids = glm.encode_glm5_messages(hist, effort, in_think);
                    size_t start_pos = 0;
                    bool hit_live = (!live_tokens.empty() && live_tokens.size() < pids.size() &&
                                     std::equal(live_tokens.begin(), live_tokens.end(), pids.begin()));
                    if (hit_live) {
                        start_pos = live_tokens.size();
                    } else {
                        glm.reset_state();
                        live_tokens.clear();
                        sieve_carved = false;
                    }
                    bool do_sieve = (glm.enable_sieve && !sieve_carved);
                    if (do_sieve) { glm.reset_sieve(); glm.sieve_recording = true; }
                    glm.stats = {};
                    auto tp0 = std::chrono::steady_clock::now();
                    for (size_t i = start_pos; i < pids.size(); ++i) {
                        glm.forward_token(pids[i], (int)i, 0.0f, (i + 1 == pids.size()));
                    }
                    live_tokens = pids;
                    glm.sieve_recording = false;
                    if (do_sieve) { glm.apply_prompt_sieve(glm_sieve_max_nvme); sieve_carved = true; }
                    double ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                    printf("GLM5> "); fflush(stdout);

                    std::vector<int> recent;
                    recent.reserve(64);
                    int next_tok = glm.sample_top32(glm_temp, 0.95f, recent, rng, glm_temp > 0.0f ? 1.05f : 1.0f);
                    glm.stats = {};
                    int cur_pos = (int)pids.size();
                    std::string reply;
                    auto td0 = std::chrono::steady_clock::now();
                    int gen = 0;
                    for (int g = 0; g < n_gen && cur_pos < gopt.max_ctx - 1; ++g) {
                        if (next_tok == glm.model.cfg.eos_id || next_tok == 154820 || next_tok == 154827) break;
                        if (next_tok == 154841) { in_think = true; printf("<think>"); }
                        else if (next_tok == 154842) { in_think = false; printf("</think>\n"); }
                        else {
                            std::string piece = glm.tok.decode_token(next_tok);
                            printf("%s", piece.c_str());
                            if (!in_think) reply += piece;
                        }
                        fflush(stdout);
                        gen++;
                        recent.push_back(next_tok);
                        if (recent.size() > 64) recent.erase(recent.begin());
                        glm.forward_token(next_tok, cur_pos++, 0.0f, true);
                        live_tokens.push_back(next_tok);
                        next_tok = glm.sample_top32(glm_temp, 0.95f, recent, rng, glm_temp > 0.0f ? 1.05f : 1.0f);
                    }
                    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                    hist.push_back({"assistant", reply});
                    printf("\n[%d tok | %.2f tok/s | TTFT %.2fs]\n", gen, gen / std::max(0.001, dec_s), ttft_s);
                }
            } else if (!glm_prompt_file.empty()) {
                std::ifstream pf(glm_prompt_file);
                if (!pf) { fprintf(stderr, "ERROR: cannot open --prompt-file %s\n", glm_prompt_file.c_str()); return 1; }
                std::string line;
                int pidx = 0;
                while (std::getline(pf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                    if (line.empty() || line[0] == '#') continue;
                    size_t t1 = line.find('\t');
                    size_t t2 = (t1 != std::string::npos) ? line.find('\t', t1 + 1) : std::string::npos;
                    std::string id = (t1 != std::string::npos) ? line.substr(0, t1) : ("p" + std::to_string(pidx));
                    int mnew = (t1 != std::string::npos && t2 != std::string::npos) ? atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()) : n_gen;
                    std::string ptxt = (t2 != std::string::npos) ? line.substr(t2 + 1) : line;
                    // Unescape literal \n
                    std::string unesc;
                    for (size_t k = 0; k < ptxt.size(); ++k) {
                        if (ptxt[k] == '\\' && k + 1 < ptxt.size() && ptxt[k + 1] == 'n') { unesc.push_back('\n'); ++k; }
                        else unesc.push_back(ptxt[k]);
                    }
                    printf("\n<<<PROMPT_START id=%s max_new=%d>>>\n", id.c_str(), mnew);
                    fflush(stdout);
                    run_one(unesc, mnew);
                    printf("\n<<<PROMPT_END id=%s>>>\n", id.c_str());
                    fflush(stdout);
                    pidx++;
                }
            } else if (std::getenv("GLM5_DIAG_RUST") != nullptr) {
                auto run_two_stage = [&](const char* tag, const std::string& ptxt, int warm_toks, bool prop, float grav, int prot) {
                    printf("\n==================== DIAG: %s ====================\n", tag);
                    fflush(stdout);
                    glm.reset_state();
                    glm.reset_sieve();
                    glm.reset_session_sieve();
                    glm.sieve_prop = prop;
                    glm.sieve_protect = prot;
                    glm.sieve_gravity = 0.0f; // ALWAYS start prefill unbiased
                    glm.sieve_recording = glm.enable_sieve;
                    glm.stats = {};
                    bool st_thk = false;
                    std::vector<yogo::ChatMessage> msgs = {{"user", ptxt}};
                    auto pids = glm.encode_glm5_messages(msgs, "none", st_thk);
                    int pos = 0, next_tok = 0;
                    for (size_t i = 0; i < pids.size(); ++i, ++pos) {
                        next_tok = glm.forward_token(pids[i], pos, 0.0f, (i + 1 == pids.size()));
                        if (glm_mtp_k > 0 && glm.mtp_loaded && i + 1 < pids.size())
                            glm.mtp_update_kv(pids[i + 1], glm.d_h_last, pos);
                    }
                    glm.sieve_recording = false;
                    glm.sieve_gravity = (warm_toks > 0) ? 0.0f : grav;
                    if (glm.enable_sieve) glm.apply_prompt_sieve(glm_sieve_max_nvme);

                    int K = std::min(glm_mtp_k, yogo::Glm5NextEngine::TSD_MAX_K);
                    cudaSetDevice(glm.dev_fast);
                    cudaMemcpyAsync(glm.d_mtp_h0, glm.d_h_last, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                    int cur_tok = next_tok, emitted = 0, rounds = 0, acc_d = 0, tot_d = 0;
                    bool did_resieve = (warm_toks <= 0);
                    if (!did_resieve) glm.session_rec_active = true;
                    glm.stats = {};
                    auto t_gen0 = std::chrono::steady_clock::now();
                    auto t_post = t_gen0;
                    int post_emitted = 0;
                    uint64_t post_vram = 0, post_ram = 0;
                    printf("[Output] ");
                    while (emitted < n_gen && pos < gopt.max_ctx - K - 1) {
                        if (cur_tok == glm.model.cfg.eos_id || cur_tok == 154820 || cur_tok == 154827) break;
                        glm.save_kda_ckpt();
                        int vtoks[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        vtoks[0] = cur_tok;
                        float* h_in = glm.d_mtp_h0;
                        float* h_out = glm.d_mtp_h1;
                        int dt = cur_tok, K_eff = 0;
                        for (int k = 0; k < K; ++k) {
                            dt = glm.mtp_draft_step(dt, h_in, h_out, (pos - 1) + k);
                            vtoks[k + 1] = dt;
                            std::swap(h_in, h_out);
                            K_eff = k + 1;
                            if (glm_mtp_conf > 0.0f && glm.last_mtp_p1 < glm_mtp_conf) break;
                        }
                        int out_v[yogo::Glm5NextEngine::TSD_MAX_K + 1];
                        glm.verify_batch_exact(vtoks, K_eff + 1, pos, out_v);
                        int a = 0;
                        while (a < K_eff && out_v[a] == vtoks[a + 1]) a++;
                        if (a < K_eff) glm.replay_kda_to(a, K_eff + 1);
                        for (int j = 1; j <= a; ++j)
                            glm.mtp_update_kv(vtoks[j], glm.d_tsd_norm + (size_t)(j - 1) * glm.D, pos + j - 1);
                        cudaMemcpyAsync(glm.d_mtp_h0, glm.d_tsd_norm + (size_t)a * glm.D, (size_t)glm.D * 4, cudaMemcpyDeviceToDevice, glm.st_fast);
                        rounds++; tot_d += K_eff; acc_d += a;
                        bool hit_eos = false;
                        int em_now = 0;
                        for (int j = 0; j <= a && emitted < n_gen; ++j) {
                            int t_emit = vtoks[j];
                            if (t_emit == glm.model.cfg.eos_id || t_emit == 154820 || t_emit == 154827) { hit_eos = true; break; }
                            printf("%s", glm.tok.decode_token(t_emit).c_str());
                            emitted++; em_now++;
                        }
                        fflush(stdout);
                        if (hit_eos) break;
                        pos += (a + 1);
                        cur_tok = out_v[a];
                        if (did_resieve) {
                            post_emitted += em_now;
                        } else if (emitted >= warm_toks) {
                            did_resieve = true;
                            glm.session_rec_active = false;
                            // Carve VRAM from the REAL generated code experts (85% session + 15% prompt)!
                            for (int ml = 0; ml < glm.L_moe; ++ml) {
                                double ss = 0.0, sp = 0.0;
                                for (int e = 0; e < glm.E; ++e) {
                                    ss += glm.session_hard[(size_t)ml * glm.E + e];
                                    sp += glm.sieve_hard[(size_t)ml * glm.E + e];
                                }
                                for (int e = 0; e < glm.E; ++e) {
                                    size_t idx = (size_t)ml * glm.E + e;
                                    double sn = (ss > 1e-9) ? (glm.session_hard[idx] / ss) : 0.0;
                                    double pn = (sp > 1e-9) ? (glm.sieve_hard[idx] / sp) : 0.0;
                                    glm.sieve_hard[idx] = 0.85 * sn + 0.15 * pn;
                                }
                            }
                            printf("\n--- [RE-SIEVE AT %d TOK -> GRAV %s%.2f] ---\n", emitted, prop ? "PROP " : "+", grav);
                            glm.sieve_gravity = grav;
                            glm.apply_prompt_sieve(glm_sieve_max_nvme, 0.75f, 0.10f, 0.15f);
                            glm.stats = {};
                            t_post = std::chrono::steady_clock::now();
                            post_emitted = 0;
                        }
                    }
                    double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - (warm_toks > 0 ? t_post : t_gen0)).count();
                    int n_m = (warm_toks > 0) ? post_emitted : emitted;
                    uint64_t hv = glm.stats.hits_vault + glm.stats.hits_dyn;
                    uint64_t ht = hv + glm.stats.misses_ram + glm.stats.misses_nvme;
                    printf("\n[DIAG %s] tot=%d tok | post=%d tok @ %.2f tok/s | VRAM=%.1f%% | acc=%.1f%%\n",
                           tag, emitted, n_m, n_m / std::max(1e-6, dt_s),
                           100.0 * hv / std::max<uint64_t>(1, ht),
                           100.0 * acc_d / std::max(1, tot_d));
                    fflush(stdout);
                };
                std::string p_rust = "i need a rust program for scraping a website that takes targets from a text file";
                std::string p_py   = "i need a python program for scraping a website that takes targets from a text file";
                run_two_stage("1_RUST_EXACT_G0",         p_rust,  0, false, 0.00f, 0);
                run_two_stage("2_RUST_WARM60_ADD_0.12",  p_rust, 60, false, 0.12f, 0);
                run_two_stage("3_RUST_WARM60_PROP_1.00", p_rust, 60, true,  1.00f, 0);
                run_two_stage("4_PY_ADD_0.12_FROM_0",    p_py,    0, false, 0.12f, 0);
            } else if (std::getenv("GLM5_SWEEP_PROP") != nullptr) {
                struct Cfg { float a; int p; };
                Cfg cfgs[] = {{0.50f, 0}, {0.75f, 0}, {1.00f, 0}, {1.00f, 2}, {1.50f, 2}};
                for (const auto& c : cfgs) {
                    printf("\n==================== SWEEP PROP alpha=%.2f protect=%d ====================\n", c.a, c.p);
                    fflush(stdout);
                    glm.sieve_prop = true;
                    glm.sieve_gravity = c.a;
                    glm.sieve_protect = c.p;
                    run_one(prompt, n_gen);
                }
            } else {
                run_one(prompt, n_gen);
            }
            return 0;
        }
        if (probe.cfg.arch == "qwen35moe") {
            gopt.mtp_k = glm_mtp_k;
            auto q35_ptr = std::make_unique<yogo::Qwen35NextEngine>();
            yogo::Qwen35NextEngine& q35 = *q35_ptr;
            std::string pg24_p = !gopt.cold_e12_path.empty() ? gopt.cold_e12_path : e8;
            if (!q35.load(gguf, pg24_p, gopt, q35_mtp_dense, q35_mtp_pg24)) return 1;
            q35.enable_sieve = glm_sieve;
            q35.sieve_gravity = glm_sieve_gravity;
            q35.sieve_protect = (glm_sieve_protect >= 0) ? glm_sieve_protect : 0;
            q35.mtp_rdte_tau = glm_mtp_rdte;

            auto run_q35_one = [&](const std::string& ptxt, int max_new) {
                q35.reset_state();
                q35.reset_sieve();
                q35.sieve_recording = q35.enable_sieve;
                q35.stats = {};
                bool in_thk = false;
                std::vector<yogo::ChatMessage> msgs = {{"user", ptxt}};
                std::vector<int> pids = glm_raw ? q35.tok.encode(ptxt)
                    : q35.encode_qwen35_messages(msgs, glm_no_think ? "none" : effort, in_thk);
                printf("\n[QWEN35] Prompt (%zu tok): %s\n", pids.size(), ptxt.substr(0, 120).c_str());
                auto tp0 = std::chrono::steady_clock::now();
                int next_tok = 0, pos = 0;
                // Chunked B=4 prefill (4x faster TTFT with exact causal DeltaNet & GQA!)
                for (size_t i = 0; i < pids.size(); ) {
                    int chunk = std::min(4, (int)(pids.size() - i));
                    int out_c[4] = {0};
                    bool need_log = (i + chunk == pids.size());
                    q35.forward_batch(pids.data() + i, chunk, pos, out_c, need_log, false);
                    if (glm_mtp_k > 0 && q35.mtp_loaded) {
                        for (int j = 0; j < chunk; ++j) {
                            if (i + j + 1 < pids.size())
                                q35.mtp_update_kv(pids[i + j + 1], q35.d_h_batch + (size_t)j * q35.D, pos + j);
                        }
                    }
                    if (need_log) next_tok = out_c[chunk - 1];
                    i += chunk; pos += chunk;
                }
                q35.sieve_recording = false;
                if (q35.enable_sieve) q35.apply_prompt_sieve();
                double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                uint64_t phv = q35.stats.hits_vault + q35.stats.hits_dyn;
                uint64_t pht = phv + q35.stats.misses_ram;
                printf("[Prefill] %zu tok | %.2f tok/s | TTFT %.1f ms | VRAM=%.1f%%\n\n[Output] ",
                       pids.size(), pids.size() / std::max(1e-6, pre_ms / 1000.0), pre_ms,
                       100.0 * phv / std::max<uint64_t>(1, pht));
                fflush(stdout);

                q35.stats = {};
                auto tg0 = std::chrono::steady_clock::now();
                int emitted = 0;
                if (glm_mtp_k > 0 && q35.mtp_loaded) {
                    int K = std::min(glm_mtp_k, yogo::Qwen35NextEngine::TSD_MAX_K);
                    cudaSetDevice(q35.dev_fast);
                    cudaMemcpyAsync(q35.d_mtp_h0, q35.d_h_last, (size_t)q35.D * 4, cudaMemcpyDeviceToDevice, q35.st_fast);
                    int cur_tok = next_tok, rounds = 0, tot_d = 0, acc_d = 0;
                    while (emitted < max_new && pos < gopt.max_ctx - K - 1) {
                        if (cur_tok == 248046 || cur_tok == 248044) break;
                        q35.save_gdn_ckpt();
                        int vtoks[8]; vtoks[0] = cur_tok;
                        float* hi = q35.d_mtp_h0; float* ho = q35.d_mtp_h1;
                        int dt = cur_tok, K_eff = 0;
                        for (int k = 0; k < K; ++k) {
                            dt = q35.mtp_draft_step(dt, hi, ho, (pos - 1) + k);
                            vtoks[k + 1] = dt;
                            std::swap(hi, ho);
                            K_eff = k + 1;
                            if (glm_mtp_conf > 0.0f && q35.last_mtp_p1 < glm_mtp_conf) break;
                        }
                        int out_v[8];
                        q35.forward_batch(vtoks, K_eff + 1, pos, out_v, true, true);
                        int a = 0;
                        while (a < K_eff && out_v[a] == vtoks[a + 1]) a++;
                        if (a < K_eff) q35.replay_gdn_to(a);
                        for (int j = 1; j <= a; ++j)
                            q35.mtp_update_kv(vtoks[j], q35.d_h_batch + (size_t)(j - 1) * q35.D, pos + j - 1);
                        cudaMemcpyAsync(q35.d_mtp_h0, q35.d_h_batch + (size_t)a * q35.D, (size_t)q35.D * 4, cudaMemcpyDeviceToDevice, q35.st_fast);
                        rounds++; tot_d += K_eff; acc_d += a;
                        bool eos = false;
                        for (int j = 0; j <= a && emitted < max_new; ++j) {
                            int te = vtoks[j];
                            if (te == 248046 || te == 248044) { eos = true; break; }
                            if (te == 248068) printf("<think>");
                            else if (te == 248069) printf("</think>\n");
                            else printf("%s", q35.tok.decode_token(te).c_str());
                            fflush(stdout); emitted++;
                        }
                        if (eos) break;
                        pos += (a + 1);
                        cur_tok = out_v[a];
                    }
                    double g_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                    uint64_t hv = q35.stats.hits_vault + q35.stats.hits_dyn;
                    uint64_t ht = hv + q35.stats.misses_ram;
                    printf("\n[QWEN35-MTP K=%d] %d tok | %.2f tok/s | %.1f ms/tok | rounds=%d | avg=%.2f | acc=%.1f%% (%d/%d) | VRAM=%.1f%% (vault=%.1f%% dyn=%.1f%% ram=%.1f%%)\n",
                           K, emitted, emitted / std::max(1e-6, g_s), 1000.0 * g_s / std::max(1, emitted),
                           rounds, (double)emitted / std::max(1, rounds),
                           100.0 * acc_d / std::max(1, tot_d), acc_d, tot_d,
                           100.0 * hv / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.hits_vault / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.hits_dyn   / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.misses_ram / std::max<uint64_t>(1, ht));
                } else {
                    int cur_tok = next_tok;
                    for (int g = 0; g < max_new && pos < gopt.max_ctx - 1; ++g, ++pos) {
                        if (cur_tok == 248046 || cur_tok == 248044) break;
                        if (cur_tok == 248068) printf("<think>");
                        else if (cur_tok == 248069) printf("</think>\n");
                        else printf("%s", q35.tok.decode_token(cur_tok).c_str());
                        fflush(stdout); emitted++;
                        int nt = 0;
                        q35.forward_batch(&cur_tok, 1, pos, &nt, true, false);
                        cur_tok = nt;
                    }
                    double g_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
                    uint64_t hv = q35.stats.hits_vault + q35.stats.hits_dyn;
                    uint64_t ht = hv + q35.stats.misses_ram;
                    printf("\n[QWEN35 B=1] %d tok | %.2f tok/s | %.1f ms/tok | VRAM=%.1f%% (vault=%.1f%% dyn=%.1f%% ram=%.1f%%)\n",
                           emitted, emitted / std::max(1e-6, g_s), 1000.0 * g_s / std::max(1, emitted),
                           100.0 * hv / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.hits_vault / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.hits_dyn   / std::max<uint64_t>(1, ht),
                           100.0 * q35.stats.misses_ram / std::max<uint64_t>(1, ht));
                }
                fflush(stdout);
            };

            if (serve_port > 0) {
                std::mt19937 rng((unsigned int)std::chrono::steady_clock::now().time_since_epoch().count());
                std::string badge = "Qwen3.5-397B-A17B &middot; Zero-NVMe P-G24 + Sieve-Gravity";
                if (glm_mtp_k > 0 && q35.mtp_loaded) badge += " + Regime-Flip MTP";
                yogo::run_http_server(serve_port, [&](const yogo::ChatRequest& req, std::function<bool(const std::string&, bool)> on_tok, std::function<void(const yogo::ToolCall&)> on_tool) {
                    (void)on_tool;
                    bool in_think = false;
                    auto pids = q35.encode_qwen35_messages(req.messages, req.reasoning_effort, in_think);
                    if ((int)pids.size() >= gopt.max_ctx - 32) pids.resize(gopt.max_ctx - 32);
                    q35.reset_state();
                    q35.reset_sieve();
                    q35.sieve_recording = q35.enable_sieve;
                    q35.stats = {};
                    int next_tok = 0;
                    for (size_t i = 0; i < pids.size(); ) {
                        int chunk = std::min(4, (int)(pids.size() - i));
                        int out_c[4] = {0};
                        bool need_log = (i + chunk == pids.size());
                        q35.forward_batch(pids.data() + i, chunk, (int)i, out_c, need_log, false);
                        if (glm_mtp_k > 0 && q35.mtp_loaded) {
                            for (int j = 0; j < chunk; ++j) {
                                if (i + j + 1 < pids.size())
                                    q35.mtp_update_kv(pids[i + j + 1], q35.d_h_batch + (size_t)j * q35.D, (int)(i + j));
                            }
                        }
                        if (need_log) next_tok = out_c[chunk - 1];
                        i += chunk;
                    }
                    q35.sieve_recording = false;
                    if (q35.enable_sieve) q35.apply_prompt_sieve();

                    std::vector<int> recent;
                    float eff_temp = (glm_temp > 0.0f) ? glm_temp : req.temperature;
                    int32_t s_ids[32]; float s_probs[32];
                    yogo::Glm5NextEngine::build_top32_dist(q35.last_top_val, q35.last_top_id, eff_temp, req.top_p, recent, 1.05f, s_ids, s_probs);
                    next_tok = yogo::Glm5NextEngine::sample_dist32(s_ids, s_probs, rng);

                    int cur_pos = (int)pids.size();
                    int limit = std::min(req.max_tokens, gopt.max_ctx - cur_pos - 1);
                    int generated = 0;
                    if (glm_mtp_k > 0 && q35.mtp_loaded) {
                        int K = std::min(glm_mtp_k, yogo::Qwen35NextEngine::TSD_MAX_K);
                        cudaSetDevice(q35.dev_fast);
                        cudaMemcpyAsync(q35.d_mtp_h0, q35.d_h_last, (size_t)q35.D * 4, cudaMemcpyDeviceToDevice, q35.st_fast);
                        int cur_tok = next_tok;
                        bool stop_gen = false;
                        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                        while (generated < limit && cur_pos < gopt.max_ctx - K - 1 && !stop_gen) {
                            if (cur_tok == 248046 || cur_tok == 248044) break;
                            q35.save_gdn_ckpt();
                            int vtoks[8]; vtoks[0] = cur_tok;
                            int32_t q_ids[8][32]; float q_probs[8][32];
                            std::vector<int> drec = recent; drec.push_back(cur_tok);
                            if (drec.size() > 256) drec.erase(drec.begin());
                            float* hi = q35.d_mtp_h0; float* ho = q35.d_mtp_h1;
                            int dt = cur_tok, K_eff = 0;
                            for (int k = 0; k < K; ++k) {
                                q35.mtp_draft_step(dt, hi, ho, (cur_pos - 1) + k);
                                yogo::Glm5NextEngine::build_top32_dist(q35.last_mtp_top_val, q35.last_mtp_top_id, eff_temp, req.top_p, drec, 1.05f, q_ids[k], q_probs[k]);
                                dt = yogo::Glm5NextEngine::sample_dist32(q_ids[k], q_probs[k], rng);
                                vtoks[k + 1] = dt; drec.push_back(dt);
                                if (drec.size() > 256) drec.erase(drec.begin());
                                std::swap(hi, ho); K_eff = k + 1;
                                if (glm_mtp_conf > 0.0f && q35.last_mtp_p1 < glm_mtp_conf) break;
                            }
                            int out_v[8];
                            q35.forward_batch(vtoks, K_eff + 1, cur_pos, out_v, true, true);
                            std::vector<int> vrec = recent; vrec.push_back(vtoks[0]);
                            if (vrec.size() > 256) vrec.erase(vrec.begin());
                            int a = 0, next_s = out_v[0];
                            for (int b = 0; b < K_eff; ++b) {
                                int32_t p_ids[32]; float p_probs[32];
                                yogo::Glm5NextEngine::build_top32_dist(q35.last_batch_top_val[b], q35.last_batch_top_id[b], eff_temp, req.top_p, vrec, 1.05f, p_ids, p_probs);
                                int cand = vtoks[b + 1];
                                float pt = 0.0f, qd = 0.0f;
                                for (int i = 0; i < 32; ++i) { if (p_ids[i] == cand) pt = p_probs[i]; if (q_ids[b][i] == cand) qd = q_probs[b][i]; }
                                bool acc = (eff_temp <= 1e-4f) ? (p_ids[0] == cand) : (pt >= qd || u01(rng) * std::max(1e-9f, qd) <= pt);
                                if (acc) { a = b + 1; vrec.push_back(cand); if (vrec.size() > 256) vrec.erase(vrec.begin()); }
                                else {
                                    float rp[32], rs = 0.0f;
                                    for (int i = 0; i < 32; ++i) {
                                        float qi = 0.0f; for (int j = 0; j < 32; ++j) if (q_ids[b][j] == p_ids[i]) { qi = q_probs[b][j]; break; }
                                        rp[i] = std::max(0.0f, p_probs[i] - qi); rs += rp[i];
                                    }
                                    if (eff_temp <= 1e-4f) next_s = p_ids[0];
                                    else if (rs > 1e-9f) { for (int i = 0; i < 32; ++i) rp[i] /= rs; next_s = yogo::Glm5NextEngine::sample_dist32(p_ids, rp, rng); }
                                    else next_s = yogo::Glm5NextEngine::sample_dist32(p_ids, p_probs, rng);
                                    break;
                                }
                            }
                            if (a == K_eff) {
                                int32_t p_ids[32]; float p_probs[32];
                                yogo::Glm5NextEngine::build_top32_dist(q35.last_batch_top_val[K_eff], q35.last_batch_top_id[K_eff], eff_temp, req.top_p, vrec, 1.05f, p_ids, p_probs);
                                next_s = yogo::Glm5NextEngine::sample_dist32(p_ids, p_probs, rng);
                            }
                            if (a < K_eff) q35.replay_gdn_to(a);
                            for (int j = 1; j <= a; ++j) q35.mtp_update_kv(vtoks[j], q35.d_h_batch + (size_t)(j - 1) * q35.D, cur_pos + j - 1);
                            cudaMemcpyAsync(q35.d_mtp_h0, q35.d_h_batch + (size_t)a * q35.D, (size_t)q35.D * 4, cudaMemcpyDeviceToDevice, q35.st_fast);
                            for (int j = 0; j <= a && generated < limit; ++j) {
                                int te = vtoks[j];
                                if (te == 248046 || te == 248044) { stop_gen = true; break; }
                                if (te == 248068) in_think = true;
                                else if (te == 248069) in_think = false;
                                else {
                                    std::string piece = q35.tok.decode_token(te);
                                    if (!piece.empty() && !on_tok(piece, in_think)) { stop_gen = true; break; }
                                }
                                recent.push_back(te); if (recent.size() > 256) recent.erase(recent.begin());
                                generated++; cur_pos++;
                            }
                            cur_tok = next_s;
                        }
                    } else {
                        int cur_tok = next_tok;
                        for (int g = 0; g < limit && cur_pos < gopt.max_ctx - 1; ++g) {
                            if (cur_tok == 248046 || cur_tok == 248044) break;
                            if (cur_tok == 248068) in_think = true;
                            else if (cur_tok == 248069) in_think = false;
                            else {
                                std::string piece = q35.tok.decode_token(cur_tok);
                                if (!piece.empty() && !on_tok(piece, in_think)) break;
                            }
                            recent.push_back(cur_tok); if (recent.size() > 256) recent.erase(recent.begin());
                            int nt = 0;
                            q35.forward_batch(&cur_tok, 1, cur_pos++, &nt, true, false);
                            int32_t p_ids[32]; float p_probs[32];
                            yogo::Glm5NextEngine::build_top32_dist(q35.last_top_val, q35.last_top_id, eff_temp, req.top_p, recent, 1.05f, p_ids, p_probs);
                            cur_tok = yogo::Glm5NextEngine::sample_dist32(p_ids, p_probs, rng);
                        }
                    }
                }, api_key, bind_all, gopt.max_ctx, "qwen3.5-397b-yogo", badge, "Qwen3.5-397B-A17B");
                return 0;
            }
            if (std::getenv("QWEN35_PHASE_SWEEP") != nullptr) {
                struct SweepCfg { const char* name; bool sieve; float grav; int mtp_k; int prot; };
                SweepCfg cfgs[] = {
                    {"0_STATIC_B1",       false, 0.00f, 0, 0},
                    {"1_SIEVE_B1",        true,  0.00f, 0, 0},
                    {"2_REGIME1_MTP3",    true,  0.00f, 3, 0},
                    {"3_GRAV1.0_B1",      true,  1.00f, 0, 0},
                    {"4_GRAV1.5_B1",      true,  1.50f, 0, 0},
                    {"5_GRAV1.0_MTP3",    true,  1.00f, 3, 0},
                    {"6_GRAV1.5_MTP3",    true,  1.50f, 3, 0},
                    {"7_GRAV2.0_MTP3",    true,  2.00f, 3, 0},
                    {"8_GRAV2.0_P2_MTP3", true,  2.00f, 3, 2},
                };
                struct PromptItem { const char* id; int mnew; const char* txt; };
                PromptItem items[] = {
                    {"C01_DIJKSTRA", 220, "Write a complete, standalone Python 3 function dijkstra(graph, start) using heapq that returns shortest distances from start to all nodes in a weighted directed graph (adjacency dict node -> list of (neighbor, weight)). Output ONLY the ```python code block."},
                    {"C04_MERGE",    180, "Write a complete, standalone Python 3 function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns the sorted merged list. Output ONLY the ```python code block."},
                    {"R01_RUST",     420, "i need a rust program for scraping a website that takes targets from a text file"},
                    {"L01_ESSAY",    300, "Explain the architectural trade-offs between B-Trees and LSM-Trees for write-heavy SSD databases, covering write amplification, read amplification, compaction strategies, and bloom filters in clear technical detail."}
                };
                for (const auto& c : cfgs) {
                    printf("\n==================== PHASE_CFG %s (sieve=%d grav=%.2f mtp=%d prot=%d) ====================\n",
                           c.name, (int)c.sieve, c.grav, c.mtp_k, c.prot);
                    fflush(stdout);
                    q35.enable_sieve  = c.sieve;
                    q35.sieve_gravity = c.grav;
                    q35.sieve_protect = c.prot;
                    glm_mtp_k         = c.mtp_k;
                    for (const auto& it : items) {
                        printf("\n<<<PROMPT_START cfg=%s id=%s max_new=%d>>>\n", c.name, it.id, it.mnew); fflush(stdout);
                        run_q35_one(it.txt, it.mnew);
                        printf("\n<<<PROMPT_END cfg=%s id=%s>>>\n", c.name, it.id); fflush(stdout);
                    }
                }
                return 0;
            }
            if (!glm_prompt_file.empty()) {
                std::ifstream pf(glm_prompt_file);
                std::string line; int pidx = 0;
                while (std::getline(pf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                    if (line.empty() || line[0] == '#') continue;
                    size_t t1 = line.find('\t'), t2 = (t1 != std::string::npos) ? line.find('\t', t1 + 1) : std::string::npos;
                    std::string id = (t1 != std::string::npos) ? line.substr(0, t1) : ("p" + std::to_string(pidx));
                    int mnew = (t1 != std::string::npos && t2 != std::string::npos) ? atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str()) : n_gen;
                    std::string ptxt = (t2 != std::string::npos) ? line.substr(t2 + 1) : line;
                    std::string unesc;
                    for (size_t k = 0; k < ptxt.size(); ++k) {
                        if (ptxt[k] == '\\' && k + 1 < ptxt.size() && ptxt[k + 1] == 'n') { unesc.push_back('\n'); ++k; }
                        else unesc.push_back(ptxt[k]);
                    }
                    printf("\n<<<PROMPT_START id=%s max_new=%d>>>\n", id.c_str(), mnew); fflush(stdout);
                    run_q35_one(unesc, mnew);
                    printf("\n<<<PROMPT_END id=%s>>>\n", id.c_str()); fflush(stdout);
                    pidx++;
                }
            } else {
                run_q35_one(prompt, n_gen);
            }
            return 0;
        }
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
