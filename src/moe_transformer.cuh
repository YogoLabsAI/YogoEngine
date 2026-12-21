#pragma once
// YogoEngine — Standard Transformer MoE Runtime (Qwen3-MoE / OLMoE / Mixtral-style) + YogoLattice E8-16bit (.yogo)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include "gguf.hpp"
#include "kernels_dense.cuh"
#include "kernels_e8_moe.cuh"
#include "tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace yogo {

struct Q8Mat {
    int8_t* d_q = nullptr;
    half*   d_s = nullptr;
    int M = 0, K = 0, dev = 0;
};

struct E8Exps {
    uint4*   d_q   = nullptr;
    half*    d_s   = nullptr;
    uint8_t* d_raw = nullptr; // YOGOLAT2 blob pointer
    int M = 0, K = 0, E = 0, dev = 0;
    bool in_pcie = false;
    bool is_v2   = false;
};

struct TransformerMoELayer {
    int dev = 0;
    float* d_attn_norm = nullptr;
    float* d_ffn_norm  = nullptr;
    float* d_q_norm    = nullptr;
    float* d_k_norm    = nullptr;
    bool qk_norm_per_head = true;

    Q8Mat wq, wk, wv, wo;
    float* d_router = nullptr; // [E, D] fp32 for exact router precision
    E8Exps gate_exps, up_exps, down_exps;

    half* d_k_cache = nullptr;
    half* d_v_cache = nullptr;
};

struct TransformerMoEEngine {
    GGUFModel model;
    TekkenTokenizer tok;
    int n_gpus = 1;
    int max_ctx = 4096;

    // Dimensions
    int L = 0, D = 0, V = 0, H = 0, H_kv = 0, D_h = 0, E = 0, K_used = 0, F_exp = 0;
    float rms_eps = 1e-5f;
    float rope_base = 10000.0f;
    bool norm_topk = true;

    // Embeddings & LM head on GPU 0
    std::vector<float> h_tok_embd; // [V, D] host lookup (zero VRAM for huge vocabs!)
    float* d_out_norm = nullptr;
    Q8Mat  w_lm_head;

    std::vector<TransformerMoELayer> layers;
    std::vector<E8FGpuCodec> e8f_codec; // per-GPU shared YOGOLAT2 46.5 KiB codec tables

    // Per-GPU scratch buffers
    struct Scratch {
        cudaStream_t stream = nullptr;
        float*   d_x        = nullptr; // [D]
        float*   d_xn       = nullptr; // [D]
        float*   d_q        = nullptr; // [H * D_h]
        float*   d_k        = nullptr; // [H_kv * D_h]
        float*   d_v        = nullptr; // [H_kv * D_h]
        float*   d_attn_out = nullptr; // [H * D_h]
        float*   d_proj     = nullptr; // [D]
        float*   d_rlogits  = nullptr; // [E]
        int32_t* d_eids     = nullptr; // [K_used]
        float*   d_ew       = nullptr; // [K_used]
        int8_t*  d_xq       = nullptr; // [max(D, H*D_h)]
        float*   d_xs       = nullptr; // [max(D, H*D_h)/32]
        int32_t* d_xsum     = nullptr; // [max(D, H*D_h)/32]
        int8_t*  d_e8_xi8   = nullptr; // [K_used * max(D, F_exp)]
        float*   d_e8_xsc   = nullptr; // [K_used]
        float*   d_gate_out = nullptr; // [K_used * F_exp]
        float*   d_up_out   = nullptr; // [K_used * F_exp]
        float*   d_down_out = nullptr; // [K_used * D]
        float*   d_logits   = nullptr; // [V] (GPU 0 only)
        int*     d_pos      = nullptr; // [1]
    };
    std::vector<Scratch> sc;

    // Quantize host float32 [M, K] -> coalesced Q8_0 SoA on GPU `dev`
    Q8Mat upload_q8_soa(const std::string& name, int dev) {
        Q8Mat out{};
        out.dev = dev;
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) {
            fprintf(stderr, "[YogoEngine-MoE] Missing tensor: %s\n", name.c_str());
            return out;
        }
        const auto& ti = it->second;
        int K = (int)ti.dims[0], M = (int)ti.dims[1];
        out.M = M; out.K = K;
        std::vector<uint8_t> raw;
        std::vector<float> f32;
        if (!model.read_tensor_host(name, raw)) return out;
        if (!GGUFModel::dequant_tensor_f32(ti.type, raw.data(), (size_t)M * K, f32)) {
            fprintf(stderr, "[YogoEngine-MoE] Unsupported type %u for %s\n", ti.type, name.c_str());
            return out;
        }
        int nb = K / 32;
        std::vector<int8_t> hq((size_t)M * K);
        std::vector<half>   hs((size_t)M * nb);
        for (int r = 0; r < M; ++r) {
            const float* row = f32.data() + (size_t)r * K;
            for (int b = 0; b < nb; ++b) {
                float am = 0.0f;
                for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(row[b * 32 + j]));
                float d = fmaxf(am / 127.0f, 1e-8f);
                float inv = 1.0f / d;
                hs[(size_t)r * nb + b] = __float2half(d);
                for (int j = 0; j < 32; ++j) {
                    int q = (int)lrintf(row[b * 32 + j] * inv);
                    hq[(size_t)r * K + b * 32 + j] = (int8_t)std::max(-127, std::min(127, q));
                }
            }
        }
        cudaSetDevice(dev);
        cudaMalloc(&out.d_q, hq.size());
        cudaMalloc(&out.d_s, hs.size() * sizeof(half));
        cudaMemcpy(out.d_q, hq.data(), hq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, hs.data(), hs.size() * sizeof(half), cudaMemcpyHostToDevice);
        return out;
    }

    float* upload_f32(const std::string& name, int dev, int* out_n = nullptr) {
        auto it = model.tensors.find(name);
        if (it == model.tensors.end()) return nullptr;
        const auto& ti = it->second;
        size_t n = (size_t)ti.dims[0] * (size_t)(ti.n_dims > 1 ? ti.dims[1] : 1);
        if (out_n) *out_n = (int)n;
        std::vector<uint8_t> raw;
        std::vector<float> f32;
        if (!model.read_tensor_host(name, raw)) return nullptr;
        if (!GGUFModel::dequant_tensor_f32(ti.type, raw.data(), n, f32)) return nullptr;
        cudaSetDevice(dev);
        float* ptr = nullptr;
        cudaMalloc(&ptr, n * sizeof(float));
        cudaMemcpy(ptr, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        return ptr;
    }

    E8Exps upload_e8(const std::string& name, int dev) {
        E8Exps out{};
        out.dev = dev;
        auto it = model.e8_manifest.find(name);
        if (it == model.e8_manifest.end()) {
            fprintf(stderr, "[YogoEngine-MoE] Missing E8 tensor in .yogo: %s\n", name.c_str());
            return out;
        }
        const auto& e = it->second;
        out.K = e.cols; out.M = e.rows; out.E = e.ne;
        if (model.yogo_version == 2) {
            out.is_v2 = true;
            const uint8_t* src = model.mmap_e8 + e.off0;
            cudaSetDevice(dev);
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            if (free_b > e.qbytes + (256ULL << 20)) {
                cudaMalloc(&out.d_raw, e.qbytes);
                cudaMemcpy(out.d_raw, src, e.qbytes, cudaMemcpyHostToDevice);
                out.in_pcie = false;
            } else {
                void* hr = nullptr;
                cudaHostAlloc(&hr, e.qbytes, cudaHostAllocMapped);
                memcpy(hr, src, e.qbytes);
                cudaHostGetDevicePointer(&out.d_raw, hr, 0);
                out.in_pcie = true;
            }
            return out;
        }
        const uint8_t* src_q = model.mmap_e8 + e.off0;
        const uint8_t* src_s = src_q + e.qbytes;

        cudaSetDevice(dev);
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        size_t need = e.qbytes + e.sbytes + (256ULL << 20);
        if (free_b > need) {
            cudaMalloc(&out.d_q, e.qbytes);
            cudaMalloc(&out.d_s, e.sbytes);
            cudaMemcpy(out.d_q, src_q, e.qbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, src_s, e.sbytes, cudaMemcpyHostToDevice);
            out.in_pcie = false;
        } else {
            // Zero-copy pinned-RAM PCIe streaming fallback for 100B-235B+ MoEs!
            void* hq = nullptr; void* hs = nullptr;
            cudaHostAlloc(&hq, e.qbytes, cudaHostAllocMapped);
            cudaHostAlloc(&hs, e.sbytes, cudaHostAllocMapped);
            memcpy(hq, src_q, e.qbytes);
            memcpy(hs, src_s, e.sbytes);
            cudaHostGetDevicePointer(&out.d_q, hq, 0);
            cudaHostGetDevicePointer(&out.d_s, hs, 0);
            out.in_pcie = true;
        }
        return out;
    }

    bool init(const std::string& gguf_path, const std::string& yogo_path, int ctx_len = 4096) {
        max_ctx = ctx_len;
        if (!model.load_gguf(gguf_path, true)) return false;
        if (!model.load_e8_dir(yogo_path)) return false;
        tok.init(&model);

        L = model.cfg.n_layer;
        D = model.cfg.n_embd;
        V = model.cfg.n_vocab;
        H = model.cfg.n_head;
        H_kv = model.cfg.n_head_kv_uniform > 0 ? model.cfg.n_head_kv_uniform : H;
        D_h = (model.cfg.d_k > 0 && model.cfg.d_k != 256) ? model.cfg.d_k : (D / H);
        E = model.cfg.n_expert;
        K_used = model.cfg.n_expert_used;
        F_exp = model.cfg.n_ff_exp_uniform;
        rms_eps = model.cfg.rms_eps;
        rope_base = model.cfg.rope_freq_base;
        norm_topk = (model.cfg.arch == "qwen3moe"); // Qwen3-MoE normalizes top-K probs; OLMoE does not

        cudaGetDeviceCount(&n_gpus);
        if (n_gpus < 1) { fprintf(stderr, "[YogoEngine-MoE] No CUDA GPU found\n"); return false; }
        e8f_codec.resize(n_gpus);
        for (int g = 0; g < n_gpus; ++g) {
            cudaSetDevice(g);
            cudaMemcpyToSymbol(c_yogo_e8_u8, YOGO_E8_U8_HOST, sizeof(YOGO_E8_U8_HOST));
            if (model.yogo_version == 2 && model.yogo2_codec_ptr) {
                Yogo2CodecBlob cb{};
                memcpy(&cb, model.yogo2_codec_ptr, sizeof(cb));
                const uint32_t* h_abs = reinterpret_cast<const uint32_t*>(model.yogo2_codec_ptr + sizeof(cb));
                e8f_codec[g].n_abs = cb.n_abs;
                cudaMalloc(&e8f_codec[g].d_dec_lut, sizeof(cb.dec_lut));
                cudaMalloc(&e8f_codec[g].d_syms,    sizeof(cb.syms));
                cudaMalloc(&e8f_codec[g].d_abs,     size_t(cb.n_abs) * sizeof(uint32_t));
                cudaMemcpy(e8f_codec[g].d_dec_lut, cb.dec_lut, sizeof(cb.dec_lut), cudaMemcpyHostToDevice);
                cudaMemcpy(e8f_codec[g].d_syms,    cb.syms,    sizeof(cb.syms),    cudaMemcpyHostToDevice);
                cudaMemcpy(e8f_codec[g].d_abs,     h_abs,      size_t(cb.n_abs) * sizeof(uint32_t), cudaMemcpyHostToDevice);
            }
        }

        printf("[YogoEngine-MoE] Arch=%s | L=%d D=%d V=%d H=%d/%d Dh=%d E=%d(top-%d) F_exp=%d | GPUs=%d | Ctx=%d\n",
               model.cfg.arch.c_str(), L, D, V, H, H_kv, D_h, E, K_used, F_exp, n_gpus, max_ctx);

        // Host embedding table
        {
            std::vector<uint8_t> raw;
            auto it = model.tensors.find("token_embd.weight");
            if (it == model.tensors.end()) return false;
            model.read_tensor_host("token_embd.weight", raw);
            GGUFModel::dequant_tensor_f32(it->second.type, raw.data(), (size_t)V * D, h_tok_embd);
        }

        d_out_norm = upload_f32("output_norm.weight", 0);
        std::string lm_name = model.tensors.count("output.weight") ? "output.weight" : "token_embd.weight";
        w_lm_head = upload_q8_soa(lm_name, 0);

        // Allocate per-GPU scratch
        sc.resize(n_gpus);
        int max_qk = std::max(D, H * D_h);
        int max_ef = std::max(D, F_exp);
        for (int g = 0; g < n_gpus; ++g) {
            cudaSetDevice(g);
            auto& s = sc[g];
            cudaStreamCreate(&s.stream);
            cudaMalloc(&s.d_x,        D * sizeof(float));
            cudaMalloc(&s.d_xn,       D * sizeof(float));
            cudaMalloc(&s.d_q,        H * D_h * sizeof(float));
            cudaMalloc(&s.d_k,        H_kv * D_h * sizeof(float));
            cudaMalloc(&s.d_v,        H_kv * D_h * sizeof(float));
            cudaMalloc(&s.d_attn_out, H * D_h * sizeof(float));
            cudaMalloc(&s.d_proj,     D * sizeof(float));
            cudaMalloc(&s.d_rlogits,  E * sizeof(float));
            cudaMalloc(&s.d_eids,     K_used * sizeof(int32_t));
            cudaMalloc(&s.d_ew,       K_used * sizeof(float));
            cudaMalloc(&s.d_xq,       max_qk * sizeof(int8_t));
            cudaMalloc(&s.d_xs,       (max_qk / 32) * sizeof(float));
            cudaMalloc(&s.d_xsum,     (max_qk / 32) * sizeof(int32_t));
            cudaMalloc(&s.d_e8_xi8,   (size_t)K_used * max_ef * sizeof(int8_t));
            cudaMalloc(&s.d_e8_xsc,   K_used * sizeof(float));
            cudaMalloc(&s.d_gate_out, (size_t)K_used * F_exp * sizeof(float));
            cudaMalloc(&s.d_up_out,   (size_t)K_used * F_exp * sizeof(float));
            cudaMalloc(&s.d_down_out, (size_t)K_used * D * sizeof(float));
            cudaMalloc(&s.d_pos,      sizeof(int));
            if (g == 0) cudaMalloc(&s.d_logits, (size_t)V * sizeof(float));
        }

        // Load layers evenly across GPUs
        layers.resize(L);
        int vram_exps = 0, pcie_exps = 0;
        for (int l = 0; l < L; ++l) {
            int dev = (n_gpus == 1) ? 0 : (l * n_gpus) / L;
            auto& ly = layers[l];
            ly.dev = dev;
            std::string p = "blk." + std::to_string(l) + ".";
            ly.d_attn_norm = upload_f32(p + "attn_norm.weight", dev);
            ly.d_ffn_norm  = upload_f32(p + "ffn_norm.weight",  dev);
            int qn_sz = 0;
            ly.d_q_norm    = upload_f32(p + "attn_q_norm.weight", dev, &qn_sz);
            ly.d_k_norm    = upload_f32(p + "attn_k_norm.weight", dev);
            ly.qk_norm_per_head = (qn_sz == D_h);

            ly.wq = upload_q8_soa(p + "attn_q.weight", dev);
            ly.wk = upload_q8_soa(p + "attn_k.weight", dev);
            ly.wv = upload_q8_soa(p + "attn_v.weight", dev);
            ly.wo = upload_q8_soa(p + "attn_output.weight", dev);
            ly.d_router  = upload_f32(p + "ffn_gate_inp.weight", dev);
            ly.gate_exps = upload_e8(p + "ffn_gate_exps.weight", dev);
            ly.up_exps   = upload_e8(p + "ffn_up_exps.weight",   dev);
            ly.down_exps = upload_e8(p + "ffn_down_exps.weight", dev);
            vram_exps += (!ly.gate_exps.in_pcie) + (!ly.up_exps.in_pcie) + (!ly.down_exps.in_pcie);
            pcie_exps += (ly.gate_exps.in_pcie)  + (ly.up_exps.in_pcie)  + (ly.down_exps.in_pcie);

            cudaSetDevice(dev);
            cudaMalloc(&ly.d_k_cache, (size_t)max_ctx * H_kv * D_h * sizeof(half));
            cudaMalloc(&ly.d_v_cache, (size_t)max_ctx * H_kv * D_h * sizeof(half));
        }
        printf("[YogoEngine-MoE] Loaded %d layers | E8 Tensors: %d VRAM, %d PCIe\n", L, vram_exps, pcie_exps);
        return true;
    }

    static void launch_q8_gemv(const Q8Mat& w, const float* d_x, float* d_y, Scratch& s) {
        quant_x_q8_32_kernel<<<(w.K + 31) / 32, 32, 0, s.stream>>>(d_x, s.d_xq, s.d_xs, s.d_xsum, w.K);
        gemv_q8_0_soa_kernel<<<(w.M + 3) / 4, 128, 0, s.stream>>>(
            reinterpret_cast<const uint4*>(w.d_q), w.d_s, s.d_xq, s.d_xs, d_y, w.M, w.K
        );
    }

    int forward_token(int token_id, int pos, bool need_logits = true) {
        if (token_id < 0 || token_id >= V) token_id = 0;
        cudaSetDevice(0);
        cudaMemcpyAsync(sc[0].d_x, h_tok_embd.data() + (size_t)token_id * D, D * sizeof(float),
                        cudaMemcpyHostToDevice, sc[0].stream);
        int cur_dev = 0;
        float attn_scale = 1.0f / sqrtf((float)D_h);

        for (int l = 0; l < L; ++l) {
            const auto& ly = layers[l];
            if (ly.dev != cur_dev) {
                cudaSetDevice(cur_dev);
                cudaStreamSynchronize(sc[cur_dev].stream);
                cudaSetDevice(ly.dev);
                cudaMemcpyPeerAsync(sc[ly.dev].d_x, ly.dev, sc[cur_dev].d_x, cur_dev, D * sizeof(float), sc[ly.dev].stream);
                cur_dev = ly.dev;
            }
            auto& s = sc[cur_dev];
            cudaMemcpyAsync(s.d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, s.stream);

            // 1. Attention RMSNorm + Q/K/V
            rmsnorm_kernel<<<1, 256, 0, s.stream>>>(s.d_x, ly.d_attn_norm, s.d_xn, D, rms_eps);
            launch_q8_gemv(ly.wq, s.d_xn, s.d_q, s);
            launch_q8_gemv(ly.wk, s.d_xn, s.d_k, s);
            launch_q8_gemv(ly.wv, s.d_xn, s.d_v, s);

            // Optional full-vector QK-Norm (OLMoE) before per-head RoPE
            if (ly.d_q_norm && !ly.qk_norm_per_head) {
                rmsnorm_kernel<<<1, 256, 0, s.stream>>>(s.d_q, ly.d_q_norm, s.d_q, H * D_h, rms_eps);
                rmsnorm_kernel<<<1, 256, 0, s.stream>>>(s.d_k, ly.d_k_norm, s.d_k, H_kv * D_h, rms_eps);
            }
            rope_neox_qknorm_kernel<<<H, 128, 0, s.stream>>>(
                s.d_q, ly.qk_norm_per_head ? ly.d_q_norm : nullptr, H, D_h, ly.qk_norm_per_head, pos, rope_base, rms_eps);
            rope_neox_qknorm_kernel<<<H_kv, 128, 0, s.stream>>>(
                s.d_k, ly.qk_norm_per_head ? ly.d_k_norm : nullptr, H_kv, D_h, ly.qk_norm_per_head, pos, rope_base, rms_eps);

            // Store KV + GQA Decode Attention + O proj + residual
            kv_store_f16_kernel<<<(H_kv * D_h + 255) / 256, 256, 0, s.stream>>>(
                s.d_k, s.d_v, ly.d_k_cache, ly.d_v_cache, s.d_pos, H_kv * D_h);
            gqa_decode_kernel<<<H, D_h, 0, s.stream>>>(
                s.d_q, ly.d_k_cache, ly.d_v_cache, s.d_attn_out, pos, H, H_kv, D_h, attn_scale);
            launch_q8_gemv(ly.wo, s.d_attn_out, s.d_proj, s);
            vec_add_inplace_kernel<<<(D + 255) / 256, 256, 0, s.stream>>>(s.d_x, s.d_proj, D);

            // 2. FFN RMSNorm + Softmax Router + YogoLattice E8-16bit SwiGLU MoE
            rmsnorm_kernel<<<1, 256, 0, s.stream>>>(s.d_x, ly.d_ffn_norm, s.d_xn, D, rms_eps);
            gemv_f32_kernel<<<(E + 3) / 4, 128, 0, s.stream>>>(ly.d_router, s.d_xn, s.d_rlogits, E, D);
            router_topk_softmax_kernel<<<1, 256, 0, s.stream>>>(s.d_rlogits, s.d_eids, s.d_ew, E, K_used, norm_topk);

            e8_fwht_quant_kernel<<<1, 256, (D + 8) * sizeof(float), s.stream>>>(s.d_xn, s.d_e8_xi8, s.d_e8_xsc, D);
            if (ly.gate_exps.is_v2) {
                const auto& co = e8f_codec[cur_dev];
                size_t sm2_d = (D / 4) * 4 + E8F_LUT_SIZE * 2 + E8F_MAX_SYMS * sizeof(E8FSymInfo);
                dim3 g2_up((F_exp + 255) / 256, K_used);
                e8full_gemv_kernel<<<g2_up, 256, sm2_d, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.gate_exps.d_raw, s.d_eids, s.d_gate_out,
                    co.d_dec_lut, co.d_syms, co.d_abs, E, F_exp, D, 1);
                e8full_gemv_kernel<<<g2_up, 256, sm2_d, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.up_exps.d_raw, s.d_eids, s.d_up_out,
                    co.d_dec_lut, co.d_syms, co.d_abs, E, F_exp, D, 1);

                e8_swiglu_fwht_quant_kernel<<<K_used, 256, (F_exp + 8) * sizeof(float), s.stream>>>(
                    s.d_gate_out, s.d_up_out, s.d_e8_xi8, s.d_e8_xsc, F_exp);
                size_t sm2_f = (F_exp / 4) * 4 + E8F_LUT_SIZE * 2 + E8F_MAX_SYMS * sizeof(E8FSymInfo);
                dim3 g2_dn((D + 255) / 256, K_used);
                e8full_gemv_kernel<<<g2_dn, 256, sm2_f, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.down_exps.d_raw, s.d_eids, s.d_down_out,
                    co.d_dec_lut, co.d_syms, co.d_abs, E, D, F_exp, K_used);
            } else {
                size_t smem_d = (D / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
                dim3 g_up((F_exp + 15) / 16, K_used);
                e8_gemv_shared_kernel<<<g_up, 128, smem_d, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.gate_exps.d_q, ly.gate_exps.d_s, s.d_eids, s.d_gate_out, F_exp, D, 1);
                e8_gemv_shared_kernel<<<g_up, 128, smem_d, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.up_exps.d_q, ly.up_exps.d_s, s.d_eids, s.d_up_out, F_exp, D, 1);

                e8_swiglu_fwht_quant_kernel<<<K_used, 256, (F_exp + 8) * sizeof(float), s.stream>>>(
                    s.d_gate_out, s.d_up_out, s.d_e8_xi8, s.d_e8_xsc, F_exp);
                size_t smem_f = (F_exp / 4) * sizeof(int32_t) + 512 * sizeof(uint64_t);
                dim3 g_dn((D + 15) / 16, K_used);
                e8_gemv_shared_kernel<<<g_dn, 128, smem_f, s.stream>>>(
                    s.d_e8_xi8, s.d_e8_xsc, ly.down_exps.d_q, ly.down_exps.d_s, s.d_eids, s.d_down_out, D, F_exp, K_used);
            }

            e8_weighted_reduce_add_kernel<<<(D + 255) / 256, 256, 0, s.stream>>>(
                s.d_down_out, s.d_ew, s.d_x, K_used, D);
        }

        if (!need_logits) return 0;

        if (cur_dev != 0) {
            cudaSetDevice(cur_dev);
            cudaStreamSynchronize(sc[cur_dev].stream);
            cudaSetDevice(0);
            cudaMemcpyPeerAsync(sc[0].d_x, 0, sc[cur_dev].d_x, cur_dev, D * sizeof(float), sc[0].stream);
        }
        auto& s0 = sc[0];
        rmsnorm_kernel<<<1, 256, 0, s0.stream>>>(s0.d_x, d_out_norm, s0.d_xn, D, rms_eps);
        launch_q8_gemv(w_lm_head, s0.d_xn, s0.d_logits, s0);

        std::vector<float> h_logits(V);
        cudaMemcpyAsync(h_logits.data(), s0.d_logits, V * sizeof(float), cudaMemcpyDeviceToHost, s0.stream);
        cudaStreamSynchronize(s0.stream);
        int best = 0; float bv = -1e30f;
        for (int i = 0; i < V; ++i) {
            if (h_logits[i] > bv) { bv = h_logits[i]; best = i; }
        }
        return best;
    }

    void run_bench(int n_tokens, const std::string& prompt) {
        std::vector<int> ids = tok.encode(prompt.empty() ? "The capital of France is" : prompt);
        if (ids.empty()) ids.push_back(model.cfg.bos_id);
        int pos = 0;
        int tok_id = ids[0];
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            forward_token(ids[i], pos++, false);
        }
        tok_id = ids.back();
        printf("[YogoEngine-MoE] Prompt (%zu tok): \"%s\"\n[Output] ", ids.size(), prompt.empty() ? "The capital of France is" : prompt.c_str());
        fflush(stdout);

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n_tokens; ++i) {
            tok_id = forward_token(tok_id, pos++, true);
            printf("%s", tok.decode_token(tok_id).c_str());
            fflush(stdout);
            if (tok_id == model.cfg.eos_id) break;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        printf("\n\n[YogoEngine-MoE] Generated %d tokens in %.2fs -> %.2f tok/s\n", n_tokens, dt, n_tokens / dt);
    }
};

} // namespace yogo
