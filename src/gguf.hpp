#pragma once
// YogoEngine — Standalone Multi-Shard GGUF v3 + YogoLattice E8-16bit Loader (Zero external deps!)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include "yogo_platform.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "yogo_e8full.cuh"

namespace yogo {

enum GGMLType : uint32_t {
    GGML_F32  = 0,
    GGML_F16  = 1,
    GGML_Q8_0 = 8,
    GGML_Q4_K = 12,
    GGML_Q6_K = 14,
    GGML_BF16 = 30,
};

struct TensorInfo {
    std::string name;
    std::string shard_path;
    int64_t dims[4] = {1, 1, 1, 1};
    int n_dims = 0;
    uint32_t type = 0;
    uint64_t abs_offset = 0;
    size_t nbytes = 0;
};

struct E8ManifestEntry {
    int cols = 0, rows = 0, ne = 0;
    size_t off0 = 0, qbytes = 0, sbytes = 0, off1 = 0;
};

struct Mistral5Config {
    std::string arch = "mistral5";
    int n_layer = 40;
    int n_embd = 3072;
    int n_vocab = 262144;
    int n_head = 16;
    int d_k = 256;
    int d_v = 256;
    int n_streams = 3;
    float max_forget = 0.1f;
    float rms_eps = 1e-5f;
    float rope_freq_base = 1000000.0f;
    float relu_sqr_clamp = 16.0f;

    // GDP-SSM / Gated DeltaNet (Qwen3.5-MoE)
    int ssm_d_conv = 4;
    int ssm_d_inner = 1536;
    int ssm_d_state = 128;
    int ssm_h = 24;
    int ssm_n_group = 16;
    int ssm_dt_rank = 64;
    int full_attn_interval = 4;
    int rope_dims = 64;
    int gdp_p = 3;

    // MoE
    int n_expert = 512;
    int n_expert_used = 10;
    int n_expert_latent = 768;
    int n_ff_shexp = 4096;
    int n_head_kv_uniform = 0;
    int n_ff_exp_uniform = 0;
    float expert_weights_scale = 3.16f;
    bool expert_weights_norm = true;

    int n_head_kv[64] = {0};
    int n_ff_dense[64] = {0};
    int n_ff_exp[64] = {0};

    // GLM-5-Next (GLM-5.3-Flash) fields
    int n_layer_dense_lead = 0;
    int n_layer_nextn = 0;
    int n_expert_shared = 0;
    int expert_gating_func = 2;
    int n_lora_q = 0;
    int n_lora_kv = 0;
    int d_head_k_mla = 0;
    int d_head_v_mla = 0;
    int d_head_kda = 128;
    float kda_gate_lower_bound = -5.0f;
    float norm_eps = 1e-5f;
    int idx_n_head = 32;
    int idx_head_size = 128;
    int idx_top_k = 2048;
    int idx_kpool = 4;
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float swiglu_clamp_exp[64] = {0};
    float swiglu_clamp_shexp[64] = {0};
    int idx_full[64] = {0};

    int bos_id = 1;
    int eos_id = 2;
    int eot_id = -1;
    int eom_id = -1;
};

struct GGUFModel {
    Mistral5Config cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<std::string, int> merge_ranks;

    // Memory-mapped YogoLattice E8 (.yogo v1 YOGOLAT1, .yogo v2 YOGOLAT2, or legacy plane0.yhbp)
    const uint8_t* mmap_e8 = nullptr;
    size_t mmap_e8_size = 0;
    int yogo_version = 1;
    const uint8_t* yogo2_codec_ptr = nullptr;
    std::unordered_map<std::string, E8ManifestEntry> e8_manifest;

    static size_t calc_nbytes(uint32_t type, int64_t ne0, int64_t ne1, int64_t ne2) {
        size_t n = (size_t)ne0 * (size_t)ne1 * (size_t)ne2;
        switch (type) {
            case GGML_F32:  return n * 4;
            case GGML_F16:  return n * 2;
            case GGML_BF16: return n * 2;
            case GGML_Q8_0: return (n / 32) * 34;  // 2-byte fp16 scale + 32 int8s
            case 10:        return (n / 256) * 84; // Q2_K
            case 11:        return (n / 256) * 110;// Q3_K
            case GGML_Q4_K: return (n / 256) * 144;
            case 13:        return (n / 256) * 176;// Q5_K
            case GGML_Q6_K: return (n / 256) * 210;
            case 39:        return (n / 32)  * 17; // MXFP4
            default:        return 0;
        }
    }

    static inline float fp16_to_f32_host(uint16_t h) {
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x3FFu;
        uint32_t f = 0;
        if (e == 0) {
            if (m == 0) f = s;
            else {
                e = 1;
                while ((m & 0x400u) == 0) { m <<= 1; e--; }
                m &= 0x3FFu;
                f = s | ((e + 112) << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = s | 0x7F800000u | (m << 13);
        } else {
            f = s | ((e + 112) << 23) | (m << 13);
        }
        float out;
        memcpy(&out, &f, 4);
        return out;
    }

    static bool dequant_tensor_f32(uint32_t type, const uint8_t* raw, size_t n_elems, std::vector<float>& out) {
        out.resize(n_elems);
        if (type == GGML_F32) {
            memcpy(out.data(), raw, n_elems * 4);
            return true;
        }
        if (type == GGML_F16) {
            const uint16_t* p = (const uint16_t*)raw;
            for (size_t i = 0; i < n_elems; ++i) out[i] = fp16_to_f32_host(p[i]);
            return true;
        }
        if (type == GGML_BF16) {
            const uint16_t* p = (const uint16_t*)raw;
            for (size_t i = 0; i < n_elems; ++i) {
                uint32_t u = (uint32_t)p[i] << 16;
                memcpy(&out[i], &u, 4);
            }
            return true;
        }
        if (type == GGML_Q8_0) {
            size_t nb = n_elems / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_f32_host(dh);
                const int8_t* qs = (const int8_t*)(blk + 2);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
            }
            return true;
        }
        if (type == GGML_Q4_K) {
            size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 144;
                uint16_t dh, dminh;
                memcpy(&dh, blk, 2); memcpy(&dminh, blk + 2, 2);
                float d = fp16_to_f32_host(dh), dmin = fp16_to_f32_host(dminh);
                const uint8_t* sc = blk + 4;
                const uint8_t* qs = blk + 16;
                float* y = out.data() + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s0, m0, s1, m1;
                    if (is < 4) { s0 = sc[is] & 63; m0 = sc[is + 4] & 63; }
                    else { s0 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m0 = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
                    int is1 = is + 1;
                    if (is1 < 4) { s1 = sc[is1] & 63; m1 = sc[is1 + 4] & 63; }
                    else { s1 = (sc[is1 + 4] & 0xF) | ((sc[is1 - 4] >> 6) << 4); m1 = (sc[is1 + 4] >> 4) | ((sc[is1] >> 6) << 4); }
                    float d1 = d * s0, min1 = dmin * m0;
                    float d2 = d * s1, min2 = dmin * m1;
                    for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (qs[l] & 0xF) - min1;
                    for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (qs[l] >> 4)  - min2;
                    qs += 32; is += 2;
                }
            }
            return true;
        }
        if (type == GGML_Q6_K) {
            size_t nb = n_elems / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = raw + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = (const int8_t*)(blk + 192);
                uint16_t dh; memcpy(&dh, blk + 208, 2);
                float d = fp16_to_f32_host(dh);
                float* y = out.data() + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[n + l +  0] = d * sc[is + 0] * q1;
                        y[n + l + 32] = d * sc[is + 2] * q2;
                        y[n + l + 64] = d * sc[is + 4] * q3;
                        y[n + l + 96] = d * sc[is + 6] * q4;
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            return true;
        }
        return false;
    }

    static std::string read_str(FILE* f) {
        uint64_t n = 0;
        fread(&n, 8, 1, f);
        std::string s(n, '\0');
        if (n > 0) fread(&s[0], 1, n, f);
        return s;
    }

    static size_t kv_fixed_sz(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    static void skip_kv(FILE* f, uint32_t vt) {
        size_t sz = kv_fixed_sz(vt);
        if (sz) { _fseeki64(f, (long long)sz, SEEK_CUR); return; }
        if (vt == 8) { read_str(f); return; }
        if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
            size_t esz = kv_fixed_sz(et);
            if (esz) _fseeki64(f, (long long)(cnt * esz), SEEK_CUR);
            else for (uint64_t i = 0; i < cnt; ++i) skip_kv(f, et);
        }
    }

    bool load_gguf(const std::string& shard1_path, bool load_vocab = true) {
        namespace fs = std::filesystem;
        fs::path s1(shard1_path);
        std::vector<fs::path> shards;
        std::string fn = s1.filename().string();
        auto pos = fn.find("-00001-of-");
        if (pos != std::string::npos) {
            std::string prefix = fn.substr(0, pos);
            for (auto& p : fs::directory_iterator(s1.parent_path())) {
                std::string nm = p.path().filename().string();
                if (nm.rfind(prefix, 0) == 0 && nm.find("-of-") != std::string::npos && p.path().extension() == ".gguf")
                    shards.push_back(p.path());
            }
            std::sort(shards.begin(), shards.end());
        } else {
            shards.push_back(s1);
        }

        for (size_t si = 0; si < shards.size(); ++si) {
            FILE* f = fopen(shards[si].string().c_str(), "rb");
            if (!f) { fprintf(stderr, "[YogoEngine] Cannot open %s\n", shards[si].string().c_str()); return false; }
            char mg[4]; fread(mg, 1, 4, f);
            uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
            fread(&ver, 4, 1, f); fread(&nt, 8, 1, f); fread(&nkv, 8, 1, f);
            uint32_t alignment = 32;

            for (uint64_t i = 0; i < nkv; ++i) {
                std::string k = read_str(f);
                uint32_t vt = 0; fread(&vt, 4, 1, f);
                auto ends_with = [&](const char* suf) -> bool {
                    size_t sl = strlen(suf);
                    return k.size() >= sl && k.compare(k.size() - sl, sl, suf) == 0;
                };
                if (k == "general.alignment" && vt == 4) {
                    fread(&alignment, 4, 1, f);
                } else if (si == 0 && k == "general.architecture" && vt == 8) {
                    cfg.arch = read_str(f);
                } else if (si == 0 && ends_with(".block_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_layer = (int)v;
                } else if (si == 0 && ends_with(".embedding_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_embd = (int)v;
                } else if (si == 0 && ends_with(".vocab_size") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_vocab = (int)v;
                } else if (si == 0 && ends_with(".attention.head_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_head = (int)v;
                } else if (si == 0 && ends_with(".attention.head_count_kv") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_head_kv_uniform = (int)v;
                } else if (si == 0 && ends_with(".attention.key_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.d_k = (int)v;
                } else if (si == 0 && ends_with(".attention.value_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.d_v = (int)v;
                } else if (si == 0 && ends_with(".attention.layer_norm_rms_epsilon") && vt == 6) {
                    fread(&cfg.rms_eps, 4, 1, f);
                } else if (si == 0 && ends_with(".attention.layernorm_rms_epsilon") && vt == 6) {
                    fread(&cfg.rms_eps, 4, 1, f);
                } else if (si == 0 && ends_with(".attention.layernorm_epsilon") && vt == 6) {
                    fread(&cfg.norm_eps, 4, 1, f);
                } else if (si == 0 && ends_with(".rope.freq_base") && vt == 6) {
                    fread(&cfg.rope_freq_base, 4, 1, f);
                } else if (si == 0 && ends_with(".expert_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_expert = (int)v;
                } else if (si == 0 && ends_with(".expert_used_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_expert_used = (int)v;
                } else if (si == 0 && ends_with(".expert_shared_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_expert_shared = (int)v;
                } else if (si == 0 && ends_with(".leading_dense_block_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_layer_dense_lead = (int)v;
                } else if (si == 0 && ends_with(".nextn_predict_layers") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_layer_nextn = (int)v;
                } else if (si == 0 && ends_with(".expert_weights_scale") && vt == 6) {
                    fread(&cfg.expert_weights_scale, 4, 1, f);
                } else if (si == 0 && ends_with(".expert_weights_norm") && (vt == 7 || vt == 0 || vt == 4)) {
                    if (vt == 4) { uint32_t v = 0; fread(&v, 4, 1, f); cfg.expert_weights_norm = (v != 0); }
                    else { uint8_t v = 0; fread(&v, 1, 1, f); cfg.expert_weights_norm = (v != 0); }
                } else if (si == 0 && ends_with(".expert_gating_func") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.expert_gating_func = (int)v;
                } else if (si == 0 && ends_with(".attention.q_lora_rank") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_lora_q = (int)v;
                } else if (si == 0 && ends_with(".attention.kv_lora_rank") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_lora_kv = (int)v;
                } else if (si == 0 && ends_with(".attention.key_length_mla") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.d_head_k_mla = (int)v;
                } else if (si == 0 && ends_with(".attention.value_length_mla") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.d_head_v_mla = (int)v;
                } else if (si == 0 && ends_with(".kda.head_dim") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.d_head_kda = (int)v;
                } else if (si == 0 && ends_with(".kda.gate_lower_bound") && vt == 6) {
                    fread(&cfg.kda_gate_lower_bound, 4, 1, f);
                } else if (si == 0 && ends_with(".ssm.conv_kernel") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.ssm_d_conv = (int)v;
                } else if (si == 0 && ends_with(".ssm.state_size") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.ssm_d_state = (int)v;
                } else if (si == 0 && ends_with(".ssm.group_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.ssm_n_group = (int)v;
                } else if (si == 0 && ends_with(".ssm.time_step_rank") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.ssm_dt_rank = (int)v;
                } else if (si == 0 && ends_with(".ssm.inner_size") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.ssm_d_inner = (int)v;
                } else if (si == 0 && ends_with(".full_attention_interval") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.full_attn_interval = (int)v;
                } else if (si == 0 && ends_with(".rope.dimension_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.rope_dims = (int)v;
                } else if (si == 0 && ends_with(".expert_shared_feed_forward_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_ff_shexp = (int)v;
                } else if (si == 0 && ends_with(".attention.indexer.head_count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.idx_n_head = (int)v;
                } else if (si == 0 && ends_with(".attention.indexer.key_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.idx_head_size = (int)v;
                } else if (si == 0 && ends_with(".attention.indexer.top_k") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.idx_top_k = (int)v;
                } else if (si == 0 && ends_with(".attention.indexer.kpool") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.idx_kpool = (int)v;
                } else if (si == 0 && ends_with(".hyper_connection.count") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.hc_mult = (int)v;
                } else if (si == 0 && ends_with(".hyper_connection.sinkhorn_iterations") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.hc_sinkhorn_iters = (int)v;
                } else if (si == 0 && ends_with(".hyper_connection.epsilon") && vt == 6) {
                    fread(&cfg.hc_eps, 4, 1, f);
                } else if (si == 0 && ends_with(".swiglu_clamp_exp") && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        float v = 0.0f; fread(&v, 4, 1, f);
                        if (j < 64) cfg.swiglu_clamp_exp[j] = v;
                    }
                } else if (si == 0 && ends_with(".swiglu_clamp_shexp") && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        float v = 0.0f; fread(&v, 4, 1, f);
                        if (j < 64) cfg.swiglu_clamp_shexp[j] = v;
                    }
                } else if (si == 0 && ends_with(".expert_feed_forward_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.n_ff_exp_uniform = (int)v;
                } else if (si == 0 && ends_with(".feed_forward_length") && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f);
                    if (cfg.n_ff_exp_uniform == 0) cfg.n_ff_exp_uniform = (int)v;
                    if (cfg.n_ff_dense[0] == 0) cfg.n_ff_dense[0] = (int)v;
                } else if (si == 0 && k == "tokenizer.ggml.bos_token_id" && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.bos_id = (int)v;
                } else if (si == 0 && k == "tokenizer.ggml.eos_token_id" && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.eos_id = (int)v;
                } else if (si == 0 && k == "tokenizer.ggml.eot_token_id" && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.eot_id = (int)v;
                } else if (si == 0 && k == "tokenizer.ggml.eom_token_id" && vt == 4) {
                    uint32_t v = 0; fread(&v, 4, 1, f); cfg.eom_id = (int)v;
                } else if (si == 0 && k == "mistral5.expert_weights_scale" && vt == 6) {
                    fread(&cfg.expert_weights_scale, 4, 1, f);
                } else if (si == 0 && k == "mistral5.activation.relu_sqr_clamp" && vt == 6) {
                    fread(&cfg.relu_sqr_clamp, 4, 1, f);
                } else if (si == 0 && (k == "mistral5.attention.head_count_kv" || k == "glm5-next.attention.head_count_kv") && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        int32_t v = 0; fread(&v, 4, 1, f);
                        if (j < 64) cfg.n_head_kv[j] = (int)v;
                    }
                } else if (si == 0 && k == "glm5-next.attention.indexer_types" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        int32_t v = 0; fread(&v, 4, 1, f);
                        if (j < 64) cfg.idx_full[j] = (int)v;
                    }
                } else if (si == 0 && k == "mistral5.feed_forward_length" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint32_t v = 0; fread(&v, 4, 1, f);
                        if (j < 64) cfg.n_ff_dense[j] = (int)v;
                    }
                } else if (si == 0 && k == "mistral5.expert_feed_forward_length" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint32_t v = 0; fread(&v, 4, 1, f);
                        if (j < 64) cfg.n_ff_exp[j] = (int)v;
                    }
                } else if (si == 0 && load_vocab && k == "tokenizer.ggml.tokens" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    vocab.resize((size_t)cnt);
                    cfg.n_vocab = (int)cnt;
                    token_to_id.reserve((size_t)cnt * 2);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        vocab[j] = read_str(f);
                        token_to_id[vocab[j]] = (int)j;
                    }
                } else if (si == 0 && load_vocab && k == "tokenizer.ggml.merges" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; fread(&et, 4, 1, f); fread(&cnt, 8, 1, f);
                    merge_ranks.reserve((size_t)cnt * 2);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        std::string m = read_str(f);
                        merge_ranks[std::move(m)] = (int)j;
                    }
                } else {
                    skip_kv(f, vt);
                }
            }

            std::vector<TensorInfo> local_t;
            local_t.reserve((size_t)nt);
            for (uint64_t i = 0; i < nt; ++i) {
                TensorInfo ti;
                ti.name = read_str(f);
                ti.shard_path = shards[si].string();
                uint32_t nd = 0; fread(&nd, 4, 1, f);
                ti.n_dims = (int)nd;
                for (uint32_t d = 0; d < nd; ++d) {
                    uint64_t dim = 1; fread(&dim, 8, 1, f);
                    if (d < 4) ti.dims[d] = (int64_t)dim;
                }
                uint64_t off = 0;
                fread(&ti.type, 4, 1, f);
                fread(&off, 8, 1, f);
                ti.abs_offset = off;
                ti.nbytes = calc_nbytes(ti.type, ti.dims[0], ti.dims[1], ti.dims[2]);
                local_t.push_back(std::move(ti));
            }
            uint64_t cur = (uint64_t)_ftelli64(f);
            uint64_t data_start = ((cur + alignment - 1) / alignment) * alignment;
            fclose(f);

            for (auto& ti : local_t) {
                ti.abs_offset += data_start;
                tensors[ti.name] = std::move(ti);
            }
        }
        printf("[YogoEngine] Loaded GGUF metadata: %zu tensors across %zu shard(s) | L=%d D=%d V=%d\n",
               tensors.size(), shards.size(), cfg.n_layer, cfg.n_embd, cfg.n_vocab);
        return true;
    }

    bool load_e8_dir(const std::string& e8_path) {
        // Support BOTH single-file `.yogo` (YOGOLAT1) packs AND legacy `manifest.txt + plane0.yhbp` dirs!
        bool is_file = yogo_is_regular_file(e8_path.c_str());

        if (is_file) {
            mmap_e8 = yogo_mmap_readonly(e8_path.c_str(), mmap_e8_size);
            if (!mmap_e8 || mmap_e8_size < 64) {
                fprintf(stderr, "[YogoEngine] Invalid .yogo container: %s\n", e8_path.c_str());
                return false;
            }
            if (memcmp(mmap_e8, "YOGOLAT2", 8) == 0) {
                Yogo2Header hdr{};
                memcpy(&hdr, mmap_e8, sizeof(hdr));
                yogo_version = 2;
                yogo2_codec_ptr = mmap_e8 + hdr.codec_offset;
                const uint8_t* tbl = mmap_e8 + hdr.table_offset;
                for (uint64_t i = 0; i < hdr.n_tensors; ++i) {
                    Yogo2Entry ent{};
                    memcpy(&ent, tbl + i * sizeof(Yogo2Entry), sizeof(ent));
                    std::string nm(ent.name, strnlen(ent.name, 64));
                    E8ManifestEntry e{};
                    e.cols = (int)ent.cols;
                    e.rows = (int)ent.rows;
                    e.ne = (int)ent.ne;
                    e.off0 = (size_t)ent.abs_offset;
                    e.qbytes = (size_t)ent.total_bytes;
                    e.sbytes = 0;
                    e.off1 = 0;
                    e8_manifest[nm] = e;
                }
                printf("[YogoEngine] Mapped YOGOLAT2 (E8_full 46.5 KiB codec): %zu MoE tensors | %.3f GiB | sc=%.2f\n",
                       e8_manifest.size(), mmap_e8_size / (1024.0 * 1024.0 * 1024.0), hdr.sc);
                return true;
            }
            if (memcmp(mmap_e8, "YOGOLAT1", 8) != 0) {
                fprintf(stderr, "[YogoEngine] Invalid .yogo container: %s\n", e8_path.c_str());
                return false;
            }
            yogo_version = 1;
            struct YogoHeader {
                char magic[8];
                uint32_t version, flags;
                uint64_t n_tensors, meta_offset, meta_size, table_offset, data_offset, reserved;
            };
            struct YogoEntry {
                char name[64];
                uint32_t cols, rows, ne, group_size;
                uint64_t abs_offset, qbytes, sbytes, reserved;
            };
            YogoHeader hdr{};
            memcpy(&hdr, mmap_e8, sizeof(hdr));
            const uint8_t* tbl = mmap_e8 + hdr.table_offset;
            for (uint64_t i = 0; i < hdr.n_tensors; ++i) {
                YogoEntry ent{};
                memcpy(&ent, tbl + i * sizeof(YogoEntry), sizeof(ent));
                std::string nm(ent.name, strnlen(ent.name, 64));
                E8ManifestEntry e{};
                e.cols = (int)ent.cols;
                e.rows = (int)ent.rows;
                e.ne = (int)ent.ne;
                e.off0 = (size_t)ent.abs_offset;
                e.qbytes = (size_t)ent.qbytes;
                e.sbytes = (size_t)ent.sbytes;
                e.off1 = 0;
                e8_manifest[nm] = e;
            }
            printf("[YogoEngine] Mapped YogoLattice (.yogo v%u): %zu MoE tensors | %.2f GiB\n",
                   hdr.version, e8_manifest.size(), mmap_e8_size / (1024.0 * 1024.0 * 1024.0));
            return true;
        }

        std::ifstream mf(e8_path + "/manifest.txt");
        if (!mf.is_open()) { fprintf(stderr, "[YogoEngine] Cannot open %s/manifest.txt\n", e8_path.c_str()); return false; }
        std::string nm;
        E8ManifestEntry e{};
        while (mf >> nm >> e.cols >> e.rows >> e.ne >> e.off0 >> e.qbytes >> e.sbytes >> e.off1) {
            e8_manifest[nm] = e;
        }
        std::string p0 = e8_path + "/plane0.yhbp";
        mmap_e8 = yogo_mmap_readonly(p0.c_str(), mmap_e8_size);
        if (!mmap_e8) { fprintf(stderr, "[YogoEngine] Cannot open %s\n", p0.c_str()); return false; }
        printf("[YogoEngine] Mapped YogoLattice E8-16bit: %zu MoE tensors | %.2f GiB\n",
               e8_manifest.size(), mmap_e8_size / (1024.0 * 1024.0 * 1024.0));
        return mmap_e8 != nullptr;
    }

    bool read_tensor_host(const std::string& name, std::vector<uint8_t>& out) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& ti = it->second;
        out.resize(ti.nbytes);
        FILE* f = fopen(ti.shard_path.c_str(), "rb");
        if (!f) return false;
        _fseeki64(f, (long long)ti.abs_offset, SEEK_SET);
        size_t rd = fread(out.data(), 1, ti.nbytes, f);
        fclose(f);
        return rd == ti.nbytes;
    }
};

} // namespace yogo
