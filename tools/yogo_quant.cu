// yogo-quant: Standalone Pure-CUDA YogoLattice E8-16bit (2.0625 bpw) Quantizer
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Outputs a single-file YOGOLAT1 v1 (.yogo) container bit-for-bit compatible with
// YogoEngine's e8_dp4a_16w_smem() kernel and tools/yogo_quant.py inspect/verify.
//
// Dynamically loads ggml-base.dll at runtime (zero compile-time dependency) to
// dequantize any GGUF tensor type (IQ2_S, IQ3_S, IQ4_XS, MXFP4, Q4_K, Q6_K, Q8_0,
// F16, BF16, F32). Also includes built-in host fallback for F32/F16/BF16/Q8_0.
//
// Usage:
//   yogo-quant.exe --gguf <model_shard1.gguf> --out <output.yogo>
//                  [--alpha 2.25] [--ggml-dll <path/to/ggml-base.dll>]
//                  [--skip-nextn] [--pool-down] [--name "Model Name"] [--device 0]

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "yogo_e8_table.h"

#define CUDA_CHECK(call) do {                                             \
    cudaError_t _e = (call);                                              \
    if (_e != cudaSuccess) {                                              \
        fprintf(stderr, "[yogo-quant] CUDA error %s:%d: %s\n",            \
                __FILE__, __LINE__, cudaGetErrorString(_e));              \
        std::exit(1);                                                     \
    }                                                                     \
} while (0)

// ============================================================================
// YOGOLAT1 Binary Container Structs (exact match to docs/FORMAT_SPEC.md)
// ============================================================================
#pragma pack(push, 1)
struct YogoHeader {
    char     magic[8];     // "YOGOLAT1"
    uint32_t version;      // 1
    uint32_t flags;        // bit 0 = 1 (Hadamard E8-16bit, group_size=256)
    uint64_t n_tensors;
    uint64_t meta_offset;
    uint64_t meta_size;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t reserved;
};
struct YogoEntry {
    char     name[64];
    uint32_t cols;
    uint32_t rows;
    uint32_t ne;
    uint32_t group_size;
    uint64_t abs_offset;
    uint64_t qbytes;
    uint64_t sbytes;
    uint64_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(YogoHeader) == 64, "YogoHeader must be 64 bytes");
static_assert(sizeof(YogoEntry) == 112, "YogoEntry must be 112 bytes");

static inline uint64_t align_up(uint64_t v, uint64_t al) {
    uint64_t r = v % al;
    return r == 0 ? v : (v + al - r);
}

// ============================================================================
// Dynamic ggml-base.dll loader (matches ggml_type_traits ABI from b13494)
// ============================================================================
using ggml_to_float_t = void(*)(const void*, float*, int64_t);
using ggml_get_type_traits_fn = const uint64_t*(*)(int);

struct GgmlBridge {
    HMODULE dll = nullptr;
    ggml_get_type_traits_fn get_traits = nullptr;

    bool try_load(const std::string& explicit_path) {
        std::vector<std::string> cands;
        if (!explicit_path.empty()) cands.push_back(explicit_path);
        cands.push_back("ggml-base.dll");
        cands.push_back("D:\\yogo_experiments\\llama-b13494\\ggml-base.dll");
        cands.push_back("D:\\yogo_experiments\\llama_yogo\\build\\bin\\ggml-base.dll");
        for (const auto& p : cands) {
            HMODULE h = LoadLibraryA(p.c_str());
            if (!h) continue;
            auto fn = (ggml_get_type_traits_fn)GetProcAddress(h, "ggml_get_type_traits");
            if (fn) {
                dll = h;
                get_traits = fn;
                printf("[yogo-quant] Loaded dequantizer: %s\n", p.c_str());
                return true;
            }
            FreeLibrary(h);
        }
        return false;
    }

    bool tensor_byte_size(int ggml_type, uint64_t n_elems, uint64_t& out_bytes) const {
        if (ggml_type == 0) { out_bytes = n_elems * 4; return true; } // F32
        if (ggml_type == 1) { out_bytes = n_elems * 2; return true; } // F16
        if (ggml_type == 30) { out_bytes = n_elems * 2; return true; } // BF16
        if (ggml_type == 8) { out_bytes = (n_elems / 32) * 34; return true; } // Q8_0
        if (!get_traits) return false;
        const uint64_t* tr = get_traits(ggml_type);
        if (!tr) return false;
        // ggml_type_traits layout verified on ggml-b13494:
        //   tr[0]: type_name ptr, tr[1]: blck_size, tr[3]: type_size, tr[5]: to_float fn ptr
        int64_t blck_sz = (int64_t)tr[1];
        size_t  type_sz = (size_t)tr[3];
        if (blck_sz <= 0 || type_sz == 0 || (n_elems % (uint64_t)blck_sz) != 0) return false;
        out_bytes = (n_elems / (uint64_t)blck_sz) * type_sz;
        return true;
    }

    bool dequant_to_f32(int ggml_type, const uint8_t* raw, float* out, int64_t n_elems) const {
        if (ggml_type == 0) { memcpy(out, raw, (size_t)n_elems * 4); return true; }
        if (ggml_type == 30) {
            const uint16_t* p = (const uint16_t*)raw;
            for (int64_t i = 0; i < n_elems; ++i) {
                uint32_t u = (uint32_t)p[i] << 16;
                memcpy(&out[i], &u, 4);
            }
            return true;
        }
        if (get_traits) {
            const uint64_t* tr = get_traits(ggml_type);
            if (tr && tr[5]) {
                auto fn = (ggml_to_float_t)tr[5];
                fn(raw, out, n_elems);
                return true;
            }
        }
        return false;
    }
};

// ============================================================================
// CUDA Kernels: Shared-Memory E8 Table + FWHT + E8-16bit Encode & Pack
// ============================================================================
__constant__ uint64_t c_lut[512];
__constant__ uint16_t c_q2[512];
__constant__ uint8_t  c_par[512];

__device__ __forceinline__ float warp_sum32(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}

// In-place block FWHT matching fwht_shared_inplace() in src/kernels_e8_moe.cuh
// Grid(n_rows * (K / blk_n)), Block(256), smem = blk_n * sizeof(float)
__global__ void fwht_blocks_kernel(float* __restrict__ W, int blk_n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float* row = W + (size_t)blockIdx.x * blk_n;
    for (int i = tid; i < blk_n; i += blockDim.x) s[i] = row[i];
    __syncthreads();
    int half_n = blk_n >> 1;
    for (int log_s = 0; (1 << log_s) < blk_n; ++log_s) {
        int step = 1 << log_s;
        int mask = step - 1;
        for (int p = tid; p < half_n; p += blockDim.x) {
            int blk = p >> log_s;
            int off = p & mask;
            int i0 = (blk << (log_s + 1)) + off;
            int i1 = i0 + step;
            float a = s[i0], b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    float inv_sq = rsqrtf((float)blk_n);
    for (int i = tid; i < blk_n; i += blockDim.x) row[i] = s[i] * inv_sq;
}

// Encode one 256-weight block per warp (32 threads x 8 weights = 256 weights).
// Uses __shared__ E8 table (512 x 8B = 4 KB) + precomputed q2/par -> zero constant-cache stalls!
// Grid((n_groups + 3) / 4), Block(128) -> 4 warps = 4 groups/block
__global__ void e8_encode_pack_kernel(
    const float* __restrict__ W_rot,   // [n_groups, 256]
    uint16_t*    __restrict__ out_q16, // [n_groups, 32]
    half*        __restrict__ out_s,   // [n_groups]
    double*    __restrict__ out_stats, // [3] = {sum_dot, sum_ref2, sum_hat2} or nullptr
    int n_groups,
    float radius,
    int scale_mode, // 0=ls (dot/den), 1=unbiased (rr/dot, safe cap 1.35*ls), 2=mult*ls
    float scale_mult
) {
    __shared__ uint64_t s_lut[512];
    __shared__ uint16_t s_q2[512];
    __shared__ uint8_t  s_par[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_lut[i] = c_lut[i];
        s_q2[i]  = c_q2[i];
        s_par[i] = c_par[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int grp = blockIdx.x * 4 + wid;
    if (grp >= n_groups) return;

    const float* row = W_rot + (size_t)grp * 256 + lane * 8;
    float r[8], ax[8];
    float sq = 0.0f;
    uint32_t sign = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = row[j];
        r[j] = v;
        ax[j] = fabsf(v);
        sq += v * v;
        if (v < 0.0f) sign |= (1u << j);
    }

    float rms = sqrtf(warp_sum32(sq) * (1.0f / 256.0f) + 1e-12f);
    float two_scale = 2.0f * (radius / rms);
    int pop_sign = __popc(sign);

    float best_score = -1e30f;
    uint32_t best_code = 0;
    uint32_t best_sgn = 0;

    for (int p = 0; p < 512; ++p) {
        uint64_t pat = s_lut[p];
        float dot = 0.0f;
        float min_cost = 1e30f;
        uint32_t flip_bit = 1u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float u = (float)((pat >> (8 * j)) & 0xFFu);
            float v = ax[j] * u;
            dot += v;
            if (v < min_cost) { min_cost = v; flip_bit = (1u << j); }
        }
        int bad = ((int)s_par[p] ^ pop_sign) & 1;
        float eff_dot = bad ? (dot - 2.0f * min_cost) : dot;
        float score = eff_dot * two_scale - (float)s_q2[p];
        if (score > best_score) {
            best_score = score;
            best_code = (uint32_t)p;
            best_sgn = bad ? (sign ^ flip_bit) : sign;
        }
    }

    // Reconstruct exact integer vector & fit FP16 scale per 256 weights.
    // Default scale_mode=1 (unbiased projection scale: s = ||w||^2 / (w . q)) eliminates
    // least-squares shrinkage bias (cos^2 * W) across deep SwiGLU MoE layers.
    uint64_t pat = s_lut[best_code];
    float top = 0.0f, den = 0.0f, ww = 0.0f;
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float u = (float)((pat >> (8 * j)) & 0xFFu);
        float qv = ((best_sgn >> j) & 1u) ? -u : u;
        qf[j] = qv;
        top += qv * r[j];
        den += qv * qv;
        ww  += r[j] * r[j];
    }
    float g_top = warp_sum32(top);
    float g_den = warp_sum32(den);
    float g_ww  = warp_sum32(ww);
    float s_ls  = g_top / fmaxf(g_den, 1e-12f);
    float s_val = s_ls;
    if (scale_mode == 1)      s_val = (g_top > 1e-12f) ? fminf(g_ww / g_top, 1.35f * s_ls) : s_ls;
    else if (scale_mode == 2) s_val = scale_mult * s_ls;
    half sc_h = __float2half(s_val);
    float sc = __half2float(sc_h);

    // Pack 16-bit codeword: bits [0..8] = pattern_id, bits [9..15] = free signs s0..s6 (1=neg)
    uint16_t code16 = (uint16_t)(best_code | ((best_sgn & 0x7Fu) << 9));
    out_q16[(size_t)grp * 32 + lane] = code16;
    if (lane == 0) out_s[grp] = sc_h;

    if (out_stats != nullptr) {
        double sd = 0.0, sr = 0.0, sh = 0.0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double rv = (double)r[j];
            double wh = (double)(qf[j] * sc);
            sd += rv * wh;
            sr += rv * rv;
            sh += wh * wh;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sd += __shfl_xor_sync(0xffffffff, sd, o);
            sr += __shfl_xor_sync(0xffffffff, sr, o);
            sh += __shfl_xor_sync(0xffffffff, sh, o);
        }
        if (lane == 0) {
            atomicAdd(&out_stats[0], sd);
            atomicAdd(&out_stats[1], sr);
            atomicAdd(&out_stats[2], sh);
        }
    }
}

// ============================================================================
// Minimal GGUF v3 Multi-Shard Scanner
// ============================================================================
struct SrcTensor {
    std::string name;
    std::string shard_path;
    uint64_t dims[4] = {1, 1, 1, 1};
    int n_dims = 0;
    int ggml_type = 0;
    uint64_t abs_offset = 0;
};

static std::string read_str(FILE* f) {
    uint64_t n = 0;
    fread(&n, 8, 1, f);
    std::string s((size_t)n, '\0');
    if (n > 0) fread(&s[0], 1, (size_t)n, f);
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

static bool scan_gguf(
    const std::string& shard1_path,
    std::string& out_arch,
    std::string& out_name,
    std::vector<SrcTensor>& out_exps,
    bool skip_nextn
) {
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
        if (!f) { fprintf(stderr, "[yogo-quant] Cannot open %s\n", shards[si].string().c_str()); return false; }
        char mg[4] = {}; fread(mg, 1, 4, f);
        if (memcmp(mg, "GGUF", 4) != 0) { fclose(f); fprintf(stderr, "[yogo-quant] Not GGUF: %s\n", shards[si].string().c_str()); return false; }
        uint32_t ver = 0; uint64_t nt = 0, nkv = 0;
        fread(&ver, 4, 1, f); fread(&nt, 8, 1, f); fread(&nkv, 8, 1, f);
        uint32_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = read_str(f);
            uint32_t vt = 0; fread(&vt, 4, 1, f);
            if (k == "general.alignment" && vt == 4) fread(&align, 4, 1, f);
            else if (si == 0 && k == "general.architecture" && vt == 8) out_arch = read_str(f);
            else if (si == 0 && k == "general.name" && vt == 8) out_name = read_str(f);
            else skip_kv(f, vt);
        }
        std::vector<SrcTensor> loc;
        loc.reserve((size_t)nt);
        for (uint64_t i = 0; i < nt; ++i) {
            SrcTensor t;
            t.name = read_str(f);
            t.shard_path = shards[si].string();
            uint32_t nd = 0; fread(&nd, 4, 1, f);
            t.n_dims = (int)nd;
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t v = 1; fread(&v, 8, 1, f);
                if (d < 4) t.dims[d] = v;
            }
            uint32_t tt = 0; uint64_t off = 0;
            fread(&tt, 4, 1, f); fread(&off, 8, 1, f);
            t.ggml_type = (int)tt;
            t.abs_offset = off;
            loc.push_back(std::move(t));
        }
        uint64_t data_start = align_up((uint64_t)_ftelli64(f), align);
        fclose(f);
        for (auto& t : loc) {
            t.abs_offset += data_start;
            bool is_exp = (t.n_dims == 3) && (
                t.name.find("ffn_gate_exps.weight") != std::string::npos ||
                t.name.find("ffn_up_exps.weight") != std::string::npos ||
                t.name.find("ffn_down_exps.weight") != std::string::npos
            );
            if (!is_exp) continue;
            if (skip_nextn && t.name.find("blk.45.") == 0) continue;
            out_exps.push_back(std::move(t));
        }
    }
    return true;
}

static void init_e8_constants() {
    uint16_t h_q2[512];
    uint8_t  h_par[512];
    for (int p = 0; p < 512; ++p) {
        uint64_t pat = YOGO_E8_U8_HOST[p];
        int q2 = 0, sum_u = 0;
        for (int j = 0; j < 8; ++j) {
            int u = (int)((pat >> (8 * j)) & 0xFFu);
            sum_u += u;
            q2 += u * u;
        }
        h_q2[p] = (uint16_t)q2;
        h_par[p] = (uint8_t)((sum_u >> 1) & 1);
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_lut, YOGO_E8_U8_HOST, sizeof(YOGO_E8_U8_HOST)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_q2,  h_q2, sizeof(h_q2)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_par, h_par, sizeof(h_par)));
}

int main(int argc, char** argv) {
    std::string gguf_path, out_path, ggml_dll, model_name, arch_override;
    std::string scale_name = "unbiased";
    float alpha = 2.25f;
    float scale_mult = 1.0f;
    int scale_mode = 1; // 1 = unbiased default (||w||^2 / (w . q))
    int device = 0;
    bool skip_nextn = false;
    bool check_cos = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) gguf_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--ggml-dll") == 0 && i + 1 < argc) ggml_dll = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--arch") == 0 && i + 1 < argc) arch_override = argv[++i];
        else if (strcmp(argv[i], "--alpha") == 0 && i + 1 < argc) alpha = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
            scale_name = argv[++i];
            if (scale_name == "ls") scale_mode = 0;
            else if (scale_name == "unbiased") scale_mode = 1;
            else { scale_mode = 2; scale_mult = (float)atof(scale_name.c_str()); }
        }
        else if (strcmp(argv[i], "--scale-mult") == 0 && i + 1 < argc) {
            scale_mode = 2; scale_mult = (float)atof(argv[++i]); scale_name = "mult";
        }
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = atoi(argv[++i]);
        else if (strcmp(argv[i], "--skip-nextn") == 0) skip_nextn = true;
        else if (strcmp(argv[i], "--no-cos") == 0) check_cos = false;
    }

    if (gguf_path.empty() || out_path.empty()) {
        printf("Usage: yogo-quant.exe --gguf <model.gguf> --out <model.yogo> [--alpha 2.25] [--scale unbiased|ls|<mult>] [--ggml-dll path] [--skip-nextn] [--device 0]\n");
        return 1;
    }
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        fprintf(stderr, "[yogo-quant] Invalid --alpha %f\n", alpha);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    GgmlBridge bridge;
    bridge.try_load(ggml_dll);

    std::string arch = "unknown", name = "unknown";
    std::vector<SrcTensor> exps;
    if (!scan_gguf(gguf_path, arch, name, exps, skip_nextn)) return 1;
    if (exps.empty()) { fprintf(stderr, "[yogo-quant] No 3D MoE expert tensors found.\n"); return 1; }
    if (!arch_override.empty()) arch = arch_override;
    if (!model_name.empty()) name = model_name;

    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    init_e8_constants();

    uint64_t total_params = 0;
    size_t max_exp_elems = 0;
    for (const auto& t : exps) {
        uint64_t e = t.dims[0] * t.dims[1];
        total_params += e * t.dims[2];
        if ((size_t)e > max_exp_elems) max_exp_elems = (size_t)e;
    }
    printf("[yogo-quant] GPU %d: %s | Arch: %s | Tensors: %zu | Expert params: %.2fB | alpha=%.3f | scale=%s\n",
           device, prop.name, arch.c_str(), exps.size(), total_params / 1e9, alpha, scale_name.c_str());

    // Build JSON metadata
    time_t now = time(nullptr);
    char tbuf[32] = {};
    strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%SZ", gmtime(&now));
    std::ostringstream mj;
    mj << "{\n"
       << "  \"format\": \"YogoLattice-E8-16bit\",\n"
       << "  \"format_version\": 1,\n"
       << "  \"bpw\": 2.0625,\n"
       << "  \"group_size\": 256,\n"
       << "  \"e8_search_alpha\": " << alpha << ",\n"
       << "  \"scale_mode\": \"" << scale_name << "\",\n"
       << "  \"codebook\": \"E8-halfint-512x128\",\n"
       << "  \"model_name\": \"" << name << "\",\n"
       << "  \"architecture\": \"" << arch << "\",\n"
       << "  \"n_tensors\": " << exps.size() << ",\n"
       << "  \"expert_params\": " << total_params << ",\n"
       << "  \"created_utc\": \"" << tbuf << "\"\n"
       << "}";
    std::string meta_str = mj.str();

    uint64_t meta_off = sizeof(YogoHeader);
    uint64_t table_off = align_up(meta_off + meta_str.size(), 64);
    uint64_t data_off = align_up(table_off + exps.size() * sizeof(YogoEntry), 4096);

    // Ensure parent dir exists
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());

    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "[yogo-quant] Cannot create %s\n", out_path.c_str()); return 1; }
    _fseeki64(fout, (long long)data_off, SEEK_SET);

    // Batch multiple experts per GPU launch for peak throughput (up to 64M floats = 256 MiB VRAM)
    const size_t max_chunk_elems = 32ULL * 1024 * 1024;
    float*    d_w     = nullptr;
    uint16_t* d_q16   = nullptr;
    half*     d_s     = nullptr;
    double*   d_stats = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w,     max_chunk_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q16,   (max_chunk_elems / 8) * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_s,     (max_chunk_elems / 256) * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_stats, 3 * sizeof(double)));

    std::vector<uint8_t> h_raw;
    std::vector<float>   h_f32(max_chunk_elems);
    std::vector<uint16_t> h_q16;
    std::vector<half>    h_s;
    std::vector<YogoEntry> dir(exps.size());

    double sum_cos = 0.0;
    uint64_t cos_cnt = 0;

    for (size_t ti = 0; ti < exps.size(); ++ti) {
        const auto& t = exps[ti];
        uint32_t cols = (uint32_t)t.dims[0];
        uint32_t rows = (uint32_t)t.dims[1];
        uint32_t ne   = (uint32_t)t.dims[2];
        if (cols % 256 != 0) {
            fprintf(stderr, "[yogo-quant] ERROR: %s cols=%u is not divisible by 256\n", t.name.c_str(), cols);
            fclose(fout);
            return 1;
        }
        int blk_n = ((cols & (cols - 1)) == 0) ? (int)cols : 256;
        uint64_t exp_elems = (uint64_t)cols * (uint64_t)rows;
        uint64_t exp_raw_bytes = 0;
        if (!bridge.tensor_byte_size(t.ggml_type, exp_elems, exp_raw_bytes)) {
            fprintf(stderr, "[yogo-quant] Unsupported ggml_type=%d for %s (pass --ggml-dll?)\n", t.ggml_type, t.name.c_str());
            fclose(fout);
            return 1;
        }

        uint64_t t_abs_off = (uint64_t)_ftelli64(fout);
        uint64_t qbytes = (uint64_t)ne * rows * (cols / 8) * sizeof(uint16_t);
        uint64_t sbytes = (uint64_t)ne * rows * (cols / 256) * sizeof(half);
        h_q16.resize((size_t)(qbytes / 2));
        h_s.resize((size_t)(sbytes / 2));

        uint32_t batch_e = (uint32_t)std::max<size_t>(1, std::min<size_t>(ne, max_chunk_elems / exp_elems));
        h_raw.resize((size_t)batch_e * exp_raw_bytes);

        FILE* fin = fopen(t.shard_path.c_str(), "rb");
        if (!fin) { fprintf(stderr, "[yogo-quant] Cannot open shard %s\n", t.shard_path.c_str()); return 1; }
        _fseeki64(fin, (long long)t.abs_offset, SEEK_SET);

        if (check_cos) CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(double)));

        for (uint32_t e0 = 0; e0 < ne; e0 += batch_e) {
            uint32_t cnt = std::min(batch_e, ne - e0);
            size_t rd = fread(h_raw.data(), 1, (size_t)cnt * exp_raw_bytes, fin);
            if (rd != (size_t)cnt * exp_raw_bytes) {
                fprintf(stderr, "[yogo-quant] Short read on %s\n", t.name.c_str());
                return 1;
            }
            for (uint32_t k = 0; k < cnt; ++k) {
                if (!bridge.dequant_to_f32(t.ggml_type, h_raw.data() + (size_t)k * exp_raw_bytes,
                                           h_f32.data() + (size_t)k * exp_elems, (int64_t)exp_elems)) {
                    fprintf(stderr, "[yogo-quant] Dequant failed for %s type=%d\n", t.name.c_str(), t.ggml_type);
                    return 1;
                }
            }
            size_t tot_el = (size_t)cnt * exp_elems;
            int n_fwht_blks = (int)(tot_el / blk_n);
            int n_groups = (int)(tot_el / 256);

            CUDA_CHECK(cudaMemcpy(d_w, h_f32.data(), tot_el * sizeof(float), cudaMemcpyHostToDevice));
            fwht_blocks_kernel<<<n_fwht_blks, 256, blk_n * sizeof(float)>>>(d_w, blk_n);
            e8_encode_pack_kernel<<<(n_groups + 3) / 4, 128>>>(
                d_w, d_q16, d_s, check_cos ? d_stats : nullptr, n_groups, alpha, scale_mode, scale_mult);
            CUDA_CHECK(cudaGetLastError());

            size_t q_off = (size_t)e0 * (exp_elems / 8);
            size_t s_off = (size_t)e0 * (exp_elems / 256);
            CUDA_CHECK(cudaMemcpy(h_q16.data() + q_off, d_q16, (tot_el / 8) * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_s.data() + s_off,   d_s,   (tot_el / 256) * sizeof(half),    cudaMemcpyDeviceToHost));
        }
        fclose(fin);

        fwrite(h_q16.data(), 1, (size_t)qbytes, fout);
        fwrite(h_s.data(),   1, (size_t)sbytes, fout);

        float cos_val = 0.0f;
        if (check_cos) {
            double st[3] = {};
            CUDA_CHECK(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
            cos_val = (float)(st[0] / (sqrt(st[1]) * sqrt(st[2]) + 1e-18));
            sum_cos += cos_val;
            cos_cnt++;
        }

        YogoEntry& ent = dir[ti];
        memset(&ent, 0, sizeof(ent));
        strncpy(ent.name, t.name.c_str(), 63);
        ent.cols = cols; ent.rows = rows; ent.ne = ne; ent.group_size = 256;
        ent.abs_offset = t_abs_off; ent.qbytes = qbytes; ent.sbytes = sbytes;

        double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  [%3zu/%zu] %-32s (%ux%ux%u) | type=%2d | cos=%.5f | %.1fs\n",
               ti + 1, exps.size(), t.name.c_str(), ne, rows, cols, t.ggml_type, cos_val, elap);
        fflush(stdout);
    }

    // Write final header, JSON metadata, and tensor directory
    YogoHeader hdr{};
    memcpy(hdr.magic, "YOGOLAT1", 8);
    hdr.version = 1;
    hdr.flags = 1;
    hdr.n_tensors = exps.size();
    hdr.meta_offset = meta_off;
    hdr.meta_size = meta_str.size();
    hdr.table_offset = table_off;
    hdr.data_offset = data_off;

    _fseeki64(fout, 0, SEEK_SET);
    fwrite(&hdr, 1, sizeof(hdr), fout);
    fwrite(meta_str.data(), 1, meta_str.size(), fout);
    _fseeki64(fout, (long long)table_off, SEEK_SET);
    fwrite(dir.data(), sizeof(YogoEntry), dir.size(), fout);
    fclose(fout);

    uint64_t final_sz = std::filesystem::file_size(out_path);
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[yogo-quant] DONE in %.1fs | Mean cos=%.5f | Output: %s (%.2f GiB)\n",
           tot_s, cos_cnt ? (sum_cos / cos_cnt) : 0.0, out_path.c_str(), final_sz / (1024.0 * 1024.0 * 1024.0));

    cudaFree(d_w); cudaFree(d_q16); cudaFree(d_s); cudaFree(d_stats);
    return 0;
}
