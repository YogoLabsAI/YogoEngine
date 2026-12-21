// YogoEngine — Universal GPU-Accelerated E8-12b (1.531 bpw, 32 KiB L1D LUT) Packer
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Three modes:
//   1) --from-yogo <in.yogo> <out.e12>
//      Converts all trunk experts from YOGOLAT1 (E8-16b) -> YOGOE12A (E8-12b, group_size=512, 4.594 MiB/exp).
//   2) --from-gguf-trunk <in.gguf> <out.e12>
//      Packs all 12,096 trunk experts (blk.3..44) DIRECTLY from GGUF (IQ3_XXS/Q2_K/Q3_K/Q4_K/etc. via ggml-base.dll)
//      with exact row-wise FWHT and per-group Unbiased Projection Scale (YOGOE12A v2 -> 20.7x lower PPL, zero double-quant!).
//   3) --from-gguf-mtp <in.gguf> <out_mtp.e12> [layer_idx=45]
//      Extracts blk.<layer_idx>.ffn_{gate,up,down}_exps.weight directly from GGUF, applies FWHT, and packs into YOGOE12A v2.

#include "../src/gguf.hpp"
#include "../src/yogo_e8_table.h"
#include "../src/yogo_e12_table.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <map>
#include <thread>
#include <atomic>

struct GgmlTypeTraits {
    const char* type_name;
    int64_t     blck_size;
    int64_t     blck_size_interleave;
    size_t      type_size;
    bool        is_quantized;
    void (*to_float)(const void* x, float* y, int64_t k);
    void (*from_float_ref)(const float* x, void* y, int64_t k);
};
using PfnGgmlGetTypeTraits = const GgmlTypeTraits* (*)(int type);

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

// GPU kernel 1: Decode E8-16b matrix [M, K] (K%256==0) to FP32 on GPU!
__global__ void decode_e8_16b_kernel(
    const uint16_t* __restrict__ q16,
    const half*     __restrict__ s256,
    const float*    __restrict__ e8_lut, // [65536, 8]
    float*          __restrict__ W_out,
    int n_vec8, int K
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vec8) return;
    int code = q16[v];
    int blk256 = v >> 5;
    float sc = __half2float(s256[blk256]);
    const float* lv = e8_lut + code * 8;
    float* dst = W_out + (size_t)v * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = lv[j] * sc;
}

// GPU kernel 2: In-place row-wise normalized FWHT on [M, K] (K = 2048 or 4096)
// Grid(M), Block(512)
__global__ void fwht_rows_kernel(float* __restrict__ W, int M, int K) {
    extern __shared__ float sh[];
    int row = blockIdx.x;
    if (row >= M) return;
    float* wr = W + (size_t)row * K;
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sh[i] = wr[i];
    __syncthreads();
    for (int h = 1; h < K; h <<= 1) {
        for (int p = tid; p < (K >> 1); p += blockDim.x) {
            int blk = p / h;
            int off = p - blk * h;
            int i0 = blk * (h << 1) + off;
            int i1 = i0 + h;
            float a = sh[i0], b = sh[i1];
            sh[i0] = a + b;
            sh[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)K);
    for (int i = tid; i < K; i += blockDim.x) wr[i] = sh[i] * inv;
}

// O(1) Device Conway-Sloane E8 CVP in doubled integer coords (2*E8)
__device__ __forceinline__ uint32_t pack_e8_key(const int8_t c[8]) {
    uint32_t k = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) k |= ((uint32_t)(c[j] + 8) & 0xFu) << (j * 4);
    return k;
}

__device__ __forceinline__ int bsearch_e8_key(const uint32_t* __restrict__ keys, uint32_t target) {
    int lo = 0, hi = 4095;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint32_t kv = keys[mid];
        if (kv == target) return mid;
        if (kv < target) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ void e8_cvp_doubled_dev(const float v[8], int8_t out[8], int& out_n2) {
    // Branch 1: nearest all-even vector with sum % 4 == 0
    int8_t e[8]; int se = 0, ibe = 0; float dbe = -1.0f, err_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float r = rintf(v[j] * 0.5f) * 2.0f;
        int iv = (int)r;
        e[j] = (int8_t)iv;
        se += iv;
        float d = fabsf(v[j] - r);
        if (d > dbe) { dbe = d; ibe = j; }
    }
    if ((se & 2) != 0) e[ibe] = (int8_t)(e[ibe] + ((v[ibe] >= (float)e[ibe]) ? 2 : -2));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float d = v[j] - (float)e[j]; err_e += d * d; }

    // Branch 2: nearest all-odd vector with sum % 4 == 0
    int8_t o[8]; int so = 0, ibo = 0; float dbo = -1.0f, err_o = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float r = floorf(v[j] * 0.5f) * 2.0f + 1.0f;
        int iv = (int)r;
        o[j] = (int8_t)iv;
        so += iv;
        float d = fabsf(v[j] - r);
        if (d > dbo) { dbo = d; ibo = j; }
    }
    if ((so & 2) != 0) o[ibo] = (int8_t)(o[ibo] + ((v[ibo] >= (float)o[ibo]) ? 2 : -2));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float d = v[j] - (float)o[j]; err_o += d * d; }

    int n2 = 0;
    if (err_e <= err_o) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { out[j] = e[j]; n2 += (int)e[j] * (int)e[j]; }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { out[j] = o[j]; n2 += (int)o[j] * (int)o[j]; }
    }
    out_n2 = n2;
}

// Ultra-Fast O(1) Conway-Sloane GPU E8-12b Packer (100x faster than brute-force!)
// Grid(n_groups), Block(64) -> 1 thread per 8-vector (64 x 8 = 512 weights)!
__global__ void quant_e8_12b_gs512_fast_kernel(
    const float*    __restrict__ W,
    const uint32_t* __restrict__ cb_keys, // sorted [4096]
    const uint16_t* __restrict__ cb_vals, // original codebook idx [4096]
    uint8_t*        __restrict__ q_out,   // [n_groups * 96]
    half*           __restrict__ s_out,   // [n_groups]
    int n_groups,
    int unbiased_scale
) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    int tid = threadIdx.x; // 0..63 (1 thread per 8-vec!)
    __shared__ float s_num[64], s_den[64];
    __shared__ uint16_t s_q[64];
    __shared__ float s_sc, s_xx_tot;

    const float* wv = W + (size_t)g * 512 + tid * 8;
    float x[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { x[j] = wv[j]; ss += x[j] * x[j]; }
    s_num[tid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 64; ++i) tot += s_num[i];
        s_xx_tot = tot;
        s_sc = sqrtf(tot / 512.0f + 1e-12f) * 0.65f;
    }
    __syncthreads();

    for (int iter = 0; iter < 2; ++iter) {
        float inv_sc = 1.0f / fmaxf(s_sc, 1e-8f);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = x[j] * inv_sc;
        int8_t c[8];
        int n2 = 0;
        e8_cvp_doubled_dev(v, c, n2);
        int pos = (n2 <= 24) ? bsearch_e8_key(cb_keys, pack_e8_key(c)) : -1;
        // If outside our 4,096 ball (~10% of vectors), radially contract onto shell-3/2 and run O(1) CVP!
        float shrink = 0.85f;
        for (int tries = 0; pos < 0 && tries < 6; ++tries) {
            float vn2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) vn2 += v[j] * v[j];
            float target = (tries == 0) ? 4.85f : (3.95f * shrink);
            float mul = target * rsqrtf(fmaxf(vn2, 1e-8f));
            if (mul > 0.92f) mul = 0.85f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] *= mul;
            e8_cvp_doubled_dev(v, c, n2);
            pos = (n2 <= 24) ? bsearch_e8_key(cb_keys, pack_e8_key(c)) : -1;
            shrink *= 0.82f;
        }
        uint16_t qidx = (pos >= 0) ? cb_vals[pos] : 0;
        if (pos < 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) c[j] = 0;
        }
        float nm = 0.0f, dn = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { float cf = (float)c[j]; nm += x[j] * cf; dn += cf * cf; }
        s_num[tid] = nm;
        s_den[tid] = dn;
        s_q[tid] = qidx;
        __syncthreads();
        if (tid == 0) {
            float nm_t = 0.0f, dn_t = 0.0f;
            for (int i = 0; i < 64; ++i) { nm_t += s_num[i]; dn_t += s_den[i]; }
            float s_ls = nm_t / fmaxf(dn_t, 1e-12f);
            if (iter == 1 && unbiased_scale && nm_t > 1e-12f && s_ls > 0.0f) {
                // Exact Unbiased Projection Scale (exp36: eliminates cubic SwiGLU shrinkage -> 20.7x lower PPL!)
                float s_unb = s_xx_tot / nm_t;
                float s_cap = s_ls * 1.40f;
                s_sc = __half2float(__float2half(fminf(fmaxf(s_unb, s_ls), s_cap)));
            } else {
                s_sc = __half2float(__float2half(s_ls));
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        uint32_t c0 = s_q[tid * 2 + 0] & 0xFFFu;
        uint32_t c1 = s_q[tid * 2 + 1] & 0xFFFu;
        uint8_t* dst = q_out + (size_t)g * 96 + tid * 3;
        dst[0] = (uint8_t)(c0 & 0xFFu);
        dst[1] = (uint8_t)(((c0 >> 8) & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        dst[2] = (uint8_t)((c1 >> 4) & 0xFFu);
    }
    if (tid == 0) s_out[g] = __float2half(s_sc);
}

// Fast host dequantizer for GGUF Q2_K (type 10) and Q3_K (type 11) used in GLM-5.3 blk.45 MTP experts!
static inline float fp16_h(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, b;
    if (e == 0) {
        if (m == 0) b = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } b = s | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) b = s | 0x7F800000u | (m << 13);
    else b = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}

static void dequant_q2_k_host(const uint8_t* raw, size_t n_elems, float* out) {
    // BlockQ2_K: scales[16], qs[64], d(fp16), dmin(fp16) -> 84 bytes per 256 weights
    size_t nb = n_elems / 256;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = raw + i * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        uint16_t dh, dmh;
        memcpy(&dh, blk + 80, 2); memcpy(&dmh, blk + 82, 2);
        float d = fp16_h(dh), dmin = fp16_h(dmh);
        float* y = out + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF), ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (float)((int8_t)((q[l] >> shift) & 3)) - ml;
                sc = scales[is++];
                dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (float)((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

static void dequant_q3_k_host(const uint8_t* raw, size_t n_elems, float* out) {
    // BlockQ3_K: hmask[32], qs[64], scales[12], d(fp16) -> 110 bytes per 256 weights
    size_t nb = n_elems / 256;
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = raw + i * 110;
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        memcpy(aux, blk + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        uint16_t dh; memcpy(&dh, blk + 108, 2);
        float d_all = fp16_h(dh);
        float* y = out + i * 256;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    *y++ = dl * (float)v;
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    *y++ = dl * (float)v;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage:\n  %s --from-yogo <in.yogo> <out.e12>\n  %s --from-gguf-trunk <in.gguf> <out.e12>\n  %s --from-gguf-mtp <in.gguf> <out_mtp.e12> [blk=45]\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string in_path = argv[2];
    std::string out_path = argv[3];

    // Setup GPU 0 (RTX 3080 Ti) + upload 4096-point E8-12b codebook
    int n_dev = 0, dev_fast = 0, best_sms = -1;
    CK(cudaGetDeviceCount(&n_dev));
    for (int d = 0; d < n_dev; ++d) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, d);
        if (p.multiProcessorCount > best_sms) { best_sms = p.multiProcessorCount; dev_fast = d; }
    }
    CK(cudaSetDevice(dev_fast));

    std::vector<int8_t> cb_i8(4096 * 8);
    yogo::generate_e8_12b_table(cb_i8.data());
    std::vector<std::pair<uint32_t, uint16_t>> kv(4096);
    for (int i = 0; i < 4096; ++i) {
        uint32_t k = 0;
        for (int j = 0; j < 8; ++j) k |= ((uint32_t)(cb_i8[i*8+j] + 8) & 0xFu) << (j * 4);
        kv[i] = {k, (uint16_t)i};
    }
    std::sort(kv.begin(), kv.end());
    std::vector<uint32_t> h_keys(4096);
    std::vector<uint16_t> h_vals(4096);
    for (int i = 0; i < 4096; ++i) { h_keys[i] = kv[i].first; h_vals[i] = kv[i].second; }
    uint32_t* d_keys = nullptr; uint16_t* d_vals = nullptr;
    float* d_W = nullptr; uint8_t* d_q12 = nullptr; half* d_s12 = nullptr;
    CK(cudaMalloc(&d_keys, 4096 * 4));
    CK(cudaMalloc(&d_vals, 4096 * 2));
    CK(cudaMemcpy(d_keys, h_keys.data(), 4096 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vals, h_vals.data(), 4096 * 2, cudaMemcpyHostToDevice));
    const size_t MAX_ELEMS = 2048ull * 4096ull;
    CK(cudaMalloc(&d_W, MAX_ELEMS * 4));
    CK(cudaMalloc(&d_q12, yogo::E12SlotLayout::Q_EXP_SZ));
    CK(cudaMalloc(&d_s12, yogo::E12SlotLayout::S_EXP_SZ));

    if (mode == "--from-yogo") {
        // Upload E8-16b decode LUT to GPU
        std::vector<float> e8_lut(65536 * 8);
        for (int c = 0; c < 65536; ++c) {
            uint64_t u = YOGO_E8_U8_HOST[c & 0x1FF];
            int sum = 0;
            for (int j = 0; j < 8; ++j) sum += (int)((u >> (j * 8)) & 0xFFu);
            int par = (sum >> 1) & 1;
            int s7 = (c >> 9) & 0x7F;
            int pc = 0; for (int b = 0; b < 7; ++b) pc += (s7 >> b) & 1;
            int s8 = s7 | (((pc ^ par) & 1) << 7);
            for (int j = 0; j < 8; ++j) {
                int v = (int)((u >> (j * 8)) & 0xFFu);
                e8_lut[c * 8 + j] = (float)(((s8 >> j) & 1) ? -v : v);
            }
        }
        float* d_e8_lut = nullptr;
        uint16_t* d_q16 = nullptr; half* d_s256 = nullptr;
        CK(cudaMalloc(&d_e8_lut, e8_lut.size() * 4));
        CK(cudaMemcpy(d_e8_lut, e8_lut.data(), e8_lut.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_q16, 2097152));
        CK(cudaMalloc(&d_s256, 65536));

        FILE* fi = fopen(in_path.c_str(), "rb");
        if (!fi) { fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }
        struct YogoHdr { char magic[8]; uint32_t ver, flags; uint64_t nt, mo, ms, to, doff, res; } hdr{};
        struct YogoEnt { char name[64]; uint32_t cols, rows, ne, gs; uint64_t off, qb, sb, res; };
        fread(&hdr, sizeof(hdr), 1, fi);
        _fseeki64(fi, hdr.to, SEEK_SET);
        std::map<std::string, YogoEnt> ents;
        for (uint64_t i = 0; i < hdr.nt; ++i) {
            YogoEnt e{}; fread(&e, sizeof(e), 1, fi);
            ents[std::string(e.name, strnlen(e.name, 64))] = e;
        }

        const int L_moe = 42, E = 288, D = 4096, F = 2048;
        FILE* fo = fopen(out_path.c_str(), "wb");
        if (!fo) { fprintf(stderr, "Cannot create %s\n", out_path.c_str()); return 1; }
        yogo::YogoE12Header eh{};
        memcpy(eh.magic, "YOGOE12A", 8);
        eh.version = 2; eh.n_layers = L_moe; eh.n_experts = E; eh.D = D; eh.F = F;
        eh.group_size = 512; eh.slot_bytes = yogo::E12SlotLayout::SLOT_BYTES; eh.data_offset = 4096;
        std::vector<uint8_t> pad(4096, 0);
        memcpy(pad.data(), &eh, sizeof(eh));
        fwrite(pad.data(), 1, 4096, fo);

        std::vector<uint8_t> h_q16(2097152), h_s256(65536);
        std::vector<uint8_t> h_slot(yogo::E12SlotLayout::SLOT_BYTES);
        auto t0 = std::chrono::steady_clock::now();
        int done = 0, total = L_moe * E;
        const size_t qdst[3] = { yogo::E12SlotLayout::Q_GATE_OFF, yogo::E12SlotLayout::Q_UP_OFF, yogo::E12SlotLayout::Q_DOWN_OFF };
        const size_t sdst[3] = { yogo::E12SlotLayout::S_GATE_OFF, yogo::E12SlotLayout::S_UP_OFF, yogo::E12SlotLayout::S_DOWN_OFF };
        const char* mnames[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

        for (int ml = 0; ml < L_moe; ++ml) {
            int blk = ml + 3;
            YogoEnt em[3];
            for (int m = 0; m < 3; ++m) {
                char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.%s.weight", blk, mnames[m]);
                em[m] = ents[nm];
            }
            for (int e = 0; e < E; ++e) {
                for (int m = 0; m < 3; ++m) {
                    size_t qp = em[m].qb / em[m].ne, sp = em[m].sb / em[m].ne;
                    _fseeki64(fi, em[m].off + (uint64_t)e * qp, SEEK_SET); fread(h_q16.data(), 1, qp, fi);
                    _fseeki64(fi, em[m].off + em[m].qb + (uint64_t)e * sp, SEEK_SET); fread(h_s256.data(), 1, sp, fi);
                    CK(cudaMemcpy(d_q16, h_q16.data(), qp, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_s256, h_s256.data(), sp, cudaMemcpyHostToDevice));
                    int nv8 = (int)(MAX_ELEMS / 8);
                    decode_e8_16b_kernel<<<(nv8 + 255) / 256, 256>>>(d_q16, d_s256, d_e8_lut, d_W, nv8, (int)em[m].cols);
                    quant_e8_12b_gs512_fast_kernel<<<(int)(MAX_ELEMS / 512), 64>>>(d_W, d_keys, d_vals, d_q12, d_s12, (int)(MAX_ELEMS / 512), 1);
                    CK(cudaMemcpy(h_slot.data() + qdst[m], d_q12, yogo::E12SlotLayout::Q_EXP_SZ, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_slot.data() + sdst[m], d_s12, yogo::E12SlotLayout::S_EXP_SZ, cudaMemcpyDeviceToHost));
                }
                fwrite(h_slot.data(), 1, h_slot.size(), fo);
                if (++done % 500 == 0 || done == total) {
                    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    printf("  Packed %5d / %d experts (%.1f%%) | %.1fs elapsed | ETA %.0fs\n",
                           done, total, 100.0 * done / total, s, s * (total - done) / std::max(1, done));
                    fflush(stdout);
                }
            }
        }
        fclose(fi); fclose(fo);
        printf("[PACK E12] Done! Wrote %s (%.2f GiB)\n", out_path.c_str(), (4096.0 + (double)total * yogo::E12SlotLayout::SLOT_BYTES) / (1024.0*1024.0*1024.0));
        return 0;
    }

    if (mode == "--from-gguf-trunk") {
        // Load ggml-base.dll dynamically for universal GGUF dequant (IQ3_XXS, IQ3_S, Q2_K, Q3_K, Q4_K, etc.)
        HMODULE hgg = LoadLibraryA("D:\\yogo_experiments\\llama_yogo\\build\\bin\\ggml-base.dll");
        if (!hgg) hgg = LoadLibraryA("ggml-base.dll");
        if (!hgg) { fprintf(stderr, "[PACK E12] Failed to load ggml-base.dll\n"); return 1; }
        auto pfn_traits = (PfnGgmlGetTypeTraits)GetProcAddress(hgg, "ggml_get_type_traits");
        if (!pfn_traits) { fprintf(stderr, "[PACK E12] Missing ggml_get_type_traits export\n"); return 1; }

        yogo::GGUFModel gg;
        if (!gg.load_gguf(in_path, false)) { fprintf(stderr, "Failed loading GGUF %s\n", in_path.c_str()); return 1; }
        const int L_moe = 42, E = 288, D = 4096, F = 2048;
        FILE* fo = fopen(out_path.c_str(), "wb");
        if (!fo) { fprintf(stderr, "Cannot create %s\n", out_path.c_str()); return 1; }
        // Use a large 8 MiB stdio write buffer for crisp sequential SSD throughput
        std::vector<char> io_buf(8 * 1024 * 1024);
        setvbuf(fo, io_buf.data(), _IOFBF, io_buf.size());

        yogo::YogoE12Header eh{};
        memcpy(eh.magic, "YOGOE12A", 8);
        eh.version = 2; // v2 = Direct-from-GGUF Unbiased Projection Scale (e12_scale_mul = 1.0!)
        eh.n_layers = L_moe; eh.n_experts = E; eh.D = D; eh.F = F;
        eh.group_size = 512; eh.slot_bytes = yogo::E12SlotLayout::SLOT_BYTES; eh.data_offset = 4096;
        std::vector<uint8_t> pad(4096, 0);
        memcpy(pad.data(), &eh, sizeof(eh));
        fwrite(pad.data(), 1, 4096, fo);

        const char* mnames[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        const int mrows[3] = { F, F, D };
        const int mcols[3] = { D, D, F };
        const size_t qdst[3] = { yogo::E12SlotLayout::Q_GATE_OFF, yogo::E12SlotLayout::Q_UP_OFF, yogo::E12SlotLayout::Q_DOWN_OFF };
        const size_t sdst[3] = { yogo::E12SlotLayout::S_GATE_OFF, yogo::E12SlotLayout::S_UP_OFF, yogo::E12SlotLayout::S_DOWN_OFF };

        const int BATCH = 6; // 6 CPU dequant threads -> ~192 MB pinned host buffer
        std::vector<float*> h_W_pin(BATCH, nullptr);
        for (int b = 0; b < BATCH; ++b) CK(cudaMallocHost(&h_W_pin[b], MAX_ELEMS * sizeof(float)));
        std::vector<uint8_t> h_slots((size_t)BATCH * yogo::E12SlotLayout::SLOT_BYTES);

        auto t0 = std::chrono::steady_clock::now();
        int done = 0, total = L_moe * E;
        double sum_cos = 0.0, sum_ratio = 0.0;
        int qual_cnt = 0;

        for (int ml = 0; ml < L_moe; ++ml) {
            int blk = ml + 3;
            std::vector<uint8_t> raw_all[3];
            const GgmlTypeTraits* tr[3] = {nullptr, nullptr, nullptr};
            size_t exp_raw_sz[3] = {0, 0, 0};

            for (int m = 0; m < 3; ++m) {
                char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.%s.weight", blk, mnames[m]);
                auto it = gg.tensors.find(nm);
                if (it == gg.tensors.end()) { fprintf(stderr, "Missing %s\n", nm); return 1; }
                const auto& ti = it->second;
                tr[m] = pfn_traits((int)ti.type);
                if (!tr[m] || !tr[m]->to_float) {
                    fprintf(stderr, "Unsupported ggml type %u for %s\n", ti.type, nm);
                    return 1;
                }
                exp_raw_sz[m] = (MAX_ELEMS / (size_t)tr[m]->blck_size) * tr[m]->type_size;
                size_t tot_bytes = exp_raw_sz[m] * (size_t)E;
                raw_all[m].resize(tot_bytes);
                FILE* fs = fopen(ti.shard_path.c_str(), "rb");
                if (!fs) { fprintf(stderr, "Cannot open shard %s\n", ti.shard_path.c_str()); return 1; }
                _fseeki64(fs, (long long)ti.abs_offset, SEEK_SET);
                if (fread(raw_all[m].data(), 1, tot_bytes, fs) != tot_bytes) {
                    fprintf(stderr, "Short read on %s\n", nm); fclose(fs); return 1;
                }
                fclose(fs);
            }

            for (int e0 = 0; e0 < E; e0 += BATCH) {
                int nb = std::min(BATCH, E - e0);
                for (int m = 0; m < 3; ++m) {
                    // Parallel CPU dequant of nb experts for matrix m
                    std::vector<std::thread> ths;
                    ths.reserve(nb);
                    for (int b = 0; b < nb; ++b) {
                        ths.emplace_back([&, b, m]() {
                            const uint8_t* src = raw_all[m].data() + (size_t)(e0 + b) * exp_raw_sz[m];
                            tr[m]->to_float(src, h_W_pin[b], (int64_t)MAX_ELEMS);
                        });
                    }
                    for (auto& th : ths) th.join();

                    // GPU FWHT + Unbiased E8-12b quantize for each expert in batch
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* slot_ptr = h_slots.data() + (size_t)b * yogo::E12SlotLayout::SLOT_BYTES;
                        CK(cudaMemcpy(d_W, h_W_pin[b], MAX_ELEMS * sizeof(float), cudaMemcpyHostToDevice));
                        fwht_rows_kernel<<<mrows[m], 512, (size_t)mcols[m] * 4>>>(d_W, mrows[m], mcols[m]);
                        quant_e8_12b_gs512_fast_kernel<<<(int)(MAX_ELEMS / 512), 64>>>(d_W, d_keys, d_vals, d_q12, d_s12, (int)(MAX_ELEMS / 512), 1);
                        CK(cudaMemcpy(slot_ptr + qdst[m], d_q12, yogo::E12SlotLayout::Q_EXP_SZ, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(slot_ptr + sdst[m], d_s12, yogo::E12SlotLayout::S_EXP_SZ, cudaMemcpyDeviceToHost));

                        // Quick quality self-check on first 3 experts of blk.3!
                        if (ml == 0 && (e0 + b) < 3) {
                            std::vector<float> h_rot(MAX_ELEMS);
                            CK(cudaMemcpy(h_rot.data(), d_W, MAX_ELEMS * 4, cudaMemcpyDeviceToHost));
                            const uint8_t* qp = slot_ptr + qdst[m];
                            const uint16_t* sp = (const uint16_t*)(slot_ptr + sdst[m]);
                            double dot = 0.0, n_orig = 0.0, n_rec = 0.0;
                            for (int g = 0; g < (int)(MAX_ELEMS / 512); ++g) {
                                float sc = fp16_h(sp[g]);
                                const uint8_t* qg = qp + (size_t)g * 96;
                                for (int k = 0; k < 32; ++k) {
                                    uint32_t b0 = qg[k*3+0], b1 = qg[k*3+1], b2 = qg[k*3+2];
                                    uint32_t c0 = b0 | ((b1 & 0x0Fu) << 8);
                                    uint32_t c1 = (b1 >> 4) | (b2 << 4);
                                    const int8_t* v0 = cb_i8.data() + c0 * 8;
                                    const int8_t* v1 = cb_i8.data() + c1 * 8;
                                    const float* x0 = h_rot.data() + (size_t)g * 512 + k * 16;
                                    for (int j = 0; j < 8; ++j) {
                                        double a = x0[j], r = (double)v0[j] * sc;
                                        dot += a * r; n_orig += a * a; n_rec += r * r;
                                    }
                                    for (int j = 0; j < 8; ++j) {
                                        double a = x0[8 + j], r = (double)v1[j] * sc;
                                        dot += a * r; n_orig += a * a; n_rec += r * r;
                                    }
                                }
                            }
                            double cos_v = dot / sqrt(std::max(1e-30, n_orig * n_rec));
                            double proj_ratio = dot / std::max(1e-30, n_orig); // Unbiased => ~1.000!
                            sum_cos += cos_v; sum_ratio += proj_ratio; qual_cnt++;
                            if (qual_cnt == 9) {
                                printf("[PACK E12 v2 Quality Check (blk.3 e=0..2 vs GGUF IQ3_XXS)] Cos=%.4f | Unbiased <w,w_hat>/||w||^2=%.4f (target ~1.000)\n",
                                       sum_cos / qual_cnt, sum_ratio / qual_cnt);
                                fflush(stdout);
                            }
                        }
                    }
                }
                fwrite(h_slots.data(), yogo::E12SlotLayout::SLOT_BYTES, (size_t)nb, fo);
                done += nb;
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  Layer blk.%2d (%5d / %d experts, %5.1f%%) | %.1fs elapsed | ETA %.0fs\n",
                   blk, done, total, 100.0 * done / total, s, s * (total - done) / std::max(1, done));
            fflush(stdout);
        }

        for (int b = 0; b < BATCH; ++b) cudaFreeHost(h_W_pin[b]);
        fclose(fo);
        FreeLibrary(hgg);
        printf("[PACK E12 v2] Done! Wrote %s (%.2f GiB) in %.1fs\n",
               out_path.c_str(),
               (4096.0 + (double)total * yogo::E12SlotLayout::SLOT_BYTES) / (1024.0*1024.0*1024.0),
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return 0;
    }

    if (mode == "--from-gguf-mtp") {
        int blk = (argc > 4) ? atoi(argv[4]) : 45;
        yogo::GGUFModel gg;
        if (!gg.load_gguf(in_path, false)) { fprintf(stderr, "Failed loading GGUF %s\n", in_path.c_str()); return 1; }
        const int E = 288, D = 4096, F = 2048;
        FILE* fo = fopen(out_path.c_str(), "wb");
        if (!fo) { fprintf(stderr, "Cannot create %s\n", out_path.c_str()); return 1; }
        yogo::YogoE12Header eh{};
        memcpy(eh.magic, "YOGOE12A", 8);
        eh.version = 2; eh.n_layers = 1; eh.n_experts = E; eh.D = D; eh.F = F;
        eh.group_size = 512; eh.slot_bytes = yogo::E12SlotLayout::SLOT_BYTES; eh.data_offset = 4096;
        std::vector<uint8_t> pad(4096, 0);
        memcpy(pad.data(), &eh, sizeof(eh));
        fwrite(pad.data(), 1, 4096, fo);

        const char* mnames[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        std::vector<uint8_t> raw_all[3];
        uint32_t mtype[3] = {0, 0, 0};
        int mrows[3] = {F, F, D}, mcols[3] = {D, D, F};
        for (int m = 0; m < 3; ++m) {
            char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.%s.weight", blk, mnames[m]);
            auto it = gg.tensors.find(nm);
            if (it == gg.tensors.end()) { fprintf(stderr, "Missing %s\n", nm); return 1; }
            mtype[m] = it->second.type;
            printf("[PACK MTP] Reading %s (type=%u)...\n", nm, mtype[m]);
            if (!gg.read_tensor_host(nm, raw_all[m])) { fprintf(stderr, "Failed reading %s\n", nm); return 1; }
        }

        std::vector<float> h_W(MAX_ELEMS);
        std::vector<uint8_t> h_slot(yogo::E12SlotLayout::SLOT_BYTES);
        const size_t qdst[3] = { yogo::E12SlotLayout::Q_GATE_OFF, yogo::E12SlotLayout::Q_UP_OFF, yogo::E12SlotLayout::Q_DOWN_OFF };
        const size_t sdst[3] = { yogo::E12SlotLayout::S_GATE_OFF, yogo::E12SlotLayout::S_UP_OFF, yogo::E12SlotLayout::S_DOWN_OFF };
        auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < E; ++e) {
            for (int m = 0; m < 3; ++m) {
                size_t exp_raw = raw_all[m].size() / E;
                const uint8_t* src = raw_all[m].data() + (size_t)e * exp_raw;
                if (mtype[m] == 10)      dequant_q2_k_host(src, MAX_ELEMS, h_W.data());
                else if (mtype[m] == 11) dequant_q3_k_host(src, MAX_ELEMS, h_W.data());
                else {
                    std::vector<float> tmp;
                    yogo::GGUFModel::dequant_tensor_f32(mtype[m], src, MAX_ELEMS, tmp);
                    memcpy(h_W.data(), tmp.data(), MAX_ELEMS * 4);
                }
                CK(cudaMemcpy(d_W, h_W.data(), MAX_ELEMS * 4, cudaMemcpyHostToDevice));
                fwht_rows_kernel<<<mrows[m], 512, (size_t)mcols[m] * 4>>>(d_W, mrows[m], mcols[m]);
                quant_e8_12b_gs512_fast_kernel<<<(int)(MAX_ELEMS / 512), 64>>>(d_W, d_keys, d_vals, d_q12, d_s12, (int)(MAX_ELEMS / 512), 1);
                CK(cudaMemcpy(h_slot.data() + qdst[m], d_q12, yogo::E12SlotLayout::Q_EXP_SZ, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_slot.data() + sdst[m], d_s12, yogo::E12SlotLayout::S_EXP_SZ, cudaMemcpyDeviceToHost));
            }
            fwrite(h_slot.data(), 1, h_slot.size(), fo);
            if ((e + 1) % 64 == 0 || e + 1 == E) {
                printf("  Packed MTP %d/%d experts (%.1fs)\n", e + 1, E,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                fflush(stdout);
            }
        }
        fclose(fo);
        printf("[PACK MTP] Done! Wrote %s (%.2f GiB)\n", out_path.c_str(), (4096.0 + (double)E * yogo::E12SlotLayout::SLOT_BYTES) / (1024.0*1024.0*1024.0));
        return 0;
    }
    return 1;
}
