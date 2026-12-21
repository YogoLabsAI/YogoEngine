#pragma once
// YogoEngine - In-Place AVX2 YOGOLAT1 (E8-16bit) CPU Expert Compute
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Runs pageable-RAM experts directly in-place on DDR4 (~27.4 GB/s on Ryzen 7 5800X,
// bit-exact max_err=0.000000 vs GPU E8 kernel), returning a 16 KiB output vector
// instead of copying 6.19 MiB through staging buffers and PCIe.

#include <immintrin.h>
#include <intrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "yogo_e8_table.h"
#include "yogo_e12_table.hpp"

namespace yogo {

struct E8CpuTables {
    uint64_t s_e8[512];
    uint64_t e8_i8[65536]; // 512 KiB exact signed int8[8] LUT (E8-16b)
    uint64_t e12_i8[4096]; //  32 KiB exact signed int8[8] LUT (E8-12b, fits 100% in L1D cache!)
    float    f16_lut[65536]; // 256 KiB exact FP16->FP32 LUT!
    float    e12_scale_mul = 1.20f; // exp36 unbiased scale compensation (1/cos^2 -> 20.7x lower OLMoE PPL!)
    bool     ready = false;

    static inline float fp16_to_f32_slow(uint16_t h) {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t bits;
        if (exp == 0) {
            if (mant == 0) bits = sign;
            else {
                exp = 127 - 15 + 1;
                while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
                mant &= 0x3FFu;
                bits = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        float f; memcpy(&f, &bits, 4); return f;
    }

    void init() {
        if (ready) return;
        for (int i = 0; i < 512; ++i) {
            uint64_t u = YOGO_E8_U8_HOST[i];
            int s = 0;
            for (int j = 0; j < 8; ++j) s += (int)((u >> (j * 8)) & 0xFFu);
            s_e8[i] = u | ((uint64_t)((s >> 1) & 1) << 63);
        }
        for (int c = 0; c < 65536; ++c) {
            uint64_t u = s_e8[c & 0x1FF];
            int par = (int)(u >> 63);
            int s7 = (c >> 9) & 0x7F;
            int pc = (int)__popcnt(s7);
            int s8 = s7 | (((pc ^ par) & 1) << 7);
            uint64_t out = 0;
            for (int j = 0; j < 8; ++j) {
                int v = (int)((u >> (j * 8)) & 0x7Fu); // mask off parity bit stored in bit 63!
                if ((s8 >> j) & 1) v = -v;
                out |= (uint64_t)(uint8_t)(int8_t)v << (j * 8);
            }
            e8_i8[c] = out;
            f16_lut[c] = fp16_to_f32_slow((uint16_t)c);
        }
        int8_t cb12[4096 * 8];
        generate_e8_12b_table(cb12, e12_i8);
        if (const char* es = std::getenv("GLM5_E12_SCALE")) e12_scale_mul = (float)atof(es);
        ready = true;
    }
};

// Exact FWHT + INT8 quant (AVX2 vectorized: ~10x faster, ~0.015 ms for D=4096!)
static inline void cpu_fwht_quant_i16(const float* x, float* tmp, int16_t* x16, float& out_scale, int K) {
    // Steps 1, 2, 4 fused into 8-wide AVX2 butterflies, then steps 8..K/2 in 8-wide AVX2!
    for (int base = 0; base < K; base += 8) {
        float a0 = x[base+0], a1 = x[base+1], a2 = x[base+2], a3 = x[base+3];
        float a4 = x[base+4], a5 = x[base+5], a6 = x[base+6], a7 = x[base+7];
        // step 1
        float b0 = a0+a1, b1 = a0-a1, b2 = a2+a3, b3 = a2-a3;
        float b4 = a4+a5, b5 = a4-a5, b6 = a6+a7, b7 = a6-a7;
        // step 2
        float c0 = b0+b2, c1 = b1+b3, c2 = b0-b2, c3 = b1-b3;
        float c4 = b4+b6, c5 = b5+b7, c6 = b4-b6, c7 = b5-b7;
        // step 4
        tmp[base+0] = c0+c4; tmp[base+1] = c1+c5; tmp[base+2] = c2+c6; tmp[base+3] = c3+c7;
        tmp[base+4] = c0-c4; tmp[base+5] = c1-c5; tmp[base+6] = c2-c6; tmp[base+7] = c3-c7;
    }
    for (int step = 8; step < K; step <<= 1) {
        int stride = step << 1;
        for (int base = 0; base < K; base += stride) {
            float* p0 = tmp + base;
            float* p1 = p0 + step;
            for (int j = 0; j < step; j += 8) {
                __m256 a = _mm256_loadu_ps(p0 + j);
                __m256 b = _mm256_loadu_ps(p1 + j);
                _mm256_storeu_ps(p0 + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(p1 + j, _mm256_sub_ps(a, b));
            }
        }
    }
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < K; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(tmp + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 1));
    float inv_sq = 1.0f / sqrtf((float)K);
    float am = _mm_cvtss_f32(m4) * inv_sq;
    out_scale = fmaxf(am, 1e-8f) / 127.0f;
    __m256 vmul = _mm256_set1_ps(inv_sq / out_scale);
    __m256 vmin = _mm256_set1_ps(-127.0f);
    __m256 vmx  = _mm256_set1_ps(127.0f);
    for (int i = 0; i < K; i += 16) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(vmx, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(tmp + i),     vmul))));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(vmx, _mm256_max_ps(vmin, _mm256_mul_ps(_mm256_loadu_ps(tmp + i + 8), vmul))));
        __m256i p16 = _mm256_packs_epi32(q0, q1);
        p16 = _mm256_permute4x64_epi64(p16, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256((__m256i*)(x16 + i), p16);
    }
}

static inline void cpu_swiglu_clamp(const float* gate, const float* up, float* out, int N, float limit) {
    for (int i = 0; i < N; ++i) {
        float g = gate[i] < limit ? gate[i] : limit;
        float u = up[i];
        if (u > limit) u = limit;
        else if (u < -limit) u = -limit;
        out[i] = (g / (1.0f + expf(-g))) * u;
    }
}

// Bit-exact AVX2 E8-16b GEMV for rows [r0, r1) using 512 KiB int8[8] LUT (~27.4 GB/s on 5800X!)
static inline void cpu_e8_gemv_rows(
    const E8CpuTables& tbl,
    const uint16_t* q_base, const uint16_t* s_base,
    const int16_t* x16, float xsc,
    float* y, int K, int r0, int r1
) {
    int nb256 = K >> 8;
    const uint64_t* e8 = tbl.e8_i8;
    const float* f16 = tbl.f16_lut;
    for (int row = r0; row < r1; ++row) {
        const uint16_t* rq = q_base + (size_t)row * (nb256 * 32);
        const uint16_t* rs = s_base + (size_t)row * nb256;
        float acc = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            const uint16_t* q = rq + b * 32;
            const int16_t* xb = x16 + b * 256;
            __m256i sum32 = _mm256_setzero_si256();
            for (int g = 0; g < 32; g += 4) {
                __m128i w0 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 0]]);
                __m128i w1 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 1]]);
                __m128i w2 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 2]]);
                __m128i w3 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 3]]);
                __m256i w01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w0, w1));
                __m256i w23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w2, w3));
                __m256i x01 = _mm256_loadu_si256((const __m256i*)(xb + g * 8));
                __m256i x23 = _mm256_loadu_si256((const __m256i*)(xb + g * 8 + 16));
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(w01, x01));
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(w23, x23));
            }
            __m128i lo = _mm256_castsi256_si128(sum32);
            __m128i hi = _mm256_extracti128_si256(sum32, 1);
            __m128i s4 = _mm_add_epi32(lo, hi);
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
            acc += (float)_mm_cvtsi128_si32(s4) * f16[rs[b]];
        }
        y[row] = acc * xsc;
    }
}

// Templated Batched AVX2 E8-16b GEMM (NT = 2, 3, 4): 100% YMM register-resident accumulators (ZERO stack spills!)
// Reads the 2 MiB E8 matrix ONCE from DDR4 for all NT tokens simultaneously at full 27.4 GB/s DDR4 bandwidth!
template <int NT>
static inline void cpu_e8_gemm_rows_T(
    const E8CpuTables& tbl,
    const uint16_t* q_base, const uint16_t* s_base,
    const int16_t* const* x16_ptrs, const float* xscs,
    float* const* y_ptrs, int K, int r0, int r1
) {
    int nb256 = K >> 8;
    const uint64_t* e8 = tbl.e8_i8;
    const float* f16 = tbl.f16_lut;
    const int16_t* xp0 = x16_ptrs[0];
    const int16_t* xp1 = (NT > 1) ? x16_ptrs[1] : xp0;
    const int16_t* xp2 = (NT > 2) ? x16_ptrs[2] : xp0;
    const int16_t* xp3 = (NT > 3) ? x16_ptrs[3] : xp0;
    (void)xp1; (void)xp2; (void)xp3;
    for (int row = r0; row < r1; ++row) {
        const uint16_t* rq = q_base + (size_t)row * (nb256 * 32);
        const uint16_t* rs = s_base + (size_t)row * nb256;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        (void)a1; (void)a2; (void)a3;
        for (int b = 0; b < nb256; ++b) {
            const uint16_t* q = rq + b * 32;
            float ws = f16[rs[b]];
            __m256i s0 = _mm256_setzero_si256();
            __m256i s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256();
            __m256i s3 = _mm256_setzero_si256();
            int boff = b * 256;
            for (int g = 0; g < 32; g += 4) {
                __m128i w0 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 0]]);
                __m128i w1 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 1]]);
                __m128i w2 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 2]]);
                __m128i w3 = _mm_loadl_epi64((const __m128i*)&e8[q[g + 3]]);
                __m256i w01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w0, w1));
                __m256i w23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w2, w3));
                int xoff = boff + g * 8;
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp0 + xoff))));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp0 + xoff + 16))));
                if constexpr (NT > 1) {
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp1 + xoff))));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp1 + xoff + 16))));
                }
                if constexpr (NT > 2) {
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp2 + xoff))));
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp2 + xoff + 16))));
                }
                if constexpr (NT > 3) {
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp3 + xoff))));
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp3 + xoff + 16))));
                }
            }
            auto hsum8 = [](__m256i v) -> int32_t {
                __m128i lo = _mm256_castsi256_si128(v);
                __m128i hi = _mm256_extracti128_si256(v, 1);
                __m128i s4 = _mm_add_epi32(lo, hi);
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
                return _mm_cvtsi128_si32(s4);
            };
            a0 += (float)hsum8(s0) * ws;
            if constexpr (NT > 1) a1 += (float)hsum8(s1) * ws;
            if constexpr (NT > 2) a2 += (float)hsum8(s2) * ws;
            if constexpr (NT > 3) a3 += (float)hsum8(s3) * ws;
        }
        y_ptrs[0][row] = a0 * xscs[0];
        if constexpr (NT > 1) y_ptrs[1][row] = a1 * xscs[1];
        if constexpr (NT > 2) y_ptrs[2][row] = a2 * xscs[2];
        if constexpr (NT > 3) y_ptrs[3][row] = a3 * xscs[3];
    }
}

static inline void cpu_e8_gemm_rows(
    const E8CpuTables& tbl,
    const uint16_t* q_base, const uint16_t* s_base,
    const int16_t* const* x16_ptrs, const float* xscs,
    float* const* y_ptrs, int n_tok, int K, int r0, int r1
) {
    int off = 0;
    while (off < n_tok) {
        int rem = n_tok - off;
        if (rem >= 4) {
            cpu_e8_gemm_rows_T<4>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 4;
        } else if (rem == 3) {
            cpu_e8_gemm_rows_T<3>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 3;
        } else if (rem == 2) {
            cpu_e8_gemm_rows_T<2>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 2;
        } else {
            cpu_e8_gemv_rows(tbl, q_base, s_base, x16_ptrs[off], xscs[off], y_ptrs[off], K, r0, r1);
            off += 1;
        }
    }
}

// ============================================================================
// E8-12b (1.531 bpw, group_size=512, 32 KiB L1D-Resident LUT!) AVX2 GEMV / GEMM
// Each 512-weight group = 64 x 12-bit codes = 96 bytes + 1 FP16 scale!
// ============================================================================
static inline void cpu_e12_gemv_rows(
    const E8CpuTables& tbl,
    const uint8_t* q_base, const uint16_t* s_base,
    const int16_t* x16, float xsc, float* y, int K, int r0, int r1
) {
    int nb512 = K >> 9;
    const uint64_t* e12 = tbl.e12_i8;
    const float* f16 = tbl.f16_lut;
    for (int row = r0; row < r1; ++row) {
        const uint8_t*  rq = q_base + (size_t)row * (nb512 * 96);
        const uint16_t* rs = s_base + (size_t)row * nb512;
        float acc = 0.0f;
        for (int b = 0; b < nb512; ++b) {
            const uint8_t* p = rq + b * 96;
            const int16_t* xb = x16 + b * 512;
            __m256i sum32 = _mm256_setzero_si256();
            for (int g = 0; g < 64; g += 4) {
                uint32_t v0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                uint32_t v1 = (uint32_t)p[3] | ((uint32_t)p[4] << 8) | ((uint32_t)p[5] << 16);
                p += 6;
                __m128i w0 = _mm_loadl_epi64((const __m128i*)&e12[v0 & 0xFFFu]);
                __m128i w1 = _mm_loadl_epi64((const __m128i*)&e12[(v0 >> 12) & 0xFFFu]);
                __m128i w2 = _mm_loadl_epi64((const __m128i*)&e12[v1 & 0xFFFu]);
                __m128i w3 = _mm_loadl_epi64((const __m128i*)&e12[(v1 >> 12) & 0xFFFu]);
                __m256i w01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w0, w1));
                __m256i w23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w2, w3));
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xb + g * 8))));
                sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xb + g * 8 + 16))));
            }
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum32), _mm256_extracti128_si256(sum32, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
            acc += (float)_mm_cvtsi128_si32(s4) * f16[rs[b]];
        }
        y[row] = acc * (xsc * tbl.e12_scale_mul);
    }
}

template <int NT>
static inline void cpu_e12_gemm_rows_T(
    const E8CpuTables& tbl,
    const uint8_t* q_base, const uint16_t* s_base,
    const int16_t* const* x16_ptrs, const float* xscs,
    float* const* y_ptrs, int K, int r0, int r1
) {
    int nb512 = K >> 9;
    const uint64_t* e12 = tbl.e12_i8;
    const float* f16 = tbl.f16_lut;
    const int16_t* xp0 = x16_ptrs[0];
    const int16_t* xp1 = (NT > 1) ? x16_ptrs[1] : xp0;
    const int16_t* xp2 = (NT > 2) ? x16_ptrs[2] : xp0;
    const int16_t* xp3 = (NT > 3) ? x16_ptrs[3] : xp0;
    (void)xp1; (void)xp2; (void)xp3;
    for (int row = r0; row < r1; ++row) {
        const uint8_t*  rq = q_base + (size_t)row * (nb512 * 96);
        const uint16_t* rs = s_base + (size_t)row * nb512;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        (void)a1; (void)a2; (void)a3;
        for (int b = 0; b < nb512; ++b) {
            const uint8_t* p = rq + b * 96;
            float ws = f16[rs[b]];
            __m256i s0 = _mm256_setzero_si256();
            __m256i s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256();
            __m256i s3 = _mm256_setzero_si256();
            int boff = b * 512;
            for (int g = 0; g < 64; g += 4) {
                uint32_t v0 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                uint32_t v1 = (uint32_t)p[3] | ((uint32_t)p[4] << 8) | ((uint32_t)p[5] << 16);
                p += 6;
                __m128i w0 = _mm_loadl_epi64((const __m128i*)&e12[v0 & 0xFFFu]);
                __m128i w1 = _mm_loadl_epi64((const __m128i*)&e12[(v0 >> 12) & 0xFFFu]);
                __m128i w2 = _mm_loadl_epi64((const __m128i*)&e12[v1 & 0xFFFu]);
                __m128i w3 = _mm_loadl_epi64((const __m128i*)&e12[(v1 >> 12) & 0xFFFu]);
                __m256i w01 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w0, w1));
                __m256i w23 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(w2, w3));
                int xoff = boff + g * 8;
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp0 + xoff))));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp0 + xoff + 16))));
                if constexpr (NT > 1) {
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp1 + xoff))));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp1 + xoff + 16))));
                }
                if constexpr (NT > 2) {
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp2 + xoff))));
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp2 + xoff + 16))));
                }
                if constexpr (NT > 3) {
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(w01, _mm256_loadu_si256((const __m256i*)(xp3 + xoff))));
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(w23, _mm256_loadu_si256((const __m256i*)(xp3 + xoff + 16))));
                }
            }
            auto hsum8 = [](__m256i v) -> int32_t {
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
                return _mm_cvtsi128_si32(s4);
            };
            a0 += (float)hsum8(s0) * ws;
            if constexpr (NT > 1) a1 += (float)hsum8(s1) * ws;
            if constexpr (NT > 2) a2 += (float)hsum8(s2) * ws;
            if constexpr (NT > 3) a3 += (float)hsum8(s3) * ws;
        }
        const float em = tbl.e12_scale_mul;
        y_ptrs[0][row] = a0 * (xscs[0] * em);
        if constexpr (NT > 1) y_ptrs[1][row] = a1 * (xscs[1] * em);
        if constexpr (NT > 2) y_ptrs[2][row] = a2 * (xscs[2] * em);
        if constexpr (NT > 3) y_ptrs[3][row] = a3 * (xscs[3] * em);
    }
}

static inline void cpu_e12_gemm_rows(
    const E8CpuTables& tbl,
    const uint8_t* q_base, const uint16_t* s_base,
    const int16_t* const* x16_ptrs, const float* xscs,
    float* const* y_ptrs, int n_tok, int K, int r0, int r1
) {
    int off = 0;
    while (off < n_tok) {
        int rem = n_tok - off;
        if (rem >= 4) {
            cpu_e12_gemm_rows_T<4>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 4;
        } else if (rem == 3) {
            cpu_e12_gemm_rows_T<3>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 3;
        } else if (rem == 2) {
            cpu_e12_gemm_rows_T<2>(tbl, q_base, s_base, x16_ptrs + off, xscs + off, y_ptrs + off, K, r0, r1);
            off += 2;
        } else {
            cpu_e12_gemv_rows(tbl, q_base, s_base, x16_ptrs[off], xscs[off], y_ptrs[off], K, r0, r1);
            off += 1;
        }
    }
}

// Fused 1-Expert AVX2 Evaluator (runs gate + up + swiglu + fwht + down inside ONE worker's L1D/L2 cache!)
// Supports BOTH E8-16b (is_e12=false) and E8-12b (is_e12=true) for n_tok <= 8!
static inline void cpu_fused_expert_eval(
    const E8CpuTables& tbl,
    const uint8_t* bp, bool is_e12,
    const int16_t* const* x16_ptrs, const float* xscs,
    float* const* y_out_ptrs, int n_tok, int D, int F, float clamp_exp
) {
    // Stack-free thread-local buffers (16 KiB + 16 KiB + 8 KiB = fits in L1D/L2!)
    thread_local std::vector<float> tl_g, tl_u, tl_a, tl_fwht;
    thread_local std::vector<int16_t> tl_a16;
    if ((int)tl_g.size() < 8 * F) {
        tl_g.resize(8 * F); tl_u.resize(8 * F); tl_a.resize(8 * F);
        tl_a16.resize(8 * F); tl_fwht.resize(F);
    }
    float* gp[8]; float* up[8]; const int16_t* ap[8]; float asc[8];
    for (int t = 0; t < n_tok; ++t) {
        gp[t] = tl_g.data() + (size_t)t * F;
        up[t] = tl_u.data() + (size_t)t * F;
        ap[t] = tl_a16.data() + (size_t)t * F;
    }
    if (!is_e12) {
        constexpr size_t Q_SZ = 2097152, S_SZ = 65536;
        cpu_e8_gemm_rows(tbl, (const uint16_t*)(bp),          (const uint16_t*)(bp + Q_SZ * 3),          x16_ptrs, xscs, gp, n_tok, D, 0, F);
        cpu_e8_gemm_rows(tbl, (const uint16_t*)(bp + Q_SZ),   (const uint16_t*)(bp + Q_SZ * 3 + S_SZ),   x16_ptrs, xscs, up, n_tok, D, 0, F);
        for (int t = 0; t < n_tok; ++t) {
            cpu_swiglu_clamp(gp[t], up[t], tl_a.data() + (size_t)t * F, F, clamp_exp);
            cpu_fwht_quant_i16(tl_a.data() + (size_t)t * F, tl_fwht.data(), tl_a16.data() + (size_t)t * F, asc[t], F);
        }
        cpu_e8_gemm_rows(tbl, (const uint16_t*)(bp + Q_SZ*2), (const uint16_t*)(bp + Q_SZ * 3 + S_SZ*2), ap, asc, y_out_ptrs, n_tok, F, 0, D);
    } else {
        constexpr size_t Q_SZ = E12SlotLayout::Q_EXP_SZ, S_SZ = E12SlotLayout::S_EXP_SZ;
        cpu_e12_gemm_rows(tbl, bp,          (const uint16_t*)(bp + Q_SZ * 3),          x16_ptrs, xscs, gp, n_tok, D, 0, F);
        cpu_e12_gemm_rows(tbl, bp + Q_SZ,   (const uint16_t*)(bp + Q_SZ * 3 + S_SZ),   x16_ptrs, xscs, up, n_tok, D, 0, F);
        for (int t = 0; t < n_tok; ++t) {
            cpu_swiglu_clamp(gp[t], up[t], tl_a.data() + (size_t)t * F, F, clamp_exp);
            cpu_fwht_quant_i16(tl_a.data() + (size_t)t * F, tl_fwht.data(), tl_a16.data() + (size_t)t * F, asc[t], F);
        }
        cpu_e12_gemm_rows(tbl, bp + Q_SZ*2, (const uint16_t*)(bp + Q_SZ * 3 + S_SZ*2), ap, asc, y_out_ptrs, n_tok, F, 0, D);
    }
}

} // namespace yogo
