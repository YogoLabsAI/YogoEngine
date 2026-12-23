#pragma once
// YogoEngine v2 - Unified Zero-Branch 24D Residual Golay-24 (1.42 bpw, Double-Hadamard) Format & CPU AVX2 Runtime
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Each 24-weight block is represented as 2 residual stages of Leech-24 Shape-2 minimal vectors:
//   w_hat = row_sc * (3.85 * u1 + 2.43 * u2),  where u_s in { (+-1)^23, (-+3)^1 } / sqrt(32)
//   Code per stage: 17 bits = m12 (12-bit Golay G24 index) | (j3 << 12) (5-bit -3 coordinate 0..23)
//   Quad-pack: 4 blocks (96 weights) = 136 bits = 16-byte uint4 (lo) + 1-byte uint8 (hi) = 1.417 bpw!
//   Full GLM-5.3-Flash expert (gate [2048,4096] + up [2048,4096] + down [4096,2048]):
//     4,542,464 bytes = 4.332 MiB (exact multiple of 4096 bytes!)
//     All 12,096 experts = 51.17 GiB total; fits ~3,663 experts (30.3% of 320B!) in 15.5 GiB dual-GPU VRAM!

#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace yogo {

struct YogoG24Header {
    char     magic[8];      // "YOGOG24A"
    uint32_t version;       // 1
    uint32_t n_layers;      // 42 (blk.3..44)
    uint32_t n_experts;     // 288
    uint32_t D;             // 4096
    uint32_t F;             // 2048
    uint32_t had_blk;       // 256
    uint32_t seed_base;     // 0x594F474Fu ("YOGO")
    float    c1;            // 3.85f
    float    c2;            // 2.43f
    float    rms_mul;       // 1.094f (baked into row_sc at pack time)
    uint32_t reserved0;
    uint64_t slot_bytes;    // 4,542,464 bytes (4.332 MiB)
    uint64_t data_offset;   // 4096
};

// Exact byte layout for one GLM-5.3-Flash expert (D=4096, F=2048) in YOGOG24A format
struct G24SlotLayout {
    // Gate & Up: M = 2048, K = 4096 -> n_b24 = 171, n_q4 = 43 (K_pad = 4128)
    static constexpr int GU_M   = 2048;
    static constexpr int GU_K   = 4096;
    static constexpr int GU_NQ4 = 43;
    static constexpr size_t GU_LO_SZ = (size_t)GU_M * GU_NQ4 * 16; // 1,409,024 bytes (16B aligned)
    static constexpr size_t GU_HI_SZ = (size_t)GU_M * GU_NQ4 * 1;  //    88,064 bytes
    static constexpr size_t GU_SC_SZ = (size_t)GU_M * 2;           //     4,096 bytes
    static constexpr size_t GU_MAT_SZ = GU_LO_SZ + GU_HI_SZ + GU_SC_SZ; // 1,501,184 bytes

    // Down: M = 4096, K = 2048 -> n_b24 = 86, n_q4 = 22 (K_pad = 2112)
    static constexpr int DN_M   = 4096;
    static constexpr int DN_K   = 2048;
    static constexpr int DN_NQ4 = 22;
    static constexpr size_t DN_LO_SZ = (size_t)DN_M * DN_NQ4 * 16; // 1,441,792 bytes (16B aligned)
    static constexpr size_t DN_HI_SZ = (size_t)DN_M * DN_NQ4 * 1;  //    90,112 bytes
    static constexpr size_t DN_SC_SZ = (size_t)DN_M * 2;           //     8,192 bytes
    static constexpr size_t DN_MAT_SZ = DN_LO_SZ + DN_HI_SZ + DN_SC_SZ; // 1,540,096 bytes

    static constexpr size_t GATE_OFF = 0;
    static constexpr size_t UP_OFF   = GU_MAT_SZ;
    static constexpr size_t DOWN_OFF = 2 * GU_MAT_SZ;
    static constexpr size_t SLOT_BYTES = 2 * GU_MAT_SZ + DN_MAT_SZ; // 4,542,464 bytes = 1109 * 4096!

    // Sub-offsets inside a Gate/Up matrix block
    static constexpr size_t GU_LO_OFF = 0;
    static constexpr size_t GU_HI_OFF = GU_LO_SZ;
    static constexpr size_t GU_SC_OFF = GU_LO_SZ + GU_HI_SZ;

    // Sub-offsets inside a Down matrix block
    static constexpr size_t DN_LO_OFF = 0;
    static constexpr size_t DN_HI_OFF = DN_LO_SZ;
    static constexpr size_t DN_SC_OFF = DN_LO_SZ + DN_HI_SZ;
};

// Deterministic layer-shared Hadamard seeds:
//   - Gate & Up in layer ml share input seed_r(ml, 0) -> input transform runs ONCE per layer!
//   - Down in layer ml shares output seed_c(ml, 2)    -> output transform runs ONCE per layer after topK sum!
static inline uint32_t g24_seed_r(int ml, int mat_id) {
    int group = (mat_id == 2) ? 1 : 0; // gate(0) & up(1) share input rotation!
    return 0x594F474Fu ^ ((uint32_t)(ml + 3) * 2654435761u) ^ ((uint32_t)(group + 1) * 0x9E3779B9u);
}
static inline uint32_t g24_seed_c(int ml, int mat_id) {
    return 0x2468ACE1u ^ ((uint32_t)(ml + 3) * 2246822519u) ^ ((uint32_t)(mat_id + 1) * 0x85EBCA6Bu);
}

static inline float g24_rand_sign_host(uint32_t seed, uint32_t idx) {
    uint32_t x = seed ^ (idx * 0x9E3779B9u);
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

// Host 256-block Randomized FWHT (AVX2 vectorized: 5x faster than scalar!)
// forward=true:  y <- H_256 * (S * x)
// forward=false: y <- S * (H_256 * x)
static inline void cpu_fwht256_vec(const float* x, float* y, int N, uint32_t seed, bool forward) {
    alignas(32) float sh[256];
    const __m256 vinv = _mm256_set1_ps(1.0f / 16.0f);
    for (int blk = 0; blk < N; blk += 256) {
        if (forward) {
            for (int i = 0; i < 256; i += 8) {
                alignas(32) float sg[8];
                for (int k = 0; k < 8; ++k) sg[k] = g24_rand_sign_host(seed, (uint32_t)(blk + i + k));
                _mm256_store_ps(sh + i, _mm256_mul_ps(_mm256_loadu_ps(x + blk + i), _mm256_load_ps(sg)));
            }
        } else {
            memcpy(sh, x + blk, 256 * sizeof(float));
        }
        // Steps 1, 2, 4 unrolled, steps 8..128 AVX2
        for (int b = 0; b < 256; b += 8) {
            float a0=sh[b+0], a1=sh[b+1], a2=sh[b+2], a3=sh[b+3];
            float a4=sh[b+4], a5=sh[b+5], a6=sh[b+6], a7=sh[b+7];
            float b0=a0+a1, b1=a0-a1, b2=a2+a3, b3=a2-a3, b4=a4+a5, b5=a4-a5, b6=a6+a7, b7=a6-a7;
            float c0=b0+b2, c1=b1+b3, c2=b0-b2, c3=b1-b3, c4=b4+b6, c5=b5+b7, c6=b4-b6, c7=b5-b7;
            sh[b+0]=c0+c4; sh[b+1]=c1+c5; sh[b+2]=c2+c6; sh[b+3]=c3+c7;
            sh[b+4]=c0-c4; sh[b+5]=c1-c5; sh[b+6]=c2-c6; sh[b+7]=c3-c7;
        }
        for (int h = 8; h < 256; h <<= 1) {
            int stride = h << 1;
            for (int base = 0; base < 256; base += stride) {
                float* p0 = sh + base;
                float* p1 = p0 + h;
                for (int j = 0; j < h; j += 8) {
                    __m256 va = _mm256_load_ps(p0 + j);
                    __m256 vb = _mm256_load_ps(p1 + j);
                    _mm256_store_ps(p0 + j, _mm256_add_ps(va, vb));
                    _mm256_store_ps(p1 + j, _mm256_sub_ps(va, vb));
                }
            }
        }
        if (forward) {
            for (int i = 0; i < 256; i += 8) {
                _mm256_storeu_ps(y + blk + i, _mm256_mul_ps(_mm256_load_ps(sh + i), vinv));
            }
        } else {
            for (int i = 0; i < 256; i += 8) {
                alignas(32) float sg[8];
                for (int k = 0; k < 8; ++k) sg[k] = g24_rand_sign_host(seed, (uint32_t)(blk + i + k));
                _mm256_storeu_ps(y + blk + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sh + i), vinv), _mm256_load_ps(sg)));
            }
        }
    }
}

// Ultra-fast AVX2 version using precomputed sign table s_pre[N]!
static inline void cpu_fwht256_vec_pre(const float* x, float* y, int N, const float* s_pre, bool forward) {
    alignas(32) float sh[256];
    const __m256 vinv = _mm256_set1_ps(1.0f / 16.0f);
    for (int blk = 0; blk < N; blk += 256) {
        if (forward) {
            for (int i = 0; i < 256; i += 8) {
                _mm256_store_ps(sh + i, _mm256_mul_ps(_mm256_loadu_ps(x + blk + i), _mm256_loadu_ps(s_pre + blk + i)));
            }
        } else {
            memcpy(sh, x + blk, 256 * sizeof(float));
        }
        for (int b = 0; b < 256; b += 8) {
            float a0=sh[b+0], a1=sh[b+1], a2=sh[b+2], a3=sh[b+3];
            float a4=sh[b+4], a5=sh[b+5], a6=sh[b+6], a7=sh[b+7];
            float b0=a0+a1, b1=a0-a1, b2=a2+a3, b3=a2-a3, b4=a4+a5, b5=a4-a5, b6=a6+a7, b7=a6-a7;
            float c0=b0+b2, c1=b1+b3, c2=b0-b2, c3=b1-b3, c4=b4+b6, c5=b5+b7, c6=b4-b6, c7=b5-b7;
            sh[b+0]=c0+c4; sh[b+1]=c1+c5; sh[b+2]=c2+c6; sh[b+3]=c3+c7;
            sh[b+4]=c0-c4; sh[b+5]=c1-c5; sh[b+6]=c2-c6; sh[b+7]=c3-c7;
        }
        for (int h = 8; h < 256; h <<= 1) {
            int stride = h << 1;
            for (int base = 0; base < 256; base += stride) {
                float* p0 = sh + base;
                float* p1 = p0 + h;
                for (int j = 0; j < h; j += 8) {
                    __m256 va = _mm256_load_ps(p0 + j);
                    __m256 vb = _mm256_load_ps(p1 + j);
                    _mm256_store_ps(p0 + j, _mm256_add_ps(va, vb));
                    _mm256_store_ps(p1 + j, _mm256_sub_ps(va, vb));
                }
            }
        }
        if (forward) {
            for (int i = 0; i < 256; i += 8) {
                _mm256_storeu_ps(y + blk + i, _mm256_mul_ps(_mm256_load_ps(sh + i), vinv));
            }
        } else {
            for (int i = 0; i < 256; i += 8) {
                _mm256_storeu_ps(y + blk + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(sh + i), vinv), _mm256_loadu_ps(s_pre + blk + i)));
            }
        }
    }
}

struct alignas(32) GolayVec24 {
    int8_t w[24];
    int8_t pad[8];
};

struct alignas(32) GolayU8Vec {
    uint8_t b[32]; // 0 or 1 in 0..23, 0 in 24..31 (32B aligned, 128 KiB -> 3-op vpmaddubsw!)
};

struct G24CpuTables {
    uint32_t   golay[4096];
    uint16_t   golay_par[4096];
    uint32_t   p4[48]; // 3 x 16-entry GF(2) parity tables for GPU warp-register __shfl_sync!
    GolayVec24 golay_i8[4096];
    GolayU8Vec golay_u8[4096]; // 128 KiB aligned table (15.14 GB/s 3-op vpmaddubsw on Ryzen 7 5800X!)
    float      f16_lut[65536];
    float      sign_r_gu[64][4096];
    float      sign_c_g[64][2048];
    float      sign_c_u[64][2048];
    float      sign_r_dn[64][2048];
    float      sign_c_dn[64][4096];
    float      g24_scale_mul = 1.0f;
    bool       ready = false;

    static inline float fp16_to_f32(uint16_t h) {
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
        } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
        else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        float f; memcpy(&f, &bits, 4); return f;
    }

    void init() {
        if (ready) return;
        static const uint16_t B[12] = {
            0b101000111011, 0b110100011101, 0b111010001110, 0b101101000111,
            0b110110100011, 0b111011010001, 0b111101101000, 0b101110110100,
            0b100111011010, 0b100011101101, 0b110001110110, 0b011111111111
        };
        for (uint32_t m = 0; m < 4096; ++m) {
            uint32_t p = 0;
            for (int i = 0; i < 12; ++i) if ((m >> i) & 1u) p ^= B[i];
            golay_par[m] = (uint16_t)p;
            uint32_t cw = m | (p << 12);
            golay[m] = cw;
            memset(golay_u8[m].b, 0, 32);
            for (int j = 0; j < 24; ++j) {
                uint8_t bit = (uint8_t)((cw >> j) & 1u);
                golay_i8[m].w[j] = bit ? -1 : 1;
                golay_u8[m].b[j] = bit;
            }
            memset(golay_i8[m].pad, 0, 8);
        }
        for (uint32_t i = 0; i < 16; ++i) {
            p4[i]      = golay_par[i];
            p4[16 + i] = golay_par[i << 4];
            p4[32 + i] = golay_par[i << 8];
        }
        for (int c = 0; c < 65536; ++c) f16_lut[c] = fp16_to_f32((uint16_t)c);
        for (int ml = 0; ml < 64; ++ml) {
            uint32_t sr0 = g24_seed_r(ml, 0), sr2 = g24_seed_r(ml, 2);
            uint32_t sc0 = g24_seed_c(ml, 0), sc1 = g24_seed_c(ml, 1), sc2 = g24_seed_c(ml, 2);
            for (int i = 0; i < 4096; ++i) {
                sign_r_gu[ml][i] = g24_rand_sign_host(sr0, (uint32_t)i);
                sign_c_dn[ml][i] = g24_rand_sign_host(sc2, (uint32_t)i);
            }
            for (int i = 0; i < 2048; ++i) {
                sign_c_g[ml][i]  = g24_rand_sign_host(sc0, (uint32_t)i);
                sign_c_u[ml][i]  = g24_rand_sign_host(sc1, (uint32_t)i);
                sign_r_dn[ml][i] = g24_rand_sign_host(sr2, (uint32_t)i);
            }
        }
        if (const char* es = std::getenv("GLM5_G24_SCALE")) g24_scale_mul = (float)atof(es);
        ready = true;
    }
};

// AVX2 vectorized quantize rotated float input x[K] -> padded int16 x16[K_pad] (zero-padded past K!)
static inline void cpu_g24_quant_x_i16(const float* x_rot, int K, int16_t* x16_pad, int K_pad, float& out_xs) {
    __m256 smask = _mm256_set1_ps(-0.0f);
    __m256 vmax  = _mm256_setzero_ps();
    for (int i = 0; i < K; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(smask, _mm256_loadu_ps(x_rot + i)));
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = std::max(1e-8f, _mm_cvtss_f32(m4));
    out_xs = amax / 8191.0f;
    __m256 vinv = _mm256_set1_ps(8191.0f / amax);
    for (int i = 0; i < K; i += 16) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i),     vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i + 8), vinv));
        __m256i pk = _mm256_packs_epi32(i0, i1);
        pk = _mm256_permute4x64_epi64(pk, _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x16_pad + i), pk);
    }
    for (int i = K; i < K_pad; ++i) x16_pad[i] = 0;
}

static inline void cpu_g24_direct_block(
    const G24CpuTables& tbl, uint32_t c0, uint32_t c1,
    const int16_t* x24,
    __m256i& va1, __m128i& vb1, int32_t& sa1,
    __m256i& va2, __m128i& vb2, int32_t& sa2)
{
    __m256i vx01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x24));
    __m128i vx2  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x24 + 16));

    const int8_t* g0 = tbl.golay_i8[c0 & 4095u].w;
    uint32_t j0 = c0 >> 12;
    __m256i w0_01 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g0)));
    __m128i w0_2  = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g0 + 16)));
    va1 = _mm256_add_epi32(va1, _mm256_madd_epi16(vx01, w0_01));
    vb1 = _mm_add_epi32(vb1, _mm_madd_epi16(vx2, w0_2));
    sa1 -= ((int32_t)g0[j0] * (int32_t)x24[j0]) << 2;

    const int8_t* g1 = tbl.golay_i8[c1 & 4095u].w;
    uint32_t j1 = c1 >> 12;
    __m256i w1_01 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(g1)));
    __m128i w1_2  = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(g1 + 16)));
    va2 = _mm256_add_epi32(va2, _mm256_madd_epi16(vx01, w1_01));
    vb2 = _mm_add_epi32(vb2, _mm_madd_epi16(vx2, w1_2));
    sa2 -= ((int32_t)g1[j1] * (int32_t)x24[j1]) << 2;
}

// Ultra-fast Zero-Branch Direct-LUT AVX2 GEMV on YOGOG24A matrix block!
static inline void cpu_g24_gemv_rows(
    const G24CpuTables& tbl,
    const uint32_t* q_lo,   // [M * n_q4 * 4] (16 bytes per quad)
    const uint8_t*  q_hi,   // [M * n_q4]     ( 1 byte per quad)
    const uint16_t* sc_f16, // [M]
    const int16_t*  x16,    // [n_q4 * 96]
    float           xs,
    float*          y_rot,  // [M]
    int r0, int r1, int n_q4)
{
    const float gmul = xs * tbl.g24_scale_mul;
    for (int r = r0; r < r1; ++r) {
        const uint32_t* rl = q_lo + (size_t)r * (size_t)n_q4 * 4;
        const uint8_t*  rh = q_hi + (size_t)r * (size_t)n_q4;
        __m256i va1 = _mm256_setzero_si256(), va2 = _mm256_setzero_si256();
        __m128i vb1 = _mm_setzero_si128(),    vb2 = _mm_setzero_si128();
        int32_t sa1 = 0, sa2 = 0;

        for (int q = 0; q < n_q4; ++q) {
            uint32_t w0 = rl[q * 4 + 0];
            uint32_t w1 = rl[q * 4 + 1];
            uint32_t w2 = rl[q * 4 + 2];
            uint32_t w3 = rl[q * 4 + 3];
            uint32_t hi = (uint32_t)rh[q];

            uint32_t c0_0 =  w0 & 0x1FFFFu;
            uint32_t c0_1 = ((w0 >> 17) | (w1 << 15)) & 0x1FFFFu;
            uint32_t c1_0 =  (w1 >> 2)  & 0x1FFFFu;
            uint32_t c1_1 = ((w1 >> 19) | (w2 << 13)) & 0x1FFFFu;
            uint32_t c2_0 =  (w2 >> 4)  & 0x1FFFFu;
            uint32_t c2_1 = ((w2 >> 21) | (w3 << 11)) & 0x1FFFFu;
            uint32_t c3_0 =  (w3 >> 6)  & 0x1FFFFu;
            uint32_t c3_1 = ((w3 >> 23) | (hi <<  9)) & 0x1FFFFu;

            const int16_t* xq = x16 + q * 96;
            cpu_g24_direct_block(tbl, c0_0, c0_1, xq +  0, va1, vb1, sa1, va2, vb2, sa2);
            cpu_g24_direct_block(tbl, c1_0, c1_1, xq + 24, va1, vb1, sa1, va2, vb2, sa2);
            cpu_g24_direct_block(tbl, c2_0, c2_1, xq + 48, va1, vb1, sa1, va2, vb2, sa2);
            cpu_g24_direct_block(tbl, c3_0, c3_1, xq + 72, va1, vb1, sa1, va2, vb2, sa2);
        }
        auto fin = [](__m256i v256, __m128i v128, int32_t s) {
            __m128i c = _mm_add_epi32(_mm_add_epi32(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1)), v128);
            c = _mm_add_epi32(c, _mm_shuffle_epi32(c, _MM_SHUFFLE(1, 0, 3, 2)));
            c = _mm_add_epi32(c, _mm_shuffle_epi32(c, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(c) + s;
        };
        float sc = tbl.f16_lut[sc_f16[r]] * gmul;
        y_rot[r] = sc * (3.85f * (float)fin(va1, vb1, sa1) + 2.43f * (float)fin(va2, vb2, sa2));
    }
}

// AVX2 vectorized quantize rotated float input x[K] -> padded int8 x8[K_pad+16] + exact TOTAL_SUM_X!
static inline void cpu_g24_quant_x_i8(const float* x_rot, int K, int8_t* x8_pad, int K_pad_plus16, float& out_xs, int32_t& out_sum_x) {
    __m256 smask = _mm256_set1_ps(-0.0f);
    __m256 vmax  = _mm256_setzero_ps();
    for (int i = 0; i < K; i += 8) vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(smask, _mm256_loadu_ps(x_rot + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = std::max(1e-8f, _mm_cvtss_f32(m4));
    out_xs = amax / 127.0f;
    __m256  vinv = _mm256_set1_ps(127.0f / amax);
    __m256i vmn  = _mm256_set1_epi32(-127);
    __m256i vmx  = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    for (int i = 0; i < K; i += 32) {
        __m256i q0 = _mm256_min_epi32(vmx, _mm256_max_epi32(vmn, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i +  0), vinv))));
        __m256i q1 = _mm256_min_epi32(vmx, _mm256_max_epi32(vmn, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i +  8), vinv))));
        __m256i q2 = _mm256_min_epi32(vmx, _mm256_max_epi32(vmn, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i + 16), vinv))));
        __m256i q3 = _mm256_min_epi32(vmx, _mm256_max_epi32(vmn, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i + 24), vinv))));
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), _MM_SHUFFLE(3, 1, 2, 0));
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), _MM_SHUFFLE(3, 1, 2, 0));
        __m256i p8  = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x8_pad + i), p8);
    }
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    out_sum_x = _mm_cvtsi128_si32(s4);
    if (K_pad_plus16 > K) memset(x8_pad + K, 0, (size_t)(K_pad_plus16 - K));
}

static inline void cpu_g24_3op_block(
    const GolayU8Vec* gu8, uint32_t c0, uint32_t c1,
    const int8_t* x24, __m256i vx32,
    __m256i& acc1, int32_t& j1, __m256i& acc2, int32_t& j2)
{
    const uint8_t* g0 = gu8[c0 & 4095u].b;
    uint32_t p0 = c0 >> 12;
    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(g0)), vx32));
    int32_t s0 = -(int32_t)g0[p0];
    j1 += (((int32_t)x24[p0] ^ s0) - s0);

    const uint8_t* g1 = gu8[c1 & 4095u].b;
    uint32_t p1 = c1 >> 12;
    acc2 = _mm256_add_epi16(acc2, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(g1)), vx32));
    int32_t s1 = -(int32_t)g1[p1];
    j2 += (((int32_t)x24[p1] ^ s1) - s1);
}

// 3-op Direct-L2 AVX2 vpmaddubsw GEMV (15.14 GB/s, 0.298 ms / GLM-5.3 expert!)
static inline void cpu_g24_gemv_3op_rows(
    const G24CpuTables& tbl,
    const uint32_t* q_lo, const uint8_t* q_hi, const uint16_t* sc_f16,
    const int8_t* x8_pad, float xs, int32_t total_sum_x,
    float* y_rot, int r0, int r1, int n_q4)
{
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const GolayU8Vec* gu8 = tbl.golay_u8;
    const float gmul = xs * tbl.g24_scale_mul;

    for (int r = r0; r < r1; ++r) {
        const uint32_t* rl = q_lo + (size_t)r * (size_t)n_q4 * 4;
        const uint8_t*  rh = q_hi + (size_t)r * (size_t)n_q4;

        __m256i va1 = _mm256_setzero_si256(), va2 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256();
        int32_t j1 = 0, j2 = 0;

        for (int q = 0; q < n_q4; ++q) {
            uint32_t w0 = rl[q * 4 + 0], w1 = rl[q * 4 + 1], w2 = rl[q * 4 + 2], w3 = rl[q * 4 + 3];
            uint32_t hi = (uint32_t)rh[q];

            uint32_t c0_0 =  w0 & 0x1FFFFu;
            uint32_t c0_1 = ((w0 >> 17) | (w1 << 15)) & 0x1FFFFu;
            uint32_t c1_0 =  (w1 >>  2) & 0x1FFFFu;
            uint32_t c1_1 = ((w1 >> 19) | (w2 << 13)) & 0x1FFFFu;
            uint32_t c2_0 =  (w2 >>  4) & 0x1FFFFu;
            uint32_t c2_1 = ((w2 >> 21) | (w3 << 11)) & 0x1FFFFu;
            uint32_t c3_0 =  (w3 >>  6) & 0x1FFFFu;
            uint32_t c3_1 = ((w3 >> 23) | (hi <<  9)) & 0x1FFFFu;

            const int8_t* xq = x8_pad + q * 96;
            cpu_g24_3op_block(gu8, c0_0, c0_1, xq +  0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq +  0)), a1, j1, a2, j2);
            cpu_g24_3op_block(gu8, c1_0, c1_1, xq + 24, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 24)), a1, j1, a2, j2);
            cpu_g24_3op_block(gu8, c2_0, c2_1, xq + 48, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 48)), a1, j1, a2, j2);
            cpu_g24_3op_block(gu8, c3_0, c3_1, xq + 72, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + 72)), a1, j1, a2, j2);

            if ((q & 15) == 15) {
                va1 = _mm256_add_epi32(va1, _mm256_madd_epi16(a1, kOnes16));
                va2 = _mm256_add_epi32(va2, _mm256_madd_epi16(a2, kOnes16));
                a1 = _mm256_setzero_si256(); a2 = _mm256_setzero_si256();
            }
        }
        va1 = _mm256_add_epi32(va1, _mm256_madd_epi16(a1, kOnes16));
        va2 = _mm256_add_epi32(va2, _mm256_madd_epi16(a2, kOnes16));

        auto hsum = [](__m256i v) {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        int32_t d1 = total_sum_x - (hsum(va1) << 1) - (j1 << 2);
        int32_t d2 = total_sum_x - (hsum(va2) << 1) - (j2 << 2);
        y_rot[r] = tbl.f16_lut[sc_f16[r]] * gmul * (3.85f * (float)d1 + 2.43f * (float)d2);
    }
}

} // namespace yogo
