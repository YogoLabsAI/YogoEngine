#pragma once
// YogoEngine v2.5 - Progressive Pure-Golay-24 (P-G24) CPU AVX2 Runtime & Binary Layout
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Format YOGOPG24 (1.500 payload / 1.552 stored bpw, 4.656 MiB / GLM-5.3 expert, exact multiple of 4096 B):
//   - 100% Pure Binary Extended Golay Code G24[24,12,8] (ZERO j3 random gathers, ZERO branches!)
//   - Structure-of-Arrays by Bit-Plane (Plane 0, Plane 1, Plane 2 stored contiguously per matrix):
//       * n_planes = 1 (0.50 bpw): reads ONLY 1.56 MiB/exp (2.77x less DDR4 than Golay-S2!), Cos=0.663
//       * n_planes = 2 (1.00 bpw): reads ONLY 3.11 MiB/exp (1.39x less DDR4 than Golay-S2!), Cos=0.827
//       * n_planes = 3 (1.50 bpw): reads 4.66 MiB/exp (full quality, Cos=0.906, beats Golay-S2 & Leech-24 WT2!)
//   - Exact geometric integer bit-plane weights 16 : 12 : 9 ((3/4)^s!) with 1 FP16 row scale (emp s_rms):
//       * 3-plane dot = 16*d0 + 12*d1 + 9*d2
//       * 2-plane dot = gamma_2 * (16*d0 + 12*d1),   gamma_2 = sqrt(481 / 400) = 1.0965856f
//       * 1-plane dot = gamma_1 * (16*d0),           gamma_1 = sqrt(481 / 256) = 1.3707320f
//   - Tight 12-bit oct-packing: 8 blocks (192 dims) packed cleanly into 3 x uint32_t (12 bytes)!
//   - 3-op AVX2 inner loop per 24D block: vmovdqa (128 KiB L2 LUT) + vpmaddubsw + vpaddw (ZERO scalar j3 ops!)

#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <immintrin.h>
#include "yogo_g24.hpp" // reuses G24CpuTables (golay_u8, p4, f16_lut, precomputed FWHT signs, cpu_g24_quant_x_i8)

namespace yogo {

struct YogoPG24Header {
    char     magic[8];     // "YOGOPG24"
    uint32_t version;      // 1
    uint32_t n_layers;     // 42
    uint32_t n_experts;    // 288
    uint32_t D;            // 4096
    uint32_t F;            // 2048
    uint32_t n_planes;     // 3
    uint32_t w0, w1, w2;   // 16, 12, 9
    uint64_t slot_bytes;   // 4,882,432 (4.656 MiB, exact multiple of 4096 B)
    uint64_t data_offset;  // 4096
    uint64_t reserved[2];
};

// Exact per-expert byte layout for GLM-5.3-Flash (D=4096, F=2048):
//   Gate/Up [2048, 4096]: n_b24=171 -> n_oct=22 (176 blocks = 4224 dims) -> 22*12 = 264 B/row/plane
//     plane_bytes = 2048 * 264 = 540,672 B (exact multiple of 4096 B!)
//     mat_bytes   = 3 * 540,672 + 2048 * 2 = 1,626,112 B
//   Down    [4096, 2048]: n_b24=86  -> n_oct=11 ( 88 blocks = 2112 dims) -> 11*12 = 132 B/row/plane
//     plane_bytes = 4096 * 132 = 540,672 B (exact multiple of 4096 B!)
//     mat_bytes   = 3 * 540,672 + 4096 * 2 = 1,630,208 B
//   Total slot_bytes = 1,626,112 + 1,626,112 + 1,630,208 = 4,882,432 B (1192 * 4096 B!)
struct PG24SlotLayout {
    static constexpr int GU_NOCT      = 22;
    static constexpr int DN_NOCT      = 11;
    static constexpr int GU_KPAD      = GU_NOCT * 192; // 4224 (4096 + 128 zero pad)
    static constexpr int DN_KPAD      = DN_NOCT * 192; // 2112 (2048 +  64 zero pad)
    static constexpr size_t GU_ROW_B  = GU_NOCT * 12;  // 264 bytes/row/plane
    static constexpr size_t DN_ROW_B  = DN_NOCT * 12;  // 132 bytes/row/plane

    static constexpr size_t GU_PLANE_SZ = 2048ull * GU_ROW_B; // 540,672 B
    static constexpr size_t GU_P0_OFF   = 0;
    static constexpr size_t GU_P1_OFF   = GU_PLANE_SZ;
    static constexpr size_t GU_P2_OFF   = GU_PLANE_SZ * 2;
    static constexpr size_t GU_SC_OFF   = GU_PLANE_SZ * 3;
    static constexpr size_t GU_MAT_SZ   = GU_SC_OFF + 2048ull * 2; // 1,626,112 B

    static constexpr size_t DN_PLANE_SZ = 4096ull * DN_ROW_B; // 540,672 B
    static constexpr size_t DN_P0_OFF   = 0;
    static constexpr size_t DN_P1_OFF   = DN_PLANE_SZ;
    static constexpr size_t DN_P2_OFF   = DN_PLANE_SZ * 2;
    static constexpr size_t DN_SC_OFF   = DN_PLANE_SZ * 3;
    static constexpr size_t DN_MAT_SZ   = DN_SC_OFF + 4096ull * 2; // 1,630,208 B

    static constexpr size_t GATE_OFF    = 0;
    static constexpr size_t UP_OFF      = GU_MAT_SZ;
    static constexpr size_t DOWN_OFF    = GU_MAT_SZ * 2;
    static constexpr size_t SLOT_BYTES  = GU_MAT_SZ * 2 + DN_MAT_SZ; // 4,882,432 B

    // Variance-preserving progressive truncation multipliers relative to full 3-plane (16:12:9):
    //   16^2 = 256, 16^2+12^2 = 400, 16^2+12^2+9^2 = 481
    static constexpr float GAMMA_1P = 1.3707320124663318f; // sqrt(481 / 256)
    static constexpr float GAMMA_2P = 1.0965856099730654f; // sqrt(481 / 400)
    static constexpr float GAMMA_3P = 1.0f;
};

// Exact per-expert byte layout for Qwen3.5-397B-A17B (D=4096, F=1024, 512 experts x 60 layers):
//   Gate/Up [1024, 4096]: n_b24=171 -> n_oct=22 (4224 dims) -> 264 B/row/plane -> 270,336 B/plane (66*4096)
//     mat_bytes = 3 * 270,336 + 1024 * 2 = 813,056 B
//   Down    [4096, 1024]: n_b24=43  -> n_oct=6  (1152 dims) ->  72 B/row/plane -> 294,912 B/plane (72*4096)
//     mat_bytes = 3 * 294,912 + 4096 * 2 = 892,928 B
//   Total slot_bytes = 813,056 * 2 + 892,928 = 2,519,040 B (615 * 4096 B, 2.402 MiB/exp -> 72.07 GiB for 397B!)
struct Qwen35PG24SlotLayout {
    static constexpr int GU_NOCT      = 22;
    static constexpr int DN_NOCT      = 6;
    static constexpr int GU_KPAD      = GU_NOCT * 192; // 4224
    static constexpr int DN_KPAD      = DN_NOCT * 192; // 1152
    static constexpr size_t GU_ROW_B  = GU_NOCT * 12;  // 264 B
    static constexpr size_t DN_ROW_B  = DN_NOCT * 12;  //  72 B

    static constexpr size_t GU_PLANE_SZ = 1024ull * GU_ROW_B; // 270,336 B
    static constexpr size_t GU_SC_OFF   = GU_PLANE_SZ * 3;
    static constexpr size_t GU_MAT_SZ   = GU_SC_OFF + 1024ull * 2; // 813,056 B

    static constexpr size_t DN_PLANE_SZ = 4096ull * DN_ROW_B; // 294,912 B
    static constexpr size_t DN_SC_OFF   = DN_PLANE_SZ * 3;
    static constexpr size_t DN_MAT_SZ   = DN_SC_OFF + 4096ull * 2; // 892,928 B

    static constexpr size_t GATE_OFF    = 0;
    static constexpr size_t UP_OFF      = GU_MAT_SZ;
    static constexpr size_t DOWN_OFF    = GU_MAT_SZ * 2;
    static constexpr size_t SLOT_BYTES  = GU_MAT_SZ * 2 + DN_MAT_SZ; // 2,519,040 B
};

// Pack 8 12-bit Golay indices (c[0..7] in [0..4095]) into 3 x uint32_t (12 bytes)
static inline void pg24_pack_oct(const uint16_t c[8], uint32_t out[3]) {
    uint32_t c0 = c[0] & 0xFFFu, c1 = c[1] & 0xFFFu, c2 = c[2] & 0xFFFu, c3 = c[3] & 0xFFFu;
    uint32_t c4 = c[4] & 0xFFFu, c5 = c[5] & 0xFFFu, c6 = c[6] & 0xFFFu, c7 = c[7] & 0xFFFu;
    out[0] = c0 | (c1 << 12) | (c2 << 24);
    out[1] = (c2 >> 8) | (c3 << 4) | (c4 << 16) | (c5 << 28);
    out[2] = (c5 >> 4) | (c6 << 8) | (c7 << 20);
}

// AVX2 3-op helper: accumulate 1 oct (8 blocks = 192 dims) for ONE plane (ZERO j3!)
static inline void cpu_pg24_oct_1p(
    const GolayU8Vec* gu8, const uint32_t* p, const int8_t* x192, __m256i& a0)
{
    uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
    uint32_t c0 =  w0 & 0xFFFu;
    uint32_t c1 = (w0 >> 12) & 0xFFFu;
    uint32_t c2 = ((w0 >> 24) | (w1 << 8)) & 0xFFFu;
    uint32_t c3 = (w1 >>  4) & 0xFFFu;
    uint32_t c4 = (w1 >> 16) & 0xFFFu;
    uint32_t c5 = ((w1 >> 28) | (w2 << 4)) & 0xFFFu;
    uint32_t c6 = (w2 >>  8) & 0xFFFu;
    uint32_t c7 =  w2 >> 20;

    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c0].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 +   0))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c1].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 +  24))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c2].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 +  48))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c3].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 +  72))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c4].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 +  96))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c5].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 + 120))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c6].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 + 144))));
    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[c7].b)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x192 + 168))));
}

static inline int32_t pg24_hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Templated Progressive CPU AVX2 GEMV (NP = 1, 2, or 3 planes from the SAME packed buffer!)
//   - NP=1 touches ONLY plane0 (0.50 bpw, 3x less DDR4!)
//   - NP=2 touches ONLY plane0 + plane1 (1.00 bpw, 1.5x less DDR4!), reusing x8 in L1D!
//   - NP=3 touches plane0 + plane1 + plane2 (1.50 bpw, full quality!), reusing x8 in L1D!
template<int NP>
static inline void cpu_pg24_gemv_rows_T(
    const G24CpuTables& tbl,
    const uint8_t* mat_base,   // points to start of Gate, Up, or Down matrix
    size_t plane_sz,           // bytes per plane (540,672 for GLM-5.3)
    size_t sc_off,             // offset to FP16 row scales (plane_sz * 3)
    const int8_t* x8_pad,      // [n_oct * 192 + 16] zero-padded past K!
    float xs, int32_t total_sum_x,
    float* y_rot, int r0, int r1, int n_oct)
{
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const GolayU8Vec* gu8 = tbl.golay_u8;
    const uint32_t* p0_base = reinterpret_cast<const uint32_t*>(mat_base);
    const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(mat_base + plane_sz);
    const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(mat_base + plane_sz * 2);
    const uint16_t* sc_f16  = reinterpret_cast<const uint16_t*>(mat_base + sc_off);
    const size_t row_u32 = (size_t)n_oct * 3;
    constexpr float gamma = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                          : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
    const float gmul = xs * gamma * tbl.g24_scale_mul;

    for (int r = r0; r < r1; ++r) {
        const uint32_t* r0p = p0_base + (size_t)r * row_u32;
        const uint32_t* r1p = p1_base + (size_t)r * row_u32;
        const uint32_t* r2p = p2_base + (size_t)r * row_u32;

        __m256i va0 = _mm256_setzero_si256(), a0 = _mm256_setzero_si256();
        __m256i va1 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i va2 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256();

        for (int o = 0; o < n_oct; ++o) {
            const int8_t* xo = x8_pad + o * 192;
            if constexpr (NP == 1) {
                cpu_pg24_oct_1p(gu8, r0p + o * 3, xo, a0);
            } else {
                // Load 8 x-vectors once per oct and reuse across planes!
                __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo +   0));
                __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo +  24));
                __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo +  48));
                __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo +  72));
                __m256i vx4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo +  96));
                __m256i vx5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + 120));
                __m256i vx6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + 144));
                __m256i vx7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + 168));

                auto acc_plane = [&](const uint32_t* p, __m256i& acc) {
                    uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[w0 & 0xFFFu].b)), vx0));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[(w0 >> 12) & 0xFFFu].b)), vx1));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[((w0 >> 24) | (w1 << 8)) & 0xFFFu].b)), vx2));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[(w1 >>  4) & 0xFFFu].b)), vx3));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[(w1 >> 16) & 0xFFFu].b)), vx4));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[((w1 >> 28) | (w2 << 4)) & 0xFFFu].b)), vx5));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[(w2 >>  8) & 0xFFFu].b)), vx6));
                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[w2 >> 20].b)), vx7));
                };
                acc_plane(r0p + o * 3, a0);
                acc_plane(r1p + o * 3, a1);
                if constexpr (NP == 3) acc_plane(r2p + o * 3, a2);
            }
            // Flush int16 -> int32 every 8 octs (64 blocks -> max |a| <= 64*254 = 16,256 < 32,767!)
            if ((o & 7) == 7) {
                va0 = _mm256_add_epi32(va0, _mm256_madd_epi16(a0, kOnes16)); a0 = _mm256_setzero_si256();
                if constexpr (NP >= 2) { va1 = _mm256_add_epi32(va1, _mm256_madd_epi16(a1, kOnes16)); a1 = _mm256_setzero_si256(); }
                if constexpr (NP == 3) { va2 = _mm256_add_epi32(va2, _mm256_madd_epi16(a2, kOnes16)); a2 = _mm256_setzero_si256(); }
            }
        }
        va0 = _mm256_add_epi32(va0, _mm256_madd_epi16(a0, kOnes16));
        int32_t d0 = total_sum_x - (pg24_hsum_epi32(va0) << 1);
        int32_t acc_i = 16 * d0;
        if constexpr (NP >= 2) {
            va1 = _mm256_add_epi32(va1, _mm256_madd_epi16(a1, kOnes16));
            int32_t d1 = total_sum_x - (pg24_hsum_epi32(va1) << 1);
            acc_i += 12 * d1;
        }
        if constexpr (NP == 3) {
            va2 = _mm256_add_epi32(va2, _mm256_madd_epi16(a2, kOnes16));
            int32_t d2 = total_sum_x - (pg24_hsum_epi32(va2) << 1);
            acc_i += 9 * d2;
        }
        y_rot[r] = tbl.f16_lut[sc_f16[r]] * gmul * (float)acc_i;
    }
}

static inline void cpu_pg24_gemv_rows(
    const G24CpuTables& tbl, const uint8_t* mat_base, size_t plane_sz, size_t sc_off,
    const int8_t* x8_pad, float xs, int32_t total_sum_x,
    float* y_rot, int r0, int r1, int n_oct, int n_planes)
{
    if (n_planes == 1)      cpu_pg24_gemv_rows_T<1>(tbl, mat_base, plane_sz, sc_off, x8_pad, xs, total_sum_x, y_rot, r0, r1, n_oct);
    else if (n_planes == 2) cpu_pg24_gemv_rows_T<2>(tbl, mat_base, plane_sz, sc_off, x8_pad, xs, total_sum_x, y_rot, r0, r1, n_oct);
    else                    cpu_pg24_gemv_rows_T<3>(tbl, mat_base, plane_sz, sc_off, x8_pad, xs, total_sum_x, y_rot, r0, r1, n_oct);
}

// Multi-token P-G24 GEMM (fused 2-token AVX2 inner loop -> unpacks Golay-24 & loads gu8 ONCE per 2 tokens!)
template<int NP>
static inline void cpu_pg24_gemm_pair_rows_T(
    const G24CpuTables& tbl,
    const uint8_t* mat_base, size_t plane_sz, size_t sc_off,
    const int8_t* x0, float xs0, int32_t sum0, float* y0,
    const int8_t* x1, float xs1, int32_t sum1, float* y1,
    int r0, int r1, int n_oct)
{
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const GolayU8Vec* gu8 = tbl.golay_u8;
    const uint32_t* p0_base = reinterpret_cast<const uint32_t*>(mat_base);
    const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(mat_base + plane_sz);
    const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(mat_base + plane_sz * 2);
    const uint16_t* sc_f16  = reinterpret_cast<const uint16_t*>(mat_base + sc_off);
    const size_t row_u32 = (size_t)n_oct * 3;
    constexpr float gamma = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                          : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
    const float gmul0 = xs0 * gamma * tbl.g24_scale_mul;
    const float gmul1 = xs1 * gamma * tbl.g24_scale_mul;

    for (int r = r0; r < r1; ++r) {
        const uint32_t* r0p = p0_base + (size_t)r * row_u32;
        const uint32_t* r1p = p1_base + (size_t)r * row_u32;
        const uint32_t* r2p = p2_base + (size_t)r * row_u32;

        __m256i va0_0 = _mm256_setzero_si256(), a0_0 = _mm256_setzero_si256();
        __m256i va1_0 = _mm256_setzero_si256(), a1_0 = _mm256_setzero_si256();
        __m256i va2_0 = _mm256_setzero_si256(), a2_0 = _mm256_setzero_si256();
        __m256i va0_1 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256();
        __m256i va1_1 = _mm256_setzero_si256(), a1_1 = _mm256_setzero_si256();
        __m256i va2_1 = _mm256_setzero_si256(), a2_1 = _mm256_setzero_si256();

        for (int o = 0; o < n_oct; ++o) {
            const int8_t* xo0 = x0 + o * 192;
            const int8_t* xo1 = x1 + o * 192;
            auto acc_plane2 = [&](const uint32_t* p, __m256i& acc0, __m256i& acc1) {
                uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                uint32_t cs[8] = {
                     w0 & 0xFFFu, (w0 >> 12) & 0xFFFu, ((w0 >> 24) | (w1 << 8)) & 0xFFFu, (w1 >> 4) & 0xFFFu,
                    (w1 >> 16) & 0xFFFu, ((w1 >> 28) | (w2 << 4)) & 0xFFFu, (w2 >> 8) & 0xFFFu, w2 >> 20
                };
                for (int b = 0; b < 8; ++b) {
                    __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(gu8[cs[b]].b));
                    acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo0 + b * 24))));
                    acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(vw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo1 + b * 24))));
                }
            };
            acc_plane2(r0p + o * 3, a0_0, a0_1);
            if constexpr (NP >= 2) acc_plane2(r1p + o * 3, a1_0, a1_1);
            if constexpr (NP == 3) acc_plane2(r2p + o * 3, a2_0, a2_1);

            if ((o & 7) == 7) {
                va0_0 = _mm256_add_epi32(va0_0, _mm256_madd_epi16(a0_0, kOnes16)); a0_0 = _mm256_setzero_si256();
                va0_1 = _mm256_add_epi32(va0_1, _mm256_madd_epi16(a0_1, kOnes16)); a0_1 = _mm256_setzero_si256();
                if constexpr (NP >= 2) {
                    va1_0 = _mm256_add_epi32(va1_0, _mm256_madd_epi16(a1_0, kOnes16)); a1_0 = _mm256_setzero_si256();
                    va1_1 = _mm256_add_epi32(va1_1, _mm256_madd_epi16(a1_1, kOnes16)); a1_1 = _mm256_setzero_si256();
                }
                if constexpr (NP == 3) {
                    va2_0 = _mm256_add_epi32(va2_0, _mm256_madd_epi16(a2_0, kOnes16)); a2_0 = _mm256_setzero_si256();
                    va2_1 = _mm256_add_epi32(va2_1, _mm256_madd_epi16(a2_1, kOnes16)); a2_1 = _mm256_setzero_si256();
                }
            }
        }
        va0_0 = _mm256_add_epi32(va0_0, _mm256_madd_epi16(a0_0, kOnes16));
        va0_1 = _mm256_add_epi32(va0_1, _mm256_madd_epi16(a0_1, kOnes16));
        int32_t acc_i0 = 16 * (sum0 - (pg24_hsum_epi32(va0_0) << 1));
        int32_t acc_i1 = 16 * (sum1 - (pg24_hsum_epi32(va0_1) << 1));
        if constexpr (NP >= 2) {
            va1_0 = _mm256_add_epi32(va1_0, _mm256_madd_epi16(a1_0, kOnes16));
            va1_1 = _mm256_add_epi32(va1_1, _mm256_madd_epi16(a1_1, kOnes16));
            acc_i0 += 12 * (sum0 - (pg24_hsum_epi32(va1_0) << 1));
            acc_i1 += 12 * (sum1 - (pg24_hsum_epi32(va1_1) << 1));
        }
        if constexpr (NP == 3) {
            va2_0 = _mm256_add_epi32(va2_0, _mm256_madd_epi16(a2_0, kOnes16));
            va2_1 = _mm256_add_epi32(va2_1, _mm256_madd_epi16(a2_1, kOnes16));
            acc_i0 += 9 * (sum0 - (pg24_hsum_epi32(va2_0) << 1));
            acc_i1 += 9 * (sum1 - (pg24_hsum_epi32(va2_1) << 1));
        }
        float sc = tbl.f16_lut[sc_f16[r]];
        y0[r] = sc * gmul0 * (float)acc_i0;
        y1[r] = sc * gmul1 * (float)acc_i1;
        (void)r1p; (void)r2p;
    }
}

template<int NP>
static inline void cpu_pg24_gemm_rows_T(
    const G24CpuTables& tbl,
    const uint8_t* mat_base, size_t plane_sz, size_t sc_off,
    const int8_t* const* x8_ptrs, const float* xscs, const int32_t* xsums,
    float* const* y_ptrs, int n_tok, int r0, int r1, int n_oct)
{
    if (n_tok <= 1) {
        cpu_pg24_gemv_rows_T<NP>(tbl, mat_base, plane_sz, sc_off, x8_ptrs[0], xscs[0], xsums[0], y_ptrs[0], r0, r1, n_oct);
        return;
    }
    constexpr int RTILE = 128;
    for (int rb = r0; rb < r1; rb += RTILE) {
        int re = std::min(r1, rb + RTILE);
        int t = 0;
        for (; t + 1 < n_tok; t += 2) {
            cpu_pg24_gemm_pair_rows_T<NP>(tbl, mat_base, plane_sz, sc_off,
                x8_ptrs[t], xscs[t], xsums[t], y_ptrs[t],
                x8_ptrs[t + 1], xscs[t + 1], xsums[t + 1], y_ptrs[t + 1],
                rb, re, n_oct);
        }
        if (t < n_tok) {
            cpu_pg24_gemv_rows_T<NP>(tbl, mat_base, plane_sz, sc_off, x8_ptrs[t], xscs[t], xsums[t], y_ptrs[t], rb, re, n_oct);
        }
    }
}

static inline void cpu_pg24_gemm_rows(
    const G24CpuTables& tbl, const uint8_t* mat_base, size_t plane_sz, size_t sc_off,
    const int8_t* const* x8_ptrs, const float* xscs, const int32_t* xsums,
    float* const* y_ptrs, int n_tok, int r0, int r1, int n_oct, int n_planes)
{
    if (n_planes == 1)      cpu_pg24_gemm_rows_T<1>(tbl, mat_base, plane_sz, sc_off, x8_ptrs, xscs, xsums, y_ptrs, n_tok, r0, r1, n_oct);
    else if (n_planes == 2) cpu_pg24_gemm_rows_T<2>(tbl, mat_base, plane_sz, sc_off, x8_ptrs, xscs, xsums, y_ptrs, n_tok, r0, r1, n_oct);
    else                    cpu_pg24_gemm_rows_T<3>(tbl, mat_base, plane_sz, sc_off, x8_ptrs, xscs, xsums, y_ptrs, n_tok, r0, r1, n_oct);
}

// Fused 1-Expert Multi-Token P-G24 Evaluator (zero mid-stage barrier, reads expert ONCE across all n_tok sharing it!)
static inline void cpu_fused_pg24_expert_eval(
    const G24CpuTables& tbl, const uint8_t* exp_base, int ml, int n_planes,
    const int8_t* const* x8_ptrs, const float* xscs, const int32_t* xsums,
    float* const* y_rot_ptrs, int n_tok, int D, int F_exp, float clamp_exp)
{
    constexpr int DN_STRIDE = PG24SlotLayout::DN_KPAD + 16;
    thread_local std::vector<float> tl_g, tl_u, tl_tg, tl_tu, tl_ta, tl_tr;
    thread_local std::vector<int8_t> tl_a8;
    if ((int)tl_g.size() < 8 * F_exp) {
        tl_g.resize(8 * F_exp); tl_u.resize(8 * F_exp);
        tl_tg.resize(F_exp); tl_tu.resize(F_exp); tl_ta.resize(F_exp); tl_tr.resize(F_exp);
        tl_a8.resize(8 * DN_STRIDE);
    }
    float* g_ptrs[8]; float* u_ptrs[8];
    const int8_t* a8_ptrs[8]; float a_sc[8]; int32_t a_sum[8];
    for (int t = 0; t < n_tok; ++t) {
        g_ptrs[t] = tl_g.data() + (size_t)t * F_exp;
        u_ptrs[t] = tl_u.data() + (size_t)t * F_exp;
    }
    cpu_pg24_gemm_rows(tbl, exp_base + PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                       x8_ptrs, xscs, xsums, g_ptrs, n_tok, 0, F_exp, PG24SlotLayout::GU_NOCT, n_planes);
    cpu_pg24_gemm_rows(tbl, exp_base + PG24SlotLayout::UP_OFF,   PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
                       x8_ptrs, xscs, xsums, u_ptrs, n_tok, 0, F_exp, PG24SlotLayout::GU_NOCT, n_planes);
    for (int t = 0; t < n_tok; ++t) {
        cpu_fwht256_vec_pre(g_ptrs[t], tl_tg.data(), F_exp, tbl.sign_c_g[ml], false);
        cpu_fwht256_vec_pre(u_ptrs[t], tl_tu.data(), F_exp, tbl.sign_c_u[ml], false);
        for (int j = 0; j < F_exp; ++j) {
            float g = tl_tg[j], u = tl_tu[j];
            if (clamp_exp > 0.0f) {
                g = std::max(-clamp_exp, std::min(clamp_exp, g));
                u = std::max(-clamp_exp, std::min(clamp_exp, u));
            }
            tl_ta[j] = (g / (1.0f + expf(-g))) * u;
        }
        cpu_fwht256_vec_pre(tl_ta.data(), tl_tr.data(), F_exp, tbl.sign_r_dn[ml], true);
        int8_t* a8_dst = tl_a8.data() + (size_t)t * DN_STRIDE;
        cpu_g24_quant_x_i8(tl_tr.data(), F_exp, a8_dst, DN_STRIDE, a_sc[t], a_sum[t]);
        a8_ptrs[t] = a8_dst;
    }
    cpu_pg24_gemm_rows(tbl, exp_base + PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
                       a8_ptrs, a_sc, a_sum, y_rot_ptrs, n_tok, 0, D, PG24SlotLayout::DN_NOCT, n_planes);
}

} // namespace yogo
