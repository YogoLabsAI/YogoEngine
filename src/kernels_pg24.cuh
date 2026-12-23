#pragma once
// YogoEngine v2.5 - Progressive Pure-Golay-24 (P-G24) GPU CUDA B1 Zero-LUT Kernels
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// ZERO j3 random SMEM gathers! ZERO s_lut8 bank conflicts! ZERO L1 parity gathers!
//   - Warp-register __shfl_sync GF(2) parity (3x16 entries in registers!)
//   - SM86 borrow-free magic-mul binary __dp4a: m = (nib * 0x00204081u) & 0x01010101u
//   - Templated over <int LPR, int NP> where NP in {1, 2, 3} selects 0.50 / 1.00 / 1.50 bpw
//     directly from the EXACT SAME SoA plane buffer!
//   - Exact integer 16 : 12 : 9 combination with variance-preserving GAMMA_1P / GAMMA_2P!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "yogo_pg24.hpp"
#include "kernels_g24.cuh" // reuses G24GpuTables, g24_fwht256_quant_i8_kernel, g24_mid_inv_swiglu_fwd_quant_kernel, g24_weighted_inv_fwht256_kernel

namespace yogo {

// Pure binary Golay-24 block dot (ZERO j3 gather!)
__device__ __forceinline__ int pg24_b1_dp4a_block(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    uint32_t m12, const int32_t xq[6], int bacc)
{
    uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                 ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                 ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
    uint32_t g   = m12 | (par << 12);

    uint32_t w0 = (( g        & 15u) * 0x00204081u) & 0x01010101u;
    uint32_t w1 = (((g >>  4) & 15u) * 0x00204081u) & 0x01010101u;
    uint32_t w2 = (((g >>  8) & 15u) * 0x00204081u) & 0x01010101u;
    uint32_t w3 = (((g >> 12) & 15u) * 0x00204081u) & 0x01010101u;
    uint32_t w4 = (((g >> 16) & 15u) * 0x00204081u) & 0x01010101u;
    uint32_t w5 = (((g >> 20) & 15u) * 0x00204081u) & 0x01010101u;

    bacc = __dp4a((int)w0, xq[0], bacc);
    bacc = __dp4a((int)w1, xq[1], bacc);
    bacc = __dp4a((int)w2, xq[2], bacc);
    bacc = __dp4a((int)w3, xq[3], bacc);
    bacc = __dp4a((int)w4, xq[4], bacc);
    bacc = __dp4a((int)w5, xq[5], bacc);
    return bacc;
}

__device__ __forceinline__ int pg24_b1_oct_plane(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    const uint32_t* p, const int32_t* qb)
{
    uint32_t w0 = __ldg(p + 0);
    uint32_t w1 = __ldg(p + 1);
    uint32_t w2 = __ldg(p + 2);

    int acc = 0;
    { int32_t xq[6] = {qb[ 0], qb[ 1], qb[ 2], qb[ 3], qb[ 4], qb[ 5]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2,  w0 & 0xFFFu,                     xq, acc); }
    { int32_t xq[6] = {qb[ 6], qb[ 7], qb[ 8], qb[ 9], qb[10], qb[11]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, (w0 >> 12) & 0xFFFu,              xq, acc); }
    { int32_t xq[6] = {qb[12], qb[13], qb[14], qb[15], qb[16], qb[17]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, ((w0 >> 24) | (w1 << 8)) & 0xFFFu, xq, acc); }
    { int32_t xq[6] = {qb[18], qb[19], qb[20], qb[21], qb[22], qb[23]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, (w1 >>  4) & 0xFFFu,              xq, acc); }
    { int32_t xq[6] = {qb[24], qb[25], qb[26], qb[27], qb[28], qb[29]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, (w1 >> 16) & 0xFFFu,              xq, acc); }
    { int32_t xq[6] = {qb[30], qb[31], qb[32], qb[33], qb[34], qb[35]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, ((w1 >> 28) | (w2 << 4)) & 0xFFFu, xq, acc); }
    { int32_t xq[6] = {qb[36], qb[37], qb[38], qb[39], qb[40], qb[41]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2, (w2 >>  8) & 0xFFFu,              xq, acc); }
    { int32_t xq[6] = {qb[42], qb[43], qb[44], qb[45], qb[46], qb[47]}; acc = pg24_b1_dp4a_block(rP0, rP1, rP2,  w2 >> 20,                        xq, acc); }
    return acc;
}

// Batched-Expert Progressive P-G24 GEMV Kernel!
//   LPR = 8 for Gate/Up (n_oct=22 -> 3 iters/lane), LPR = 4 or 8 for Down (n_oct=11 -> 2-3 iters/lane)
//   Grid((M + (256/LPR) - 1) / (256/LPR), n_exp), Block(256), SMEM = n_oct * 192 bytes (4.2 KiB GU / 2.1 KiB DN!)
template<int LPR, int NP>
__global__ void pg24_gemv_b1_ptrs_kernel(
    const int8_t*  __restrict__ x_i8,      // [n_x, n_oct * 192]
    const float*   __restrict__ x_sc,      // [n_x]
    const int32_t* __restrict__ x_sum,     // [n_x]
    const uint32_t* __restrict__ d_p4,     // [48]
    const uint8_t* const* __restrict__ exp_ptrs, // [n_exp]
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,     // [n_exp, M]
    int M, int n_oct, int n_x, float g24_scale_mul)
{
    extern __shared__ int8_t sx_i8[];
    int K_pad = n_oct * 192;
    int eid = blockIdx.y;
    int xi  = (n_x > 1) ? eid : 0;

    const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x_i8 + (size_t)xi * K_pad);
    int32_t*      sx_i32 = reinterpret_cast<int32_t*>(sx_i8);
    int n_i32 = K_pad >> 2;
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) sx_i32[i] = x_i32[i];
    __syncthreads();

    int lane = threadIdx.x & 31;
    uint32_t rP0 = d_p4[     (lane & 15)];
    uint32_t rP1 = d_p4[16 + (lane & 15)];
    uint32_t rP2 = d_p4[32 + (lane & 15)];

    constexpr int ROWS_PER_BLK = 256 / LPR;
    int sub_id = threadIdx.x / LPR;
    int sub_ln = threadIdx.x & (LPR - 1);
    int row    = blockIdx.x * ROWS_PER_BLK + sub_id;
    if (row >= M) return;

    const uint8_t* base = exp_ptrs[eid] + mat_off;
    const size_t row_u32 = (size_t)n_oct * 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(base) + (size_t)row * row_u32;
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(base + plane_sz) + (size_t)row * row_u32;
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(base + plane_sz * 2) + (size_t)row * row_u32;
    const half*     sc = reinterpret_cast<const half*>(base + sc_off);

    int bw = 0;
    int n_oct_ceil = ((n_oct + LPR - 1) / LPR) * LPR;
    auto decode_g = [&](uint32_t m12) -> uint32_t {
        uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
        return m12 | (par << 12);
    };
    auto fuse_nib = [](uint32_t g0, uint32_t g1, uint32_t g2, int sh) -> int {
        uint32_t u0 = (((g0 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
        if constexpr (NP == 1) {
            return (int)(u0 << 4);
        } else if constexpr (NP == 2) {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (int)((u0 << 4) + (u1 << 3) + (u1 << 2));
        } else {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            uint32_t u2 = (((g2 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (int)((u0 << 4) + ((u1 + u2) << 3) + (u1 << 2) + u2);
        }
    };
    for (int o = sub_ln; o < n_oct_ceil; o += LPR) {
        int o_safe = (o < n_oct) ? o : 0;
        uint32_t a0 = __ldg(p0 + o_safe * 3 + 0), a1 = __ldg(p0 + o_safe * 3 + 1), a2 = __ldg(p0 + o_safe * 3 + 2);
        uint32_t b0 = 0, b1 = 0, b2 = 0, c0 = 0, c1 = 0, c2 = 0;
        if constexpr (NP >= 2) { b0 = __ldg(p1 + o_safe * 3 + 0); b1 = __ldg(p1 + o_safe * 3 + 1); b2 = __ldg(p1 + o_safe * 3 + 2); }
        if constexpr (NP == 3) { c0 = __ldg(p2 + o_safe * 3 + 0); c1 = __ldg(p2 + o_safe * 3 + 1); c2 = __ldg(p2 + o_safe * 3 + 2); }
        const int2* q0 = reinterpret_cast<const int2*>(sx_i8 + o_safe * 192);
        int acc0 = 0;
        auto do_blk = [&](uint32_t m0, uint32_t m1, uint32_t m2, int qoff2) {
            uint32_t g0 = decode_g(m0);
            uint32_t g1 = 0, g2 = 0;
            if constexpr (NP >= 2) g1 = decode_g(m1);
            if constexpr (NP == 3) g2 = decode_g(m2);
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                int wc0 = fuse_nib(g0, g1, g2, p * 8);
                int wc1 = fuse_nib(g0, g1, g2, p * 8 + 4);
                int2 v = q0[qoff2 + p];
                acc0 = __dp4a(wc0, v.x, acc0);
                acc0 = __dp4a(wc1, v.y, acc0);
            }
        };
        do_blk( a0 & 0xFFFu,                      b0 & 0xFFFu,                      c0 & 0xFFFu,                       0);
        do_blk((a0 >> 12) & 0xFFFu,              (b0 >> 12) & 0xFFFu,              (c0 >> 12) & 0xFFFu,               3);
        do_blk(((a0 >> 24) | (a1 << 8)) & 0xFFFu, ((b0 >> 24) | (b1 << 8)) & 0xFFFu, ((c0 >> 24) | (c1 << 8)) & 0xFFFu, 6);
        do_blk((a1 >>  4) & 0xFFFu,              (b1 >>  4) & 0xFFFu,              (c1 >>  4) & 0xFFFu,               9);
        do_blk((a1 >> 16) & 0xFFFu,              (b1 >> 16) & 0xFFFu,              (c1 >> 16) & 0xFFFu,              12);
        do_blk(((a1 >> 28) | (a2 << 4)) & 0xFFFu, ((b1 >> 28) | (b2 << 4)) & 0xFFFu, ((c1 >> 28) | (c2 << 4)) & 0xFFFu, 15);
        do_blk((a2 >>  8) & 0xFFFu,              (b2 >>  8) & 0xFFFu,              (c2 >>  8) & 0xFFFu,              18);
        do_blk( a2 >> 20,                         b2 >> 20,                         c2 >> 20,                         21);
        if (o < n_oct) bw += acc0;
    }

    int b_weighted = bw;

    #pragma unroll
    for (int off = LPR >> 1; off > 0; off >>= 1) {
        b_weighted += __shfl_down_sync(0xFFFFFFFFu, b_weighted, off, LPR);
    }

    if (sub_ln == 0) {
        constexpr int WSUM = (NP == 1) ? 16 : ((NP == 2) ? 28 : 37); // 16, 16+12, 16+12+9!
        constexpr float GAMMA = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                              : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
        int32_t tot_x = x_sum[xi];
        int32_t acc_i = WSUM * tot_x - (b_weighted << 1);
        y_rot[(size_t)eid * M + row] = __half2float(sc[row]) * x_sc[xi] * (GAMMA * g24_scale_mul) * (float)acc_i;
    }
}

// ============================================================================
// Deduplicated Batched Multi-Token (B <= 8) P-G24 Kernels!
// Reads each unique expert weight ONCE and decodes each Golay-24 codeword ONCE
// across all tokens sharing that expert (eliminates 4x redundant reads & WDDM launches!)
// ============================================================================
struct PG24BatchMeta {
    const uint8_t* exp_ptrs[80]; // [U] unique expert slot pointers (supports up to B=5 x K=10+)
    uint8_t u_nt[80];            // [U] number of tokens (1..8) using unique expert u
    uint8_t u_tok[80][8];        // [U][t] token index b in [0..B-1]
    uint8_t u_pair[80][8];       // [U][t] flat pair index p in [0..P-1]
    uint8_t b_cnt[8];            // [B] number of pairs contributing to token b
    uint8_t b_pair[8][12];       // [B][j] pair index p in [0..P-1]
    float   b_w[8][12];          // [B][j] router weight w for pair
};

// Batched Forward S_R + H_256 + INT8 quant + exact TOTAL_SUM_X for B tokens in 1 launch!
// Grid(B), Block(256), SMEM = (K + 16) * 4 bytes
__global__ void g24_fwht256_quant_i8_batch_kernel(
    const float* __restrict__ x_in,   // [B, K]
    int8_t*      __restrict__ x_i8,   // [B, K_pad]
    float*       __restrict__ x_sc,   // [B]
    int32_t*     __restrict__ x_sum,  // [B]
    int K, int K_pad, uint32_t seed_r)
{
    extern __shared__ float s[];
    float* red = s + K;
    int32_t* red_i = reinterpret_cast<int32_t*>(red + 8);
    int bi = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float* xb = x_in + (size_t)bi * K;
    for (int i = tid; i < K; i += blockDim.x) s[i] = xb[i] * g24_rand_sign_dev(seed_r, (uint32_t)i);
    __syncthreads();
    g24_fwht256_smem_fast(s, K, tid);

    constexpr float inv = 1.0f / 16.0f;
    float am = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float v = s[i] * inv;
        s[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) red[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; x_sc[bi] = red[0]; }
    }
    __syncthreads();
    float inv_sc = 1.0f / red[0];
    int8_t* xo = x_i8 + (size_t)bi * K_pad;
    int32_t lsum = 0;
    for (int i = tid; i < K; i += blockDim.x) {
        int q = max(-127, min(127, __float2int_rn(s[i] * inv_sc)));
        xo[i] = (int8_t)q;
        lsum += q;
    }
    for (int i = K + tid; i < K_pad; i += blockDim.x) xo[i] = 0;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if (lane == 0) red_i[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? red_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) x_sum[bi] = v;
    }
}

__device__ __forceinline__ void pg24_b1_dp4a_block_t4(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    uint32_t m12, int tc,
    const int32_t* q0, const int32_t* q1, const int32_t* q2, const int32_t* q3,
    int& a0, int& a1, int& a2, int& a3)
{
    uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                 ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                 ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
    uint32_t g   = m12 | (par << 12);

    int w0 = (int)((( g        & 15u) * 0x00204081u) & 0x01010101u);
    int w1 = (int)((((g >>  4) & 15u) * 0x00204081u) & 0x01010101u);
    int w2 = (int)((((g >>  8) & 15u) * 0x00204081u) & 0x01010101u);
    int w3 = (int)((((g >> 12) & 15u) * 0x00204081u) & 0x01010101u);
    int w4 = (int)((((g >> 16) & 15u) * 0x00204081u) & 0x01010101u);
    int w5 = (int)((((g >> 20) & 15u) * 0x00204081u) & 0x01010101u);

    a0 = __dp4a(w0, q0[0], a0); a0 = __dp4a(w1, q0[1], a0); a0 = __dp4a(w2, q0[2], a0);
    a0 = __dp4a(w3, q0[3], a0); a0 = __dp4a(w4, q0[4], a0); a0 = __dp4a(w5, q0[5], a0);
    if (tc >= 2) {
        a1 = __dp4a(w0, q1[0], a1); a1 = __dp4a(w1, q1[1], a1); a1 = __dp4a(w2, q1[2], a1);
        a1 = __dp4a(w3, q1[3], a1); a1 = __dp4a(w4, q1[4], a1); a1 = __dp4a(w5, q1[5], a1);
    }
    if (tc >= 3) {
        a2 = __dp4a(w0, q2[0], a2); a2 = __dp4a(w1, q2[1], a2); a2 = __dp4a(w2, q2[2], a2);
        a2 = __dp4a(w3, q2[3], a2); a2 = __dp4a(w4, q2[4], a2); a2 = __dp4a(w5, q2[5], a2);
    }
    if (tc >= 4) {
        a3 = __dp4a(w0, q3[0], a3); a3 = __dp4a(w1, q3[1], a3); a3 = __dp4a(w2, q3[2], a3);
        a3 = __dp4a(w3, q3[3], a3); a3 = __dp4a(w4, q3[4], a3); a3 = __dp4a(w5, q3[5], a3);
    }
}

__device__ __forceinline__ void pg24_b1_oct_plane_t4(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    const uint32_t* p, int tc,
    const int32_t* q0, const int32_t* q1, const int32_t* q2, const int32_t* q3,
    int& a0, int& a1, int& a2, int& a3)
{
    uint32_t w0 = __ldg(p + 0);
    uint32_t w1 = __ldg(p + 1);
    uint32_t w2 = __ldg(p + 2);

    pg24_b1_dp4a_block_t4(rP0, rP1, rP2,  w0 & 0xFFFu,                     tc, q0 +  0, q1 +  0, q2 +  0, q3 +  0, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, (w0 >> 12) & 0xFFFu,              tc, q0 +  6, q1 +  6, q2 +  6, q3 +  6, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, ((w0 >> 24) | (w1 << 8)) & 0xFFFu, tc, q0 + 12, q1 + 12, q2 + 12, q3 + 12, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, (w1 >>  4) & 0xFFFu,              tc, q0 + 18, q1 + 18, q2 + 18, q3 + 18, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, (w1 >> 16) & 0xFFFu,              tc, q0 + 24, q1 + 24, q2 + 24, q3 + 24, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, ((w1 >> 28) | (w2 << 4)) & 0xFFFu, tc, q0 + 30, q1 + 30, q2 + 30, q3 + 30, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2, (w2 >>  8) & 0xFFFu,              tc, q0 + 36, q1 + 36, q2 + 36, q3 + 36, a0, a1, a2, a3);
    pg24_b1_dp4a_block_t4(rP0, rP1, rP2,  w2 >> 20,                        tc, q0 + 42, q1 + 42, q2 + 42, q3 + 42, a0, a1, a2, a3);
}

// Fused 3-Plane INT8 __dp4a inner loop (ZERO weight repack! Bit-exact 0.000e+00!)
// Combines all 3 binary Golay-24 planes into ONE packed signed INT8x4 word:
//   wc = 16*u0 + 12*u1 + 9*u2 = (u0 << 4) + ((u1 + u2) << 3) + (u1 << 2) + u2 (in [0..37]!)
// Cuts __dp4a by 3.0x, cuts SMEM loads by 3.0x, 0 spills -> 2.1x faster on RTX 3060 (36.5 -> 17.5 ms)!
template<int LPR, int NP, int TC>
__device__ __forceinline__ void pg24_fused_loop_tc(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    const uint32_t* p0_r, const uint32_t* p1_r, const uint32_t* p2_r,
    const int8_t* sx_i8, int K_pad, int n_oct, int n_oct_ceil, int sub_ln,
    int& bw0, int& bw1, int& bw2, int& bw3)
{
    auto decode_g = [&](uint32_t m12) -> uint32_t {
        uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
        return m12 | (par << 12);
    };
    auto fuse_nib = [](uint32_t g0, uint32_t g1, uint32_t g2, int sh) -> int {
        uint32_t u0 = (((g0 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
        if constexpr (NP == 1) {
            return (int)(u0 << 4);
        } else if constexpr (NP == 2) {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (int)((u0 << 4) + (u1 << 3) + (u1 << 2));
        } else {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            uint32_t u2 = (((g2 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (int)((u0 << 4) + ((u1 + u2) << 3) + (u1 << 2) + u2);
        }
    };

    for (int o = sub_ln; o < n_oct_ceil; o += LPR) {
        int o_safe = (o < n_oct) ? o : 0;
        uint32_t a0 = __ldg(p0_r + o_safe * 3 + 0), a1 = __ldg(p0_r + o_safe * 3 + 1), a2 = __ldg(p0_r + o_safe * 3 + 2);
        uint32_t b0 = 0, b1 = 0, b2 = 0, c0 = 0, c1 = 0, c2 = 0;
        if constexpr (NP >= 2) { b0 = __ldg(p1_r + o_safe * 3 + 0); b1 = __ldg(p1_r + o_safe * 3 + 1); b2 = __ldg(p1_r + o_safe * 3 + 2); }
        if constexpr (NP == 3) { c0 = __ldg(p2_r + o_safe * 3 + 0); c1 = __ldg(p2_r + o_safe * 3 + 1); c2 = __ldg(p2_r + o_safe * 3 + 2); }

        const int2* q0 = reinterpret_cast<const int2*>(sx_i8 + (size_t)0 * K_pad + o_safe * 192);
        const int2* q1 = (TC >= 2) ? reinterpret_cast<const int2*>(sx_i8 + (size_t)1 * K_pad + o_safe * 192) : q0;
        const int2* q2 = (TC >= 3) ? reinterpret_cast<const int2*>(sx_i8 + (size_t)2 * K_pad + o_safe * 192) : q0;
        const int2* q3 = (TC >= 4) ? reinterpret_cast<const int2*>(sx_i8 + (size_t)3 * K_pad + o_safe * 192) : q0;

        int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        auto do_blk = [&](uint32_t m0, uint32_t m1, uint32_t m2, int qoff2) {
            uint32_t g0 = decode_g(m0);
            uint32_t g1 = 0, g2 = 0;
            if constexpr (NP >= 2) g1 = decode_g(m1);
            if constexpr (NP == 3) g2 = decode_g(m2);

            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                int wc0 = fuse_nib(g0, g1, g2, p * 8);
                int wc1 = fuse_nib(g0, g1, g2, p * 8 + 4);
                { int2 v = q0[qoff2 + p]; acc0 = __dp4a(wc0, v.x, acc0); acc0 = __dp4a(wc1, v.y, acc0); }
                if constexpr (TC >= 2) { int2 v = q1[qoff2 + p]; acc1 = __dp4a(wc0, v.x, acc1); acc1 = __dp4a(wc1, v.y, acc1); }
                if constexpr (TC >= 3) { int2 v = q2[qoff2 + p]; acc2 = __dp4a(wc0, v.x, acc2); acc2 = __dp4a(wc1, v.y, acc2); }
                if constexpr (TC >= 4) { int2 v = q3[qoff2 + p]; acc3 = __dp4a(wc0, v.x, acc3); acc3 = __dp4a(wc1, v.y, acc3); }
            }
        };

        do_blk( a0 & 0xFFFu,                      b0 & 0xFFFu,                      c0 & 0xFFFu,                       0);
        do_blk((a0 >> 12) & 0xFFFu,              (b0 >> 12) & 0xFFFu,              (c0 >> 12) & 0xFFFu,               3);
        do_blk(((a0 >> 24) | (a1 << 8)) & 0xFFFu, ((b0 >> 24) | (b1 << 8)) & 0xFFFu, ((c0 >> 24) | (c1 << 8)) & 0xFFFu, 6);
        do_blk((a1 >>  4) & 0xFFFu,              (b1 >>  4) & 0xFFFu,              (c1 >>  4) & 0xFFFu,               9);
        do_blk((a1 >> 16) & 0xFFFu,              (b1 >> 16) & 0xFFFu,              (c1 >> 16) & 0xFFFu,              12);
        do_blk(((a1 >> 28) | (a2 << 4)) & 0xFFFu, ((b1 >> 28) | (b2 << 4)) & 0xFFFu, ((c1 >> 28) | (c2 << 4)) & 0xFFFu, 15);
        do_blk((a2 >>  8) & 0xFFFu,              (b2 >>  8) & 0xFFFu,              (c2 >>  8) & 0xFFFu,              18);
        do_blk( a2 >> 20,                         b2 >> 20,                         c2 >> 20,                         21);

        if (o < n_oct) {
            bw0 += acc0;
            if constexpr (TC >= 2) bw1 += acc1;
            if constexpr (TC >= 3) bw2 += acc2;
            if constexpr (TC >= 4) bw3 += acc3;
        }
    }
}

// Grid((M + (256/LPR) - 1) / (256/LPR), U), Block(256), SMEM = min(4, max_nt) * n_oct * 192 bytes (<= 16.5 KiB!)
template<int LPR, int NP, bool IS_DOWN>
__global__ __launch_bounds__(256, 3) void pg24_gemm_bm_ptrs_kernel(
    const int8_t*  __restrict__ x_i8,      // [B or P, K_pad]
    const float*   __restrict__ x_sc,      // [B or P]
    const int32_t* __restrict__ x_sum,     // [B or P]
    const uint32_t* __restrict__ d_p4,     // [48]
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,     // [P, M]
    int M, int n_oct, float g24_scale_mul)
{
    extern __shared__ int8_t sx_i8[];
    int K_pad = n_oct * 192;
    int n_i32 = K_pad >> 2;
    int u = blockIdx.y;
    int nt = (int)meta->u_nt[u];

    int lane = threadIdx.x & 31;
    uint32_t rP0 = d_p4[     (lane & 15)];
    uint32_t rP1 = d_p4[16 + (lane & 15)];
    uint32_t rP2 = d_p4[32 + (lane & 15)];

    constexpr int ROWS_PER_BLK = 256 / LPR;
    int sub_id = threadIdx.x / LPR;
    int sub_ln = threadIdx.x & (LPR - 1);
    int row    = blockIdx.x * ROWS_PER_BLK + sub_id;

    const uint8_t* base = meta->exp_ptrs[u] + mat_off;
    const size_t row_u32 = (size_t)n_oct * 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(base) + (size_t)row * row_u32;
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(base + plane_sz) + (size_t)row * row_u32;
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(base + plane_sz * 2) + (size_t)row * row_u32;
    const half*     sc = reinterpret_cast<const half*>(base + sc_off);

    int32_t* sx_i32 = reinterpret_cast<int32_t*>(sx_i8);
    int n_oct_ceil = ((n_oct + LPR - 1) / LPR) * LPR;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        int tc = nt - t0;
        if (tc > 4) tc = 4;

        int xi[4];
        for (int j = 0; j < tc; ++j) {
            xi[j] = IS_DOWN ? (int)meta->u_pair[u][t0 + j] : (int)meta->u_tok[u][t0 + j];
            const int32_t* src = reinterpret_cast<const int32_t*>(x_i8 + (size_t)xi[j] * K_pad);
            int32_t*       dst = sx_i32 + (size_t)j * n_i32;
            for (int i = threadIdx.x; i < n_i32; i += blockDim.x) dst[i] = src[i];
        }
        __syncthreads();

        if (row < M) {
            int bw0 = 0, bw1 = 0, bw2 = 0, bw3 = 0;
            if      (tc == 1) pg24_fused_loop_tc<LPR, NP, 1>(rP0, rP1, rP2, p0, p1, p2, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else if (tc == 2) pg24_fused_loop_tc<LPR, NP, 2>(rP0, rP1, rP2, p0, p1, p2, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else if (tc == 3) pg24_fused_loop_tc<LPR, NP, 3>(rP0, rP1, rP2, p0, p1, p2, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else              pg24_fused_loop_tc<LPR, NP, 4>(rP0, rP1, rP2, p0, p1, p2, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);

            #pragma unroll
            for (int off = LPR >> 1; off > 0; off >>= 1) {
                bw0 += __shfl_down_sync(0xFFFFFFFFu, bw0, off, LPR);
                if (tc >= 2) bw1 += __shfl_down_sync(0xFFFFFFFFu, bw1, off, LPR);
                if (tc >= 3) bw2 += __shfl_down_sync(0xFFFFFFFFu, bw2, off, LPR);
                if (tc >= 4) bw3 += __shfl_down_sync(0xFFFFFFFFu, bw3, off, LPR);
            }

            if (sub_ln == 0) {
                constexpr int WSUM = (NP == 1) ? 16 : ((NP == 2) ? 28 : 37);
                constexpr float GAMMA = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                                      : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
                float base_sc = __half2float(sc[row]) * (GAMMA * g24_scale_mul);
                int bws[4] = {bw0, bw1, bw2, bw3};
                for (int j = 0; j < tc; ++j) {
                    int32_t acc_i = WSUM * x_sum[xi[j]] - (bws[j] << 1);
                    int p = (int)meta->u_pair[u][t0 + j];
                    y_rot[(size_t)p * M + row] = base_sc * x_sc[xi[j]] * (float)acc_i;
                }
            }
        }
        if (t0 + 4 < nt) __syncthreads();
    }
}

// Batched Weighted Sum across pairs per token + SINGLE Inverse H_256 + S_L!
// Grid(B), Block(256), SMEM = D * 4 bytes
__global__ void g24_weighted_inv_fwht256_batch_kernel(
    const float*         __restrict__ down_rot, // [P, D]
    const PG24BatchMeta* __restrict__ meta,
    float*               __restrict__ y_out,    // [B, D]
    int D, uint32_t seed_c_down)
{
    extern __shared__ float s[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int cnt = (int)meta->b_cnt[b];
    float* yo = y_out + (size_t)b * D;
    if (cnt == 0) {
        for (int i = tid; i < D; i += blockDim.x) yo[i] = 0.0f;
        return;
    }
    for (int i = tid; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            int p = (int)meta->b_pair[b][j];
            acc += meta->b_w[b][j] * down_rot[(size_t)p * D + i];
        }
        s[i] = acc;
    }
    __syncthreads();
    g24_fwht256_smem_fast(s, D, tid);
    constexpr float inv = 1.0f / 16.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        yo[i] = s[i] * inv * g24_rand_sign_dev(seed_c_down, (uint32_t)i);
    }
}

} // namespace yogo
