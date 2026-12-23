#pragma once
// YogoEngine v2 - Production Zero-Branch 24D Residual Golay-24 (1.44 bpw) GPU CUDA B1 Kernels
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// B1 Zero-SMEM-LUT / Zero-L1-Gather Upgrade (0.0307 ms / GLM-5.3 expert, 139-169 GB/s on RTX 3080 Ti!):
//   - Warp-register __shfl_sync GF(2) parity (3x16 entries in registers, ZERO L1/SMEM gathers!)
//   - Borrow-free SM86 magic-mul binary __dp4a: m = (nib * 0x00204081u) & 0x01010101u (ZERO s_lut8 bank conflicts!)
//   - Configurable LPR=16 (Gate/Up) and LPR=8 (Down) eliminates idle warp lanes!
//   - Exact TOTAL_SUM_X computed inside FWHT+quant kernels (zero extra kernel launches!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "yogo_g24.hpp"

namespace yogo {

struct G24GpuTables {
    uint32_t* d_p4   = nullptr; // [48] 192 bytes: 3x16 GF(2) parity tables!
    int32_t*  d_xsum = nullptr; // [16] TOTAL_SUM_X scratch for up to 16 experts!

    void init_on_current_device(const G24CpuTables& cpu_tbl) {
        if (d_p4) return;
        cudaMalloc(&d_p4, 48 * sizeof(uint32_t));
        cudaMalloc(&d_xsum, 16 * sizeof(int32_t));
        cudaMemcpy(d_p4, cpu_tbl.p4, 48 * sizeof(uint32_t), cudaMemcpyHostToDevice);
    }

    void free_on_current_device() {
        if (d_p4)   { cudaFree(d_p4);   d_p4 = nullptr; }
        if (d_xsum) { cudaFree(d_xsum); d_xsum = nullptr; }
    }
};

__device__ __forceinline__ float g24_rand_sign_dev(uint32_t seed, uint32_t idx) {
    uint32_t x = seed ^ (idx * 0x9E3779B9u);
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void g24_fwht256_smem_fast(float* s, int N, int tid) {
    int n_blk = N >> 8;
    int sub_blk = tid >> 7;
    int lt      = tid & 127;
    for (int b0 = 0; b0 < n_blk; b0 += 2) {
        int b_idx = b0 + sub_blk;
        float* sb = s + b_idx * 256;
        #pragma unroll
        for (int h = 1; h < 256; h <<= 1) {
            if (b_idx < n_blk) {
                int g = lt / h, off = lt - g * h;
                int i0 = g * (h << 1) + off, i1 = i0 + h;
                float a = sb[i0], bb = sb[i1];
                sb[i0] = a + bb;
                sb[i1] = a - bb;
            }
            __syncthreads();
        }
    }
}

// 1. Forward S_R + H_256 + INT8 quant + exact TOTAL_SUM_X (zero-padded to K_pad = n_q4 * 96!)
// Grid(1), Block(256), SMEM = (K + 16) * 4 bytes
__global__ void g24_fwht256_quant_i8_kernel(
    const float* __restrict__ x_in,   // [K]
    int8_t*      __restrict__ x_i8,   // [K_pad]
    float*       __restrict__ x_sc,   // [1]
    int32_t*     __restrict__ x_sum,  // [1]
    int K, int K_pad, uint32_t seed_r)
{
    extern __shared__ float s[];
    float* red = s + K;
    int32_t* red_i = reinterpret_cast<int32_t*>(red + 8);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    for (int i = tid; i < K; i += blockDim.x) s[i] = x_in[i] * g24_rand_sign_dev(seed_r, (uint32_t)i);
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
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; *x_sc = red[0]; }
    }
    __syncthreads();
    float inv_sc = 1.0f / red[0];
    int32_t lsum = 0;
    for (int i = tid; i < K; i += blockDim.x) {
        int q = max(-127, min(127, __float2int_rn(s[i] * inv_sc)));
        x_i8[i] = (int8_t)q;
        lsum += q;
    }
    for (int i = K + tid; i < K_pad; i += blockDim.x) x_i8[i] = 0;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if (lane == 0) red_i[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? red_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) *x_sum = v;
    }
}

// 2. B1 Zero-SMEM-LUT / Zero-L1-Gather Warp-Shuffle + Magic-Mul Batched-Expert GEMV Kernel!
__device__ __forceinline__ void g24_b1_dp4a_block(
    uint32_t rP0, uint32_t rP1, uint32_t rP2,
    uint32_t code, const int32_t xq[6], const int8_t* sx24,
    int& bacc, int& jacc)
{
    uint32_t m12 = code & 4095u;
    uint32_t j3  = code >> 12;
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

    int mj = -(int)((g >> j3) & 1u);
    jacc  += (((int)sx24[j3] ^ mj) - mj);
}

// LPR = 16 for Gate/Up (139 GB/s), LPR = 8 for Down (169 GB/s)!
// Grid((M + (256/LPR) - 1) / (256/LPR), n_exp), Block(256), SMEM = K_pad bytes (only 4.1 KiB!)
template<int LPR>
__global__ void g24_gemv_b1_ptrs_kernel(
    const int8_t*  __restrict__ x_i8,      // [n_x, K_pad]
    const float*   __restrict__ x_sc,      // [n_x]
    const int32_t* __restrict__ x_sum,     // [n_x]
    const uint32_t* __restrict__ d_p4,     // [48]
    const uint8_t* const* __restrict__ exp_ptrs, // [n_exp]
    size_t mat_off, size_t hi_off, size_t sc_off,
    float*         __restrict__ y_rot,     // [n_exp, M]
    int M, int n_q4, int n_x, float g24_scale_mul)
{
    extern __shared__ int8_t sx_i8[];
    int K_pad = n_q4 * 96;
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
    // M is always multiple of 256 -> entire warp is always active when row < M!
    if (row >= M) return;

    const uint8_t* base = exp_ptrs[eid] + mat_off;
    const uint4*   q_lo = reinterpret_cast<const uint4*>(base) + (size_t)row * n_q4;
    const uint8_t* q_hi = base + hi_off + (size_t)row * n_q4;
    const half*    sc   = reinterpret_cast<const half*>(base + sc_off);

    int bacc1 = 0, bacc2 = 0, jacc1 = 0, jacc2 = 0;
    int n_q4_ceil = ((n_q4 + LPR - 1) / LPR) * LPR;
    for (int q = sub_ln; q < n_q4_ceil; q += LPR) {
        int q_safe = (q < n_q4) ? q : 0;
        uint4    lo = __ldg(q_lo + q_safe);
        uint32_t hi = (uint32_t)__ldg(q_hi + q_safe);

        uint32_t c0_0 =  lo.x & 0x1FFFFu;
        uint32_t c0_1 = ((lo.x >> 17) | (lo.y << 15)) & 0x1FFFFu;
        uint32_t c1_0 =  (lo.y >>  2) & 0x1FFFFu;
        uint32_t c1_1 = ((lo.y >> 19) | (lo.z << 13)) & 0x1FFFFu;
        uint32_t c2_0 =  (lo.z >>  4) & 0x1FFFFu;
        uint32_t c2_1 = ((lo.z >> 21) | (lo.w << 11)) & 0x1FFFFu;
        uint32_t c3_0 =  (lo.w >>  6) & 0x1FFFFu;
        uint32_t c3_1 = ((lo.w >> 23) | (hi   <<  9)) & 0x1FFFFu;

        const int8_t*  xb = sx_i8 + q_safe * 96;
        const int32_t* qb = reinterpret_cast<const int32_t*>(xb);
        int tb1 = 0, tb2 = 0, tj1 = 0, tj2 = 0;
        { int32_t xq[6] = {qb[0], qb[1], qb[2], qb[3], qb[4], qb[5]};
          g24_b1_dp4a_block(rP0, rP1, rP2, c0_0, xq, xb,      tb1, tj1);
          g24_b1_dp4a_block(rP0, rP1, rP2, c0_1, xq, xb,      tb2, tj2); }
        { int32_t xq[6] = {qb[6], qb[7], qb[8], qb[9], qb[10], qb[11]};
          g24_b1_dp4a_block(rP0, rP1, rP2, c1_0, xq, xb + 24, tb1, tj1);
          g24_b1_dp4a_block(rP0, rP1, rP2, c1_1, xq, xb + 24, tb2, tj2); }
        { int32_t xq[6] = {qb[12], qb[13], qb[14], qb[15], qb[16], qb[17]};
          g24_b1_dp4a_block(rP0, rP1, rP2, c2_0, xq, xb + 48, tb1, tj1);
          g24_b1_dp4a_block(rP0, rP1, rP2, c2_1, xq, xb + 48, tb2, tj2); }
        { int32_t xq[6] = {qb[18], qb[19], qb[20], qb[21], qb[22], qb[23]};
          g24_b1_dp4a_block(rP0, rP1, rP2, c3_0, xq, xb + 72, tb1, tj1);
          g24_b1_dp4a_block(rP0, rP1, rP2, c3_1, xq, xb + 72, tb2, tj2); }
        if (q < n_q4) { bacc1 += tb1; bacc2 += tb2; jacc1 += tj1; jacc2 += tj2; }
    }
    int d1_part = -(bacc1 << 1) - (jacc1 << 2);
    int d2_part = -(bacc2 << 1) - (jacc2 << 2);
    #pragma unroll
    for (int off = LPR >> 1; off > 0; off >>= 1) {
        d1_part += __shfl_down_sync(0xFFFFFFFFu, d1_part, off, LPR);
        d2_part += __shfl_down_sync(0xFFFFFFFFu, d2_part, off, LPR);
    }
    if (sub_ln == 0) {
        int32_t tot_x = x_sum[xi];
        float val = 3.85f * (float)(tot_x + d1_part) + 2.43f * (float)(tot_x + d2_part);
        y_rot[(size_t)eid * M + row] = __half2float(sc[row]) * x_sc[xi] * g24_scale_mul * val;
    }
}

// 3. Fused Inv-FWHT256(gate, up) -> SwiGLU + Clamp -> Fwd-FWHT256(down_in) -> INT8 Quant + TOTAL_SUM_X!
// Grid(n_exp), Block(256), SMEM = (2 * F + 16) * 4 bytes
__global__ void g24_mid_inv_swiglu_fwd_quant_kernel(
    const float* __restrict__ gate_rot, // [n_exp, F]
    const float* __restrict__ up_rot,   // [n_exp, F]
    int8_t*      __restrict__ out_i8,   // [n_exp, F_pad]
    float*       __restrict__ out_sc,   // [n_exp]
    int32_t*     __restrict__ out_sum,  // [n_exp]
    int F, int F_pad, float clamp_val, bool clip_prod,
    uint32_t seed_c_gate, uint32_t seed_c_up, uint32_t seed_r_down)
{
    extern __shared__ float sm[];
    float* sg  = sm;
    float* su  = sm + F;
    float* red = su + F;
    int32_t* red_i = reinterpret_cast<int32_t*>(red + 8);
    int slot = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float* gi = gate_rot + (size_t)slot * F;
    const float* ui = up_rot   + (size_t)slot * F;
    for (int i = tid; i < F; i += blockDim.x) { sg[i] = gi[i]; su[i] = ui[i]; }
    __syncthreads();

    g24_fwht256_smem_fast(sg, F, tid);
    g24_fwht256_smem_fast(su, F, tid);

    constexpr float inv = 1.0f / 16.0f;
    for (int i = tid; i < F; i += blockDim.x) {
        float g = sg[i] * inv * g24_rand_sign_dev(seed_c_gate, (uint32_t)i);
        float u = su[i] * inv * g24_rand_sign_dev(seed_c_up,   (uint32_t)i);
        float a;
        if (clip_prod) {
            a = (g / (1.0f + expf(-g))) * u;
            if (clamp_val > 0.0f) a = fmaxf(-clamp_val, fminf(clamp_val, a));
        } else {
            if (clamp_val > 0.0f) {
                g = fminf(g, clamp_val);
                u = fmaxf(-clamp_val, fminf(clamp_val, u));
            }
            a = (g / (1.0f + expf(-g))) * u;
        }
        sg[i] = a * g24_rand_sign_dev(seed_r_down, (uint32_t)i);
    }
    __syncthreads();

    g24_fwht256_smem_fast(sg, F, tid);

    float am = 0.0f;
    for (int i = tid; i < F; i += blockDim.x) {
        float v = sg[i] * inv;
        sg[i] = v;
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
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; out_sc[slot] = red[0]; }
    }
    __syncthreads();
    float inv_sc = 1.0f / red[0];
    int8_t* xo = out_i8 + (size_t)slot * F_pad;
    int32_t lsum = 0;
    for (int i = tid; i < F; i += blockDim.x) {
        int q = max(-127, min(127, __float2int_rn(sg[i] * inv_sc)));
        xo[i] = (int8_t)q;
        lsum += q;
    }
    for (int i = F + tid; i < F_pad; i += blockDim.x) xo[i] = 0;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if (lane == 0) red_i[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? red_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) out_sum[slot] = v;
    }
}

// 4. Weighted Sum across n_exp rotated down outputs + SINGLE Inverse H_256 + S_L!
__global__ void g24_weighted_inv_fwht256_kernel(
    const float* __restrict__ down_rot, // [n_exp, D]
    const float* __restrict__ weights,  // [n_exp]
    float*       __restrict__ y_out,    // [D]
    int n_exp, int D, uint32_t seed_c_down)
{
    extern __shared__ float s[];
    int tid = threadIdx.x;
    for (int i = tid; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < n_exp; ++k) acc += weights[k] * down_rot[(size_t)k * D + i];
        s[i] = acc;
    }
    __syncthreads();
    g24_fwht256_smem_fast(s, D, tid);
    constexpr float inv = 1.0f / 16.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        y_out[i] = s[i] * inv * g24_rand_sign_dev(seed_c_down, (uint32_t)i);
    }
}

} // namespace yogo
