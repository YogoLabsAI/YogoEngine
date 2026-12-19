#pragma once
// YogoEngine — Fused YogoLattice E8-16bit MoE Super-Kernels (sm_86)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include "kernels_dense.cuh"
#include "yogo_e8_table.h"

namespace yogo {

__constant__ uint64_t c_yogo_e8_u8[512];

// ============================================================================
// 1. Router Top-K (512 experts, sigmoid, top-10, normalize + scale 3.16) — Warp-Parallel!
// ============================================================================
// Grid(1), Block(256)
__global__ void router_topk10_sigmoid_kernel(
    const float* __restrict__ logits,     // [512]
    const float* __restrict__ probs_bias, // [512] or nullptr
    int32_t*     __restrict__ out_ids,    // [10]
    float*       __restrict__ out_weights,// [10]
    int n_expert, int k_used, float scale, bool norm_w
) {
    __shared__ float s_p[512];
    __shared__ float s_sel[512];
    int tid = threadIdx.x;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float p = 1.0f / (1.0f + expf(-logits[i]));
        s_p[i] = p;
        s_sel[i] = probs_bias ? (p + probs_bias[i]) : p;
    }
    __syncthreads();

    // Warp 0 (32 threads) runs 32x faster parallel top-10 selection!
    if (tid < 32) {
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int i = tid; i < n_expert; i += 32) {
                float v = s_sel[i];
                if (v > bv) { bv = v; bi = i; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, o);
                int   oi = __shfl_xor_sync(0xffffffff, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) {
                out_ids[k] = bi;
                out_weights[k] = s_p[bi];
                wsum += s_p[bi];
                s_sel[bi] = -1e30f;
            }
            __syncwarp();
        }
        if (tid == 0) {
            float mul = norm_w ? (scale / fmaxf(wsum, 1e-12f)) : scale;
            for (int k = 0; k < k_used; ++k) {
                out_weights[k] *= mul;
            }
        }
    }
}

// ============================================================================
// 2. FWHT + INT8 Quantization (auto block-256 for K=768, full for K=4096)
// ============================================================================
__device__ __forceinline__ void fwht_shared_inplace(float* s, int N, int tid, int bdim) {
    int half_n = N >> 1;
    int blk_n = ((N & (N - 1)) == 0) ? N : 256;
    for (int log_s = 0; (1 << log_s) < blk_n; ++log_s) {
        int step = 1 << log_s;
        int mask = step - 1;
        for (int p = tid; p < half_n; p += bdim) {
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
    for (int i = tid; i < N; i += bdim) s[i] *= inv_sq;
    __syncthreads();
}

// Grid(n_vecs), Block(256), smem = (K + 8) * sizeof(float)
__global__ void e8_fwht_quant_kernel(
    const float* __restrict__ x_in,
    int8_t*      __restrict__ x_rot_i8,
    float*       __restrict__ out_scales,
    int K
) {
    extern __shared__ float s[];
    float* red = s + K;
    int bidx = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* xi = x_in + (size_t)bidx * K;
    int8_t* xo = x_rot_i8 + (size_t)bidx * K;

    for (int i = tid; i < K; i += blockDim.x) s[i] = xi[i];
    __syncthreads();
    fwht_shared_inplace(s, K, tid, blockDim.x);

    float am = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) am = fmaxf(am, fabsf(s[i]));
    am = warp_max_all(am);
    if (lane == 0) red[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = warp_max_all(v);
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; out_scales[bidx] = red[0]; }
    }
    __syncthreads();

    float inv_sc = 1.0f / red[0];
    for (int i = tid; i < K; i += blockDim.x) {
        int q = __float2int_rn(s[i] * inv_sc);
        xo[i] = (int8_t)max(-127, min(127, q));
    }
}

// ============================================================================
// 3. Branchless SWAR E8-16bit __dp4a GEMV with 4 KB __shared__ Table
// ============================================================================
__device__ __forceinline__ int32_t e8_dp4a_16w_smem(
    uint32_t packed_two_u16, int32_t x0, int32_t x1, int32_t x2, int32_t x3,
    const uint64_t* __restrict__ s_e8
) {
    uint32_t c0 = packed_two_u16 & 0xFFFFu;
    uint32_t c1 = packed_two_u16 >> 16;

    uint64_t u0 = s_e8[c0 & 0x1FFu];
    uint32_t u0_lo = (uint32_t)u0;
    uint32_t u0_hi_raw = (uint32_t)(u0 >> 32);
    uint32_t par0 = u0_hi_raw >> 31;
    uint32_t u0_hi = u0_hi_raw & 0x7FFFFFFFu;
    uint32_t s0_7 = (c0 >> 9) & 0x7Fu;
    uint32_t s0_8 = s0_7 | ((((__popc(s0_7) ^ par0) & 1u)) << 7);
    uint32_t t0_lo = ((s0_8 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t t0_hi = ((s0_8 >> 4)   * 0x00204081u) & 0x01010101u;
    int32_t w0_lo = (int32_t)((u0_lo ^ (t0_lo * 0xFFu)) + t0_lo);
    int32_t w0_hi = (int32_t)((u0_hi ^ (t0_hi * 0xFFu)) + t0_hi);

    uint64_t u1 = s_e8[c1 & 0x1FFu];
    uint32_t u1_lo = (uint32_t)u1;
    uint32_t u1_hi_raw = (uint32_t)(u1 >> 32);
    uint32_t par1 = u1_hi_raw >> 31;
    uint32_t u1_hi = u1_hi_raw & 0x7FFFFFFFu;
    uint32_t s1_7 = (c1 >> 9) & 0x7Fu;
    uint32_t s1_8 = s1_7 | ((((__popc(s1_7) ^ par1) & 1u)) << 7);
    uint32_t t1_lo = ((s1_8 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t t1_hi = ((s1_8 >> 4)   * 0x00204081u) & 0x01010101u;
    int32_t w1_lo = (int32_t)((u1_lo ^ (t1_lo * 0xFFu)) + t1_lo);
    int32_t w1_hi = (int32_t)((u1_hi ^ (t1_hi * 0xFFu)) + t1_hi);

    int32_t acc = __dp4a(w0_lo, x0, 0);
    acc = __dp4a(w0_hi, x1, acc);
    acc = __dp4a(w1_lo, x2, acc);
    acc = __dp4a(w1_hi, x3, acc);
    return acc;
}

// Grid((M + 15) / 16, n_ids), Block(128), smem = (K/4)*4 + 512*8 bytes
// Processes 16 rows per block -> 4x less s_e8 & sx shared-memory load overhead!
// For K <= 1024 (e.g. up_exps K=768, nb2=12), uses 16-thread half-warps -> 2x higher lane utilization!
__global__ void e8_gemv_shared_kernel(
    const int8_t*  __restrict__ x_rot_i8, // [n_y_rows, K]
    const float*   __restrict__ x_scales, // [n_y_rows]
    const uint4*   __restrict__ w_q0,     // [E, M, K/64] (each uint4 = 8 uint16_t = 64 weights)
    const half*    __restrict__ w_s256,   // [E, M, K/256]
    const int32_t* __restrict__ exp_ids,  // [n_ids]
    float*         __restrict__ y_rot,    // [n_ids, M]
    int M, int K, int n_y_rows
) {
    extern __shared__ int32_t sx_raw[];
    int K4 = K >> 2;
    int32_t* sx = sx_raw;
    uint64_t* s_e8 = reinterpret_cast<uint64_t*>(sx_raw + K4);

    // Load 4 KB E8 table into shared memory with precomputed parity packed in bit 63!
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        uint64_t u = c_yogo_e8_u8[i];
        uint32_t lo = (uint32_t)u, hi = (uint32_t)(u >> 32);
        int s = __dp4a((int32_t)lo, 0x01010101, 0) + __dp4a((int32_t)hi, 0x01010101, 0);
        s_e8[i] = u | ((uint64_t)((s >> 1) & 1) << 63);
    }

    int slot = blockIdx.y;
    int y_idx = (n_y_rows == 1) ? 0 : slot;
    const int32_t* xi32 = reinterpret_cast<const int32_t*>(x_rot_i8 + (size_t)y_idx * K);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) sx[i] = xi32[i];
    __syncthreads();

    int e = exp_ids[slot];
    int nb2 = K >> 6;
    int nb256 = K >> 8;
    float xsc = x_scales[y_idx];
    int row_base = blockIdx.x * 16;

    if (nb2 <= 16) {
        // 16-thread half-warp mode (8 half-warps per block x 2 passes = 16 rows!)
        int hwid = threadIdx.x >> 4; // 0..7
        int hlane = threadIdx.x & 15; // 0..15
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int row = row_base + p * 8 + hwid;
            if (row >= M) break;
            const uint4* row_q = w_q0 + ((size_t)e * M + row) * nb2;
            const half*  row_s = w_s256 + ((size_t)e * M + row) * nb256;
            float acc = 0.0f;
            if (hlane < nb2) {
                uint4 v0 = row_q[hlane];
                int xb0 = hlane << 4;
                int32_t d0 = e8_dp4a_16w_smem(v0.x, sx[xb0+0],  sx[xb0+1],  sx[xb0+2],  sx[xb0+3],  s_e8)
                           + e8_dp4a_16w_smem(v0.y, sx[xb0+4],  sx[xb0+5],  sx[xb0+6],  sx[xb0+7],  s_e8)
                           + e8_dp4a_16w_smem(v0.z, sx[xb0+8],  sx[xb0+9],  sx[xb0+10], sx[xb0+11], s_e8)
                           + e8_dp4a_16w_smem(v0.w, sx[xb0+12], sx[xb0+13], sx[xb0+14], sx[xb0+15], s_e8);
                acc = (float)d0 * __half2float(row_s[hlane >> 2]);
            }
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o, 16);
            if (hlane == 0) y_rot[(size_t)slot * M + row] = acc * xsc;
        }
    } else {
        // 32-thread full-warp mode (4 warps per block x 4 passes = 16 rows!)
        int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int row = row_base + p * 4 + wid;
            if (row >= M) break;
            const uint4* row_q = w_q0 + ((size_t)e * M + row) * nb2;
            const half*  row_s = w_s256 + ((size_t)e * M + row) * nb256;
            float acc = 0.0f;
            for (int b2 = lane; b2 < nb2; b2 += 32) {
                uint4 v0 = row_q[b2];
                int xb0 = b2 << 4;
                int32_t d0 = e8_dp4a_16w_smem(v0.x, sx[xb0+0],  sx[xb0+1],  sx[xb0+2],  sx[xb0+3],  s_e8)
                           + e8_dp4a_16w_smem(v0.y, sx[xb0+4],  sx[xb0+5],  sx[xb0+6],  sx[xb0+7],  s_e8)
                           + e8_dp4a_16w_smem(v0.z, sx[xb0+8],  sx[xb0+9],  sx[xb0+10], sx[xb0+11], s_e8)
                           + e8_dp4a_16w_smem(v0.w, sx[xb0+12], sx[xb0+13], sx[xb0+14], sx[xb0+15], s_e8);
                acc += (float)d0 * __half2float(row_s[b2 >> 2]);
            }
            acc = warp_sum(acc) * xsc;
            if (lane == 0) y_rot[(size_t)slot * M + row] = acc;
        }
    }
}

// ============================================================================
// 4. FUSED SUPER-KERNEL #1: iFWHT(up_rot) -> ReLU^2 -> FWHT_quant (1 kernel instead of 4!)
// ============================================================================
// Grid(n_ids=10), Block(256), smem = (M + 8) * sizeof(float)
__global__ void e8_ifwht_relu2_fwht_quant_fused_kernel(
    const float* __restrict__ up_rot,     // [n_ids, M=4096]
    int8_t*      __restrict__ down_x_i8,  // [n_ids, M=4096]
    float*       __restrict__ down_x_sc,  // [n_ids]
    int M
) {
    extern __shared__ float s[];
    float* red = s + M;
    int slot = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float* src = up_rot + (size_t)slot * M;
    for (int i = tid; i < M; i += blockDim.x) s[i] = src[i];
    __syncthreads();

    // 1. Inverse FWHT -> standard coordinates
    fwht_shared_inplace(s, M, tid, blockDim.x);

    // 2. ReLU^2 in-place (Note: NemoChonk routed MoE uses plain ReLU^2 per mistral5.cpp LLM_FFN_RELU_SQR!)
    for (int i = tid; i < M; i += blockDim.x) {
        float v = fmaxf(0.0f, s[i]);
        s[i] = v * v;
    }
    __syncthreads();

    // 3. Forward FWHT -> rotated coordinates for down_exps!
    fwht_shared_inplace(s, M, tid, blockDim.x);

    // 4. Per-vector INT8 quantization
    float am = 0.0f;
    for (int i = tid; i < M; i += blockDim.x) am = fmaxf(am, fabsf(s[i]));
    am = warp_max_all(am);
    if (lane == 0) red[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = warp_max_all(v);
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; down_x_sc[slot] = red[0]; }
    }
    __syncthreads();

    float inv_sc = 1.0f / red[0];
    int8_t* dst = down_x_i8 + (size_t)slot * M;
    for (int i = tid; i < M; i += blockDim.x) {
        int q = __float2int_rn(s[i] * inv_sc);
        dst[i] = (int8_t)max(-127, min(127, q));
    }
}

// ============================================================================
// 5. FUSED SUPER-KERNEL #2: Weighted Sum (10 exps) -> Single iFWHT -> RMSNorm!
//    Exploits linearity of FWHT: sum(w_k * H^-1(y_k)) == H^-1(sum(w_k * y_k)) -> 10x less iFWHT!
// ============================================================================
// Grid(1), Block(256), smem = (M + 8) * sizeof(float)
__global__ void e8_weighted_reduce_ifwht_rmsnorm_fused_kernel(
    const float* __restrict__ down_rot,   // [n_ids=10, M=768]
    const float* __restrict__ weights,    // [n_ids=10]
    const float* __restrict__ routed_norm,// [M=768] or nullptr
    float*       __restrict__ z_out,      // [M=768]
    int n_ids, int M, float rms_eps
) {
    extern __shared__ float s[];
    float* red = s + M;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    // 1. Weighted sum of all 10 experts in rotated space!
    for (int i = tid; i < M; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < n_ids; ++k) {
            acc += weights[k] * down_rot[(size_t)k * M + i];
        }
        s[i] = acc;
    }
    __syncthreads();

    // 2. SINGLE inverse FWHT (instead of 10!)
    fwht_shared_inplace(s, M, tid, blockDim.x);

    // 3. Optional RMSNorm (ffn_routed_norm)
    if (routed_norm != nullptr) {
        float ss = 0.0f;
        for (int i = tid; i < M; i += blockDim.x) ss += s[i] * s[i];
        ss = warp_sum(ss);
        if (lane == 0) red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) red[0] = rsqrtf(tot / (float)M + rms_eps);
        }
        __syncthreads();
        float inv = red[0];
        for (int i = tid; i < M; i += blockDim.x) z_out[i] = s[i] * inv * routed_norm[i];
    } else {
        for (int i = tid; i < M; i += blockDim.x) z_out[i] = s[i];
    }
}

// ============================================================================
// 6. Standard Transformer MoE Kernels (Softmax Router + Fused SwiGLU->FWHT->INT8)
// ============================================================================
// Grid(1), Block(256)
__global__ void router_topk_softmax_kernel(
    const float* __restrict__ logits,     // [n_expert] (up to 512)
    int32_t*     __restrict__ out_ids,    // [k_used]
    float*       __restrict__ out_weights,// [k_used]
    int n_expert, int k_used, bool norm_w
) {
    __shared__ float s_p[512];
    __shared__ float s_red[8];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    float lm = -1e30f;
    for (int i = tid; i < n_expert; i += blockDim.x) lm = fmaxf(lm, logits[i]);
    lm = warp_max_all(lm);
    if (lane == 0) s_red[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -1e30f;
        v = warp_max_all(v);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    float maxv = s_red[0];

    float ls = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float e = expf(logits[i] - maxv);
        s_p[i] = e;
        ls += e;
    }
    ls = warp_sum(ls);
    if (lane == 0) s_red[wid] = ls;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_red[0] = 1.0f / fmaxf(v, 1e-12f);
    }
    __syncthreads();
    float inv_sum = s_red[0];
    for (int i = tid; i < n_expert; i += blockDim.x) s_p[i] *= inv_sum;
    __syncthreads();

    if (tid < 32) {
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int i = tid; i < n_expert; i += 32) {
                float v = s_p[i];
                if (v > bv) { bv = v; bi = i; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, o);
                int   oi = __shfl_xor_sync(0xffffffff, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) {
                out_ids[k] = bi;
                out_weights[k] = bv;
                wsum += bv;
                s_p[bi] = -1e30f;
            }
            __syncwarp();
        }
        if (tid == 0 && norm_w) {
            float mul = 1.0f / fmaxf(wsum, 1e-12f);
            for (int k = 0; k < k_used; ++k) out_weights[k] *= mul;
        }
    }
}

// Fuses SiLU(gate) * up -> FWHT -> INT8 quant for E8 down_exps (Grid(k_used), Block(256))
__global__ void e8_swiglu_fwht_quant_kernel(
    const float* __restrict__ gate_in,    // [k_used, F]
    const float* __restrict__ up_in,      // [k_used, F]
    int8_t*      __restrict__ out_rot_i8, // [k_used, F]
    float*       __restrict__ out_scales, // [k_used]
    int F
) {
    extern __shared__ float s[];
    float* red = s + F;
    int slot = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* gi = gate_in + (size_t)slot * F;
    const float* ui = up_in   + (size_t)slot * F;
    int8_t* xo = out_rot_i8 + (size_t)slot * F;

    for (int i = tid; i < F; i += blockDim.x) {
        float g = gi[i];
        s[i] = (g / (1.0f + expf(-g))) * ui[i];
    }
    __syncthreads();
    fwht_shared_inplace(s, F, tid, blockDim.x);

    float am = 0.0f;
    for (int i = tid; i < F; i += blockDim.x) am = fmaxf(am, fabsf(s[i]));
    am = warp_max_all(am);
    if (lane == 0) red[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = warp_max_all(v);
        if (lane == 0) { red[0] = fmaxf(v, 1e-8f) / 127.0f; out_scales[slot] = red[0]; }
    }
    __syncthreads();
    float inv_sc = 1.0f / red[0];
    for (int i = tid; i < F; i += blockDim.x) {
        int q = __float2int_rn(s[i] * inv_sc);
        xo[i] = (int8_t)max(-127, min(127, q));
    }
}

// Weighted sum of K expert outputs added directly to residual x_inout[D]
__global__ void e8_weighted_reduce_add_kernel(
    const float* __restrict__ down_out, // [k_used, D]
    const float* __restrict__ weights,  // [k_used]
    float*       __restrict__ x_inout,  // [D]
    int k_used, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float acc = 0.0f;
        for (int k = 0; k < k_used; ++k) acc += weights[k] * down_out[(size_t)k * D + i];
        x_inout[i] += acc;
    }
}

} // namespace yogo
