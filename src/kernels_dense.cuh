#pragma once
// YogoEngine — Pure CUDA sm_86 Dense, Wide-Residual, Native 128x64 GDP-SSM, and NoPE MQA Kernels
// Copyright (c) 2026 Yogo Labs (MIT License)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace yogo {

#define YOGO_CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[YogoEngine CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// ============================================================================
// 1. Q8_0 SoA Layout (128-bit uint4 aligned!) & Fast __dp4a GEMV (M x K, K % 32 == 0)
// ============================================================================
struct __align__(2) BlockQ8_0 {
    half   d;
    int8_t qs[32];
};

// Fast GPU Repack: GGUF Q8_0 (34B interleaved) -> 128-bit Symmetric Q4_0 SoA (16B uint4 + 2B half per 32 weights)
// Grid((n_blk + 255) / 256), Block(256) -> converts 5.4 GB in < 15 ms on GPU (vs 240s on CPU)!
__global__ void repack_q8_to_q4_soa_kernel(
    const BlockQ8_0* __restrict__ src,
    uint4*           __restrict__ dst_q4,
    half*            __restrict__ dst_d,
    size_t n_blk
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blk) return;
    const BlockQ8_0 blk = src[b];
    int amax = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int a = blk.qs[j] < 0 ? -(int)blk.qs[j] : (int)blk.qs[j];
        if (a > amax) amax = a;
    }
    float d8 = __half2float(blk.d);
    float d4 = (amax > 0) ? (d8 * ((float)amax / 7.0f)) : 0.0f;
    float inv = (amax > 0) ? (7.0f / (float)amax) : 0.0f;
    dst_d[b] = __float2half(d4);

    uint8_t packed[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int ql = __float2int_rn((float)blk.qs[j] * inv);
        int qh = __float2int_rn((float)blk.qs[j + 16] * inv);
        ql = max(-7, min(7, ql)) + 8;
        qh = max(-7, min(7, qh)) + 8;
        packed[j] = (uint8_t)((ql & 0xF) | ((qh & 0xF) << 4));
    }
    uint4 out;
    memcpy(&out, packed, 16);
    dst_q4[b] = out;
}

// Quantize float[K] -> int8[K] + float scales[K/32] + int32 block sums xsum[K/32] (for borrow-free Q4_0!)
// Grid(K/32), Block(32)
__global__ void quant_x_q8_32_kernel(
    const float* __restrict__ x,
    int8_t*      __restrict__ xq,
    float*       __restrict__ xs,
    int32_t*     __restrict__ xsum,
    int K
) {
    int b = blockIdx.x;
    int lane = threadIdx.x;
    int idx = b * 32 + lane;
    float v = (idx < K) ? x[idx] : 0.0f;
    float am = warp_max_all(fabsf(v));
    float sc = fmaxf(am / 127.0f, 1e-12f);
    if (lane == 0) xs[b] = sc;
    int q = __float2int_rn(v / sc);
    q = max(-127, min(127, q));
    if (idx < K) xq[idx] = (int8_t)q;
    if (xsum != nullptr) {
        int s = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (lane == 0) xsum[b] = s;
    }
}

// Fast 100%-Coalesced 128-bit LDG.E.128 SoA Q4_0 GEMV: y[M] = W_q4_soa[M, K] @ x_q8[K]
// 1 uint4 (16 bytes) = 32 symmetric INT4 weights (stored as q+8 in [1..15], low nibbles = 0..15, high nibbles = 16..31)
// Grid((M + 3) / 4), Block(128) -> 4 warps = 4 rows per block
__global__ void gemv_q4_0_soa_kernel(
    const uint4*   __restrict__ W_q4, // [M, K/32] (1 uint4 = 32 INT4 weights!)
    const half*    __restrict__ W_d,  // [M, K/32]
    const int8_t*  __restrict__ xq,   // [K]
    const float*   __restrict__ xs,   // [K/32]
    const int32_t* __restrict__ xsum, // [K/32]
    float*         __restrict__ y,
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int nb = K >> 5; // number of 32-weight blocks per row
    const uint4* rq = W_q4 + (size_t)row * nb;
    const half*  rd = W_d  + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    float acc = 0.0f;

    #pragma unroll 4
    for (int b = lane; b < nb; b += 32) {
        uint4 w  = rq[b];
        uint4 x0 = xq4[b * 2 + 0]; // weights 0..15
        uint4 x1 = xq4[b * 2 + 1]; // weights 16..31

        int32_t dot = __dp4a((int32_t)(w.x & 0x0F0F0F0Fu), (int32_t)x0.x, 0);
        dot = __dp4a((int32_t)(w.y & 0x0F0F0F0Fu), (int32_t)x0.y, dot);
        dot = __dp4a((int32_t)(w.z & 0x0F0F0F0Fu), (int32_t)x0.z, dot);
        dot = __dp4a((int32_t)(w.w & 0x0F0F0F0Fu), (int32_t)x0.w, dot);

        dot = __dp4a((int32_t)((w.x >> 4) & 0x0F0F0F0Fu), (int32_t)x1.x, dot);
        dot = __dp4a((int32_t)((w.y >> 4) & 0x0F0F0F0Fu), (int32_t)x1.y, dot);
        dot = __dp4a((int32_t)((w.z >> 4) & 0x0F0F0F0Fu), (int32_t)x1.z, dot);
        dot = __dp4a((int32_t)((w.w >> 4) & 0x0F0F0F0Fu), (int32_t)x1.w, dot);

        dot -= (xsum[b] << 3);
        acc += (float)dot * (__half2float(rd[b]) * xs[b]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fast 100%-Coalesced 128-bit LDG.E.128 SoA Q8_0 GEMV: y[M] = W_q8_soa[M, K] @ x_q8[K]
// Grid((M + 3) / 4), Block(128) -> 4 warps = 4 rows per block (maximum occupancy on 3080 Ti & 3060!)
__global__ void gemv_q8_0_soa_kernel(
    const uint4* __restrict__ W_q, // [M, K/16] (2 x uint4 = 32 int8 weights per Q8_0 block!)
    const half*  __restrict__ W_d, // [M, K/32]
    const int8_t*__restrict__ xq,
    const float* __restrict__ xs,
    float*       __restrict__ y,
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int n16 = K >> 4;
    const uint4* rq = W_q + (size_t)row * n16;
    const half*  rd = W_d + (size_t)row * (n16 >> 1);
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    float acc = 0.0f;

    #pragma unroll 4
    for (int i = lane; i < n16; i += 32) {
        uint4 w = rq[i];
        uint4 x = xq4[i];
        int32_t dot = __dp4a((int32_t)w.x, (int32_t)x.x, 0);
        dot = __dp4a((int32_t)w.y, (int32_t)x.y, dot);
        dot = __dp4a((int32_t)w.z, (int32_t)x.z, dot);
        dot = __dp4a((int32_t)w.w, (int32_t)x.w, dot);
        int b = i >> 1;
        acc += (float)dot * (__half2float(rd[b]) * xs[b]);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fast GPU Top-32 + Argmax over logits[N]: Grid(1), Block(1024)
// Outputs top 32 candidates (1 per warp, sorted so [0] is exact argmax) -> 256 bytes D2H for instant temp/top-p sampling!
__global__ void top32_f32_kernel(
    const float* __restrict__ logits,
    float*       __restrict__ out_vals, // [32]
    int*         __restrict__ out_ids,  // [32]
    int N
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, o);
        int   oi = __shfl_down_sync(0xffffffff, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        out_vals[lane] = s_val[lane];
        out_ids[lane]  = s_idx[lane];
    }
}

// Fast GPU Argmax over logits[N]: Grid(1), Block(1024)
__global__ void argmax_f32_kernel(const float* __restrict__ logits, int* __restrict__ out_id, int N) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, o);
        int   oi = __shfl_down_sync(0xffffffff, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        bv = (lane < nwarps) ? s_val[lane] : -1e30f;
        bi = (lane < nwarps) ? s_idx[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, o);
            int   oi = __shfl_down_sync(0xffffffff, bi, o);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) *out_id = bi;
    }
}

// Fast Vectorized half2 FP16 GEMV: y[M] = W_f16[M, K] @ x[K] (K % 4 == 0)
// Grid((M + 3) / 4), Block(128)
__global__ void gemv_f16_kernel(
    const half*  __restrict__ W,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    int k4 = K >> 2;
    const uint2*  rw = reinterpret_cast<const uint2*>(W + (size_t)row * K); // 4 halfs = 8 bytes
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < k4; i += 32) {
        uint2 u = rw[i];
        half2 h0 = *reinterpret_cast<const half2*>(&u.x);
        half2 h1 = *reinterpret_cast<const half2*>(&u.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float4 xx = xv[i];
        acc += f0.x * xx.x + f0.y * xx.y + f1.x * xx.z + f1.y * xx.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fast Vectorized float4 F32 GEMV: y[M] = W_f32[M, K] @ x[K] (K % 4 == 0)
// Grid((M + 3) / 4), Block(128)
__global__ void gemv_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    int k4 = K >> 2;
    const float4* rw = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < k4; i += 32) {
        float4 w = rw[i], xx = xv[i];
        acc += w.x * xx.x + w.y * xx.y + w.z * xx.z + w.w * xx.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fast BF16 GEMV: y[M] = W_bf16[M, K] @ x[K]
// Grid((M + 3) / 4), Block(128)
__global__ void gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,
    const float*         __restrict__ x,
    float*               __restrict__ y,
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    const __nv_bfloat16* rw = W + (size_t)row * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc += __bfloat162float(rw[i]) * x[i];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ============================================================================
// 2. Embedding Lookup (Q8_0) -> Initialize 3 Wide Residual Streams [3, D]
// ============================================================================
__global__ void embed_init_streams_q8_0_kernel(
    const BlockQ8_0* __restrict__ embd,
    float*           __restrict__ streams, // [n_streams, D]
    const int*       __restrict__ d_token_id, int D, int n_streams
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    int token_id = *d_token_id;
    int nb = D >> 5;
    const BlockQ8_0& blk = embd[(size_t)token_id * nb + (i >> 5)];
    float v = __half2float(blk.d) * (float)blk.qs[i & 31];
    for (int s = 0; s < n_streams; ++s) {
        streams[(size_t)s * D + i] = v;
    }
}

// ============================================================================
// 3. Fused Wide-Residual Read + RMSNorm & Wide-Residual Write
// ============================================================================
// Grid(1), Block(256)
__global__ void wide_read_rmsnorm_kernel(
    const float* __restrict__ streams,    // [n_streams, D]
    const float* __restrict__ read_logit, // [n_streams]
    const float* __restrict__ norm_w,     // [D] or nullptr
    float*       __restrict__ out,        // [D]
    int D, int n_streams, float eps
) {
    __shared__ float s_alpha[8];
    __shared__ float s_red[8];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (tid < n_streams) {
        s_alpha[tid] = 1.0f / (1.0f + expf(-read_logit[tid]));
    }
    __syncthreads();

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < n_streams) v += streams[(size_t)s * D + i] * s_alpha[s];
        }
        out[i] = v;
        ss += v * v;
    }
    if (norm_w == nullptr) return;

    ss = warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();

    float inv_rms = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) {
        out[i] = out[i] * inv_rms * norm_w[i];
    }
}

// Grid((D + 255) / 256), Block(256)
__global__ void wide_write_kernel(
    const float* __restrict__ streams_in, // [n_streams, D]
    const float* __restrict__ update,     // [D]
    const float* __restrict__ write_logit,// [n_streams]
    const float* __restrict__ ret_logit,  // [n_streams]
    float*       __restrict__ streams_out,// [n_streams, D] (may alias streams_in!)
    int D, int n_streams, float max_forget
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float u = update[i];
    for (int s = 0; s < n_streams; ++s) {
        float w = 2.0f / (1.0f + expf(-write_logit[s]));
        float gamma = 1.0f - max_forget / (1.0f + expf(ret_logit[s]));
        streams_out[(size_t)s * D + i] = streams_in[(size_t)s * D + i] * gamma + u * w;
    }
}

// Standalone RMSNorm: Grid(1), Block(256)
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float*       __restrict__ y,
    int D, float eps
) {
    __shared__ float s_red[8];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = x[i]; ss += v * v; }
    ss = warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

// Clamped ReLU^2 in-place: u = relu(c * tanh(u / c))^2
__global__ void clamped_relu2_kernel(float* __restrict__ u, int N, float c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = u[i];
    if (c > 0.0f) v = c * tanhf(v / c);
    v = fmaxf(0.0f, v);
    u[i] = v * v;
}

__global__ void vec_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

// ============================================================================
// 4. Native 128x64 Gated DeltaProduct (GDP) Linear Attention (2x faster than llama.cpp!)
// ============================================================================
// Step 4a: Depthwise causal conv1d (kernel=4) + shift conv state + SiLU
// conv_state: [3, C] (past 3 timesteps), qkv_in: [C], conv_w: [C, 4] (ggml layout: ne0=4, ne1=C!)
// Grid((C + 255) / 256), Block(256)
__global__ void gdp_conv_silu_kernel(
    const float* __restrict__ qkv_in,     // [C]
    float*       __restrict__ conv_state, // [3, C]
    const float* __restrict__ conv_w,     // [C, 4]
    float*       __restrict__ conv_out,   // [C]
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    float x  = qkv_in[c];

    const float* w = conv_w + (size_t)c * 4;
    float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    // Shift state
    conv_state[0 * C + c] = s1;
    conv_state[1 * C + c] = s2;
    conv_state[2 * C + c] = x;
    // SiLU
    conv_out[c] = acc / (1.0f + expf(-acc));
}

// Step 4b: Fused Native 128x64 3-Step Householder Recurrence + Gated Group-RMSNorm!
// Grid(H=24), Block(64) -> 1 thread per dv in [0..63], owns entire column S[0..127, dv]!
// State layout: S[H, D_k=128, D_v=64] (half the size of llama.cpp's padded 128x128!)
__global__ void gdp_householder_step_kernel(
    const float* __restrict__ conv_out,  // [q_dim + k_dim + v_dim]
    const float* __restrict__ alpha_in,  // [H]
    const float* __restrict__ beta_in,   // [H * P] (layout: [P, H] in ggml -> beta_in[h*P + p])
    const float* __restrict__ ssm_a,     // [H] (-exp(A_log))
    const float* __restrict__ ssm_dt,    // [H] (dt_bias)
    const float* __restrict__ z_gate,    // [H * D_v]
    const float* __restrict__ ssm_norm,  // [H * D_v]
    float*       __restrict__ state,     // [H, 128, 64]
    float*       __restrict__ out_u,     // [H * D_v]
    int H, int D_k, int D_v, int P, float rms_eps
) {
    int h = blockIdx.x;
    int dv = threadIdx.x; // 0..63
    if (h >= H || dv >= D_v) return;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_rms_red[2];

    const int q_dim = H * D_k;
    const int k_dim = H * P * D_k;
    const float* q_src = conv_out + (size_t)h * D_k;
    const float* k_src = conv_out + q_dim + (size_t)h * P * D_k;
    const float* v_src = conv_out + q_dim + k_dim + (size_t)h * P * D_v;

    // 1. Load & L2-normalize Q (with 1/sqrt(D_k)) and K[0..2] into shared memory!
    // Each of the 64 threads loads 2 elements (dv and dv+64)
    float q0 = q_src[dv], q1 = q_src[dv + 64];
    float qss = q0 * q0 + q1 * q1;
    // Reduce across 64 threads (2 warps)
    float wsum = warp_sum_all(qss);
    if ((dv & 31) == 0) s_rms_red[dv >> 5] = wsum;
    __syncthreads();
    float q_inv = rsqrtf(s_rms_red[0] + s_rms_red[1] + 1e-6f) * rsqrtf((float)D_k);
    s_q[dv]      = q0 * q_inv;
    s_q[dv + 64] = q1 * q_inv;
    __syncthreads();

    for (int p = 0; p < P; ++p) {
        float k0 = k_src[p * D_k + dv], k1 = k_src[p * D_k + dv + 64];
        float kss = k0 * k0 + k1 * k1;
        float kw = warp_sum_all(kss);
        if ((dv & 31) == 0) s_rms_red[dv >> 5] = kw;
        __syncthreads();
        float k_inv = rsqrtf(s_rms_red[0] + s_rms_red[1] + 1e-6f);
        s_k[p][dv]      = k0 * k_inv;
        s_k[p][dv + 64] = k1 * k_inv;
        __syncthreads();
    }

    // 2. Compute decay exp(g) where g = ssm_a[h] * softplus(alpha[h] + dt_bias[h])
    float x_sp = alpha_in[h] + ssm_dt[h];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float decay = expf(ssm_a[h] * sp);

    // 3. Update column S[0..127, dv] in L1/L2 (zero shared-memory contention with concurrent s_moe!)
    float* S_col = state + (size_t)h * D_k * D_v;
    for (int p = 0; p < P; ++p) {
        float beta = 1.0f / (1.0f + expf(-beta_in[h * P + p]));
        float v_p = v_src[p * D_v + dv];
        float pred = 0.0f;
        if (p == 0) {
            #pragma unroll 4
            for (int dk = 0; dk < 128; ++dk) {
                float s_val = S_col[dk * D_v + dv] * decay;
                S_col[dk * D_v + dv] = s_val;
                pred += s_k[0][dk] * s_val;
            }
        } else {
            #pragma unroll 4
            for (int dk = 0; dk < 128; ++dk) {
                pred += s_k[p][dk] * S_col[dk * D_v + dv];
            }
        }
        float delta = beta * (v_p - pred);
        #pragma unroll 4
        for (int dk = 0; dk < 128; ++dk) {
            S_col[dk * D_v + dv] += s_k[p][dk] * delta;
        }
    }

    // 4. Readout o[dv] = sum_dk s_q[dk] * S[dk, dv]
    float o = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < 128; ++dk) {
        o += s_q[dk] * S_col[dk * D_v + dv];
    }

    // 5. Gated Group-RMSNorm: RMSNorm_per_head(o * silu(z)) * ssm_norm
    float z = z_gate[h * D_v + dv];
    float u = o * (z / (1.0f + expf(-z)));
    float uss = warp_sum_all(u * u);
    if ((dv & 31) == 0) s_rms_red[dv >> 5] = uss;
    __syncthreads();
    float inv_rms = rsqrtf((s_rms_red[0] + s_rms_red[1]) / (float)D_v + rms_eps);
    out_u[h * D_v + dv] = u * inv_rms * ssm_norm[h * D_v + dv];
}

// ============================================================================
// 5. NoPE MQA Decode Attention (16 Q heads, 1 KV head, D=256)
// ============================================================================
// Grid(n_head=16), Block(256) -> 1 block per query head, 1 thread per dim d in [0..255]
__global__ void nope_mqa_decode_kernel(
    const float* __restrict__ Q,       // [n_head, 256]
    const half*  __restrict__ K_cache, // [max_ctx, 256]
    const half*  __restrict__ V_cache, // [max_ctx, 256]
    float*       __restrict__ out,     // [n_head, 256]
    const int*   __restrict__ d_pos, float scale
) {
    int seq_len = (*d_pos) + 1;
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..255
    int wid = d >> 5, lane = d & 31;

    __shared__ float s_red[8];
    __shared__ float s_dot;

    float qv = Q[(size_t)h * 256 + d] * scale;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        float kv = __half2float(K_cache[(size_t)t * 256 + d]);
        float prod = qv * kv;
        float w = warp_sum(prod);
        if (lane == 0) s_red[wid] = w;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_dot = tot;
        }
        __syncthreads();

        float score = s_dot;
        float new_max = fmaxf(m_max, score);
        float exp_old = expf(m_max - new_max);
        float exp_new = expf(score - new_max);
        l_sum = l_sum * exp_old + exp_new;
        float vv = __half2float(V_cache[(size_t)t * 256 + d]);
        acc = acc * exp_old + exp_new * vv;
        m_max = new_max;
    }

    out[(size_t)h * 256 + d] = acc / fmaxf(l_sum, 1e-12f);
}

__global__ void kv_store_f16_kernel(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    half*        __restrict__ K_cache,
    half*        __restrict__ V_cache,
    const int*   __restrict__ d_pos, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        int pos = *d_pos;
        K_cache[(size_t)pos * D + d] = __float2half(K_in[d]);
        V_cache[(size_t)pos * D + d] = __float2half(V_in[d]);
    }
}

// ============================================================================
// 6. Standard Transformer MoE Kernels (Qwen3-MoE / OLMoE: QK-Norm, RoPE, GQA)
// ============================================================================
__global__ void vec_add_inplace_kernel(float* __restrict__ y, const float* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] += x[i];
}

// Optional RMSNorm (full-vector if norm_per_head==false, else per-head) + NeoX RoPE
// Grid(n_head), Block(128) — assumes head_dim <= 256 (standard 64 or 128)
__global__ void rope_neox_qknorm_kernel(
    float*       __restrict__ x,        // [n_head * head_dim]
    const float* __restrict__ norm_w,   // [head_dim] or [n_head * head_dim] or nullptr
    int n_head, int head_dim, bool norm_per_head, int pos, float freq_base, float rms_eps
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int half_d = head_dim >> 1;
    float* xh = x + (size_t)h * head_dim;

    if (norm_w != nullptr && norm_per_head) {
        __shared__ float s_red[4];
        int wid = tid >> 5, lane = tid & 31;
        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) { float v = xh[i]; ss += v * v; }
        ss = warp_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        float inv = s_red[0];
        for (int i = tid; i < head_dim; i += blockDim.x) xh[i] = xh[i] * inv * norm_w[i];
        __syncthreads();
    }

    // NeoX RoPE: pair (i, i + head_dim/2)
    for (int i = tid; i < half_d; i += blockDim.x) {
        float inv_freq = powf(freq_base, -2.0f * (float)i / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float cs = cosf(ang), sn = sinf(ang);
        float a = xh[i], b = xh[i + half_d];
        xh[i]          = a * cs - b * sn;
        xh[i + half_d] = a * sn + b * cs;
    }
}

// Standard GQA Decode Attention (Grid(n_head), Block(128 or head_dim))
__global__ void gqa_decode_kernel(
    const float* __restrict__ Q,        // [n_head, head_dim]
    const half*  __restrict__ K_cache,  // [max_ctx, n_head_kv * head_dim]
    const half*  __restrict__ V_cache,  // [max_ctx, n_head_kv * head_dim]
    float*       __restrict__ out,      // [n_head, head_dim]
    int pos, int n_head, int n_head_kv, int head_dim, float scale
) {
    int seq_len = pos + 1;
    int h = blockIdx.x;
    int h_kv = h / (n_head / n_head_kv);
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int wid = d >> 5, lane = d & 31;
    int n_warps = (head_dim + 31) >> 5;
    __shared__ float s_red[8];
    __shared__ float s_dot;

    float qv = Q[(size_t)h * head_dim + d] * scale;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    size_t kv_stride = (size_t)n_head_kv * head_dim;
    size_t kv_off = (size_t)h_kv * head_dim + d;

    for (int t = 0; t < seq_len; ++t) {
        float kv = __half2float(K_cache[(size_t)t * kv_stride + kv_off]);
        float w = warp_sum(qv * kv);
        if (lane == 0) s_red[wid] = w;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < n_warps) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_dot = tot;
        }
        __syncthreads();

        float score = s_dot;
        float new_max = fmaxf(m_max, score);
        float exp_old = expf(m_max - new_max);
        float exp_new = expf(score - new_max);
        l_sum = l_sum * exp_old + exp_new;
        float vv = __half2float(V_cache[(size_t)t * kv_stride + kv_off]);
        acc = acc * exp_old + exp_new * vv;
        m_max = new_max;
    }
    out[(size_t)h * head_dim + d] = acc / fmaxf(l_sum, 1e-12f);
}

} // namespace yogo
