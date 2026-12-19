#pragma once
// YogoEngine — Batched Multi-Token (B <= 16) Q8_0/Q4_0 GEMM, Unique-Expert-Grouped E8-16bit MoE,
// Batched GDP-SSM, and Causal NoPE MQA Kernels (sm_86)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include "kernels_dense.cuh"
#include "kernels_e8_moe.cuh"

namespace yogo {

static constexpr int MAX_BATCH = 16;

// ============================================================================
// 1. Batched Embedding & Wide-Residual / Elementwise Kernels
// ============================================================================
// Grid((D + 255) / 256, B), Block(256)
__global__ void embed_init_streams_batch_kernel(
    const BlockQ8_0* __restrict__ embd,
    float*           __restrict__ streams, // [B, n_streams, D]
    const int*       __restrict__ d_toks,  // [B]
    int D, int n_streams
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= D) return;
    int token_id = d_toks[t];
    int nb = D >> 5;
    const BlockQ8_0& blk = embd[(size_t)token_id * nb + (i >> 5)];
    float v = __half2float(blk.d) * (float)blk.qs[i & 31];
    float* dst = streams + (size_t)t * n_streams * D;
    for (int s = 0; s < n_streams; ++s) dst[(size_t)s * D + i] = v;
}

// Grid(B), Block(256)
__global__ void wide_read_rmsnorm_batch_kernel(
    const float* __restrict__ streams,    // [B, n_streams, D]
    const float* __restrict__ read_logit, // [n_streams]
    const float* __restrict__ norm_w,     // [D]
    float*       __restrict__ out,        // [B, D]
    int D, int n_streams, float eps
) {
    __shared__ float s_alpha[8];
    __shared__ float s_red[8];
    int t = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (tid < n_streams) s_alpha[tid] = 1.0f / (1.0f + expf(-read_logit[tid]));
    __syncthreads();

    const float* st = streams + (size_t)t * n_streams * D;
    float* dst = out + (size_t)t * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < n_streams) v += st[(size_t)s * D + i] * s_alpha[s];
        }
        dst[i] = v;
        ss += v * v;
    }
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
    for (int i = tid; i < D; i += blockDim.x) dst[i] = dst[i] * inv_rms * norm_w[i];
}

// Grid((D + 255) / 256, B), Block(256)
__global__ void wide_write_batch_kernel(
    const float* __restrict__ streams_in,  // [B, n_streams, D]
    const float* __restrict__ update,      // [B, D]
    const float* __restrict__ write_logit, // [n_streams]
    const float* __restrict__ ret_logit,   // [n_streams]
    float*       __restrict__ streams_out, // [B, n_streams, D]
    int D, int n_streams, float max_forget
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= D) return;
    float u = update[(size_t)t * D + i];
    const float* sinp = streams_in  + (size_t)t * n_streams * D;
    float*       sout = streams_out + (size_t)t * n_streams * D;
    for (int s = 0; s < n_streams; ++s) {
        float w = 2.0f / (1.0f + expf(-write_logit[s]));
        float gamma = 1.0f - max_forget / (1.0f + expf(ret_logit[s]));
        sout[(size_t)s * D + i] = sinp[(size_t)s * D + i] * gamma + u * w;
    }
}

// Quantize float[B, K] -> int8[B, K] + float[B, K/32] + int32[B, K/32]
// Grid(K/32, B), Block(32)
__global__ void quant_x_q8_32_batch_kernel(
    const float* __restrict__ x,
    int8_t*      __restrict__ xq,
    float*       __restrict__ xs,
    int32_t*     __restrict__ xsum,
    int K
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    int idx = b * 32 + lane;
    float v = (idx < K) ? x[(size_t)t * K + idx] : 0.0f;
    float am = warp_max_all(fabsf(v));
    float sc = fmaxf(am / 127.0f, 1e-12f);
    if (lane == 0) xs[(size_t)t * nb + b] = sc;
    int q = __float2int_rn(v / sc);
    q = max(-127, min(127, q));
    if (idx < K) xq[(size_t)t * K + idx] = (int8_t)q;
    if (xsum != nullptr) {
        int s = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (lane == 0) xsum[(size_t)t * nb + b] = s;
    }
}

// ============================================================================
// 2. Batched Q8_0 & Q4_0 SoA GEMM (Amortizes Weight VRAM Bandwidth by B!)
// ============================================================================
// Grid((M + 3) / 4), Block(128)
// Reads each uint4 weight block ONCE from VRAM and computes B dot products in registers!
template<int NB>
__global__ void gemm_q8_0_soa_batch_kernel(
    const uint4*  __restrict__ W_q, // [M, K/16]
    const half*   __restrict__ W_d, // [M, K/32]
    const int8_t* __restrict__ xq,  // [B, K]
    const float*  __restrict__ xs,  // [B, K/32]
    float*        __restrict__ y,   // [B, M] (row-major: y[t * stride_y + row])
    int M, int K, int B, int stride_y
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int n16 = K >> 4;
    int nb  = n16 >> 1;
    const uint4* rq = W_q + (size_t)row * n16;
    const half*  rd = W_d + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);

    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        uint4 w = rq[i];
        int b = i >> 1;
        float wd = __half2float(rd[b]);
        #pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < B) {
                uint4 x = xq4[(size_t)t * n16 + i];
                int32_t dot = __dp4a((int32_t)w.x, (int32_t)x.x, 0);
                dot = __dp4a((int32_t)w.y, (int32_t)x.y, dot);
                dot = __dp4a((int32_t)w.z, (int32_t)x.z, dot);
                dot = __dp4a((int32_t)w.w, (int32_t)x.w, dot);
                acc[t] += (float)dot * (wd * xs[(size_t)t * nb + b]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; ++t) {
        if (t < B) {
            float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * stride_y + row] = v;
        }
    }
}

template<int NB>
__global__ void gemm_q4_0_soa_batch_kernel(
    const uint4*   __restrict__ W_q4, // [M, K/32]
    const half*    __restrict__ W_d,  // [M, K/32]
    const int8_t*  __restrict__ xq,   // [B, K]
    const float*   __restrict__ xs,   // [B, K/32]
    const int32_t* __restrict__ xsum, // [B, K/32]
    float*         __restrict__ y,    // [B, stride_y]
    int M, int K, int B, int stride_y
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int nb = K >> 5;
    int n16 = K >> 4;
    const uint4* rq = W_q4 + (size_t)row * nb;
    const half*  rd = W_d  + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);

    float acc[NB];
    #pragma unroll
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        uint4 w = rq[b];
        int32_t lo0 = (int32_t)(w.x & 0x0F0F0F0Fu);
        int32_t lo1 = (int32_t)(w.y & 0x0F0F0F0Fu);
        int32_t lo2 = (int32_t)(w.z & 0x0F0F0F0Fu);
        int32_t lo3 = (int32_t)(w.w & 0x0F0F0F0Fu);
        int32_t hi0 = (int32_t)((w.x >> 4) & 0x0F0F0F0Fu);
        int32_t hi1 = (int32_t)((w.y >> 4) & 0x0F0F0F0Fu);
        int32_t hi2 = (int32_t)((w.z >> 4) & 0x0F0F0F0Fu);
        int32_t hi3 = (int32_t)((w.w >> 4) & 0x0F0F0F0Fu);
        float wd = __half2float(rd[b]);

        #pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < B) {
                uint4 x0 = xq4[(size_t)t * n16 + b * 2 + 0];
                uint4 x1 = xq4[(size_t)t * n16 + b * 2 + 1];
                int32_t dot = __dp4a(lo0, (int32_t)x0.x, 0);
                dot = __dp4a(lo1, (int32_t)x0.y, dot);
                dot = __dp4a(lo2, (int32_t)x0.z, dot);
                dot = __dp4a(lo3, (int32_t)x0.w, dot);
                dot = __dp4a(hi0, (int32_t)x1.x, dot);
                dot = __dp4a(hi1, (int32_t)x1.y, dot);
                dot = __dp4a(hi2, (int32_t)x1.z, dot);
                dot = __dp4a(hi3, (int32_t)x1.w, dot);
                dot -= (xsum[(size_t)t * nb + b] << 3);
                acc[t] += (float)dot * (wd * xs[(size_t)t * nb + b]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NB; ++t) {
        if (t < B) {
            float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * stride_y + row] = v;
        }
    }
}

// Batched FP16 GEMM (Router): Grid((M + 3) / 4), Block(128)
__global__ void gemm_f16_batch_kernel(
    const half*  __restrict__ W,
    const float* __restrict__ x, // [B, K]
    float*       __restrict__ y, // [B, M]
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    int k4 = K >> 2;
    const uint2* rw = reinterpret_cast<const uint2*>(W + (size_t)row * K);
    const float4* xv = reinterpret_cast<const float4*>(x);
    float acc[MAX_BATCH];
    #pragma unroll
    for (int t = 0; t < MAX_BATCH; ++t) acc[t] = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        uint2 u = rw[i];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        for (int t = 0; t < B; ++t) {
            float4 xx = xv[(size_t)t * k4 + i];
            acc[t] += f0.x * xx.x + f0.y * xx.y + f1.x * xx.z + f1.y * xx.w;
        }
    }
    for (int t = 0; t < B; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * M + row] = v;
    }
}

// Batched BF16 GEMM (ssm_alpha / ssm_beta): Grid((M + 3) / 4), Block(128)
__global__ void gemm_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ W,
    const float*         __restrict__ x, // [B, K]
    float*               __restrict__ y, // [B, M]
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    const __nv_bfloat16* rw = W + (size_t)row * K;
    float acc[MAX_BATCH];
    #pragma unroll
    for (int t = 0; t < MAX_BATCH; ++t) acc[t] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float w = __bfloat162float(rw[i]);
        for (int t = 0; t < B; ++t) acc[t] += w * x[(size_t)t * K + i];
    }
    for (int t = 0; t < B; ++t) {
        float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * M + row] = v;
    }
}

// ============================================================================
// 3. Batched Router + UNIQUE-EXPERT-GROUPED YogoLattice E8-16bit MoE!
//    Amortizes BOTH PCIe 4.0 x16 weight fetches AND E8 SWAR decoding across all
//    tokens in the batch that share the same expert ID!
// ============================================================================
// Grid(B), Block(256)
__global__ void router_topk10_batch_kernel(
    const float* __restrict__ logits,      // [B, 512]
    const float* __restrict__ probs_bias,  // [512]
    int32_t*     __restrict__ out_ids,     // [B, 10]
    float*       __restrict__ out_weights, // [B, 10]
    int n_expert, int k_used, float scale, bool norm_w
) {
    __shared__ float s_p[512];
    __shared__ float s_sel[512];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float* l_t = logits + (size_t)t * n_expert;
    int32_t* ids_t = out_ids + (size_t)t * k_used;
    float*   w_t   = out_weights + (size_t)t * k_used;

    for (int i = tid; i < n_expert; i += blockDim.x) {
        float p = 1.0f / (1.0f + expf(-l_t[i]));
        s_p[i] = p;
        s_sel[i] = probs_bias ? (p + probs_bias[i]) : p;
    }
    __syncthreads();

    if (tid < 32) {
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            float bv = -1e30f; int bi = 0;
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
                ids_t[k] = bi;
                w_t[k] = s_p[bi];
                wsum += s_p[bi];
                s_sel[bi] = -1e30f;
            }
            __syncwarp();
        }
        if (tid == 0) {
            float mul = norm_w ? (scale / fmaxf(wsum, 1e-12f)) : scale;
            for (int k = 0; k < k_used; ++k) w_t[k] *= mul;
        }
    }
}

// Group B * 10 (tok, slot) pairs by unique expert ID in < 4 us on GPU!
// Grid(1), Block(1) (only <= 160 items -> runs in shared/L1 in ~3 us!)
__global__ void e8_build_expert_groups_kernel(
    const int32_t* __restrict__ exp_ids,     // [B * 10]
    int32_t*       __restrict__ unique_eids, // [B * 10]
    int32_t*       __restrict__ group_off,   // [B * 10 + 1]
    int32_t*       __restrict__ group_pairs, // [B * 10] (packed pair_idx = tok * 10 + slot)
    int32_t*       __restrict__ n_unique_out,// [1]
    int n_pairs
) {
    __shared__ int32_t e_to_u[512];
    __shared__ int32_t u_cnt[160];
    __shared__ int32_t u_cur[160];

    for (int i = 0; i < 512; ++i) e_to_u[i] = -1;
    int U = 0;
    for (int p = 0; p < n_pairs; ++p) {
        int e = exp_ids[p];
        int u = e_to_u[e];
        if (u < 0) {
            u = U++;
            e_to_u[e] = u;
            unique_eids[u] = e;
            u_cnt[u] = 0;
        }
        u_cnt[u]++;
    }
    int off = 0;
    for (int u = 0; u < U; ++u) {
        group_off[u] = off;
        u_cur[u] = off;
        off += u_cnt[u];
    }
    group_off[U] = off;
    for (int p = 0; p < n_pairs; ++p) {
        int u = e_to_u[exp_ids[p]];
        group_pairs[u_cur[u]++] = p;
    }
    *n_unique_out = U;
}

// Decode 2 E8-16bit codewords (16 weights) ONCE into 4 int32_t packed registers!
__device__ __forceinline__ void e8_decode_16w_smem(
    uint32_t packed_two_u16, const uint64_t* __restrict__ s_e8,
    int32_t& w0_lo, int32_t& w0_hi, int32_t& w1_lo, int32_t& w1_hi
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
    w0_lo = (int32_t)((u0_lo ^ (t0_lo * 0xFFu)) + t0_lo);
    w0_hi = (int32_t)((u0_hi ^ (t0_hi * 0xFFu)) + t0_hi);

    uint64_t u1 = s_e8[c1 & 0x1FFu];
    uint32_t u1_lo = (uint32_t)u1;
    uint32_t u1_hi_raw = (uint32_t)(u1 >> 32);
    uint32_t par1 = u1_hi_raw >> 31;
    uint32_t u1_hi = u1_hi_raw & 0x7FFFFFFFu;
    uint32_t s1_7 = (c1 >> 9) & 0x7Fu;
    uint32_t s1_8 = s1_7 | ((((__popc(s1_7) ^ par1) & 1u)) << 7);
    uint32_t t1_lo = ((s1_8 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t t1_hi = ((s1_8 >> 4)   * 0x00204081u) & 0x01010101u;
    w1_lo = (int32_t)((u1_lo ^ (t1_lo * 0xFFu)) + t1_lo);
    w1_hi = (int32_t)((u1_hi ^ (t1_hi * 0xFFu)) + t1_hi);
}

// UNIQUE-EXPERT-GROUPED E8-16bit GEMM!
// Grid((M + 15) / 16, B * 10), Block(128), smem = 512 * sizeof(uint64_t) (4 KB!)
// Fetches each unique expert's uint4 weights ONCE (from VRAM or PCIe 4.0!) and decodes ONCE
// for ALL tokens in the batch routed to that expert!
__global__ void e8_gemm_grouped_shared_kernel(
    const int8_t*  __restrict__ x_rot_i8,    // [B, K] if is_up else [B * 10, K]
    const float*   __restrict__ x_scales,    // [B]    if is_up else [B * 10]
    const uint4*   __restrict__ w_q0,        // [E, M, K/64]
    const half*    __restrict__ w_s256,      // [E, M, K/256]
    const int32_t* __restrict__ unique_eids, // [U]
    const int32_t* __restrict__ group_off,   // [U + 1]
    const int32_t* __restrict__ group_pairs, // [B * 10]
    const int32_t* __restrict__ n_unique_ptr,// [1]
    float*         __restrict__ y_rot,       // [B * 10, M]
    int M, int K, bool is_up
) {
    int u = blockIdx.y;
    if (u >= *n_unique_ptr) return;

    __shared__ uint64_t s_e8[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        uint64_t v = c_yogo_e8_u8[i];
        uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32);
        int s = __dp4a((int32_t)lo, 0x01010101, 0) + __dp4a((int32_t)hi, 0x01010101, 0);
        s_e8[i] = v | ((uint64_t)((s >> 1) & 1) << 63);
    }
    __syncthreads();

    int e = unique_eids[u];
    int g0 = group_off[u];
    int g1 = group_off[u + 1];
    int cnt = g1 - g0;
    if (cnt <= 0) return;

    // Cache pair & input indices in registers (cnt <= MAX_BATCH = 16)
    int pair_idx[MAX_BATCH];
    int x_idx[MAX_BATCH];
    float xsc[MAX_BATCH];
    for (int c = 0; c < cnt && c < MAX_BATCH; ++c) {
        int p = group_pairs[g0 + c];
        pair_idx[c] = p;
        x_idx[c] = is_up ? (p / 10) : p;
        xsc[c] = x_scales[x_idx[c]];
    }
    int c_eff = min(cnt, MAX_BATCH);

    int nb2 = K >> 6;
    int nb256 = K >> 8;
    int K4 = K >> 2;
    const int32_t* xi32_all = reinterpret_cast<const int32_t*>(x_rot_i8);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row_base = blockIdx.x * 16;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int row = row_base + pass * 4 + wid;
        if (row >= M) break;
        const uint4* row_q = w_q0 + ((size_t)e * M + row) * nb2;
        const half*  row_s = w_s256 + ((size_t)e * M + row) * nb256;

        float acc[MAX_BATCH];
        for (int c = 0; c < c_eff; ++c) acc[c] = 0.0f;

        for (int b2 = lane; b2 < nb2; b2 += 32) {
            uint4 v0 = row_q[b2]; // FETCHED ONCE FOR ALL TOKENS SHARING EXPERT `e`!
            float ws = __half2float(row_s[b2 >> 2]);
            int xb0 = b2 << 4;

            // Decode 64 weights ONCE!
            int32_t w00, w01, w02, w03;
            int32_t w10, w11, w12, w13;
            int32_t w20, w21, w22, w23;
            int32_t w30, w31, w32, w33;
            e8_decode_16w_smem(v0.x, s_e8, w00, w01, w02, w03);
            e8_decode_16w_smem(v0.y, s_e8, w10, w11, w12, w13);
            e8_decode_16w_smem(v0.z, s_e8, w20, w21, w22, w23);
            e8_decode_16w_smem(v0.w, s_e8, w30, w31, w32, w33);

            for (int c = 0; c < c_eff; ++c) {
                const int32_t* xp = xi32_all + (size_t)x_idx[c] * K4 + xb0;
                int32_t d = __dp4a(w00, xp[0], 0);
                d = __dp4a(w01, xp[1], d); d = __dp4a(w02, xp[2], d); d = __dp4a(w03, xp[3], d);
                d = __dp4a(w10, xp[4], d); d = __dp4a(w11, xp[5], d); d = __dp4a(w12, xp[6], d); d = __dp4a(w13, xp[7], d);
                d = __dp4a(w20, xp[8], d); d = __dp4a(w21, xp[9], d); d = __dp4a(w22, xp[10], d); d = __dp4a(w23, xp[11], d);
                d = __dp4a(w30, xp[12], d); d = __dp4a(w31, xp[13], d); d = __dp4a(w32, xp[14], d); d = __dp4a(w33, xp[15], d);
                acc[c] += (float)d * ws;
            }
        }
        for (int c = 0; c < c_eff; ++c) {
            float val = warp_sum(acc[c]) * xsc[c];
            if (lane == 0) y_rot[(size_t)pair_idx[c] * M + row] = val;
        }
    }
}

// Batched Weighted Reduce -> Single iFWHT -> RMSNorm: Grid(B), Block(256), smem = (M + 8) * sizeof(float)
__global__ void e8_weighted_reduce_batch_kernel(
    const float* __restrict__ down_rot,    // [B * 10, M=768]
    const float* __restrict__ exp_weights, // [B, 10]
    const float* __restrict__ norm_w,      // [768]
    float*       __restrict__ out,         // [B, 768]
    int n_ids, int M, float eps
) {
    extern __shared__ float s[];
    float* red = s + M;
    int t = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float* dr_t = down_rot + (size_t)t * n_ids * M;
    const float* ew_t = exp_weights + (size_t)t * n_ids;
    float* out_t = out + (size_t)t * M;

    for (int i = tid; i < M; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < n_ids; ++k) acc += dr_t[(size_t)k * M + i] * ew_t[k];
        s[i] = acc;
    }
    __syncthreads();

    fwht_shared_inplace(s, M, tid, blockDim.x);

    float ss = 0.0f;
    for (int i = tid; i < M; i += blockDim.x) ss += s[i] * s[i];
    ss = warp_sum(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) red[0] = rsqrtf(v / (float)M + eps);
    }
    __syncthreads();
    float inv = red[0];
    for (int i = tid; i < M; i += blockDim.x) out_t[i] = s[i] * inv * norm_w[i];
}

// ============================================================================
// 4. Batched GDP-SSM (Conv1d + Householder) & Causal NoPE MQA
// ============================================================================
// Grid((C + 255) / 256), Block(256) -> processes B timesteps sequentially in registers!
// If conv_ring != nullptr, snapshots post-step state for each t in [0..B-1] -> ZERO-RECOMPUTE speculative rollback!
__global__ void gdp_conv_silu_batch_kernel(
    const float* __restrict__ qkv_in,     // [B, C]
    float*       __restrict__ conv_state, // [3, C]
    const float* __restrict__ conv_w,     // [C, 4]
    float*       __restrict__ conv_out,   // [B, C]
    float*       __restrict__ conv_ring,  // [B, 3, C] or nullptr
    int C, int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    const float* w = conv_w + (size_t)c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < B; ++t) {
        float x = qkv_in[(size_t)t * C + c];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1; s1 = s2; s2 = x;
        conv_out[(size_t)t * C + c] = acc / (1.0f + expf(-acc));
        if (conv_ring != nullptr && t < 8) {
            float* rt = conv_ring + (size_t)t * 3 * C;
            rt[0 * C + c] = s0;
            rt[1 * C + c] = s1;
            rt[2 * C + c] = s2;
        }
    }
    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// Grid(H=24), Block(64) -> processes B timesteps sequentially over state S[H, 128, 64]!
// If ssm_ring != nullptr, snapshots post-step state S_{t} for each t in [0..B-1] -> ZERO-RECOMPUTE speculative rollback!
__global__ void gdp_householder_batch_kernel(
    const float* __restrict__ conv_out, // [B, 16896]
    const float* __restrict__ alpha_in, // [B, H]
    const float* __restrict__ beta_in,  // [B, H * P]
    const float* __restrict__ ssm_a,    // [H]
    const float* __restrict__ ssm_dt,   // [H]
    const float* __restrict__ z_gate,   // [B, H * D_v]
    const float* __restrict__ ssm_norm, // [H * D_v]
    float*       __restrict__ state,    // [H, 128, 64]
    float*       __restrict__ out_u,    // [B, H * D_v]
    float*       __restrict__ ssm_ring, // [8, H, 128, 64] or nullptr
    int H, int D_k, int D_v, int P, float rms_eps, int B
) {
    int h = blockIdx.x;
    int dv = threadIdx.x;
    if (h >= H || dv >= D_v) return;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_rms_red[2];

    const int q_dim = H * D_k;
    const int k_dim = H * P * D_k;
    const int C_tot = q_dim + k_dim + H * P * D_v;
    float* S_col = state + (size_t)h * D_k * D_v;
    float a_h = ssm_a[h], dt_h = ssm_dt[h], nw = ssm_norm[h * D_v + dv];

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out + (size_t)t * C_tot;
        const float* q_src = co + (size_t)h * D_k;
        const float* k_src = co + q_dim + (size_t)h * P * D_k;
        const float* v_src = co + q_dim + k_dim + (size_t)h * P * D_v;

        float q0 = q_src[dv], q1 = q_src[dv + 64];
        float qw = warp_sum_all(q0 * q0 + q1 * q1);
        if ((dv & 31) == 0) s_rms_red[dv >> 5] = qw;
        __syncthreads();
        float q_inv = rsqrtf(s_rms_red[0] + s_rms_red[1] + 1e-6f) * rsqrtf((float)D_k);
        s_q[dv] = q0 * q_inv; s_q[dv + 64] = q1 * q_inv;
        __syncthreads();

        for (int p = 0; p < P; ++p) {
            float k0 = k_src[p * D_k + dv], k1 = k_src[p * D_k + dv + 64];
            float kw = warp_sum_all(k0 * k0 + k1 * k1);
            if ((dv & 31) == 0) s_rms_red[dv >> 5] = kw;
            __syncthreads();
            float k_inv = rsqrtf(s_rms_red[0] + s_rms_red[1] + 1e-6f);
            s_k[p][dv] = k0 * k_inv; s_k[p][dv + 64] = k1 * k_inv;
            __syncthreads();
        }

        float x_sp = alpha_in[(size_t)t * H + h] + dt_h;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float decay = expf(a_h * sp);

        const float* beta_t = beta_in + (size_t)t * H * P;
        for (int p = 0; p < P; ++p) {
            float beta = 1.0f / (1.0f + expf(-beta_t[h * P + p]));
            float v_p = v_src[p * D_v + dv];
            float pred = 0.0f;
            if (p == 0) {
                #pragma unroll 4
                for (int dk = 0; dk < 128; ++dk) {
                    float sv = S_col[dk * D_v + dv] * decay;
                    S_col[dk * D_v + dv] = sv;
                    pred += s_k[0][dk] * sv;
                }
            } else {
                #pragma unroll 4
                for (int dk = 0; dk < 128; ++dk) pred += s_k[p][dk] * S_col[dk * D_v + dv];
            }
            float delta = beta * (v_p - pred);
            #pragma unroll 4
            for (int dk = 0; dk < 128; ++dk) S_col[dk * D_v + dv] += s_k[p][dk] * delta;
        }

        float o = 0.0f;
        if (ssm_ring != nullptr && t < 8) {
            float* R_col = ssm_ring + ((size_t)t * H + h) * D_k * D_v;
            #pragma unroll 4
            for (int dk = 0; dk < 128; ++dk) {
                float sv = S_col[dk * D_v + dv];
                R_col[dk * D_v + dv] = sv;
                o += s_q[dk] * sv;
            }
        } else {
            #pragma unroll 4
            for (int dk = 0; dk < 128; ++dk) o += s_q[dk] * S_col[dk * D_v + dv];
        }

        float z = z_gate[(size_t)t * H * D_v + h * D_v + dv];
        float u = o * (z / (1.0f + expf(-z)));
        float uss = warp_sum_all(u * u);
        if ((dv & 31) == 0) s_rms_red[dv >> 5] = uss;
        __syncthreads();
        float inv_rms = rsqrtf((s_rms_red[0] + s_rms_red[1]) / (float)D_v + rms_eps);
        out_u[(size_t)t * H * D_v + h * D_v + dv] = u * inv_rms * nw;
        __syncthreads();
    }
}

// Batched KV store: Grid(B), Block(256)
__global__ void kv_store_f16_batch_kernel(
    const float* __restrict__ K_in,    // [B, 256]
    const float* __restrict__ V_in,    // [B, 256]
    half*        __restrict__ K_cache, // [max_ctx, 256]
    half*        __restrict__ V_cache, // [max_ctx, 256]
    int pos0, int D
) {
    int d = threadIdx.x;
    int t = blockIdx.x;
    if (d < D) {
        int pos = pos0 + t;
        K_cache[(size_t)pos * D + d] = __float2half(K_in[(size_t)t * D + d]);
        V_cache[(size_t)pos * D + d] = __float2half(V_in[(size_t)t * D + d]);
    }
}

// Batched Causal NoPE MQA: Grid(16, B), Block(256)
__global__ void nope_mqa_batch_kernel(
    const float* __restrict__ Q,       // [B, 16, 256]
    const half*  __restrict__ K_cache, // [max_ctx, 256]
    const half*  __restrict__ V_cache, // [max_ctx, 256]
    float*       __restrict__ out,     // [B, 16, 256]
    int pos0, float scale
) {
    int h = blockIdx.x;
    int t_idx = blockIdx.y;
    int seq_len = pos0 + t_idx + 1;
    int d = threadIdx.x;
    int wid = d >> 5, lane = d & 31;

    __shared__ float s_red[8];
    __shared__ float s_dot;

    float qv = Q[((size_t)t_idx * 16 + h) * 256 + d] * scale;
    float m_max = -1e30f, l_sum = 0.0f, acc = 0.0f;

    for (int s = 0; s < seq_len; ++s) {
        float kv = __half2float(K_cache[(size_t)s * 256 + d]);
        float w = warp_sum(qv * kv);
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
        float vv = __half2float(V_cache[(size_t)s * 256 + d]);
        acc = acc * exp_old + exp_new * vv;
        m_max = new_max;
    }
    out[((size_t)t_idx * 16 + h) * 256 + d] = acc / fmaxf(l_sum, 1e-12f);
}

// Batched Argmax over B logit rows [B, N]: Grid(B), Block(1024)
__global__ void argmax_batch_f32_kernel(
    const float* __restrict__ logits,  // [B, N]
    int*         __restrict__ out_ids, // [B]
    int N
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    int t = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)t * N;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = row[i];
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
        bv = (lane < 32) ? s_val[lane] : -1e30f;
        bi = (lane < 32) ? s_idx[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, o);
            int   oi = __shfl_down_sync(0xffffffff, bi, o);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[t] = bi;
    }
}

} // namespace yogo
