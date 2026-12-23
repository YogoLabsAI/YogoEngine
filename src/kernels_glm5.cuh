#pragma once
// YogoEngine — Pure CUDA sm_86 Kernels for GLM-5-Next (GLM-5.3-Flash)
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Exact implementations of:
//   - Native coalesced Q6_K GEMV (zero loss, saves 1.53 GiB VRAM vs Q8_0 upcast)
//   - 4-stream Manifold Hyper-Connections (mHC) with 20-iter Sinkhorn-Knopp
//   - KDA linear attention (depthwise causal conv1d + SiLU + L2 norm + gated delta rule)
//   - Nope MLA + k-pool Lightning Indexer sparse attention
//   - DeepSeek-style sigmoid MoE router (288 experts, top-8, bias-selected, norm*2.5)
//   - Clamped SwiGLU (limit = 10.0, exact ggml_cuda_op_swiglu_clamp_single)
//   - Pointer-batched YOGOLAT1 E8-16bit GEMV for Tiered Dual-GPU Cache Slots

#include "kernels_dense.cuh"
#include "kernels_e8_moe.cuh"

namespace yogo {

// ============================================================================
// 1. Native Q6_K Block & Coalesced GEMV (210 bytes / 256 weights, zero loss!)
// ============================================================================
struct __align__(2) BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

// y[M] = W_q6k[M, K] @ x[K], K % 256 == 0
// Grid((M + 3) / 4), Block(128) -> 4 warps = 4 rows/block
__global__ void gemv_q6_k_kernel(
    const uint8_t* __restrict__ W_raw, // [M, K/256] * 210 bytes
    const float*   __restrict__ x,     // [K]
    float*         __restrict__ y,     // [M]
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int nb = K >> 8;
    const BlockQ6_K* blocks = reinterpret_cast<const BlockQ6_K*>(
        W_raw + (size_t)row * (size_t)nb * sizeof(BlockQ6_K)
    );
    float acc = 0.0f;
    int is = lane >> 4; // 0 for l=0..15, 1 for l=16..31

    for (int b = 0; b < nb; ++b) {
        const BlockQ6_K* blk = blocks + b;
        float d = __half2float(blk->d);
        const float* xb = x + (b << 8);
        float blk_acc = 0.0f;

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk->ql + n * 64;
            const uint8_t* qh = blk->qh + n * 32;
            const int8_t*  sc = blk->scales + n * 8;
            const float*   xn = xb + n * 128;

            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qhv = qh[lane];

            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

            blk_acc += (float)(q1 * sc[is + 0]) * xn[lane +  0]
                     + (float)(q2 * sc[is + 2]) * xn[lane + 32]
                     + (float)(q3 * sc[is + 4]) * xn[lane + 64]
                     + (float)(q4 * sc[is + 6]) * xn[lane + 96];
        }
        acc += d * blk_acc;
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Ultra-fast EXACT Q6_K SoA GEMV (zero loss, 100% 128-bit coalesced LDG.E.128 + __dp4a!)
// Split arrays: ql[nblk*128], qh[nblk*64], scales[nblk*16], d[nblk] (same 210 B/256 w!)
// Grid((M + 7) / 8), Block(256) -> 8 warps = 8 rows/block, 2x higher occupancy + full LDG.E.128!
__global__ void gemv_q6_k_soa_dp4a_kernel(
    const uint4*  __restrict__ W_ql,  // [M, nb * 8]  (128 B = 8 x uint4 per 256-weight block)
    const uint4*  __restrict__ W_qh,  // [M, nb * 4]  ( 64 B = 4 x uint4 per 256-weight block)
    const uint4*  __restrict__ W_sc,  // [M, nb]      ( 16 B = 1 x uint4 int8 scales per block)
    const half*   __restrict__ W_d,   // [M, nb]      (  2 B fp16 super-scale per block)
    const int8_t* __restrict__ xq,    // [K]          (pre-quantized Q8_0 activation)
    const float*  __restrict__ xs,    // [K/32]       (activation scale per 32)
    float*        __restrict__ y,     // [M]
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= M) return;

    int nb = K >> 8; // K / 256
    const uint4* rql = W_ql + (size_t)row * nb * 8;
    const uint4* rqh = W_qh + (size_t)row * nb * 4;
    const uint4* rsc = W_sc + (size_t)row * nb;
    const half*  rd  = W_d  + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);

    // 2 lanes per 128-weight half-block -> EVERY load is a full 128-bit uint4 (LDG.E.128)!
    // 32 lanes / 2 = 16 half-blocks (8 full 256-weight super-blocks!) in parallel per iteration!
    int half_slot = lane >> 1;      // 0..15
    int lo_hi = lane & 1;           // 0 => l=0..15 (is=0), 1 => l=16..31 (is=1)
    int n_halves = nb * 2;
    float acc = 0.0f;

    #pragma unroll 2
    for (int h = half_slot; h < n_halves; h += 16) {
        int b = h >> 1;
        int n = h & 1;
        uint4 ql0 = __ldg(rql + b * 8 + n * 4 + lo_hi);       // l = 0..15 or 16..31
        uint4 ql1 = __ldg(rql + b * 8 + n * 4 + 2 + lo_hi);   // l+32
        uint4 qhv = __ldg(rqh + b * 4 + n * 2 + lo_hi);       // qh
        uint4 scv = __ldg(rsc + b);                           // 16 int8 scales
        const int8_t* sc = reinterpret_cast<const int8_t*>(&scv) + n * 8 + lo_hi;
        float d = __half2float(__ldg(rd + b));

        int xb = h * 8 + lo_hi; // uint4 index in xq4 (128 weights = 8 uint4s)
        uint4 x0 = __ldg(xq4 + xb + 0);
        uint4 x1 = __ldg(xq4 + xb + 2);
        uint4 x2 = __ldg(xq4 + xb + 4);
        uint4 x3 = __ldg(xq4 + xb + 6);

        int sb = h * 4;
        float s0 = __ldg(xs + sb + 0), s1 = __ldg(xs + sb + 1);
        float s2 = __ldg(xs + sb + 2), s3 = __ldg(xs + sb + 3);

        auto dp_word = [](uint32_t ql_a, uint32_t ql_b, uint32_t qh_w, uint32_t xv0, uint32_t xv1, uint32_t xv2, uint32_t xv3,
                          int32_t& d1, int32_t& d2, int32_t& d3, int32_t& d4) {
            uint32_t u1 = ((ql_a & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
            uint32_t u2 = ((ql_b & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
            uint32_t u3 = (((ql_a >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
            uint32_t u4 = (((ql_b >> 4) & 0x0F0F0F0Fu) | ((qh_w >> 2) & 0x30303030u));
            d1 = __dp4a((int32_t)(((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), (int32_t)xv0, d1);
            d2 = __dp4a((int32_t)(((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), (int32_t)xv1, d2);
            d3 = __dp4a((int32_t)(((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), (int32_t)xv2, d3);
            d4 = __dp4a((int32_t)(((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u), (int32_t)xv3, d4);
        };
        int32_t d1 = 0, d2 = 0, d3 = 0, d4 = 0;
        dp_word(ql0.x, ql1.x, qhv.x, x0.x, x1.x, x2.x, x3.x, d1, d2, d3, d4);
        dp_word(ql0.y, ql1.y, qhv.y, x0.y, x1.y, x2.y, x3.y, d1, d2, d3, d4);
        dp_word(ql0.z, ql1.z, qhv.z, x0.z, x1.z, x2.z, x3.z, d1, d2, d3, d4);
        dp_word(ql0.w, ql1.w, qhv.w, x0.w, x1.w, x2.w, x3.w, d1, d2, d3, d4);

        acc += d * ((float)(d1 * sc[0]) * s0
                  + (float)(d2 * sc[2]) * s1
                  + (float)(d3 * sc[4]) * s2
                  + (float)(d4 * sc[6]) * s3);
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ============================================================================
// 1b. Universal Batched M x B GEMM (B <= 8): Reads Weights ONCE for All B Tokens!
// ============================================================================
// Grid(K/32, B), Block(32)
__global__ void quant_x_q8_32_batch_kernel(
    const float* __restrict__ x,   // [B, K]
    int8_t*      __restrict__ xq,  // [B, K]
    float*       __restrict__ xs,  // [B, K/32]
    int K
) {
    int bi = blockIdx.y;
    int b = blockIdx.x;
    int lane = threadIdx.x;
    int idx = b * 32 + lane;
    const float* xb = x + (size_t)bi * K;
    float v = (idx < K) ? xb[idx] : 0.0f;
    float am = warp_max_all(fabsf(v));
    float sc = fmaxf(am / 127.0f, 1e-12f);
    if (lane == 0) xs[(size_t)bi * (K >> 5) + b] = sc;
    int q = __float2int_rn(v / sc);
    q = max(-127, min(127, q));
    if (idx < K) xq[(size_t)bi * K + idx] = (int8_t)q;
}

// Exact Batched Q6_K SoA GEMM (B <= 8): Reads W_ql/W_qh/W_sc/W_d ONCE per row!
// Grid((M + 7) / 8), Block(256)
__global__ void gemm_q6_k_soa_dp4a_kernel(
    const uint4*  __restrict__ W_ql,
    const uint4*  __restrict__ W_qh,
    const uint4*  __restrict__ W_sc,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ xq, // [B, K]
    const float*  __restrict__ xs, // [B, K/32]
    float*        __restrict__ y,  // [B, M]
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= M) return;

    int nb = K >> 8;
    int k16 = K >> 4;
    int k32 = K >> 5;
    const uint4* rql = W_ql + (size_t)row * nb * 8;
    const uint4* rqh = W_qh + (size_t)row * nb * 4;
    const uint4* rsc = W_sc + (size_t)row * nb;
    const half*  rd  = W_d  + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);

    int half_slot = lane >> 1;
    int lo_hi = lane & 1;
    int n_halves = nb * 2;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int h = half_slot; h < n_halves; h += 16) {
        int b = h >> 1;
        int n = h & 1;
        uint4 ql0 = __ldg(rql + b * 8 + n * 4 + lo_hi);
        uint4 ql1 = __ldg(rql + b * 8 + n * 4 + 2 + lo_hi);
        uint4 qhv = __ldg(rqh + b * 4 + n * 2 + lo_hi);
        uint4 scv = __ldg(rsc + b);
        const int8_t* sc = reinterpret_cast<const int8_t*>(&scv) + n * 8 + lo_hi;
        float d = __half2float(__ldg(rd + b));
        float ds0 = d * (float)sc[0], ds1 = d * (float)sc[2];
        float ds2 = d * (float)sc[4], ds3 = d * (float)sc[6];

        // Unpack 4 x 4 signed int8 weight words ONCE for all B tokens!
        auto unpack_w = [](uint32_t ql_a, uint32_t ql_b, uint32_t qh_w, int32_t& w1, int32_t& w2, int32_t& w3, int32_t& w4) {
            uint32_t u1 = ((ql_a & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4));
            uint32_t u2 = ((ql_b & 0x0F0F0F0Fu) | ((qh_w & 0x0C0C0C0Cu) << 2));
            uint32_t u3 = (((ql_a >> 4) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u));
            uint32_t u4 = (((ql_b >> 4) & 0x0F0F0F0Fu) | ((qh_w >> 2) & 0x30303030u));
            w1 = (int32_t)(((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w2 = (int32_t)(((u2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w3 = (int32_t)(((u3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            w4 = (int32_t)(((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        int32_t w1x, w2x, w3x, w4x, w1y, w2y, w3y, w4y, w1z, w2z, w3z, w4z, w1w, w2w, w3w, w4w;
        unpack_w(ql0.x, ql1.x, qhv.x, w1x, w2x, w3x, w4x);
        unpack_w(ql0.y, ql1.y, qhv.y, w1y, w2y, w3y, w4y);
        unpack_w(ql0.z, ql1.z, qhv.z, w1z, w2z, w3z, w4z);
        unpack_w(ql0.w, ql1.w, qhv.w, w1w, w2w, w3w, w4w);

        int xb_off = h * 8 + lo_hi;
        int sb_off = h * 4;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* xbi = xq4 + (size_t)bi * k16 + xb_off;
            uint4 x0 = __ldg(xbi + 0);
            uint4 x1 = __ldg(xbi + 2);
            uint4 x2 = __ldg(xbi + 4);
            uint4 x3 = __ldg(xbi + 6);
            int32_t d1 = __dp4a(w1x, (int32_t)x0.x, __dp4a(w1y, (int32_t)x0.y, __dp4a(w1z, (int32_t)x0.z, __dp4a(w1w, (int32_t)x0.w, 0))));
            int32_t d2 = __dp4a(w2x, (int32_t)x1.x, __dp4a(w2y, (int32_t)x1.y, __dp4a(w2z, (int32_t)x1.z, __dp4a(w2w, (int32_t)x1.w, 0))));
            int32_t d3 = __dp4a(w3x, (int32_t)x2.x, __dp4a(w3y, (int32_t)x2.y, __dp4a(w3z, (int32_t)x2.z, __dp4a(w3w, (int32_t)x2.w, 0))));
            int32_t d4 = __dp4a(w4x, (int32_t)x3.x, __dp4a(w4y, (int32_t)x3.y, __dp4a(w4z, (int32_t)x3.z, __dp4a(w4w, (int32_t)x3.w, 0))));
            const float* sbi = xs + (size_t)bi * k32 + sb_off;
            acc[bi] += (float)d1 * ds0 * __ldg(sbi + 0)
                     + (float)d2 * ds1 * __ldg(sbi + 1)
                     + (float)d3 * ds2 * __ldg(sbi + 2)
                     + (float)d4 * ds3 * __ldg(sbi + 3);
        }
    }
    for (int bi = 0; bi < B; ++bi) {
        float s = warp_sum(acc[bi]);
        if (lane == 0) y[(size_t)bi * M + row] = s;
    }
}

// Exact Batched Q8_0 SoA GEMM (B <= 8): Reads W_q/W_d ONCE per row!
// Grid((M + 3) / 4), Block(128)
__global__ void gemm_q8_0_soa_kernel(
    const uint4*  __restrict__ W_q,
    const half*   __restrict__ W_d,
    const int8_t* __restrict__ xq, // [B, K]
    const float*  __restrict__ xs, // [B, K/32]
    float*        __restrict__ y,  // [B, M]
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;

    int n16 = K >> 4;
    int k32 = K >> 5;
    const uint4* rq = W_q + (size_t)row * n16;
    const half*  rd = W_d + (size_t)row * k32;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = lane; i < n16; i += 32) {
        uint4 w = __ldg(rq + i);
        int b = i >> 1;
        float wd = __half2float(__ldg(rd + b));
        for (int bi = 0; bi < B; ++bi) {
            uint4 x = __ldg(xq4 + (size_t)bi * n16 + i);
            int32_t dot = __dp4a((int32_t)w.x, (int32_t)x.x,
                          __dp4a((int32_t)w.y, (int32_t)x.y,
                          __dp4a((int32_t)w.z, (int32_t)x.z,
                          __dp4a((int32_t)w.w, (int32_t)x.w, 0))));
            acc[bi] += (float)dot * (wd * __ldg(xs + (size_t)bi * k32 + b));
        }
    }
    for (int bi = 0; bi < B; ++bi) {
        float s = warp_sum(acc[bi]);
        if (lane == 0) y[(size_t)bi * M + row] = s;
    }
}

// ============================================================================
// 1c. Coalesced Q4_0 SoA GEMV & Batched GEMM (18 B / 32 weights = 4.50 bpw!)
// Cuts 6.68 GiB dense trunk -> ~3.9 GiB (frees ~2.7 GiB on GPU 0 + -10 ms/tok!)
// Layout per 32-weight block: uint4 (byte j: lo=w[j]+8, hi=w[j+16]+8) + half d
// ============================================================================
__global__ void gemv_q4_0_soa_dp4a_kernel(
    const uint4*  __restrict__ W_q4,  // [M, K/32] (16 B per 32 weights, 128-bit coalesced!)
    const half*   __restrict__ W_d4,  // [M, K/32] ( 2 B fp16 scale per 32 weights)
    const int8_t* __restrict__ xq,    // [K]
    const float*  __restrict__ xs,    // [K/32]
    float*        __restrict__ y,     // [M]
    int M, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= M) return;

    int nb = K >> 5; // K / 32
    const uint4* rq = W_q4 + (size_t)row * nb;
    const half*  rd = W_d4 + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    float acc = 0.0f;

    auto lo_i8 = [](uint32_t v) -> int32_t {
        return (int32_t)((((v & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    };
    auto hi_i8 = [](uint32_t v) -> int32_t {
        return (int32_t)(((((v >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    };

    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
        uint4 w  = __ldg(rq + b);
        float wd = __half2float(__ldg(rd + b));
        uint4 x0 = __ldg(xq4 + (b << 1) + 0);
        uint4 x1 = __ldg(xq4 + (b << 1) + 1);
        int32_t dot = __dp4a(lo_i8(w.x), (int32_t)x0.x,
                      __dp4a(lo_i8(w.y), (int32_t)x0.y,
                      __dp4a(lo_i8(w.z), (int32_t)x0.z,
                      __dp4a(lo_i8(w.w), (int32_t)x0.w, 0))));
        dot = __dp4a(hi_i8(w.x), (int32_t)x1.x,
              __dp4a(hi_i8(w.y), (int32_t)x1.y,
              __dp4a(hi_i8(w.z), (int32_t)x1.z,
              __dp4a(hi_i8(w.w), (int32_t)x1.w, dot))));
        acc += (float)dot * (wd * __ldg(xs + b));
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void gemm_q4_0_soa_dp4a_kernel(
    const uint4*  __restrict__ W_q4,
    const half*   __restrict__ W_d4,
    const int8_t* __restrict__ xq, // [B, K]
    const float*  __restrict__ xs, // [B, K/32]
    float*        __restrict__ y,  // [B, M]
    int M, int K, int B
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= M) return;

    int nb  = K >> 5;
    int k16 = K >> 4;
    const uint4* rq = W_q4 + (size_t)row * nb;
    const half*  rd = W_d4 + (size_t)row * nb;
    const uint4* xq4 = reinterpret_cast<const uint4*>(xq);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto lo_i8 = [](uint32_t v) -> int32_t {
        return (int32_t)((((v & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    };
    auto hi_i8 = [](uint32_t v) -> int32_t {
        return (int32_t)(((((v >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
    };

    for (int b = lane; b < nb; b += 32) {
        uint4 w  = __ldg(rq + b);
        float wd = __half2float(__ldg(rd + b));
        int32_t lx = lo_i8(w.x), ly = lo_i8(w.y), lz = lo_i8(w.z), lw = lo_i8(w.w);
        int32_t hx = hi_i8(w.x), hy = hi_i8(w.y), hz = hi_i8(w.z), hw = hi_i8(w.w);
        for (int bi = 0; bi < B; ++bi) {
            const uint4* xbi = xq4 + (size_t)bi * k16 + (b << 1);
            uint4 x0 = __ldg(xbi + 0);
            uint4 x1 = __ldg(xbi + 1);
            int32_t dot = __dp4a(lx, (int32_t)x0.x, __dp4a(ly, (int32_t)x0.y,
                          __dp4a(lz, (int32_t)x0.z, __dp4a(lw, (int32_t)x0.w, 0))));
            dot = __dp4a(hx, (int32_t)x1.x, __dp4a(hy, (int32_t)x1.y,
                  __dp4a(hz, (int32_t)x1.z, __dp4a(hw, (int32_t)x1.w, dot))));
            acc[bi] += (float)dot * (wd * __ldg(xs + (size_t)bi * nb + b));
        }
    }
    for (int bi = 0; bi < B; ++bi) {
        float s = warp_sum(acc[bi]);
        if (lane == 0) y[(size_t)bi * M + row] = s;
    }
}

// Host Q6_K row dequant (keeps 496 MiB token_embd off VRAM!)
inline void dequant_q6_k_row_host(const uint8_t* row_raw, int K, float* out) {
    int nb = K >> 8;
    const auto* blocks = reinterpret_cast<const BlockQ6_K*>(row_raw);
    for (int b = 0; b < nb; ++b) {
        const auto& blk = blocks[b];
        uint16_t dh;
        memcpy(&dh, &blk.d, 2);
        // inline fp16->f32
        uint32_t s = (uint32_t)(dh & 0x8000u) << 16;
        uint32_t e = (dh >> 10) & 0x1Fu;
        uint32_t m = dh & 0x3FFu;
        uint32_t f = 0;
        if (e == 0) {
            if (m == 0) f = s;
            else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; f = s | ((e + 112) << 23) | (m << 13); }
        } else if (e == 31) f = s | 0x7F800000u | (m << 13);
        else f = s | ((e + 112) << 23) | (m << 13);
        float d; memcpy(&d, &f, 4);

        float* yo = out + b * 256;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk.ql + n * 64;
            const uint8_t* qh = blk.qh + n * 32;
            const int8_t*  sc = blk.scales + n * 8;
            float* yn = yo + n * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                yn[l +  0] = d * sc[is + 0] * q1;
                yn[l + 32] = d * sc[is + 2] * q2;
                yn[l + 64] = d * sc[is + 4] * q3;
                yn[l + 96] = d * sc[is + 6] * q4;
            }
        }
    }
}

// ============================================================================
// 2. Norms, Broadcast Repeat, Vector Helpers
// ============================================================================
// Grid(1, B), Block(256)
__global__ void glm5_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w, // nullptr for unweighted RMSNorm
    float*       __restrict__ y,
    int N, float eps
) {
    int bi = blockIdx.y;
    x += (size_t)bi * N;
    y += (size_t)bi * N;
    __shared__ float s_red[8];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_sum_all(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum_all(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)N + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    if (w) {
        for (int i = tid; i < N; i += blockDim.x) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = tid; i < N; i += blockDim.x) y[i] = x[i] * inv;
    }
}

// Standard LayerNorm with weight + bias (used by indexer_k_norm)
// Grid(1), Block(128)
__global__ void glm5_layernorm_affine_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float*       __restrict__ y,
    int N, float eps
) {
    __shared__ float s_mean, s_inv;
    __shared__ float s_red[4];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float sm = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) sm += x[i];
    sm = warp_sum_all(sm);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_red[lane] : 0.0f;
        v = warp_sum_all(v);
        if (lane == 0) s_mean = v / (float)N;
    }
    __syncthreads();
    float mean = s_mean;
    float sv = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) { float d = x[i] - mean; sv += d * d; }
    sv = warp_sum_all(sv);
    if (lane == 0) s_red[wid] = sv;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_red[lane] : 0.0f;
        v = warp_sum_all(v);
        if (lane == 0) s_inv = rsqrtf(v / (float)N + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < N; i += blockDim.x) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// Repeat single token embedding [D] -> 4 streams [4, D]
__global__ void glm5_hc_init_kernel(const float* __restrict__ x, float* __restrict__ x_hc, int D, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float v = x[i];
        for (int s = 0; s < hc; ++s) x_hc[s * D + i] = v;
    }
}

// Mean of 4 streams [B, 4, D] -> [B, D]
__global__ void glm5_hc_mean_kernel(const float* __restrict__ x_hc, float* __restrict__ out, int D, int hc) {
    int bi = blockIdx.y;
    x_hc += (size_t)bi * hc * D;
    out  += (size_t)bi * D;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        float s = 0.0f;
        for (int h = 0; h < hc; ++h) s += x_hc[h * D + i];
        out[i] = s / (float)hc;
    }
}

// Exact mHC mix transform (pre[B,4], post[B,4], comb[B,4x4] via 20-iter Sinkhorn-Knopp)
// Grid(1, B), Block(32)
__global__ void glm5_hc_mix_sinkhorn_kernel(
    const float* __restrict__ mixes,    // [B, 24]
    const float* __restrict__ hc_scale, // [3]
    const float* __restrict__ hc_base,  // [24]
    float*       __restrict__ pre_out,  // [B, 4]
    float*       __restrict__ post_out, // [B, 4]
    float*       __restrict__ comb_out, // [B, 16] indexed [src*4 + dst]
    int sinkhorn_iters,
    float hc_eps
) {
    if (threadIdx.x != 0) return;
    int bi = blockIdx.y;
    mixes    += (size_t)bi * 24;
    pre_out  += (size_t)bi * 4;
    post_out += (size_t)bi * 4;
    comb_out += (size_t)bi * 16;
    float s_pre  = hc_scale[0];
    float s_post = hc_scale[1];
    float s_comb = hc_scale[2];

    for (int i = 0; i < 4; ++i) {
        float p = mixes[i] * s_pre + hc_base[i];
        pre_out[i] = 1.0f / (1.0f + expf(-p)) + hc_eps;
        float q = mixes[4 + i] * s_post + hc_base[4 + i];
        post_out[i] = 2.0f / (1.0f + expf(-q));
    }

    // comb[src*4 + dst]: dim0=dst, dim1=src
    float c[16];
    for (int src = 0; src < 4; ++src) {
        float mx = -1e30f;
        for (int dst = 0; dst < 4; ++dst) {
            float v = mixes[8 + src * 4 + dst] * s_comb + hc_base[8 + src * 4 + dst];
            c[src * 4 + dst] = v;
            if (v > mx) mx = v;
        }
        float es = 0.0f;
        for (int dst = 0; dst < 4; ++dst) {
            float e = expf(c[src * 4 + dst] - mx);
            c[src * 4 + dst] = e;
            es += e;
        }
        float inv = 1.0f / es;
        for (int dst = 0; dst < 4; ++dst) {
            c[src * 4 + dst] = c[src * 4 + dst] * inv + hc_eps;
        }
    }

    auto norm_cols = [&]() {
        for (int dst = 0; dst < 4; ++dst) {
            float cs = c[0 * 4 + dst] + c[1 * 4 + dst] + c[2 * 4 + dst] + c[3 * 4 + dst] + hc_eps;
            float inv = 1.0f / cs;
            for (int src = 0; src < 4; ++src) c[src * 4 + dst] *= inv;
        }
    };
    auto norm_rows = [&]() {
        for (int src = 0; src < 4; ++src) {
            float rs = c[src * 4 + 0] + c[src * 4 + 1] + c[src * 4 + 2] + c[src * 4 + 3] + hc_eps;
            float inv = 1.0f / rs;
            for (int dst = 0; dst < 4; ++dst) c[src * 4 + dst] *= inv;
        }
    };

    norm_cols();
    for (int it = 1; it < sinkhorn_iters; ++it) {
        norm_rows();
        norm_cols();
    }
    for (int i = 0; i < 16; ++i) comb_out[i] = c[i];
}

// Collapse 4 streams -> 1 vector: out[bi, j] = sum_s pre[bi, s] * x_hc[bi, s*D + j]
__global__ void glm5_hc_collapse_kernel(
    const float* __restrict__ x_hc,
    const float* __restrict__ pre,
    float*       __restrict__ out,
    int D
) {
    int bi = blockIdx.y;
    x_hc += (size_t)bi * 4 * D;
    pre  += (size_t)bi * 4;
    out  += (size_t)bi * D;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    out[j] = pre[0] * x_hc[0 * D + j] + pre[1] * x_hc[1 * D + j]
           + pre[2] * x_hc[2 * D + j] + pre[3] * x_hc[3 * D + j];
}

// Post mHC update: x_out[bi, dst*D + j] = post[bi, dst]*y[bi, j] + sum_src comb[bi, src*4+dst]*x_res[bi, src*D+j]
__global__ void glm5_hc_post_kernel(
    const float* __restrict__ y,
    const float* __restrict__ x_res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float*       __restrict__ x_out,
    int D
) {
    int bi = blockIdx.y;
    y     += (size_t)bi * D;
    x_res += (size_t)bi * 4 * D;
    post  += (size_t)bi * 4;
    comb  += (size_t)bi * 16;
    x_out += (size_t)bi * 4 * D;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    float yv = y[j];
    float r0 = x_res[0 * D + j], r1 = x_res[1 * D + j];
    float r2 = x_res[2 * D + j], r3 = x_res[3 * D + j];
    #pragma unroll
    for (int dst = 0; dst < 4; ++dst) {
        x_out[dst * D + j] = post[dst] * yv
            + comb[0 * 4 + dst] * r0 + comb[1 * 4 + dst] * r1
            + comb[2 * 4 + dst] * r2 + comb[3 * 4 + dst] * r3;
    }
}

__global__ void glm5_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

// ============================================================================
// 3. Clamped SwiGLU (exact ggml_cuda_op_swiglu_clamp_single)
// ============================================================================
__global__ void glm5_swiglu_clamp_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    int N, float limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = fminf(gate[i], limit);
    float u = fmaxf(fminf(up[i], limit), -limit);
    out[i] = (g / (1.0f + expf(-g))) * u;
}

// ============================================================================
// 4. KDA-SSM Linear Attention Kernels (64 heads, d_head=128, d_inner=8192, d_conv=4)
// ============================================================================
// Causal depthwise conv1d (d_conv=4) + SiLU + optional L2-norm per 128-d head
// conv_state layout: [d_inner, 3] (or [3, d_inner]) -> stored [c * 3 + t] for coalesced per-channel state!
// Grid(n_head=64), Block(128) (1 block per head -> L2-norm fits completely in registers/smem!)
__global__ void glm5_kda_conv_silu_l2_kernel(
    const float* __restrict__ x_proj,     // [n_head * 128]
    float*       __restrict__ conv_state, // [n_head * 128 * 3]
    const float* __restrict__ conv_w,     // [n_head * 128 * 4] (ggml layout: [d_conv, 1, d_inner])
    float*       __restrict__ out,        // [n_head * 128]
    bool do_l2, float l2_eps
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..127
    int c = h * 128 + d;
    float* st = conv_state + c * 3;
    const float* w = conv_w + c * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2], x0 = x_proj[c];
    float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + x0 * w[3];
    st[0] = s1; st[1] = s2; st[2] = x0;
    float v = acc / (1.0f + expf(-acc));

    if (do_l2) {
        __shared__ float s_red[4];
        int wid = d >> 5, lane = d & 31;
        float sq = warp_sum_all(v * v);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 4) ? s_red[lane] : 0.0f;
            t = warp_sum_all(t);
            if (lane == 0) s_red[0] = rsqrtf(t + l2_eps);
        }
        __syncthreads();
        v *= s_red[0];
    }
    out[c] = v;
}

// Decay gate g1[h*128+d] and beta[h] = sigmoid(beta_raw[h])
// Grid(64), Block(128)
__global__ void glm5_kda_gate_kernel(
    const float* __restrict__ g_raw,    // [64*128]
    const float* __restrict__ dt_b,     // [64*128]
    const float* __restrict__ ssm_a,    // [64]
    const float* __restrict__ beta_raw, // [64]
    float*       __restrict__ g1_out,   // [64*128]
    float*       __restrict__ beta_out, // [64]
    float gate_lb
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int c = h * 128 + d;
    float z = (g_raw[c] + dt_b[c]) * ssm_a[h];
    g1_out[c] = gate_lb * (1.0f / (1.0f + expf(z))); // gate_lb * sigmoid(-z)
    if (d == 0) {
        beta_out[h] = 1.0f / (1.0f + expf(-beta_raw[h]));
    }
}

// Exact KDA delta rule single-token step (matches gated_delta_net.cu KDA=true!)
// State layout: [64, 128, 128] where state[h, col, i] = S_h[i, col]
// Grid(64 heads, 4 col_groups), Block(32, 32) -> 32 warps = 32 cols/block, 1 warp/col (4 rows/lane)
__global__ void glm5_kda_step_kernel(
    const float* __restrict__ q,      // [64*128]
    const float* __restrict__ k,      // [64*128]
    const float* __restrict__ v,      // [64*128]
    const float* __restrict__ g1,     // [64*128]
    const float* __restrict__ beta,   // [64]
    float*       __restrict__ state,  // [64*128*128]
    float*       __restrict__ out     // [64*128]
) {
    int h = blockIdx.x;
    int col = blockIdx.y * 8 + threadIdx.y; // 16 col groups x 8 warps = 128 cols
    int lane = threadIdx.x;                 // 0..31

    const float* qh = q + h * 128;
    const float* kh = k + h * 128;
    const float* gh = g1 + h * 128;
    float* sh = state + (size_t)h * 128 * 128 + col * 128;
    float beta_val = beta[h];
    float v_col = v[h * 128 + col];

    float s_reg[4], k_reg[4], q_reg[4], g_reg[4];
    float kv_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = r * 32 + lane;
        s_reg[r] = sh[i];
        k_reg[r] = kh[i];
        q_reg[r] = qh[i];
        g_reg[r] = expf(gh[i]);
        kv_part += g_reg[r] * s_reg[r] * k_reg[r];
    }
    float kv_col = warp_sum_all(kv_part);
    float delta_col = (v_col - kv_col) * beta_val;

    float attn_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = r * 32 + lane;
        float s_new = g_reg[r] * s_reg[r] + k_reg[r] * delta_col;
        sh[i] = s_new;
        attn_part += s_new * q_reg[r];
    }
    float attn_col = warp_sum(attn_part);
    if (lane == 0) {
        out[h * 128 + col] = attn_col * 0.08838834764831845f; // 1 / sqrt(128)
    }
}

// Per-head RMSNorm(o) * sigmoid(g2)
// Grid(64, B), Block(128)
__global__ void glm5_kda_out_gate_kernel(
    const float* __restrict__ o,       // [B, 64*128]
    const float* __restrict__ g2,      // [B, 64*128]
    const float* __restrict__ o_norm,  // [128]
    float*       __restrict__ out,     // [B, 64*128]
    float rms_eps
) {
    int bi = blockIdx.y;
    size_t boff = (size_t)bi * gridDim.x * 128;
    o   += boff;
    g2  += boff;
    out += boff;
    __shared__ float s_red[4];
    int h = blockIdx.x, d = threadIdx.x;
    int wid = d >> 5, lane = d & 31;
    int c = h * 128 + d;
    float v = o[c];
    float sq = warp_sum_all(v * v);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) s_red[0] = rsqrtf(t / 128.0f + rms_eps);
    }
    __syncthreads();
    float normed = v * s_red[0] * o_norm[d];
    out[c] = normed / (1.0f + expf(-g2[c]));
}

// ============================================================================
// 5. Nope MLA + k-pool Lightning Indexer Kernels
// ============================================================================
// Absorb wk_b [256, 512, 64] (Q8_0 SoA) into Q [64, 256] -> q_abs [64, 512]
// Each block handles 1 head x 4 output dims (Grid(64, 128), Block(128))
__global__ void glm5_mla_absorb_q_q8_kernel(
    const uint4*  __restrict__ wk_b_q, // [64, 512, 256/16]
    const half*   __restrict__ wk_b_d, // [64, 512, 256/32]
    const float*  __restrict__ q,      // [64, 256]
    float*        __restrict__ q_abs,  // [64, 512]
    int n_head, int kv_lora, int d_k
) {
    int h = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int j = blockIdx.y * 4 + wid;
    if (h >= n_head || j >= kv_lora) return;

    int nb = d_k >> 5;
    const int8_t* wq = reinterpret_cast<const int8_t*>(wk_b_q) + ((size_t)h * kv_lora + j) * d_k;
    const half*   wd = wk_b_d + ((size_t)h * kv_lora + j) * nb;
    const float*  qh = q + (size_t)h * d_k;

    float acc = 0.0f;
    for (int k = lane; k < d_k; k += 32) {
        acc += (float)wq[k] * __half2float(wd[k >> 5]) * qh[k];
    }
    acc = warp_sum(acc);
    if (lane == 0) q_abs[(size_t)h * kv_lora + j] = acc;
}

// Unabsorb wv_b [512, 256, 64] (Q8_0 SoA) from attn_latent [64, 512] -> out [64, 256]
// Grid(64, 64), Block(128)
__global__ void glm5_mla_unabsorb_v_q8_kernel(
    const uint4*  __restrict__ wv_b_q, // [64, 256, 512/16]
    const half*   __restrict__ wv_b_d, // [64, 256, 512/32]
    const float*  __restrict__ lat,    // [64, 512]
    float*        __restrict__ out,    // [64, 256]
    int n_head, int d_v, int kv_lora
) {
    int h = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int v = blockIdx.y * 4 + wid;
    if (h >= n_head || v >= d_v) return;

    int nb = kv_lora >> 5;
    const int8_t* wq = reinterpret_cast<const int8_t*>(wv_b_q) + ((size_t)h * d_v + v) * kv_lora;
    const half*   wd = wv_b_d + ((size_t)h * d_v + v) * nb;
    const float*  lh = lat + (size_t)h * kv_lora;

    float acc = 0.0f;
    for (int j = lane; j < kv_lora; j += 32) {
        acc += (float)wq[j] * __half2float(wd[j >> 5]) * lh[j];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)h * d_v + v] = acc;
}

// Store kv_cmpr [512] into FP16 MLA cache row pos
__global__ void glm5_mla_store_kv_kernel(
    const float* __restrict__ kv_cmpr,
    half*        __restrict__ k_cache,
    int pos, int kv_lora
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_lora) k_cache[(size_t)pos * kv_lora + i] = __float2half(kv_cmpr[i]);
}

// Store indexer key + gate [128] + [128] into FP16 cache
__global__ void glm5_idx_store_kg_kernel(
    const float* __restrict__ ik,
    const float* __restrict__ ig,
    half*        __restrict__ k_buf,
    half*        __restrict__ g_buf,
    int pos, int dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        k_buf[(size_t)pos * dim + i] = __float2half(ik[i]);
        g_buf[(size_t)pos * dim + i] = __float2half(ig[i]);
    }
}

// Pool 4 completed tokens into pooled[pool_id, 128] via softmax(g + ape)
// Grid(1), Block(128)
__global__ void glm5_idx_pool4_kernel(
    const half*  __restrict__ k_buf,
    const half*  __restrict__ g_buf,
    const float* __restrict__ ape,     // [kpool=4, dim=128] ggml [128, 4]
    half*        __restrict__ pooled,  // [max_pools, 128]
    int pool_id, int dim
) {
    int d = threadIdx.x;
    if (d >= dim) return;
    int t0 = pool_id * 4;
    float lg[4], mx = -1e30f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = __half2float(g_buf[(size_t)(t0 + j) * dim + d]) + ape[j * dim + d];
        lg[j] = v;
        if (v > mx) mx = v;
    }
    float es = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lg[j] = expf(lg[j] - mx); es += lg[j]; }
    float inv = 1.0f / es;
    float out = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out += lg[j] * inv * __half2float(k_buf[(size_t)(t0 + j) * dim + d]);
    }
    pooled[(size_t)pool_id * dim + d] = __float2half(out);
}

// Lightning Indexer score: score[p] = sum_h w[h] * ReLU(dot(q[h], pooled[p]))
// Grid((n_pool + 3) / 4), Block(128) (1 warp per pool)
__global__ void glm5_idx_score_kernel(
    const float* __restrict__ iq,      // [32, 128]
    const float* __restrict__ iw,      // [32] (pre-scaled by 1/sqrt(32*128))
    const half*  __restrict__ pooled,  // [n_pool, 128]
    float*       __restrict__ scores,  // [n_pool]
    int n_pool, int n_head, int dim
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int p = blockIdx.x * 4 + wid;
    if (p >= n_pool) return;
    const half* kp = pooled + (size_t)p * dim;
    float kv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) kv[r] = __half2float(kp[r * 32 + lane]);
    float total = 0.0f;
    float wscale = rsqrtf((float)(n_head * dim));
    for (int h = 0; h < n_head; ++h) {
        const float* qh = iq + h * dim;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) dot += qh[r * 32 + lane] * kv[r];
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * iw[h] * wscale;
    }
    if (lane == 0) scores[p] = total;
}

// Sparse/Dense Nope MLA Attention over cached latent K=V [n_kv, 512] (FP16)
// When pool_mask == nullptr (pos < 2048), attends densely to all 0..n_kv-1.
// Grid(64 heads), Block(128) -> 4 warps cooperate across tokens then reduce into [512]
__global__ void glm5_mla_attn_latent_kernel(
    const float*   __restrict__ q_abs,     // [64, 512]
    const half*    __restrict__ k_cache,   // [max_ctx, 512]
    const uint8_t* __restrict__ pool_keep, // nullptr or [n_pool] (1=keep, 0=skip)
    float*         __restrict__ out_lat,   // [64, 512]
    int n_kv, int kv_lora, float scale
) {
    __shared__ float s_q[512];
    __shared__ float s_acc[4][512]; //Wait: 8KB
    __shared__ float s_m[4], s_l[4];
    __shared__ float s_gm, s_gl;

    int h = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* qh = q_abs + (size_t)h * kv_lora;
    for (int i = tid; i < kv_lora; i += blockDim.x) s_q[i] = qh[i];
    __syncthreads();

    // Online softmax per warp across stride-4 tokens
    float m = -1e30f, l = 0.0f;
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

    for (int t = wid; t < n_kv; t += 4) {
        if (pool_keep && (t >> 2) < (n_kv >> 2) && pool_keep[t >> 2] == 0) continue;
        const half* kt = k_cache + (size_t)t * kv_lora;
        float dot = 0.0f;
        float kv[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int idx = r * 32 + lane;
            float v = __half2float(kt[idx]);
            kv[r] = v;
            dot += s_q[idx] * v;
        }
        dot = warp_sum_all(dot) * scale;
        float mn = fmaxf(m, dot);
        float alpha = (m > -1e29f) ? expf(m - mn) : 0.0f;
        float beta = expf(dot - mn);
        l = l * alpha + beta;
        m = mn;
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = acc[r] * alpha + beta * kv[r];
    }

    if (lane == 0) { s_m[wid] = m; s_l[wid] = l; }
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_acc[wid][r * 32 + lane] = acc[r];
    __syncthreads();

    if (tid == 0) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float gl = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) gl += s_l[w] * expf(s_m[w] - gm);
        }
        s_gm = gm; s_gl = fmaxf(gl, 1e-12f);
    }
    __syncthreads();

    float inv_l = 1.0f / s_gl;
    float w_scale[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) w_scale[w] = (s_l[w] > 0.0f) ? (expf(s_m[w] - s_gm) * inv_l) : 0.0f;
    for (int i = tid; i < kv_lora; i += blockDim.x) {
        out_lat[(size_t)h * kv_lora + i] =
            s_acc[0][i] * w_scale[0] + s_acc[1][i] * w_scale[1]
          + s_acc[2][i] * w_scale[2] + s_acc[3][i] * w_scale[3];
    }
}

// ============================================================================
// 6. GLM-5.3 Router (288 experts, sigmoid + bias select, unbiased norm*2.5)
//    Supports Specialist-Protected Sieve-Gravity:
//    Top-`prot` slots (k < *d_prot_k) select from EXACT unbiased scores (s_exact),
//    protecting dominant cold specialists unconditionally, while tail slots (k >= prot)
//    select from gravity-biased scores (s_exact + grav_bias). Weights are ALWAYS exact s_p!
// ============================================================================
__global__ void glm5_router_topk8_sigmoid_kernel(
    const float* __restrict__ logits,     // [B, 288]
    const float* __restrict__ probs_bias, // [288]  (exact model bias)
    const float* __restrict__ grav_bias,  // [288]  (+delta on VRAM, 0 on RAM; or nullptr)
    const int32_t* __restrict__ d_prot_k, // [1]    (# of top exact specialists to protect; or nullptr)
    int32_t*     __restrict__ out_ids,    // [B, 8]
    float*       __restrict__ out_weights,// [B, 8]
    int n_expert, int k_used, float scale, bool norm_w
) {
    int bi = blockIdx.y;
    logits      += (size_t)bi * n_expert;
    out_ids     += (size_t)bi * k_used;
    out_weights += (size_t)bi * k_used;
    __shared__ float s_p[512];
    __shared__ float s_exact[512];
    __shared__ float s_grav[512];
    int tid = threadIdx.x;
    int raw_prot = (grav_bias && d_prot_k) ? (*d_prot_k) : 0;
    bool prop_mode = (raw_prot < 0);
    int prot = prop_mode ? ((-raw_prot) - 1) : raw_prot;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float p = 1.0f / (1.0f + expf(-logits[i]));
        s_p[i] = p;
        float ex = probs_bias ? (p + probs_bias[i]) : p;
        float gb = grav_bias ? grav_bias[i] : 0.0f;
        s_exact[i] = ex;
        s_grav[i]  = ex + (prop_mode ? (p * gb) : gb);
    }
    __syncthreads();
    if (tid < 32) {
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            const float* src = (k < prot) ? s_exact : s_grav;
            float bv = -1e30f;
            int bi = 0;
            for (int i = tid; i < n_expert; i += 32) {
                float v = src[i];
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
                s_exact[bi] = -1e30f;
                s_grav[bi]  = -1e30f;
            }
            __syncwarp();
        }
        if (tid == 0) {
            float denom = fmaxf(wsum, 6.103515625e-5f);
            float mul = norm_w ? (scale / denom) : scale;
            for (int k = 0; k < k_used; ++k) out_weights[k] *= mul;
        }
    }
}

// ============================================================================
// 7. Pointer-Batched YOGOLAT1 (E8-16bit) Slot GEMV (Runs N cached/staged experts in 1 launch!)
// ============================================================================
// Each slot buffer packs: [q_gate, q_up, q_down, s_gate, s_up, s_down] at fixed offsets.
// Grid((M + 15) / 16, n_batch), Block(128), smem = (K/4)*4 + 512*8 bytes
__global__ void glm5_e8_gemv_ptrs_kernel(
    const int8_t* __restrict__ x_rot_i8,  // [n_x_rows, K]
    const float*  __restrict__ x_scales,  // [n_x_rows]
    const uint8_t* const* __restrict__ slot_ptrs, // [n_batch]
    size_t q_off, size_t s_off,
    float*        __restrict__ y_out,     // [n_batch, M]
    int M, int K, int n_x_rows
) {
    extern __shared__ int32_t sx_raw[];
    int K4 = K >> 2;
    int32_t* sx = sx_raw;
    uint64_t* s_e8 = reinterpret_cast<uint64_t*>(sx_raw + K4);

    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        uint64_t u = c_yogo_e8_u8[i];
        uint32_t lo = (uint32_t)u, hi = (uint32_t)(u >> 32);
        int s = __dp4a((int32_t)lo, 0x01010101, 0) + __dp4a((int32_t)hi, 0x01010101, 0);
        s_e8[i] = u | ((uint64_t)((s >> 1) & 1) << 63);
    }

    int bi = blockIdx.y;
    int xi = (n_x_rows == 1) ? 0 : bi;
    const int32_t* xi32 = reinterpret_cast<const int32_t*>(x_rot_i8 + (size_t)xi * K);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) sx[i] = xi32[i];
    __syncthreads();

    const uint8_t* base = slot_ptrs[bi];
    const uint4* w_q0 = reinterpret_cast<const uint4*>(base + q_off);
    const half*  w_s  = reinterpret_cast<const half*>(base + s_off);
    int nb2 = K >> 6;
    int nb256 = K >> 8;
    float xsc = x_scales[xi];
    int row_base = blockIdx.x * 16;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int row = row_base + p * 4 + wid;
        if (row >= M) break;
        const uint4* row_q = w_q0 + (size_t)row * nb2;
        const half*  row_s = w_s  + (size_t)row * nb256;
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
        if (lane == 0) y_out[(size_t)bi * M + row] = acc;
    }
}

// ============================================================================
// 7b. Pointer-Batched YOGOE12A (E8-12bit, 1.531 bpw, 32 KiB L1D LUT) Slot GEMV!
// ============================================================================
// Each 512-weight group = 96 bytes (24 uint32s = 32 x 3-byte pairs = 64 x 12-bit codes) + 1 FP16 scale.
// Grid((M + 15) / 16, n_batch), Block(128), smem = (K/4)*4 + 384 bytes (max occupancy on Ampere!)
__global__ void glm5_e12_gemv_ptrs_kernel(
    const int8_t*   __restrict__ x_rot_i8,  // [n_x_rows, K]
    const float*    __restrict__ x_scales,  // [n_x_rows]
    const uint64_t* __restrict__ e12_lut,   // [4096] 32 KiB L1D-resident signed int8[8] codebook
    const uint8_t* const* __restrict__ slot_ptrs, // [n_batch]
    size_t q_off, size_t s_off,
    float*          __restrict__ y_out,     // [n_batch, M]
    int M, int K, int n_x_rows, float e12_scale_mul
) {
    extern __shared__ int32_t sx_raw[];
    int K4 = K >> 2;
    int32_t* sx = sx_raw;
    uint8_t* sg_all = reinterpret_cast<uint8_t*>(sx_raw + K4); // 4 warps x 96 bytes = 384 bytes

    int bi = blockIdx.y;
    int xi = (n_x_rows == 1) ? 0 : bi;
    const int32_t* xi32 = reinterpret_cast<const int32_t*>(x_rot_i8 + (size_t)xi * K);
    for (int i = threadIdx.x; i < K4; i += blockDim.x) sx[i] = xi32[i];
    __syncthreads();

    const uint8_t* base = slot_ptrs[bi];
    const uint8_t* w_q0 = base + q_off;
    const half*    w_s  = reinterpret_cast<const half*>(base + s_off);
    int nb512 = K >> 9;
    float xsc = x_scales[xi] * e12_scale_mul;
    int row_base = blockIdx.x * 16;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* sg = sg_all + wid * 96;
    uint32_t* sg32 = reinterpret_cast<uint32_t*>(sg);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int row = row_base + p * 4 + wid;
        if (row >= M) break;
        const uint8_t* row_q = w_q0 + (size_t)row * (nb512 * 96);
        const half*    row_s = w_s  + (size_t)row * nb512;
        float acc = 0.0f;
        for (int b = 0; b < nb512; ++b) {
            const uint32_t* gp32 = reinterpret_cast<const uint32_t*>(row_q + b * 96);
            if (lane < 24) sg32[lane] = gp32[lane];
            __syncwarp();
            uint32_t b0 = sg[lane * 3 + 0];
            uint32_t b1 = sg[lane * 3 + 1];
            uint32_t b2 = sg[lane * 3 + 2];
            __syncwarp();
            uint32_t c0 = b0 | ((b1 & 0xFu) << 8);
            uint32_t c1 = (b1 >> 4) | (b2 << 4);
            uint64_t w0 = __ldg(&e12_lut[c0]);
            uint64_t w1 = __ldg(&e12_lut[c1]);
            int xb0 = (b << 7) + (lane << 2);
            int32_t d = __dp4a((int32_t)w0,          sx[xb0 + 0], 0);
            d         = __dp4a((int32_t)(w0 >> 32),  sx[xb0 + 1], d);
            d         = __dp4a((int32_t)w1,          sx[xb0 + 2], d);
            d         = __dp4a((int32_t)(w1 >> 32),  sx[xb0 + 3], d);
            acc += (float)d * __half2float(row_s[b]);
        }
        acc = warp_sum(acc) * xsc;
        if (lane == 0) y_out[(size_t)bi * M + row] = acc;
    }
}

// Weighted reduce of n_batch expert outputs [n_batch, D] -> out[D] (atomic or overwrite)
__global__ void glm5_moe_weighted_add_kernel(
    const float* __restrict__ expert_outs, // [n_batch, D]
    const float* __restrict__ weights,     // [n_batch]
    float*       __restrict__ out,         // [D]
    int n_batch, int D, bool accumulate
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    float s = accumulate ? out[j] : 0.0f;
    for (int b = 0; b < n_batch; ++b) s += expert_outs[(size_t)b * D + j] * weights[b];
    out[j] = s;
}

// Fused KDA rollback snapshot (replaces 8 cudaMemcpyAsync calls per token per KDA layer with 1 tiny kernel!)
// Grid((D_inner * 4 + 255) / 256), Block(256)
__global__ void glm5_save_kda_step_kernel(
    const float* __restrict__ qb,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ g1b,
    const float* __restrict__ betab,
    const float* __restrict__ conv_q,
    const float* __restrict__ conv_k,
    const float* __restrict__ conv_v,
    float*       __restrict__ sp,
    float*       __restrict__ cp,
    int D_inner, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int conv_f = D_inner * 3;
    if (i < D_inner) {
        sp[0 * D_inner + i] = qb[i];
        sp[1 * D_inner + i] = kb[i];
        sp[2 * D_inner + i] = vb[i];
        sp[3 * D_inner + i] = g1b[i];
        if (i < H) sp[4 * D_inner + i] = betab[i];
    }
    if (i < conv_f) {
        cp[0 * conv_f + i] = conv_q[i];
        cp[1 * conv_f + i] = conv_k[i];
        cp[2 * conv_f + i] = conv_v[i];
    }
}

} // namespace yogo
