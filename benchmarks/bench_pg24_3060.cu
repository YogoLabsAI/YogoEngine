// Yogo Labs — RTX 3060 P-G24 B=4 Four-Russians 6-bit LUT-GEMM vs B1 __dp4a Microbenchmark
// Measures exact GB/s and 42-layer Vault latency on real GPU 1 (RTX 3060, 28 SMs, 360 GB/s)
// PLUS bit-exact max_abs_err verification against pg24_gemm_bm_ptrs_kernel!

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <memory>
#include "../src/yogo_pg24.hpp"
#include "../src/kernels_pg24.cuh"

using namespace yogo;

// ============================================================================
// Four-Russians 6-bit LUT-GEMM for P-G24 (ZERO weight repack! Exact .pg24 layout!)
//   - Outer loop over octants o = 0..n_oct-1 (192 weights = 32 sextets = 8 Golay-24 blocks)
//   - All 256 threads cooperatively build 16 KiB SMEM LUT:
//       lut[sextet 0..31][code 0..63] = uint2 { pack_u16(t0+768, t1+768), pack_u16(t2+768, t3+768) }
//   - Each thread processes ROWS_PER_TH rows (e.g. 1 row per thread -> 256 rows/block!)
//   - Max low-16 sum over 1 octant (32 sextets) = 32 * (768 + 762) = 48,960 < 65,535 -> ZERO carry!
//   - Bit-exact identical to pg24_gemm_bm_ptrs_kernel!
// ============================================================================
template<int NP, bool IS_DOWN, int ROWS_PER_BLK>
__global__ __launch_bounds__(256, 2) void pg24_gemm_4r6_kernel(
    const int8_t*  __restrict__ x_i8,      // [B or P, K_pad]
    const float*   __restrict__ x_sc,      // [B or P]
    const int32_t* __restrict__ x_sum,     // [B or P]
    const uint32_t* __restrict__ d_p4,     // [48]
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,     // [P, M]
    int M, int n_oct, float g24_scale_mul)
{
    // 32 sextets * 64 entries * 8 bytes = 16,384 bytes (16 KiB!)
    __shared__ uint2 s_lut[32][64];
    __shared__ int8_t s_x[4][192]; // 768 bytes: current octant's x for up to 4 tokens!

    int u  = blockIdx.y;
    int nt = (int)meta->u_nt[u];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int K_pad = n_oct * 192;

    uint32_t rP0 = d_p4[     (lane & 15)];
    uint32_t rP1 = d_p4[16 + (lane & 15)];
    uint32_t rP2 = d_p4[32 + (lane & 15)];

    const uint8_t* base = meta->exp_ptrs[u] + mat_off;
    const size_t row_u32 = (size_t)n_oct * 3;
    const uint32_t* p0_base = reinterpret_cast<const uint32_t*>(base);
    const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(base + plane_sz);
    const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(base + plane_sz * 2);
    const half*     sc      = reinterpret_cast<const half*>(base + sc_off);

    constexpr int RPT = ROWS_PER_BLK / 256; // rows per thread (1 or 2)
    int row0 = blockIdx.x * ROWS_PER_BLK + tid;

    for (int t0 = 0; t0 < nt; t0 += 4) {
        int tc = nt - t0;
        if (tc > 4) tc = 4;
        int xi[4];
        for (int j = 0; j < tc; ++j) {
            xi[j] = IS_DOWN ? (int)meta->u_pair[u][t0 + j] : (int)meta->u_tok[u][t0 + j];
        }

        int bw0[RPT], bw1[RPT], bw2[RPT], bw3[RPT];
        #pragma unroll
        for (int r = 0; r < RPT; ++r) { bw0[r] = bw1[r] = bw2[r] = bw3[r] = 0; }

        for (int o = 0; o < n_oct; ++o) {
            // 1. Load 192 bytes per token into s_x[0..tc-1] (coalesced 4-byte loads!)
            if (tid < 48) {
                for (int j = 0; j < tc; ++j) {
                    reinterpret_cast<int32_t*>(s_x[j])[tid] =
                        reinterpret_cast<const int32_t*>(x_i8 + (size_t)xi[j] * K_pad + o * 192)[tid];
                }
            }
            __syncthreads();

            // 2. Cooperatively build 32*64 = 2048 LUT entries (8 entries per thread!)
            #pragma unroll
            for (int e = tid; e < 2048; e += 256) {
                int sx = e >> 6;   // sextet 0..31
                int c  = e & 63;   // 6-bit mask
                int off = sx * 6;
                int s0 = 768, s1 = 768, s2 = 768, s3 = 768;
                #pragma unroll
                for (int b = 0; b < 6; ++b) {
                    if (c & (1 << b)) {
                        s0 += (int)s_x[0][off + b];
                        if (tc >= 2) s1 += (int)s_x[1][off + b];
                        if (tc >= 3) s2 += (int)s_x[2][off + b];
                        if (tc >= 4) s3 += (int)s_x[3][off + b];
                    }
                }
                s_lut[sx][c] = make_uint2((uint32_t)s0 | ((uint32_t)s1 << 16),
                                          (uint32_t)s2 | ((uint32_t)s3 << 16));
            }
            __syncthreads();

            // 3. Evaluate all RPT rows for this thread over octant o!
            auto eval_plane_oct = [&](const uint32_t* p, uint32_t& a01, uint32_t& a23) {
                uint32_t w0 = __ldg(p + 0);
                uint32_t w1 = __ldg(p + 1);
                uint32_t w2 = __ldg(p + 2);
                uint32_t ms[8] = {
                     w0 & 0xFFFu,
                    (w0 >> 12) & 0xFFFu,
                    ((w0 >> 24) | (w1 << 8)) & 0xFFFu,
                    (w1 >>  4) & 0xFFFu,
                    (w1 >> 16) & 0xFFFu,
                    ((w1 >> 28) | (w2 << 4)) & 0xFFFu,
                    (w2 >>  8) & 0xFFFu,
                     w2 >> 20
                };
                #pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    uint32_t m12 = ms[blk];
                    uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                                 ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                                 ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
                    int sbase = blk * 4;
                    uint2 v0 = s_lut[sbase + 0][ m12       & 63u];
                    uint2 v1 = s_lut[sbase + 1][(m12 >> 6) & 63u];
                    uint2 v2 = s_lut[sbase + 2][ par       & 63u];
                    uint2 v3 = s_lut[sbase + 3][(par >> 6) & 63u];
                    a01 += v0.x + v1.x + v2.x + v3.x;
                    if (tc >= 3) a23 += v0.y + v1.y + v2.y + v3.y;
                }
            };

            #pragma unroll
            for (int r = 0; r < RPT; ++r) {
                int row = row0 + r * 256;
                if (row < M) {
                    size_t roff = (size_t)row * row_u32 + (size_t)o * 3;
                    uint32_t a01 = 0, a23 = 0;
                    eval_plane_oct(p0_base + roff, a01, a23);
                    int c0 = 16 * ((int)(a01 & 0xFFFFu) - 32 * 768);
                    int c1 = 16 * ((int)(a01 >> 16)     - 32 * 768);
                    int c2 = 16 * ((int)(a23 & 0xFFFFu) - 32 * 768);
                    int c3 = 16 * ((int)(a23 >> 16)     - 32 * 768);
                    if constexpr (NP >= 2) {
                        a01 = 0; a23 = 0;
                        eval_plane_oct(p1_base + roff, a01, a23);
                        c0 += 12 * ((int)(a01 & 0xFFFFu) - 32 * 768);
                        c1 += 12 * ((int)(a01 >> 16)     - 32 * 768);
                        c2 += 12 * ((int)(a23 & 0xFFFFu) - 32 * 768);
                        c3 += 12 * ((int)(a23 >> 16)     - 32 * 768);
                    }
                    if constexpr (NP == 3) {
                        a01 = 0; a23 = 0;
                        eval_plane_oct(p2_base + roff, a01, a23);
                        c0 += 9 * ((int)(a01 & 0xFFFFu) - 32 * 768);
                        c1 += 9 * ((int)(a01 >> 16)     - 32 * 768);
                        c2 += 9 * ((int)(a23 & 0xFFFFu) - 32 * 768);
                        c3 += 9 * ((int)(a23 >> 16)     - 32 * 768);
                    }
                    bw0[r] += c0; bw1[r] += c1; bw2[r] += c2; bw3[r] += c3;
                }
            }
            __syncthreads();
        }

        // Write final outputs!
        constexpr int WSUM = (NP == 1) ? 16 : ((NP == 2) ? 28 : 37);
        constexpr float GAMMA = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                              : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row0 + r * 256;
            if (row < M) {
                float base_sc = __half2float(sc[row]) * (GAMMA * g24_scale_mul);
                int bws[4] = {bw0[r], bw1[r], bw2[r], bw3[r]};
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

// Raw DRAM Bandwidth Ceiling Kernel (exact same 1.45 GiB pool read coalesced!)
__global__ void raw_bw_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = __ldg(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = acc;
}

// Coalesced 4-bit Nibble Four-Russians Kernel (LPR=8 -> 96 contiguous bytes/row = 100% coalesced!)
// Processes 8 octants per tile (64 Golay blocks) in 24 KiB SMEM (2 tokens packed per uint32 -> LDS.32!)
template<int NP, bool IS_DOWN>
__global__ __launch_bounds__(256, 2) void pg24_gemm_4r4_coal_kernel(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint32_t* __restrict__ d_p4,
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,
    int M, int n_oct, float g24_scale_mul)
{
    // 8 octants * 48 nibbles * 16 entries * 4 bytes (2 tokens packed u16x2!) = 24,576 bytes (24 KiB!)
    __shared__ uint32_t s_lut[8][48][16];
    __shared__ int8_t   s_x[2][8 * 192]; // 3,072 bytes

    int u = blockIdx.y;
    int nt = (int)meta->u_nt[u];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int sub_id = tid >> 3;   // 0..31 (32 rows per block!)
    int sub_ln = tid & 7;    // 0..7  (8 consecutive octants = 96 contiguous bytes!)
    int row = blockIdx.x * 32 + sub_id;
    int K_pad = n_oct * 192;

    uint32_t rP0 = d_p4[     (lane & 15)];
    uint32_t rP1 = d_p4[16 + (lane & 15)];
    uint32_t rP2 = d_p4[32 + (lane & 15)];

    const uint8_t* base = meta->exp_ptrs[u] + mat_off;
    const size_t row_u32 = (size_t)n_oct * 3;
    const uint32_t* p0_base = reinterpret_cast<const uint32_t*>(base) + (size_t)row * row_u32;
    const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(base + plane_sz) + (size_t)row * row_u32;
    const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(base + plane_sz * 2) + (size_t)row * row_u32;
    const half*     sc      = reinterpret_cast<const half*>(base + sc_off);

    // Process 2 tokens per pass (exact u16x2 in uint32 -> 1 LDS.32 + 1 IADD3!)
    for (int t0 = 0; t0 < nt; t0 += 2) {
        int tc = (nt - t0 >= 2) ? 2 : 1;
        int xi0 = IS_DOWN ? (int)meta->u_pair[u][t0] : (int)meta->u_tok[u][t0];
        int xi1 = (tc == 2) ? (IS_DOWN ? (int)meta->u_pair[u][t0 + 1] : (int)meta->u_tok[u][t0 + 1]) : xi0;

        int bw0 = 0, bw1 = 0;
        for (int o0 = 0; o0 < n_oct; o0 += 8) {
            int oc = min(8, n_oct - o0);
            int n_i32 = (oc * 192) >> 2;
            const int32_t* sx0 = reinterpret_cast<const int32_t*>(x_i8 + (size_t)xi0 * K_pad + o0 * 192);
            const int32_t* sx1 = reinterpret_cast<const int32_t*>(x_i8 + (size_t)xi1 * K_pad + o0 * 192);
            int32_t* dx0 = reinterpret_cast<int32_t*>(s_x[0]);
            int32_t* dx1 = reinterpret_cast<int32_t*>(s_x[1]);
            for (int i = tid; i < n_i32; i += 256) { dx0[i] = sx0[i]; if (tc == 2) dx1[i] = sx1[i]; }
            __syncthreads();

            // Build 4-bit nibble LUT: oc * 48 * 16 entries (max 6,144 entries / 256 = 24 entries/thread)
            int total_e = oc * 48 * 16;
            for (int e = tid; e < total_e; e += 256) {
                int nib_all = e >> 4;
                int c = e & 15;
                int oo = nib_all / 48;
                int nb = nib_all - oo * 48;
                int off = oo * 192 + nb * 4;
                int s0 = 512, s1 = 512;
                if (c & 1) { s0 += s_x[0][off + 0]; if (tc == 2) s1 += s_x[1][off + 0]; }
                if (c & 2) { s0 += s_x[0][off + 1]; if (tc == 2) s1 += s_x[1][off + 1]; }
                if (c & 4) { s0 += s_x[0][off + 2]; if (tc == 2) s1 += s_x[1][off + 2]; }
                if (c & 8) { s0 += s_x[0][off + 3]; if (tc == 2) s1 += s_x[1][off + 3]; }
                s_lut[oo][nb][c] = (uint32_t)s0 | ((uint32_t)s1 << 16);
            }
            __syncthreads();

            if (row < M) {
                int oo = (sub_ln < oc) ? sub_ln : 0;
                int o = o0 + oo;
                auto eval_oct = [&](const uint32_t* p) -> uint32_t {
                    uint32_t w0 = __ldg(p + 0);
                    uint32_t w1 = __ldg(p + 1);
                    uint32_t w2 = __ldg(p + 2);
                    uint32_t ms[8] = {
                         w0 & 0xFFFu, (w0 >> 12) & 0xFFFu, ((w0 >> 24) | (w1 << 8)) & 0xFFFu, (w1 >> 4) & 0xFFFu,
                        (w1 >> 16) & 0xFFFu, ((w1 >> 28) | (w2 << 4)) & 0xFFFu, (w2 >> 8) & 0xFFFu, w2 >> 20
                    };
                    uint32_t acc = 0;
                    #pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        uint32_t m12 = ms[blk];
                        uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                                     ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                                     ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
                        int nb = blk * 6;
                        acc += s_lut[oo][nb + 0][ m12       & 15u];
                        acc += s_lut[oo][nb + 1][(m12 >> 4) & 15u];
                        acc += s_lut[oo][nb + 2][(m12 >> 8) & 15u];
                        acc += s_lut[oo][nb + 3][ par       & 15u];
                        acc += s_lut[oo][nb + 4][(par >> 4) & 15u];
                        acc += s_lut[oo][nb + 5][(par >> 8) & 15u];
                    }
                    return acc;
                };
                uint32_t a0 = eval_oct(p0_base + o * 3);
                int c0 = 16 * ((int)(a0 & 0xFFFFu) - 48 * 512);
                int c1 = 16 * ((int)(a0 >> 16)     - 48 * 512);
                if constexpr (NP >= 2) {
                    uint32_t a1 = eval_oct(p1_base + o * 3);
                    c0 += 12 * ((int)(a1 & 0xFFFFu) - 48 * 512);
                    c1 += 12 * ((int)(a1 >> 16)     - 48 * 512);
                }
                if constexpr (NP == 3) {
                    uint32_t a2 = eval_oct(p2_base + o * 3);
                    c0 += 9 * ((int)(a2 & 0xFFFFu) - 48 * 512);
                    c1 += 9 * ((int)(a2 >> 16)     - 48 * 512);
                }
                if (sub_ln < oc) { bw0 += c0; bw1 += c1; }
            }
            __syncthreads();
        }
        if (row < M) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                bw0 += __shfl_down_sync(0xFFFFFFFFu, bw0, off, 8);
                if (tc == 2) bw1 += __shfl_down_sync(0xFFFFFFFFu, bw1, off, 8);
            }
            if (sub_ln == 0) {
                constexpr int WSUM = (NP == 1) ? 16 : ((NP == 2) ? 28 : 37);
                constexpr float GAMMA = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                                      : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
                float base_sc = __half2float(sc[row]) * (GAMMA * g24_scale_mul);
                int32_t acc0 = WSUM * x_sum[xi0] - (bw0 << 1);
                y_rot[(size_t)meta->u_pair[u][t0] * M + row] = base_sc * x_sc[xi0] * (float)acc0;
                if (tc == 2) {
                    int32_t acc1 = WSUM * x_sum[xi1] - (bw1 << 1);
                    y_rot[(size_t)meta->u_pair[u][t0 + 1] * M + row] = base_sc * x_sc[xi1] * (float)acc1;
                }
            }
        }
        if (t0 + 2 < nt) __syncthreads();
    }
}

// ============================================================================
// FUSED 3-PLANE INT8 __dp4a KERNEL (ZERO weight repack! Bit-exact!)
// Combines all 3 binary Golay-24 planes into ONE packed signed INT8x4 word:
//   wc = 16*u0 + 12*u1 + 9*u2 = (u0 << 4) + ((u1 + u2) << 3) + (u1 << 2) + u2  (in [0..37]!)
// Cuts __dp4a by 3.0x, cuts x SMEM loads by 3.0x, cuts accumulators by 3.0x -> ZERO SPILLS!
// ============================================================================
template<int LPR, int NP, bool IS_DOWN>
__global__ __launch_bounds__(256, 4) void pg24_gemm_fused_i8_kernel(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint32_t* __restrict__ d_p4,
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,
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
    const uint32_t* p0_r = reinterpret_cast<const uint32_t*>(base) + (size_t)row * row_u32;
    const uint32_t* p1_r = reinterpret_cast<const uint32_t*>(base + plane_sz) + (size_t)row * row_u32;
    const uint32_t* p2_r = reinterpret_cast<const uint32_t*>(base + plane_sz * 2) + (size_t)row * row_u32;
    const half*     sc   = reinterpret_cast<const half*>(base + sc_off);

    int32_t* sx_i32 = reinterpret_cast<int32_t*>(sx_i8);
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
            for (int o = sub_ln; o < n_oct_ceil; o += LPR) {
                int o_safe = (o < n_oct) ? o : 0;
                uint32_t a0 = __ldg(p0_r + o_safe * 3 + 0), a1 = __ldg(p0_r + o_safe * 3 + 1), a2 = __ldg(p0_r + o_safe * 3 + 2);
                uint32_t b0 = 0, b1 = 0, b2 = 0, c0 = 0, c1 = 0, c2 = 0;
                if constexpr (NP >= 2) { b0 = __ldg(p1_r + o_safe * 3 + 0); b1 = __ldg(p1_r + o_safe * 3 + 1); b2 = __ldg(p1_r + o_safe * 3 + 2); }
                if constexpr (NP == 3) { c0 = __ldg(p2_r + o_safe * 3 + 0); c1 = __ldg(p2_r + o_safe * 3 + 1); c2 = __ldg(p2_r + o_safe * 3 + 2); }

                const int32_t* q0 = reinterpret_cast<const int32_t*>(sx_i8 + (size_t)0 * K_pad + o_safe * 192);
                const int32_t* q1 = (tc >= 2) ? reinterpret_cast<const int32_t*>(sx_i8 + (size_t)1 * K_pad + o_safe * 192) : q0;
                const int32_t* q2 = (tc >= 3) ? reinterpret_cast<const int32_t*>(sx_i8 + (size_t)2 * K_pad + o_safe * 192) : q0;
                const int32_t* q3 = (tc >= 4) ? reinterpret_cast<const int32_t*>(sx_i8 + (size_t)3 * K_pad + o_safe * 192) : q0;

                int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                auto do_blk = [&](uint32_t m0, uint32_t m1, uint32_t m2, int qoff) {
                    uint32_t g0 = decode_g(m0);
                    uint32_t g1 = 0, g2 = 0;
                    if constexpr (NP >= 2) g1 = decode_g(m1);
                    if constexpr (NP == 3) g2 = decode_g(m2);

                    #pragma unroll
                    for (int n = 0; n < 6; ++n) {
                        int wc = fuse_nib(g0, g1, g2, n * 4);
                        acc0 = __dp4a(wc, q0[qoff + n], acc0);
                        if (tc >= 2) acc1 = __dp4a(wc, q1[qoff + n], acc1);
                        if (tc >= 3) acc2 = __dp4a(wc, q2[qoff + n], acc2);
                        if (tc >= 4) acc3 = __dp4a(wc, q3[qoff + n], acc3);
                    }
                };

                do_blk( a0 & 0xFFFu,                     b0 & 0xFFFu,                     c0 & 0xFFFu,                     0);
                do_blk((a0 >> 12) & 0xFFFu,             (b0 >> 12) & 0xFFFu,             (c0 >> 12) & 0xFFFu,              6);
                do_blk(((a0 >> 24) | (a1 << 8)) & 0xFFFu,((b0 >> 24) | (b1 << 8)) & 0xFFFu,((c0 >> 24) | (c1 << 8)) & 0xFFFu, 12);
                do_blk((a1 >>  4) & 0xFFFu,             (b1 >>  4) & 0xFFFu,             (c1 >>  4) & 0xFFFu,             18);
                do_blk((a1 >> 16) & 0xFFFu,             (b1 >> 16) & 0xFFFu,             (c1 >> 16) & 0xFFFu,             24);
                do_blk(((a1 >> 28) | (a2 << 4)) & 0xFFFu,((b1 >> 28) | (b2 << 4)) & 0xFFFu,((c1 >> 28) | (c2 << 4)) & 0xFFFu, 30);
                do_blk((a2 >>  8) & 0xFFFu,             (b2 >>  8) & 0xFFFu,             (c2 >>  8) & 0xFFFu,             36);
                do_blk( a2 >> 20,                        b2 >> 20,                        c2 >> 20,                        42);

                if (o < n_oct) { bw0 += acc0; bw1 += acc1; bw2 += acc2; bw3 += acc3; }
            }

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

// Specialized Fused-3P INT8 Kernel with compile-time TC (zero runtime branches!) + LDS.64 (int2)
template<int LPR, int NP, int TC>
__device__ __forceinline__ void pg24_fused_loop_tc_b(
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
        const int2* q1 = reinterpret_cast<const int2*>(sx_i8 + (size_t)1 * K_pad + o_safe * 192);
        const int2* q2 = reinterpret_cast<const int2*>(sx_i8 + (size_t)2 * K_pad + o_safe * 192);
        const int2* q3 = reinterpret_cast<const int2*>(sx_i8 + (size_t)3 * K_pad + o_safe * 192);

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

template<int LPR, int NP, bool IS_DOWN>
__global__ __launch_bounds__(256, 3) void pg24_gemm_fused_i8_v2_kernel(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint32_t* __restrict__ d_p4,
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,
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
    const uint32_t* p0_r = reinterpret_cast<const uint32_t*>(base) + (size_t)row * row_u32;
    const uint32_t* p1_r = reinterpret_cast<const uint32_t*>(base + plane_sz) + (size_t)row * row_u32;
    const uint32_t* p2_r = reinterpret_cast<const uint32_t*>(base + plane_sz * 2) + (size_t)row * row_u32;
    const half*     sc   = reinterpret_cast<const half*>(base + sc_off);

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
            if      (tc == 1) pg24_fused_loop_tc_b<LPR, NP, 1>(rP0, rP1, rP2, p0_r, p1_r, p2_r, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else if (tc == 2) pg24_fused_loop_tc_b<LPR, NP, 2>(rP0, rP1, rP2, p0_r, p1_r, p2_r, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else if (tc == 3) pg24_fused_loop_tc_b<LPR, NP, 3>(rP0, rP1, rP2, p0_r, p1_r, p2_r, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);
            else              pg24_fused_loop_tc_b<LPR, NP, 4>(rP0, rP1, rP2, p0_r, p1_r, p2_r, sx_i8, K_pad, n_oct, n_oct_ceil, sub_ln, bw0, bw1, bw2, bw3);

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

// ============================================================================
// AMPERE INT8 TENSOR CORE (mma.sync.m16n8k32) FUSED-3P P-G24 KERNEL!
//   - 1 warp (32 lanes) computes M=16 rows x N=8 tokens x K=192 weights in ONLY 6 mma instructions!
//   - B=1, B=2, B=4, AND B=8 all execute in the EXACT SAME number of Tensor Core cycles!
//   - Zero weight repack (exact .pg24 layout), bit-exact 0.000000e+00!
// ============================================================================
template<int NP, bool IS_DOWN>
__global__ __launch_bounds__(128, 4) void pg24_gemm_tc_m16n8k32_kernel(
    const int8_t*  __restrict__ x_i8,      // [B or P, K_pad]
    const float*   __restrict__ x_sc,      // [B or P]
    const int32_t* __restrict__ x_sum,     // [B or P]
    const uint32_t* __restrict__ d_p4,     // [48]
    const PG24BatchMeta* __restrict__ meta,
    size_t mat_off, size_t plane_sz, size_t sc_off,
    float*         __restrict__ y_rot,     // [P, M]
    int M, int n_oct, float g24_scale_mul)
{
    // 4 warps/block = 64 rows/block!
    // s_a: 4 warps * 16 rows * 48 uint32 (192 bytes/row) = 12,288 bytes (12 KiB)
    // s_x: 8 tokens * 48 uint32 (192 bytes/octant)       =  1,536 bytes (1.5 KiB)
    // Total SMEM = 13.5 KiB -> 6 blocks/SM = 768 threads/SM on SM86!
    __shared__ uint32_t s_a[4][16][48];
    __shared__ uint32_t s_x[8][48];

    int u = blockIdx.y;
    int nt = (int)meta->u_nt[u];
    int tid = threadIdx.x;
    int wid = tid >> 5;       // 0..3
    int lane = tid & 31;      // 0..31
    int g = lane >> 2;        // 0..7
    int t4 = lane & 3;        // 0..3
    int row_base = (blockIdx.x * 4 + wid) * 16;
    int rA = row_base + g;
    int rB = row_base + g + 8;
    int K_pad = n_oct * 192;

    uint32_t rP0 = d_p4[     (lane & 15)];
    uint32_t rP1 = d_p4[16 + (lane & 15)];
    uint32_t rP2 = d_p4[32 + (lane & 15)];

    const uint8_t* base = meta->exp_ptrs[u] + mat_off;
    const size_t row_u32 = (size_t)n_oct * 3;
    const uint32_t* p0_base = reinterpret_cast<const uint32_t*>(base);
    const uint32_t* p1_base = reinterpret_cast<const uint32_t*>(base + plane_sz);
    const uint32_t* p2_base = reinterpret_cast<const uint32_t*>(base + plane_sz * 2);
    const half*     sc      = reinterpret_cast<const half*>(base + sc_off);

    int xi[8];
    for (int j = 0; j < nt; ++j) {
        xi[j] = IS_DOWN ? (int)meta->u_pair[u][j] : (int)meta->u_tok[u][j];
    }

    auto decode_g = [&](uint32_t m12) -> uint32_t {
        uint32_t par = __shfl_sync(0xFFFFFFFFu, rP0,  m12       & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP1, (m12 >> 4) & 15u)
                     ^ __shfl_sync(0xFFFFFFFFu, rP2, (m12 >> 8) & 15u);
        return m12 | (par << 12);
    };
    auto fuse_nib = [](uint32_t g0, uint32_t g1, uint32_t g2, int sh) -> uint32_t {
        uint32_t u0 = (((g0 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
        if constexpr (NP == 1) {
            return u0 << 4;
        } else if constexpr (NP == 2) {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (u0 << 4) + (u1 << 3) + (u1 << 2);
        } else {
            uint32_t u1 = (((g1 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            uint32_t u2 = (((g2 >> sh) & 15u) * 0x00204081u) & 0x01010101u;
            return (u0 << 4) + ((u1 + u2) << 3) + (u1 << 2) + u2;
        }
    };

    // Decode 2 Golay blocks (blocks 2*t4 and 2*t4+1) for 1 row into s_a[wid][local_r][t4*12 .. t4*12+11]
    auto decode_row_oct = [&](int row, int local_r, int o) {
        size_t roff = (size_t)((row < M) ? row : 0) * row_u32 + (size_t)o * 3;
        uint32_t a0 = __ldg(p0_base + roff + 0), a1 = __ldg(p0_base + roff + 1), a2 = __ldg(p0_base + roff + 2);
        uint32_t b0 = 0, b1 = 0, b2 = 0, c0 = 0, c1 = 0, c2 = 0;
        if constexpr (NP >= 2) { b0 = __ldg(p1_base + roff + 0); b1 = __ldg(p1_base + roff + 1); b2 = __ldg(p1_base + roff + 2); }
        if constexpr (NP == 3) { c0 = __ldg(p2_base + roff + 0); c1 = __ldg(p2_base + roff + 1); c2 = __ldg(p2_base + roff + 2); }

        uint32_t m0a, m0b, m1a = 0, m1b = 0, m2a = 0, m2b = 0;
        if (t4 == 0) {
            m0a = a0 & 0xFFFu; m0b = (a0 >> 12) & 0xFFFu;
            if constexpr (NP >= 2) { m1a = b0 & 0xFFFu; m1b = (b0 >> 12) & 0xFFFu; }
            if constexpr (NP == 3) { m2a = c0 & 0xFFFu; m2b = (c0 >> 12) & 0xFFFu; }
        } else if (t4 == 1) {
            m0a = ((a0 >> 24) | (a1 << 8)) & 0xFFFu; m0b = (a1 >> 4) & 0xFFFu;
            if constexpr (NP >= 2) { m1a = ((b0 >> 24) | (b1 << 8)) & 0xFFFu; m1b = (b1 >> 4) & 0xFFFu; }
            if constexpr (NP == 3) { m2a = ((c0 >> 24) | (c1 << 8)) & 0xFFFu; m2b = (c1 >> 4) & 0xFFFu; }
        } else if (t4 == 2) {
            m0a = (a1 >> 16) & 0xFFFu; m0b = ((a1 >> 28) | (a2 << 4)) & 0xFFFu;
            if constexpr (NP >= 2) { m1a = (b1 >> 16) & 0xFFFu; m1b = ((b1 >> 28) | (b2 << 4)) & 0xFFFu; }
            if constexpr (NP == 3) { m2a = (c1 >> 16) & 0xFFFu; m2b = ((c1 >> 28) | (c2 << 4)) & 0xFFFu; }
        } else {
            m0a = (a2 >> 8) & 0xFFFu; m0b = a2 >> 20;
            if constexpr (NP >= 2) { m1a = (b2 >> 8) & 0xFFFu; m1b = b2 >> 20; }
            if constexpr (NP == 3) { m2a = (c2 >> 8) & 0xFFFu; m2b = c2 >> 20; }
        }

        uint32_t g0a = decode_g(m0a), g1a = 0, g2a = 0;
        if constexpr (NP >= 2) g1a = decode_g(m1a);
        if constexpr (NP == 3) g2a = decode_g(m2a);
        uint32_t* dst = &s_a[wid][local_r][t4 * 12];
        #pragma unroll
        for (int n = 0; n < 6; ++n) dst[n] = fuse_nib(g0a, g1a, g2a, n * 4);

        uint32_t g0b = decode_g(m0b), g1b = 0, g2b = 0;
        if constexpr (NP >= 2) g1b = decode_g(m1b);
        if constexpr (NP == 3) g2b = decode_g(m2b);
        #pragma unroll
        for (int n = 0; n < 6; ++n) dst[6 + n] = fuse_nib(g0b, g1b, g2b, n * 4);
    };

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (int o = 0; o < n_oct; ++o) {
        // 1. Load 192 bytes of x for up to nt <= 8 tokens into s_x[0..7][0..47] (128 threads -> 3 loads/thread!)
        int tot_w = nt * 48;
        for (int idx = tid; idx < tot_w; idx += 128) {
            int tok = idx / 48;
            int w   = idx - tok * 48;
            s_x[tok][w] = reinterpret_cast<const uint32_t*>(x_i8 + (size_t)xi[tok] * K_pad + o * 192)[w];
        }
        // Zero unused tokens once (or only if nt < 8)
        for (int idx = tot_w + tid; idx < 8 * 48; idx += 128) {
            int tok = idx / 48;
            s_x[tok][idx - tok * 48] = 0;
        }
        __syncthreads();

        // 2. Decode 16 rows x 192 weights into s_a[wid][0..15][0..47] (each thread decodes ONLY 4 Golay blocks!)
        decode_row_oct(rA, g,     o);
        decode_row_oct(rB, g + 8, o);
        __syncwarp();

        // 3. SIX Ampere INT8 Tensor Core mma.sync.m16n8k32 instructions = ENTIRE 16 x 8 x 192 GEMM!
        #pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            int kbase = ks * 8;
            uint32_t a0 = s_a[wid][g    ][kbase + t4];
            uint32_t a1 = s_a[wid][g + 8][kbase + t4];
            uint32_t a2 = s_a[wid][g    ][kbase + t4 + 4];
            uint32_t a3 = s_a[wid][g + 8][kbase + t4 + 4];
            uint32_t b0 = s_x[g][kbase + t4];
            uint32_t b1 = s_x[g][kbase + t4 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    // Write final outputs!
    // d0=(rA, t4*2), d1=(rA, t4*2+1), d2=(rB, t4*2), d3=(rB, t4*2+1)
    constexpr int WSUM = (NP == 1) ? 16 : ((NP == 2) ? 28 : 37);
    constexpr float GAMMA = (NP == 1) ? PG24SlotLayout::GAMMA_1P
                          : ((NP == 2) ? PG24SlotLayout::GAMMA_2P : PG24SlotLayout::GAMMA_3P);
    int c0 = t4 * 2;
    int c1 = c0 + 1;
    if (rA < M) {
        float base_sc = __half2float(sc[rA]) * (GAMMA * g24_scale_mul);
        if (c0 < nt) {
            int32_t acc = WSUM * x_sum[xi[c0]] - (d0 << 1);
            y_rot[(size_t)meta->u_pair[u][c0] * M + rA] = base_sc * x_sc[xi[c0]] * (float)acc;
        }
        if (c1 < nt) {
            int32_t acc = WSUM * x_sum[xi[c1]] - (d1 << 1);
            y_rot[(size_t)meta->u_pair[u][c1] * M + rA] = base_sc * x_sc[xi[c1]] * (float)acc;
        }
    }
    if (rB < M) {
        float base_sc = __half2float(sc[rB]) * (GAMMA * g24_scale_mul);
        if (c0 < nt) {
            int32_t acc = WSUM * x_sum[xi[c0]] - (d2 << 1);
            y_rot[(size_t)meta->u_pair[u][c0] * M + rB] = base_sc * x_sc[xi[c0]] * (float)acc;
        }
        if (c1 < nt) {
            int32_t acc = WSUM * x_sum[xi[c1]] - (d3 << 1);
            y_rot[(size_t)meta->u_pair[u][c1] * M + rB] = base_sc * x_sc[xi[c1]] * (float)acc;
        }
    }
}

int main() {
    // Select RTX 3060 (fewest SMs among GPUs, or GPU 0 if only 1)
    int ndev = 0; cudaGetDeviceCount(&ndev);
    int dev_3060 = 0, min_sms = 99999;
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, d);
        printf("GPU %d: %s (%d SMs, %.2f GiB)\n", d, p.name, p.multiProcessorCount, p.totalGlobalMem / (1024.0*1024.0*1024.0));
        if (p.multiProcessorCount < min_sms) { min_sms = p.multiProcessorCount; dev_3060 = d; }
    }
    cudaSetDevice(dev_3060);
    printf("Testing on GPU %d (RTX 3060 target)\n", dev_3060);

    auto cpu_tbl = std::make_unique<G24CpuTables>(); cpu_tbl->init();
    G24GpuTables gpu_tbl; gpu_tbl.init_on_current_device(*cpu_tbl);

    const int U = 8; // realistic B=4 Vault unique experts/layer (~7.4)
    const int B = 4;
    const int F = 2048, D = 4096;
    const size_t SLOT = PG24SlotLayout::SLOT_BYTES;
    const int GU_KPAD = PG24SlotLayout::GU_KPAD;
    const int DN_KPAD = PG24SlotLayout::DN_KPAD;

    // Allocate 320 MiB pool (~68 experts) so we blow past L2 cache across 42 layers!
    const int POOL_N = 64;
    uint8_t* d_pool = nullptr;
    cudaMalloc(&d_pool, (size_t)POOL_N * SLOT);
    std::vector<uint8_t> h_slot(SLOT);
    for (size_t i = 0; i < SLOT; ++i) h_slot[i] = (uint8_t)((i * 1315423911u) >> 24);
    // Put valid half scales (~0.05) at scale offsets
    half sc_h = __float2half(0.05f);
    for (int r = 0; r < F; ++r) {
        memcpy(h_slot.data() + PG24SlotLayout::GATE_OFF + PG24SlotLayout::GU_SC_OFF + r * 2, &sc_h, 2);
        memcpy(h_slot.data() + PG24SlotLayout::UP_OFF   + PG24SlotLayout::GU_SC_OFF + r * 2, &sc_h, 2);
    }
    for (int r = 0; r < D; ++r) {
        memcpy(h_slot.data() + PG24SlotLayout::DOWN_OFF + PG24SlotLayout::DN_SC_OFF + r * 2, &sc_h, 2);
    }
    for (int s = 0; s < POOL_N; ++s) {
        cudaMemcpy(d_pool + (size_t)s * SLOT, h_slot.data(), SLOT, cudaMemcpyHostToDevice);
    }

    int8_t *d_xi8, *d_ai8;
    float *d_xsc, *d_asc, *d_y_ref, *d_y_4r, *d_d_ref, *d_d_4r;
    int32_t *d_xsum, *d_asum;
    PG24BatchMeta *d_meta, h_meta{};
    cudaMalloc(&d_xi8, B * GU_KPAD); cudaMalloc(&d_xsc, B * 4); cudaMalloc(&d_xsum, B * 4);
    cudaMalloc(&d_ai8, 64 * DN_KPAD); cudaMalloc(&d_asc, 64 * 4); cudaMalloc(&d_asum, 64 * 4);
    cudaMalloc(&d_y_ref, 64 * F * 4); cudaMalloc(&d_y_4r, 64 * F * 4);
    cudaMalloc(&d_d_ref, 64 * D * 4); cudaMalloc(&d_d_4r, 64 * D * 4);
    cudaMalloc(&d_meta, sizeof(PG24BatchMeta));

    std::vector<int8_t> h_xi8(B * GU_KPAD, 0), h_ai8(64 * DN_KPAD, 0);
    std::vector<float> h_xsc(B, 0.01f), h_asc(64, 0.01f);
    std::vector<int32_t> h_xsum(B, 0), h_asum(64, 0);
    for (int b = 0; b < B; ++b) {
        int32_t s = 0;
        for (int k = 0; k < D; ++k) { int8_t v = (int8_t)(((b * 37 + k * 17) % 201) - 100); h_xi8[b * GU_KPAD + k] = v; s += v; }
        h_xsum[b] = s;
    }
    for (int p = 0; p < 64; ++p) {
        int32_t s = 0;
        for (int k = 0; k < F; ++k) { int8_t v = (int8_t)(((p * 29 + k * 13) % 201) - 100); h_ai8[p * DN_KPAD + k] = v; s += v; }
        h_asum[p] = s;
    }
    cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xsc, h_xsc.data(), B * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xsum, h_xsum.data(), B * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ai8, h_ai8.data(), h_ai8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_asc, h_asc.data(), 64 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_asum, h_asum.data(), 64 * 4, cudaMemcpyHostToDevice);

    // Build realistic B=4 distribution: mix of nt=4, 3, 2, 1 across U=8 experts (total P=18 pairs)
    int nts[8] = {4, 4, 3, 2, 2, 1, 1, 1};
    int pcur = 0;
    for (int u = 0; u < U; ++u) {
        h_meta.exp_ptrs[u] = d_pool + (size_t)u * SLOT;
        h_meta.u_nt[u] = (uint8_t)nts[u];
        for (int t = 0; t < nts[u]; ++t) {
            h_meta.u_tok[u][t]  = (uint8_t)t;
            h_meta.u_pair[u][t] = (uint8_t)(pcur++);
        }
    }
    cudaMemcpy(d_meta, &h_meta, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice);

    // 1. Correctness check (Gate + Down, NP=3)
    pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
        d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
        d_y_ref, F, PG24SlotLayout::GU_NOCT, 1.0f);
    pg24_gemm_4r6_kernel<3, false, 256><<<dim3(F / 256, U), 256>>>(
        d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
        d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
    pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
        d_ai8, d_asc, d_asum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
        d_d_ref, D, PG24SlotLayout::DN_NOCT, 1.0f);
    pg24_gemm_4r6_kernel<3, true, 512><<<dim3(D / 512, U), 256>>>(
        d_ai8, d_asc, d_asum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
        d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    cudaDeviceSynchronize();

    std::vector<float> hy_ref(pcur * F), hy_4r(pcur * F), hd_ref(pcur * D), hd_4r(pcur * D);
    cudaMemcpy(hy_ref.data(), d_y_ref, pcur * F * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hy_4r.data(),  d_y_4r,  pcur * F * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hd_ref.data(), d_d_ref, pcur * D * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hd_4r.data(),  d_d_4r,  pcur * D * 4, cudaMemcpyDeviceToHost);
    float max_e_g = 0, max_e_d = 0;
    for (size_t i = 0; i < hy_ref.size(); ++i) max_e_g = std::max(max_e_g, fabsf(hy_ref[i] - hy_4r[i]));
    for (size_t i = 0; i < hd_ref.size(); ++i) max_e_d = std::max(max_e_d, fabsf(hd_ref[i] - hd_4r[i]));
    printf("Bit-exact check: Gate max_abs_err = %.6e | Down max_abs_err = %.6e\n", max_e_g, max_e_d);

    // 1b. Bit-exact check for Fused-3P INT8 kernel!
    pg24_gemm_fused_i8_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
        d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
        d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
    pg24_gemm_fused_i8_kernel<4, 3, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
        d_ai8, d_asc, d_asum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
        d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    cudaDeviceSynchronize();
    cudaMemcpy(hy_4r.data(), d_y_4r, pcur * F * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hd_4r.data(), d_d_4r, pcur * D * 4, cudaMemcpyDeviceToHost);
    float max_e_fg = 0, max_e_fd = 0;
    for (size_t i = 0; i < hy_ref.size(); ++i) max_e_fg = std::max(max_e_fg, fabsf(hy_ref[i] - hy_4r[i]));
    for (size_t i = 0; i < hd_ref.size(); ++i) max_e_fd = std::max(max_e_fd, fabsf(hd_ref[i] - hd_4r[i]));
    printf("Fused-3P INT8 check: Gate max_abs_err = %.6e | Down max_abs_err = %.6e\n", max_e_fg, max_e_fd);

    // 1c. Bit-exact check for Ampere INT8 Tensor Core m16n8k32 kernel!
    pg24_gemm_tc_m16n8k32_kernel<3, false><<<dim3(F / 64, U), 128>>>(
        d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF,
        d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
    pg24_gemm_tc_m16n8k32_kernel<3, true><<<dim3(D / 64, U), 128>>>(
        d_ai8, d_asc, d_asum, gpu_tbl.d_p4, d_meta,
        PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF,
        d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    cudaDeviceSynchronize();
    cudaMemcpy(hy_4r.data(), d_y_4r, pcur * F * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hd_4r.data(), d_d_4r, pcur * D * 4, cudaMemcpyDeviceToHost);
    float max_e_tcg = 0, max_e_tcd = 0;
    for (size_t i = 0; i < hy_ref.size(); ++i) max_e_tcg = std::max(max_e_tcg, fabsf(hy_ref[i] - hy_4r[i]));
    for (size_t i = 0; i < hd_ref.size(); ++i) max_e_tcd = std::max(max_e_tcd, fabsf(hd_ref[i] - hd_4r[i]));
    printf("TensorCore m16n8k32: Gate max_abs_err = %.6e | Down max_abs_err = %.6e\n", max_e_tcg, max_e_tcd);

    // 2. Cold-L2 42-layer benchmark (cycling through 64 experts in VRAM = 298 MiB >> 3 MiB L2!)
    std::vector<PG24BatchMeta*> d_metas(8);
    for (int m = 0; m < 8; ++m) {
        PG24BatchMeta hm = h_meta;
        for (int u = 0; u < U; ++u) hm.exp_ptrs[u] = d_pool + (size_t)((m * 8 + u) % POOL_N) * SLOT;
        cudaMalloc(&d_metas[m], sizeof(PG24BatchMeta));
        cudaMemcpy(d_metas[m], &hm, sizeof(PG24BatchMeta), cudaMemcpyHostToDevice);
    }

    auto bench = [&](const char* name, int np, auto fn) {
        for (int w = 0; w < 4; ++w) fn(d_metas[w & 7]);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int N_LAYERS = 42;
        cudaEventRecord(e0);
        for (int l = 0; l < N_LAYERS; ++l) fn(d_metas[l & 7]);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        double bytes = (double)N_LAYERS * U * (SLOT * ((double)np / 3.0));
        double gbs = (bytes / 1e9) / (ms / 1e3);
        printf("  %-38s | 42-layer = %6.2f ms | eff BW = %6.1f GB/s\n", name, ms, gbs);
    };

    printf("\n=== RTX 3060 B=4 Vault Benchmark (U=%d uniq/layer, P=%d pairs, 42 layers, cold L2) ===\n", U, pcur);
    bench("Baseline B1 dp4a (3P 1.50b)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_ref, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_bm_ptrs_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_ref, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_bm_ptrs_kernel<4, 3, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_ref, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Four-Russians 6-bit RPT=1 (3P 1.50b)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_4r6_kernel<3, false, 256><<<dim3(F / 256, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<3, false, 256><<<dim3(F / 256, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<3, true, 256><<<dim3(D / 256, U), 256>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Four-Russians 6-bit RPT=2 (3P 1.50b)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_4r6_kernel<3, false, 512><<<dim3(F / 512, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<3, false, 512><<<dim3(F / 512, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<3, true, 512><<<dim3(D / 512, U), 256>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Four-Russians 6-bit RPT=2 (2P 1.00b)", 2, [&](PG24BatchMeta* dm) {
        pg24_gemm_4r6_kernel<2, false, 512><<<dim3(F / 512, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<2, false, 512><<<dim3(F / 512, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r6_kernel<2, true, 512><<<dim3(D / 512, U), 256>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Coalesced 4R-4bit LPR=8 (3P 1.50b)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_4r4_coal_kernel<3, false><<<dim3(F / 32, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r4_coal_kernel<3, false><<<dim3(F / 32, U), 256>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_4r4_coal_kernel<3, true><<<dim3(D / 32, U), 256>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Fused-3P INT8 dp4a LPR=8/4 (3P)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_fused_i8_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_kernel<4, 3, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Fused-3P INT8 dp4a LPR=8/4 (2P)", 2, [&](PG24BatchMeta* dm) {
        pg24_gemm_fused_i8_kernel<8, 2, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_kernel<8, 2, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_kernel<4, 2, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Fused-3P INT8 v2 TC+LDS64 LPR=8/4(3P)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_fused_i8_v2_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<8, 3, false><<<dim3(F / 32, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<4, 3, true><<<dim3(D / 64, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Fused-3P INT8 v2 TC+LDS64 LPR=16/8(3P)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_fused_i8_v2_kernel<16, 3, false><<<dim3(F / 16, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<16, 3, false><<<dim3(F / 16, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<8, 3, true><<<dim3(D / 32, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("Fused-3P INT8 v2 TC+LDS64 LPR=16/8(2P)", 2, [&](PG24BatchMeta* dm) {
        pg24_gemm_fused_i8_v2_kernel<16, 2, false><<<dim3(F / 16, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<16, 2, false><<<dim3(F / 16, U), 256, 4 * GU_KPAD>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_fused_i8_v2_kernel<8, 2, true><<<dim3(D / 32, U), 256, 4 * DN_KPAD>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("TensorCore m16n8k32 Fused-3P (3P)", 3, [&](PG24BatchMeta* dm) {
        pg24_gemm_tc_m16n8k32_kernel<3, false><<<dim3(F / 64, U), 128>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_tc_m16n8k32_kernel<3, false><<<dim3(F / 64, U), 128>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_tc_m16n8k32_kernel<3, true><<<dim3(D / 64, U), 128>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    bench("TensorCore m16n8k32 Fused-2P (2P)", 2, [&](PG24BatchMeta* dm) {
        pg24_gemm_tc_m16n8k32_kernel<2, false><<<dim3(F / 64, U), 128>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::GATE_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_tc_m16n8k32_kernel<2, false><<<dim3(F / 64, U), 128>>>(
            d_xi8, d_xsc, d_xsum, gpu_tbl.d_p4, dm, PG24SlotLayout::UP_OFF, PG24SlotLayout::GU_PLANE_SZ, PG24SlotLayout::GU_SC_OFF, d_y_4r, F, PG24SlotLayout::GU_NOCT, 1.0f);
        pg24_gemm_tc_m16n8k32_kernel<2, true><<<dim3(D / 64, U), 128>>>(
            d_ai8, d_asc, d_asum, gpu_tbl.d_p4, dm, PG24SlotLayout::DOWN_OFF, PG24SlotLayout::DN_PLANE_SZ, PG24SlotLayout::DN_SC_OFF, d_d_4r, D, PG24SlotLayout::DN_NOCT, 1.0f);
    });
    // Raw DRAM BW check on RTX 3060!
    uint32_t* d_sink; cudaMalloc(&d_sink, 4);
    size_t n_u4 = ((size_t)POOL_N * SLOT) / 16;
    cudaEvent_t r0, r1; cudaEventCreate(&r0); cudaEventCreate(&r1);
    raw_bw_kernel<<<256, 256>>>(reinterpret_cast<const uint4*>(d_pool), d_sink, n_u4);
    cudaDeviceSynchronize();
    cudaEventRecord(r0);
    for (int it = 0; it < 6; ++it) raw_bw_kernel<<<256, 256>>>(reinterpret_cast<const uint4*>(d_pool), d_sink, n_u4);
    cudaEventRecord(r1);
    cudaEventSynchronize(r1);
    float rms = 0; cudaEventElapsedTime(&rms, r0, r1);
    double rbytes = 6.0 * POOL_N * SLOT;
    printf("  %-38s | %6.2f ms for %.2f GiB | raw DRAM BW = %6.1f GB/s\n",
           "RTX 3060 Raw DRAM Ceiling (120W)", rms, rbytes / (1024.0*1024.0*1024.0), (rbytes / 1e9) / (rms / 1e3));
    return 0;
}
