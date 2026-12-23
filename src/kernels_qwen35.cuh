#pragma once
// YogoEngine v2.6 - Qwen3.5-397B-A17B CUDA Kernels (Gated DeltaNet + Partial-RoPE GQA + 512-Expert Softmax Sieve-Gravity)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace yogo {

// 1. Gated DeltaNet Causal Conv1D (k=4) + SiLU + In-Place Ring Shift
//    x_in: [conv_dim] (12288 = Q[2048] + K[2048] + V[8192])
//    conv_state: [conv_dim, 3] (row-major: channel c has 3 history taps [t-3, t-2, t-1])
//    conv_w: [conv_dim, 4] (GGUF dims (4, 12288) -> contiguous 4 weights per channel!)
__global__ void qwen35_gdn_conv_silu_kernel(
    const float* __restrict__ x_in,
    float*       __restrict__ conv_state,
    const float* __restrict__ conv_w,
    float*       __restrict__ out,
    int conv_dim
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* st = conv_state + (size_t)c * 3;
    const float* w = conv_w + (size_t)c * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float x = x_in[c];
    float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    st[0] = s1;
    st[1] = s2;
    st[2] = x;
    out[c] = y / (1.0f + expf(-y));
}

// 2. L2-Norm for Q and K heads (matches llama.cpp gdn_rms_norm_scale * (1/sqrt(128))!)
//    Grid(H_k * 2, B), Block(128) -> blocks 0..H_k-1 norm Q, blocks H_k..2*H_k-1 norm K
__global__ void qwen35_gdn_l2norm_qk_kernel(
    float* __restrict__ qkv, // [B, conv_dim] (Q at 0, K at H_k*128)
    int conv_dim, int H_k, float eps
) {
    int b = blockIdx.y;
    int h = blockIdx.x; // 0..2*H_k-1
    int tid = threadIdx.x; // 0..127
    float* p = qkv + (size_t)b * conv_dim + (size_t)h * 128;
    float v = p[tid];
    float ss = v * v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float inv = rsqrtf(tot + eps); // EXACT match to llama.cpp build_gdn_l2_norm: rsqrt(tot/128 + eps/128) / sqrt(128)
    p[tid] = v * inv;
}

// 3. Gated DeltaNet Gate + Beta Prep + Save Step Inputs for Speculative Rollback
//    Grid(1), Block(64) for H_v = 64
__global__ void qwen35_gdn_gate_beta_kernel(
    const float* __restrict__ alpha_in, // [H_v]
    const float* __restrict__ beta_in,  // [H_v]
    const float* __restrict__ ssm_dt,   // [H_v]
    const float* __restrict__ ssm_a,    // [H_v]
    float*       __restrict__ g_out,    // [H_v] (stores g_val = exp(g_log))
    float*       __restrict__ b_out,    // [H_v] (stores beta = sigmoid(beta_in))
    int H_v
) {
    int h = threadIdx.x;
    if (h >= H_v) return;
    float a = alpha_in[h] + ssm_dt[h];
    float sp = (a > 20.0f) ? a : log1pf(expf(a));
    g_out[h] = expf(sp * ssm_a[h]);
    b_out[h] = 1.0f / (1.0f + expf(-beta_in[h]));
}

// Save (K[2048], V[8192], g[64], beta[64]) + conv_state[12288*3] for speculative rollback
__global__ void qwen35_save_gdn_step_kernel(
    const float* __restrict__ qkv,       // [12288] (K at 2048, V at 4096)
    const float* __restrict__ g_val,     // [64]
    const float* __restrict__ beta_val,  // [64]
    const float* __restrict__ conv_st,   // [12288 * 3]
    float*       __restrict__ dst_step,  // [2048 + 8192 + 64 + 64 = 10368]
    float*       __restrict__ dst_conv,  // [12288 * 3]
    int conv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int ctot = conv_dim * 3;
    if (i < ctot) dst_conv[i] = conv_st[i];
    if (i < 10240) dst_step[i] = qkv[2048 + i]; // K[2048] + V[8192]
    else if (i < 10304) dst_step[i] = g_val[i - 10240];
    else if (i < 10368) dst_step[i] = beta_val[i - 10304];
}

// 4. Gated DeltaNet Recurrent Step (EXACT bit-parity with llama.cpp gated_delta_net.cu!)
//    State layout: S[H_v=64, col=128, row=128] (transposed: col contiguous over row i=0..127!)
//    Grid(H_v=64, 16), Block(32, 8) -> each warp owns 1 column (8 cols/block * 16 blocks = 128 cols!)
//    Note: hk = h % H_k (exact match to llama.cpp fastmodulo(h_idx, neqk1_magic)!)
__global__ void qwen35_gdn_step_kernel(
    const float* __restrict__ q,       // [H_k=16, 128]
    const float* __restrict__ k,       // [H_k=16, 128]
    const float* __restrict__ v,       // [H_v=64, 128]
    const float* __restrict__ g_val,   // [H_v=64] (already expf(g_log))
    const float* __restrict__ beta_val,// [H_v=64] (already sigmoid)
    float*       __restrict__ state,   // [H_v=64, 128, 128]
    float*       __restrict__ out,     // [H_v=64, 128] (nullptr during replay!)
    int H_k
) {
    int h   = blockIdx.x; // 0..63
    int hk  = h % H_k;    // EXACT match to llama.cpp!
    int col = blockIdx.y * 8 + threadIdx.y; // 0..127
    int ln  = threadIdx.x; // 0..31 (4 rows per lane: ln, ln+32, ln+64, ln+96)

    const float* qh = q + (size_t)hk * 128;
    const float* kh = k + (size_t)hk * 128;
    float* sc = state + ((size_t)h * 128 + col) * 128;

    float gv = g_val[h];
    float bv = beta_val[h];
    float vc = v[(size_t)h * 128 + col];

    float s0 = sc[ln],      s1 = sc[ln + 32], s2 = sc[ln + 64], s3 = sc[ln + 96];
    float k0 = kh[ln],      k1 = kh[ln + 32], k2 = kh[ln + 64], k3 = kh[ln + 96];
    float kv = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) kv += __shfl_xor_sync(0xFFFFFFFFu, kv, o);

    float delta = (vc - gv * kv) * bv;
    s0 = gv * s0 + k0 * delta;
    s1 = gv * s1 + k1 * delta;
    s2 = gv * s2 + k2 * delta;
    s3 = gv * s3 + k3 * delta;
    sc[ln] = s0; sc[ln + 32] = s1; sc[ln + 64] = s2; sc[ln + 96] = s3;

    if (out != nullptr) {
        float acc = s0 * qh[ln] + s1 * qh[ln + 32] + s2 * qh[ln + 64] + s3 * qh[ln + 96];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (ln == 0) out[(size_t)h * 128 + col] = acc * 0.08838834764831845f; // / sqrt(128)
    }
}

// 5. Gated DeltaNet Output RMSNorm (per 128D head) * SiLU(z)
//    Grid(H_v=64, B), Block(128)
__global__ void qwen35_gdn_norm_gated_kernel(
    const float* __restrict__ o_in,   // [B, 8192]
    const float* __restrict__ z_in,   // [B, 8192]
    const float* __restrict__ norm_w, // [128]
    float*       __restrict__ out,    // [B, 8192]
    int D_inner, float eps
) {
    int b = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    size_t idx = (size_t)b * D_inner + (size_t)h * 128 + tid;
    float v = o_in[idx];
    float ss = v * v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 128.0f + eps);
    float z = z_in[idx];
    float sz = z / (1.0f + expf(-z));
    out[idx] = (v * inv * norm_w[tid]) * sz;
}

// 6. Full-Attention GQA: Split Q_full[32, 2, 256] -> Q[32, 256] + Gate[32, 256],
//    RMSNorm Q & K, apply Partial NeoX RoPE on dims 0..63 (theta=1e7), store K/V into FP16 KV cache!
//    Grid(H_q + H_kv = 34, B), Block(256)
__global__ void qwen35_gqa_prep_kv_kernel(
    const float* __restrict__ q_full,   // [B, H_q * 512]
    const float* __restrict__ k_in,     // [B, H_kv * 256]
    const float* __restrict__ v_in,     // [B, H_kv * 256]
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    float*       __restrict__ q_out,    // [B, H_q * 256]
    float*       __restrict__ gate_out, // [B, H_q * 256]
    half*        __restrict__ k_cache,  // [max_ctx, H_kv * 256]
    half*        __restrict__ v_cache,  // [max_ctx, H_kv * 256]
    int pos_start, int H_q, int H_kv, int d_head, int rope_dims, float rope_base, float eps
) {
    int b = blockIdx.y;
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int pos = pos_start + b;
    __shared__ float sh[256];
    __shared__ float sm[8];

    if (blk < H_q) {
        int h = blk;
        const float* qf = q_full + ((size_t)b * H_q + h) * (d_head * 2);
        float qv = qf[tid];
        float gv = qf[d_head + tid];
        gate_out[((size_t)b * H_q + h) * d_head + tid] = gv;

        float ss = qv * qv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        float inv = rsqrtf(tot / (float)d_head + eps);
        sh[tid] = qv * inv * q_norm_w[tid];
        __syncthreads();

        float res = sh[tid];
        int half_r = rope_dims >> 1; // 32
        if (tid < half_r) {
            float freq = (float)pos * powf(rope_base, -2.0f * (float)tid / (float)rope_dims);
            float c = cosf(freq), s = sinf(freq);
            res = sh[tid] * c - sh[tid + half_r] * s;
        } else if (tid < rope_dims) {
            int i0 = tid - half_r;
            float freq = (float)pos * powf(rope_base, -2.0f * (float)i0 / (float)rope_dims);
            float c = cosf(freq), s = sinf(freq);
            res = sh[i0] * s + sh[tid] * c;
        }
        q_out[((size_t)b * H_q + h) * d_head + tid] = res;
    } else {
        int kh = blk - H_q;
        const float* ki = k_in + ((size_t)b * H_kv + kh) * d_head;
        const float* vi = v_in + ((size_t)b * H_kv + kh) * d_head;
        v_cache[((size_t)pos * H_kv + kh) * d_head + tid] = __float2half(vi[tid]);

        float kv = ki[tid];
        float ss = kv * kv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        float inv = rsqrtf(tot / (float)d_head + eps);
        sh[tid] = kv * inv * k_norm_w[tid];
        __syncthreads();

        float res = sh[tid];
        int half_r = rope_dims >> 1;
        if (tid < half_r) {
            float freq = (float)pos * powf(rope_base, -2.0f * (float)tid / (float)rope_dims);
            float c = cosf(freq), s = sinf(freq);
            res = sh[tid] * c - sh[tid + half_r] * s;
        } else if (tid < rope_dims) {
            int i0 = tid - half_r;
            float freq = (float)pos * powf(rope_base, -2.0f * (float)i0 / (float)rope_dims);
            float c = cosf(freq), s = sinf(freq);
            res = sh[i0] * s + sh[tid] * c;
        }
        k_cache[((size_t)pos * H_kv + kh) * d_head + tid] = __float2half(res);
    }
}

// 7. Full-Attention GQA Online-Softmax + Sigmoid Output Gate (fused!)
//    Grid(H_q=32, B), Block(256) -> 1 block per (head, batch_tok), 1 thread per d_head=256!
__global__ void qwen35_gqa_attn_gated_kernel(
    const float* __restrict__ q_in,    // [B, H_q * 256]
    const float* __restrict__ gate_in, // [B, H_q * 256]
    const half*  __restrict__ k_cache, // [max_ctx, H_kv * 256]
    const half*  __restrict__ v_cache, // [max_ctx, H_kv * 256]
    float*       __restrict__ out,     // [B, H_q * 256]
    int pos_start, int H_q, int H_kv, int d_head, float kq_scale
) {
    int b = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int kh = h / (H_q / H_kv);
    int n_kv = pos_start + b + 1;

    float qv = q_in[((size_t)b * H_q + h) * d_head + tid];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    __shared__ float sm[8];
    const size_t kv_stride = (size_t)H_kv * d_head;
    const size_t kh_off = (size_t)kh * d_head + tid;

    for (int t = 0; t < n_kv; ++t) {
        size_t off = (size_t)t * kv_stride + kh_off;
        float kv = __half2float(k_cache[off]);
        float prod = qv * kv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, o);
        if ((tid & 31) == 0) sm[tid >> 5] = prod;
        __syncthreads();
        float score = (sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) * kq_scale;
        __syncthreads();

        float new_m = fmaxf(m_max, score);
        float alpha = expf(m_max - new_m);
        float w = expf(score - new_m);
        l_sum = l_sum * alpha + w;
        acc = acc * alpha + w * __half2float(v_cache[off]);
        m_max = new_m;
    }
    float o = acc / fmaxf(l_sum, 1e-12f);
    float g = gate_in[((size_t)b * H_q + h) * d_head + tid];
    out[((size_t)b * H_q + h) * d_head + tid] = o * (1.0f / (1.0f + expf(-g)));
}

// 8. 512-Expert Softmax Top-10 Router with Specialist-Protected Sieve-Gravity
//    - Selection uses logits + grav_bias (pre-softmax logit gravity on VRAM experts)
//    - Top-`prot` slots use EXACT unbiased logits; tail slots k >= prot use gravity-biased logits
//    - Output weights are ALWAYS 100% UNBIASED Softmax probabilities normalized over chosen Top-K!
//    Grid(1, B), Block(256)
__global__ void qwen35_router_topk10_softmax_kernel(
    const float*   __restrict__ logits,      // [B, 512]
    const float*   __restrict__ grav_bias,   // [512] (+delta on VRAM, 0 on RAM; or nullptr)
    const int32_t* __restrict__ d_prot_k,    // [1] (# of top exact specialists to protect; or nullptr)
    int32_t*       __restrict__ out_ids,     // [B, K]
    float*         __restrict__ out_weights, // [B, K]
    int n_expert, int k_used
) {
    int bi = blockIdx.y;
    logits      += (size_t)bi * n_expert;
    out_ids     += (size_t)bi * k_used;
    out_weights += (size_t)bi * k_used;

    __shared__ float s_exact[512];
    __shared__ float s_grav[512];
    __shared__ float s_p[512];
    __shared__ float s_red[8];

    int tid = threadIdx.x;
    int prot = (grav_bias && d_prot_k) ? (*d_prot_k) : 0;

    float lmax = -1e30f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float x = logits[i];
        s_exact[i] = x;
        s_grav[i]  = grav_bias ? (x + grav_bias[i]) : x;
        if (x > lmax) lmax = x;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, o));
    if ((tid & 31) == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    lmax = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
                 fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7])));

    float esum = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        float e = expf(s_exact[i] - lmax);
        s_p[i] = e;
        esum += e;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(0xFFFFFFFFu, esum, o);
    if ((tid & 31) == 0) s_red[tid >> 5] = esum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7], 1e-12f);
    for (int i = tid; i < n_expert; i += blockDim.x) s_p[i] *= inv_sum;
    __syncthreads();

    if (tid < 32) {
        float wsum = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            const float* src = (k < prot) ? s_exact : s_grav;
            float bv = -1e30f;
            int idx = 0;
            for (int i = tid; i < n_expert; i += 32) {
                float v = src[i];
                if (v > bv) { bv = v; idx = i; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, idx, o);
                if (ov > bv || (ov == bv && oi < idx)) { bv = ov; idx = oi; }
            }
            if (tid == 0) {
                out_ids[k] = idx;
                out_weights[k] = s_p[idx];
                wsum += s_p[idx];
                s_exact[idx] = -1e30f;
                s_grav[idx]  = -1e30f;
            }
            __syncwarp();
        }
        if (tid == 0) {
            float mul = 1.0f / fmaxf(wsum, 1e-12f);
            for (int k = 0; k < k_used; ++k) out_weights[k] *= mul;
        }
    }
}

// 9. Fused Shared-Expert Sigmoid Gate + MoE + Residual Add
//    x_res[b, d] += moe_out[b, d] + sigmoid(dot(x_norm[b], shexp_gate_w)) * shexp_out[b, d]
//    Grid(B), Block(256)
__global__ void qwen35_shexp_gate_merge_kernel(
    const float* __restrict__ x_norm,      // [B, D]
    const float* __restrict__ shexp_gate_w,// [D]
    const float* __restrict__ shexp_out,   // [B, D]
    const float* __restrict__ moe_out,     // [B, D]
    float*       __restrict__ x_res,       // [B, D] (in/out)
    int D
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* xn = x_norm + (size_t)b * D;
    float s = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) s += xn[i] * shexp_gate_w[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    float dot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
    float sg = 1.0f / (1.0f + expf(-dot));

    const float* sh = shexp_out + (size_t)b * D;
    const float* mo = moe_out   + (size_t)b * D;
    float* xr = x_res + (size_t)b * D;
    for (int i = tid; i < D; i += blockDim.x) {
        xr[i] += mo[i] + sg * sh[i];
    }
}

// 10. SwiGLU without clamp (Qwen3.5 standard SiLU(g) * u)
__global__ void qwen35_swiglu_kernel(
    const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

} // namespace yogo
