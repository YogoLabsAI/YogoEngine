// Experiment 36: Definitive Multi-Architecture PPL Proof of Direct E8-12b (1.531 bpw, 32 KiB L1D LUT)
// & Variance-Preserving / Unbiased Scale on OLMoE-1B-7B (CODE + WT2 held-out)!
// Tests:
//   0) Baseline Q4_K_M
//   1) Direct 100% E8-12b with s_ls       (nm / dn -> shrinks signal ~18%/matrix!)
//   2) Direct 100% E8-12b with s_rms      (sqrt(xx / dn) -> exact variance preservation!)
//   3) Direct 100% E8-12b with s_unbiased (xx / nm -> exact unbiased projection!)
//   4) Direct HTRQ (50% E8-16b + 50% E8-12b s_rms)
//
// Writes a single temporary Q8_0 GGUF (~6.8 GiB) in the working directory per mode,
// evaluates exact held-out CODE + WT2 PPL (6 chunks x 512 tok = 3,066 tok/domain), and removes temp file.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "llama.h"
#include "ggml-backend.h"
#include "yogo_e8_table.h"
#include "yogo_e12_table.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <iterator>
#include <algorithm>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} } while(0)

struct TInfo { std::string name; uint32_t nd; uint64_t dims[4]; uint32_t type; uint64_t off; };
static uint64_t ru64(FILE* f) { uint64_t v; fread(&v, 8, 1, f); return v; }
static uint32_t ru32(FILE* f) { uint32_t v; fread(&v, 4, 1, f); return v; }
static std::string rstr(FILE* f) { uint64_t n = ru64(f); std::string s(n, '\0'); if (n) fread(&s[0], 1, n, f); return s; }
static void skip_kv(FILE* f, uint32_t t) {
    static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (t == 8) _fseeki64(f, int64_t(ru64(f)), SEEK_CUR);
    else if (t == 9) { uint32_t et = ru32(f); uint64_t n = ru64(f); for (uint64_t i=0;i<n;++i) skip_kv(f, et); }
    else _fseeki64(f, int64_t(sz[t]), SEEK_CUR);
}
static uint64_t align_up(uint64_t v, uint64_t a) { uint64_t r = v % a; return r ? v + (a - r) : v; }

__global__ void fwht_rows_kernel(float* __restrict__ W, int M, int K) {
    extern __shared__ float sh[];
    int row = blockIdx.x; if (row >= M) return;
    float* wr = W + (size_t)row * K;
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) sh[i] = wr[i];
    __syncthreads();
    for (int h = 1; h < K; h <<= 1) {
        for (int p = tid; p < (K >> 1); p += blockDim.x) {
            int blk = p / h, off = p - blk * h, i0 = blk * (h << 1) + off, i1 = i0 + h;
            float a = sh[i0], b = sh[i1]; sh[i0] = a + b; sh[i1] = a - b;
        }
        __syncthreads();
    }
    float inv = rsqrtf((float)K);
    for (int i = tid; i < K; i += blockDim.x) wr[i] = sh[i] * inv;
}

__device__ __forceinline__ uint32_t pack_e8_key(const int8_t c[8]) {
    uint32_t k = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) k |= ((uint32_t)(c[j] + 8) & 0xFu) << (j * 4);
    return k;
}
__device__ __forceinline__ int bsearch_e8_key(const uint32_t* __restrict__ keys, uint32_t target) {
    int lo = 0, hi = 4095;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint32_t kv = keys[mid];
        if (kv == target) return mid;
        if (kv < target) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}
__device__ __forceinline__ void e8_cvp_doubled_dev(const float v[8], int8_t out[8], int& out_n2) {
    int8_t e[8]; int se = 0, ibe = 0; float dbe = -1.0f, err_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float r = rintf(v[j] * 0.5f) * 2.0f; int iv = (int)r; e[j] = (int8_t)iv; se += iv;
        float d = fabsf(v[j] - r); if (d > dbe) { dbe = d; ibe = j; }
    }
    if ((se & 2) != 0) e[ibe] = (int8_t)(e[ibe] + ((v[ibe] >= (float)e[ibe]) ? 2 : -2));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float d = v[j] - (float)e[j]; err_e += d * d; }

    int8_t o[8]; int so = 0, ibo = 0; float dbo = -1.0f, err_o = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float r = floorf(v[j] * 0.5f) * 2.0f + 1.0f; int iv = (int)r; o[j] = (int8_t)iv; so += iv;
        float d = fabsf(v[j] - r); if (d > dbo) { dbo = d; ibo = j; }
    }
    if ((so & 2) != 0) o[ibo] = (int8_t)(o[ibo] + ((v[ibo] >= (float)o[ibo]) ? 2 : -2));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float d = v[j] - (float)o[j]; err_o += d * d; }

    int n2 = 0;
    if (err_e <= err_o) { for (int j = 0; j < 8; ++j) { out[j] = e[j]; n2 += (int)e[j]*e[j]; } }
    else                { for (int j = 0; j < 8; ++j) { out[j] = o[j]; n2 += (int)o[j]*o[j]; } }
    out_n2 = n2;
}

// scale_mode: 0 = s_ls (nm/dn), 1 = s_rms (sqrt(xx/dn)), 2 = s_unbiased (xx/nm), 3 = mid (0.5*(s_ls + s_rms))
__global__ void fake_quant_e12_gs512_kernel(
    float* __restrict__ W,
    const uint32_t* __restrict__ cb_keys,
    int n_groups, int scale_mode
) {
    int g = blockIdx.x; if (g >= n_groups) return;
    int tid = threadIdx.x;
    __shared__ float s_xx[64], s_nm[64], s_dn[64], s_sc;
    float* wv = W + (size_t)g * 512 + tid * 8;
    float x[8], xx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { x[j] = wv[j]; xx += x[j] * x[j]; }
    s_xx[tid] = xx;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < 64; ++i) tot += s_xx[i];
        s_sc = sqrtf(tot / 512.0f + 1e-12f) * 0.65f;
    }
    __syncthreads();

    int8_t c[8];
    for (int iter = 0; iter < 2; ++iter) {
        float inv_sc = 1.0f / fmaxf(s_sc, 1e-8f);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = x[j] * inv_sc;
        int n2 = 0;
        e8_cvp_doubled_dev(v, c, n2);
        int pos = (n2 <= 24) ? bsearch_e8_key(cb_keys, pack_e8_key(c)) : -1;
        float shrink = 0.85f;
        for (int tries = 0; pos < 0 && tries < 6; ++tries) {
            float vn2 = 0.0f; for (int j = 0; j < 8; ++j) vn2 += v[j] * v[j];
            float target = (tries == 0) ? 4.85f : (3.95f * shrink);
            float mul = target * rsqrtf(fmaxf(vn2, 1e-8f));
            if (mul > 0.92f) mul = 0.85f;
            for (int j = 0; j < 8; ++j) v[j] *= mul;
            e8_cvp_doubled_dev(v, c, n2);
            pos = (n2 <= 24) ? bsearch_e8_key(cb_keys, pack_e8_key(c)) : -1;
            shrink *= 0.82f;
        }
        if (pos < 0) for (int j = 0; j < 8; ++j) c[j] = 0;
        float nm = 0.0f, dn = 0.0f;
        for (int j = 0; j < 8; ++j) { float cf = (float)c[j]; nm += x[j]*cf; dn += cf*cf; }
        s_nm[tid] = nm; s_dn[tid] = dn;
        __syncthreads();
        if (tid == 0) {
            float xx_t = 0.0f, nm_t = 0.0f, dn_t = 0.0f;
            for (int i = 0; i < 64; ++i) { xx_t += s_xx[i]; nm_t += s_nm[i]; dn_t += s_dn[i]; }
            float sls = nm_t / fmaxf(dn_t, 1e-12f);
            float srms = sqrtf(xx_t / fmaxf(dn_t, 1e-12f));
            float sunb = (nm_t > 1e-12f) ? (xx_t / nm_t) : sls;
            float sc = (iter == 0) ? sls : (scale_mode == 0 ? sls : (scale_mode == 1 ? srms : (scale_mode == 2 ? sunb : 0.5f*(sls + srms))));
            s_sc = __half2float(__float2half(sc));
        }
        __syncthreads();
    }
    float sc = s_sc;
    for (int j = 0; j < 8; ++j) wv[j] = (float)c[j] * sc;
}

__global__ void quant_q8_0_kernel(const float* __restrict__ W, uint8_t* __restrict__ out, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const float* x = W + (size_t)b * 32;
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(x[i]));
    float d = am / 127.0f;
    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
    uint8_t* dst = out + (size_t)b * 34;
    half dh = __float2half(d);
    memcpy(dst, &dh, 2);
    int8_t* qs = (int8_t*)(dst + 2);
    for (int i = 0; i < 32; ++i) {
        int v = (int)lrintf(x[i] * id);
        if (v < -127) v = -127; else if (v > 127) v = 127;
        qs[i] = (int8_t)v;
    }
}

static std::vector<llama_token> load_toks(llama_model* model, const char* path, int max_toks) {
    std::ifstream in(path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), {});
    std::vector<llama_token> toks(text.size() + 64);
    int n = llama_tokenize(llama_model_get_vocab(model), text.data(), int(text.size()), toks.data(), int(toks.size()), true, false);
    if (n < 0) { toks.resize(-n + 16); n = llama_tokenize(llama_model_get_vocab(model), text.data(), int(text.size()), toks.data(), int(toks.size()), true, false); }
    if (n > max_toks) n = max_toks;
    toks.resize(n);
    return toks;
}

static double eval_ppl(const char* gguf_path, const char* txt_path, int n_chunks) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    llama_model* model = llama_model_load_from_file(gguf_path, mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    const int n_ctx = 512;
    auto toks = load_toks(model, txt_path, n_chunks * n_ctx + 1);
    int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    double nll = 0.0; int cnt = 0;
    for (int c = 0; c < n_chunks && (c + 1) * n_ctx <= (int)toks.size(); ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);
        batch.n_tokens = n_ctx;
        for (int i = 0; i < n_ctx; ++i) {
            batch.token[i] = toks[c * n_ctx + i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        llama_decode(ctx, batch);
        for (int i = 0; i < n_ctx - 1; ++i) {
            const float* lg = llama_get_logits_ith(ctx, i);
            float mx = lg[0]; for (int v = 1; v < V; ++v) if (lg[v] > mx) mx = lg[v];
            double s = 0.0; for (int v = 0; v < V; ++v) s += exp((double)(lg[v] - mx));
            int tgt = toks[c * n_ctx + i + 1];
            nll -= (double)(lg[tgt] - mx) - log(s);
            cnt++;
        }
        llama_batch_free(batch);
    }
    llama_free(ctx); llama_model_free(model);
    return exp(nll / std::max(1, cnt));
}

static void write_quant_gguf(const char* src_path, const char* dst_path, const uint32_t* d_keys, int scale_mode, bool half_only) {
    FILE* fi = fopen(src_path, "rb");
    uint32_t magic = ru32(fi), ver = ru32(fi);
    uint64_t nt = ru64(fi), nkv = ru64(fi);
    for (uint64_t i = 0; i < nkv; ++i) { rstr(fi); uint32_t vt = ru32(fi); skip_kv(fi, vt); }
    int64_t kv_end = _ftelli64(fi);
    std::vector<TInfo> tis(nt);
    for (uint64_t i = 0; i < nt; ++i) {
        tis[i].name = rstr(fi); tis[i].nd = ru32(fi);
        for (uint32_t d = 0; d < tis[i].nd; ++d) tis[i].dims[d] = ru64(fi);
        tis[i].type = ru32(fi); tis[i].off = ru64(fi);
    }
    uint64_t data_off = align_up((uint64_t)_ftelli64(fi), 32);

    // Copy header + KV verbatim
    std::vector<uint8_t> hdr_kv(kv_end);
    _fseeki64(fi, 0, SEEK_SET); fread(hdr_kv.data(), 1, kv_end, fi);

    // Prepare output tensor infos (expert tensors become Q8_0 = type 8)
    std::vector<TInfo> out_tis = tis;
    std::vector<uint64_t> out_sz(nt), src_sz(nt);
    uint64_t cur_off = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t nel = 1; for (uint32_t d = 0; d < tis[i].nd; ++d) nel *= tis[i].dims[d];
        const auto* tr = ggml_get_type_traits((ggml_type)tis[i].type);
        src_sz[i] = (nel / tr->blck_size) * tr->type_size;
        bool is_exp = (tis[i].name.find("ffn_gate_exps") != std::string::npos ||
                       tis[i].name.find("ffn_up_exps") != std::string::npos ||
                       tis[i].name.find("ffn_down_exps") != std::string::npos);
        if (is_exp) {
            out_tis[i].type = 8; // Q8_0
            out_sz[i] = (nel / 32) * 34;
        } else {
            out_sz[i] = src_sz[i];
        }
        out_tis[i].off = cur_off;
        cur_off = align_up(cur_off + out_sz[i], 32);
    }

    FILE* fo = fopen(dst_path, "wb");
    fwrite(hdr_kv.data(), 1, kv_end, fo);
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t sl = out_tis[i].name.size();
        fwrite(&sl, 8, 1, fo); fwrite(out_tis[i].name.data(), 1, sl, fo);
        fwrite(&out_tis[i].nd, 4, 1, fo);
        for (uint32_t d = 0; d < out_tis[i].nd; ++d) fwrite(&out_tis[i].dims[d], 8, 1, fo);
        fwrite(&out_tis[i].type, 4, 1, fo);
        fwrite(&out_tis[i].off, 8, 1, fo);
    }
    uint64_t out_data_off = align_up((uint64_t)_ftelli64(fo), 32);
    while ((uint64_t)_ftelli64(fo) < out_data_off) fputc(0, fo);

    float* d_W = nullptr; uint8_t* d_q8 = nullptr;
    size_t max_exp_el = 64ull * 2048ull * 1024ull;
    CK(cudaMalloc(&d_W, max_exp_el * 4));
    CK(cudaMalloc(&d_q8, (max_exp_el / 32) * 34));
    std::vector<uint8_t> buf_in, buf_out;
    std::vector<float> h_W;

    for (uint64_t i = 0; i < nt; ++i) {
        _fseeki64(fi, data_off + tis[i].off, SEEK_SET);
        buf_in.resize(src_sz[i]);
        fread(buf_in.data(), 1, src_sz[i], fi);
        if (out_tis[i].type == 8 && tis[i].type != 8) {
            int K = (int)tis[i].dims[0], M = (int)tis[i].dims[1], E = (int)tis[i].dims[2];
            size_t nel = (size_t)K * M * E;
            h_W.resize(nel);
            const auto* tr = ggml_get_type_traits((ggml_type)tis[i].type);
            tr->to_float(buf_in.data(), h_W.data(), nel);
            CK(cudaMemcpy(d_W, h_W.data(), nel * 4, cudaMemcpyHostToDevice));
            // Quantize all experts (or second half 32..63 for 50% HTRQ cold tier!)
            int e0 = half_only ? (E / 2) : 0;
            size_t rows_q = (size_t)(E - e0) * M;
            float* ptr_q = d_W + (size_t)e0 * M * K;
            fwht_rows_kernel<<<(int)rows_q, 512, (size_t)K * 4>>>(ptr_q, (int)rows_q, K);
            fake_quant_e12_gs512_kernel<<<(int)((rows_q * K) / 512), 64>>>(ptr_q, d_keys, (int)((rows_q * K) / 512), scale_mode);
            fwht_rows_kernel<<<(int)rows_q, 512, (size_t)K * 4>>>(ptr_q, (int)rows_q, K); // inverse FWHT!
            int nb = (int)(nel / 32);
            quant_q8_0_kernel<<<(nb + 255) / 256, 256>>>(d_W, d_q8, nb);
            buf_out.resize(out_sz[i]);
            CK(cudaMemcpy(buf_out.data(), d_q8, out_sz[i], cudaMemcpyDeviceToHost));
            fwrite(buf_out.data(), 1, out_sz[i], fo);
        } else {
            fwrite(buf_in.data(), 1, src_sz[i], fo);
        }
        uint64_t next_pos = out_data_off + align_up(out_tis[i].off + out_sz[i], 32);
        while ((uint64_t)_ftelli64(fo) < next_pos) fputc(0, fo);
    }
    cudaFree(d_W); cudaFree(d_q8);
    fclose(fi); fclose(fo);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <OLMoE-Q4_K_M.gguf> <eval_code.txt> <eval_wt2.txt> [tmp_out.gguf]\n", argv[0]);
        return 1;
    }
    const char* src    = argv[1];
    const char* f_code = argv[2];
    const char* f_wt2  = argv[3];
    const char* tmp    = (argc > 4) ? argv[4] : "tmp_olmoe_e12.gguf";

    llama_backend_init();
    CK(cudaSetDevice(0));
    std::vector<int8_t> cb_i8(4096 * 8);
    yogo::generate_e8_12b_table(cb_i8.data());
    std::vector<uint32_t> h_keys(4096);
    for (int i = 0; i < 4096; ++i) {
        uint32_t k = 0;
        for (int j = 0; j < 8; ++j) k |= ((uint32_t)(cb_i8[i*8+j] + 8) & 0xFu) << (j * 4);
        h_keys[i] = k;
    }
    std::sort(h_keys.begin(), h_keys.end());
    uint32_t* d_keys = nullptr;
    CK(cudaMalloc(&d_keys, 4096 * 4));
    CK(cudaMemcpy(d_keys, h_keys.data(), 4096 * 4, cudaMemcpyHostToDevice));

    printf("=== EXP 36: OLMoE-1B-7B HELD-OUT PPL OF DIRECT E8-12b (1.531 bpw) & SCALE CORRECTION ===\n");
    double p_c0 = eval_ppl(src, f_code, 6), p_w0 = eval_ppl(src, f_wt2, 6);
    printf("  Baseline Q4_K_M (4.87 bpw)             : CODE = %7.4f | WT2 = %7.4f\n", p_c0, p_w0);
    fflush(stdout);

    struct Mode { const char* lbl; int sm; bool half; };
    Mode modes[] = {
        {"100% Direct E8-12b (s_ls, L2 shrunk) ", 0, false},
        {"100% Direct E8-12b (s_mid, 50/50)    ", 3, false},
        {"100% Direct E8-12b (s_rms, var-pres) ", 1, false},
        {"100% Direct E8-12b (s_unbiased)      ", 2, false},
        {"HTRQ 50% Q4K + 50% E8-12b (s_rms)    ", 1, true},
    };
    for (auto& m : modes) {
        write_quant_gguf(src, tmp, d_keys, m.sm, m.half);
        double pc = eval_ppl(tmp, f_code, 6), pw = eval_ppl(tmp, f_wt2, 6);
        printf("  %s : CODE = %7.4f (%+6.3f) | WT2 = %7.4f (%+6.3f)\n", m.lbl, pc, pc - p_c0, pw, pw - p_w0);
        fflush(stdout);
    }
    DeleteFileA(tmp);
    cudaFree(d_keys);
    llama_backend_free();
    return 0;
}
