#pragma once
// YogoEngine — YOGOLAT2 Unbounded Shell-Indexed E8_full Codec & Fused dp4a GEMV (sm_86)
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Format YOGOLAT2 (v2):
//   - Interleaved-nibble uint32_t unsigned |u| LUT for m=1..10 (11,903 entries = 46.5 KiB,
//     133x smaller than signed LUT, fits 2.5x inside Ampere L1 via __ldg()!).
//   - Canonical 11-bit Huffman (4 KiB SMEM) + truncated-binary pattern index (0 mul/div!)
//     + free raw sign bits (H_8 parity sign recovered in 3 ALU ops, D_8 signs via SWAR).
//   - 1 CUDA thread per matrix row, 32 rows per warp, warp-interleaved uint32_t bitstream
//     (100% coalesced reads, zero inter-thread sync during decode!).
//   - Full-row FP16 unbiased projection scale (s_unbiased = ||w||^2 / (w . q)), eliminating
//     least-squares shrinkage bias across deep SwiGLU MoE layers while saving ~0.058 bpw raw.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <vector>

namespace yogo {

static constexpr int E8F_FAST_M   = 10;
static constexpr int E8F_LUT_BITS = 11;
static constexpr int E8F_LUT_SIZE = 1 << E8F_LUT_BITS; // 2048
static constexpr int E8F_MAX_SYMS = 128;

#pragma pack(push, 1)
struct Yogo2Header {
    char     magic[8];     // "YOGOLAT2"
    uint32_t version;      // 2
    uint32_t flags;        // bit 0 = 1: Hadamard E8_full, bit 1 = 1: full-row unbiased scale
    uint64_t n_tensors;
    uint64_t meta_offset;
    uint64_t meta_size;
    uint64_t table_offset;
    uint64_t codec_offset; // offset of shared Yogo2CodecBlob
    uint64_t data_offset;  // 4096-aligned tensor payloads
    float    sc;           // lattice scale (e.g. 0.95)
    uint32_t reserved;
};

struct Yogo2Entry {
    char     name[64];
    uint32_t cols;         // K (input dim, multiple of 256)
    uint32_t rows;         // M (output dim, multiple of 32)
    uint32_t ne;           // E (number of experts)
    uint32_t group_size;   // K (full-row)
    uint64_t abs_offset;   // offset where [exp_offsets[E]][scales_f16[E*M]][bitstream] starts
    uint64_t total_bytes;  // total bytes of this tensor payload
    uint64_t reserved;
};

struct E8FSymInfo {
    uint8_t  is_esc;
    uint8_t  is_zero;
    uint8_t  is_h8;
    uint8_t  nnz;
    uint8_t  tb_bits;
    uint8_t  pad[3];
    uint32_t tb_thr;
    uint32_t base_off;
};

struct Yogo2CodecBlob {
    uint32_t   n_abs;                  // 11903
    uint32_t   n_syms;
    uint16_t   dec_lut[E8F_LUT_SIZE];  // 4 KiB
    E8FSymInfo syms[E8F_MAX_SYMS];     // 2 KiB
    // Followed immediately by uint32_t flat_abs[n_abs] (46.5 KiB)
};
#pragma pack(pop)

// ============================================================================
// Exact Host Table Builder (verified against Ramanujan theta series 240*sigma3)
// ============================================================================
static inline uint32_t e8f_sigma3(int m) {
    uint32_t s = 0;
    for (int d = 1; d <= m; ++d) if (m % d == 0) s += uint32_t(d) * uint32_t(d) * uint32_t(d);
    return s;
}

static inline uint32_t e8f_pack_nibble(const uint8_t a[8]) {
    uint32_t lo = uint32_t(a[0]) | (uint32_t(a[1]) << 8) | (uint32_t(a[2]) << 16) | (uint32_t(a[3]) << 24);
    uint32_t hi = uint32_t(a[4]) | (uint32_t(a[5]) << 8) | (uint32_t(a[6]) << 16) | (uint32_t(a[7]) << 24);
    return lo | (hi << 4);
}

struct E8FHostTables {
    std::vector<uint32_t> abs_d[E8F_FAST_M + 1][9];
    std::vector<uint32_t> abs_h[E8F_FAST_M + 1];
    int off_d[E8F_FAST_M + 1][9];
    int cnt_d[E8F_FAST_M + 1][9];
    int off_h[E8F_FAST_M + 1];
    int cnt_h[E8F_FAST_M + 1];
    std::vector<uint32_t> flat_abs;
    std::vector<E8FSymInfo> syms;
    int d_sym[E8F_FAST_M + 1][9];
    int h_sym[E8F_FAST_M + 1];
    int esc_sym = 0;

    static void gen_d8(int pos, int rem_s, int sp, int nnz, uint8_t cur[8], E8FHostTables& T, int m) {
        if (pos == 8) {
            if (rem_s == 0 && (sp & 1) == 0) T.abs_d[m][nnz].push_back(e8f_pack_nibble(cur));
            return;
        }
        int mk = int(std::sqrt(double(rem_s)));
        for (int k = 0; k <= mk; ++k) {
            cur[pos] = uint8_t(k * 2);
            gen_d8(pos + 1, rem_s - k * k, (sp + k) & 1, nnz + (k != 0), cur, T, m);
        }
    }
    static void gen_h8(int pos, int rem_t, uint8_t cur[8], E8FHostTables& T, int m) {
        if (pos == 8) {
            if (rem_t == 0) T.abs_h[m].push_back(e8f_pack_nibble(cur));
            return;
        }
        for (int u = 1; ; u += 2) {
            int dt = (u * u - 1) / 8;
            if (dt > rem_t) break;
            cur[pos] = uint8_t(u);
            gen_h8(pos + 1, rem_t - dt, cur, T, m);
        }
    }
    static void make_tb(uint32_t cnt, uint8_t& kb, uint32_t& thr) {
        if (cnt <= 1) { kb = 0; thr = 1; return; }
        int b = 0; while ((1u << (b + 1)) <= cnt) ++b;
        kb = uint8_t(b); thr = (1u << (b + 1)) - cnt;
    }

    void build() {
        std::memset(off_d, 0, sizeof(off_d)); std::memset(cnt_d, 0, sizeof(cnt_d));
        std::memset(off_h, 0, sizeof(off_h)); std::memset(cnt_h, 0, sizeof(cnt_h));
        std::memset(d_sym, -1, sizeof(d_sym)); std::memset(h_sym, -1, sizeof(h_sym));
        flat_abs.clear(); syms.clear();
        uint8_t cur[8];
        for (int m = 1; m <= E8F_FAST_M; ++m) {
            gen_d8(0, 2 * m, 0, 0, cur, *this, m);
            gen_h8(0, m - 1, cur, *this, m);
            uint64_t tot = 0;
            for (int nnz = 0; nnz <= 8; ++nnz) {
                std::sort(abs_d[m][nnz].begin(), abs_d[m][nnz].end());
                off_d[m][nnz] = int(flat_abs.size());
                cnt_d[m][nnz] = int(abs_d[m][nnz].size());
                for (auto x : abs_d[m][nnz]) flat_abs.push_back(x);
                tot += uint64_t(abs_d[m][nnz].size()) << nnz;
            }
            std::sort(abs_h[m].begin(), abs_h[m].end());
            off_h[m] = int(flat_abs.size());
            cnt_h[m] = int(abs_h[m].size());
            for (auto x : abs_h[m]) flat_abs.push_back(x);
            tot += uint64_t(abs_h[m].size()) << 7;
            if (tot != 240ULL * e8f_sigma3(m)) {
                fprintf(stderr, "[YOGOLAT2] FATAL theta mismatch at m=%d\n", m);
                std::exit(1);
            }
        }
        { E8FSymInfo s{}; s.is_zero = 1; syms.push_back(s); }
        for (int m = 1; m <= E8F_FAST_M; ++m) {
            for (int nnz = 1; nnz <= 8; ++nnz) {
                if (!cnt_d[m][nnz]) continue;
                E8FSymInfo s{}; s.nnz = uint8_t(nnz); s.base_off = uint32_t(off_d[m][nnz]);
                make_tb(uint32_t(cnt_d[m][nnz]), s.tb_bits, s.tb_thr);
                d_sym[m][nnz] = int(syms.size());
                syms.push_back(s);
            }
            E8FSymInfo s{}; s.is_h8 = 1; s.nnz = 7; s.base_off = uint32_t(off_h[m]);
            make_tb(uint32_t(cnt_h[m]), s.tb_bits, s.tb_thr);
            h_sym[m] = int(syms.size());
            syms.push_back(s);
        }
        esc_sym = int(syms.size());
        { E8FSymInfo s{}; s.is_esc = 1; syms.push_back(s); }
    }
};

static inline uint16_t e8f_bit_reverse(uint16_t x, int n) {
    uint16_t r = 0; for (int i = 0; i < n; ++i) { r = (r << 1) | (x & 1); x >>= 1; } return r;
}

static inline void e8f_build_huffman(int n_syms, const uint64_t* counts,
                                     uint16_t out_code[E8F_MAX_SYMS],
                                     uint8_t  out_len[E8F_MAX_SYMS],
                                     uint16_t out_dec_lut[E8F_LUT_SIZE]) {
    std::memset(out_code, 0, E8F_MAX_SYMS * 2);
    std::memset(out_len, 0, E8F_MAX_SYMS);
    std::memset(out_dec_lut, 0, E8F_LUT_SIZE * 2);
    double freq[E8F_MAX_SYMS], total = 0.0;
    for (int i = 0; i < n_syms; ++i) { freq[i] = double(counts[i]) + 1.0; total += freq[i]; }
    int len[E8F_MAX_SYMS];
    double boost = 0.0;
    while (true) {
        struct Node { double w; int l, r, sym; };
        std::vector<Node> nodes; nodes.reserve(2 * n_syms);
        auto cmp = [&](int a, int b) { return nodes[a].w > nodes[b].w; };
        std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
        for (int i = 0; i < n_syms; ++i) {
            nodes.push_back({freq[i] + boost, -1, -1, i});
            pq.push(int(nodes.size()) - 1);
        }
        while (pq.size() > 1) {
            int a = pq.top(); pq.pop();
            int b = pq.top(); pq.pop();
            nodes.push_back({nodes[a].w + nodes[b].w, a, b, -1});
            pq.push(int(nodes.size()) - 1);
        }
        int ml = 0;
        auto dfs = [&](auto&& self, int u, int d) -> void {
            if (nodes[u].sym >= 0) { len[nodes[u].sym] = d; ml = std::max(ml, d); return; }
            self(self, nodes[u].l, d + 1);
            self(self, nodes[u].r, d + 1);
        };
        dfs(dfs, pq.top(), 0);
        if (ml <= E8F_LUT_BITS) break;
        boost = (boost == 0.0) ? (total * 1e-4) : (boost * 1.5);
    }
    int bl[E8F_LUT_BITS + 1] = {};
    for (int i = 0; i < n_syms; ++i) { out_len[i] = uint8_t(len[i]); bl[len[i]]++; }
    uint16_t nc[E8F_LUT_BITS + 1] = {}, c = 0;
    for (int b = 1; b <= E8F_LUT_BITS; ++b) { c = uint16_t((c + bl[b - 1]) << 1); nc[b] = c; }
    for (int i = 0; i < n_syms; ++i) {
        int l = out_len[i]; out_code[i] = nc[l]++;
        uint16_t rev = e8f_bit_reverse(out_code[i], l);
        uint16_t ent = uint16_t((i << 8) | l);
        for (int s = 0; s < (1 << (E8F_LUT_BITS - l)); ++s) out_dec_lut[rev | (s << l)] = ent;
    }
}

// ============================================================================
// Device Fused E8_full Decode + INT8 __dp4a GEMV (1 thread/row, 32 rows/warp)
// ============================================================================
struct E8FGpuCodec {
    uint16_t*   d_dec_lut = nullptr; // [2048]
    E8FSymInfo* d_syms    = nullptr; // [128]
    uint32_t*   d_abs     = nullptr; // [11903] (46.5 KiB, L1-resident via __ldg!)
    uint32_t    n_abs     = 0;
};

__device__ __forceinline__ uint32_t e8f_bw_peek(const uint32_t* __restrict__ st,
                                                uint64_t& buf, int& bits, uint32_t& pos) {
    if (bits < 32) {
        buf |= uint64_t(st[size_t(pos) * 32u]) << bits;
        ++pos;
        bits += 32;
    }
    return uint32_t(buf);
}

// Per-expert tensor layout:
//   [uint64_t exp_offsets[E]]       (byte offset from tensor start to expert e's warp table)
//   [half     scales_f16[E * M]]    (full-row unbiased scale)
//   At exp_offsets[e]:
//     [uint32_t warp_offsets[M/32]] (uint32 word offset from start of expert e's warp block)
//     warp-interleaved uint32 streams [max_words_w, 32] (coalesced!)
//
// Grid(M / 256, n_ids), Block(256) -> 8 warps = 256 rows/block (8x less sx/lut loading!)
__global__ void e8full_gemv_kernel(
    const int8_t*     __restrict__ x_rot_i8,  // [n_y_rows, K]
    const float*      __restrict__ x_scales,  // [n_y_rows]
    const uint8_t*    __restrict__ t_base,    // tensor base pointer
    const int32_t*    __restrict__ exp_ids,   // [n_ids]
    float*            __restrict__ y_rot,     // [n_ids, M]
    const uint16_t*   __restrict__ dec_lut,   // [2048]
    const E8FSymInfo* __restrict__ syms,      // [128]
    const uint32_t*   __restrict__ flat_abs,  // [11903] (46.5 KiB L1!)
    int E, int M, int K, int n_y_rows
) {
    extern __shared__ uint32_t smem[];
    int K4 = K >> 2;
    int32_t*    sx        = reinterpret_cast<int32_t*>(smem);
    uint16_t*   s_dec_lut = reinterpret_cast<uint16_t*>(sx + K4);
    E8FSymInfo* s_syms    = reinterpret_cast<E8FSymInfo*>(s_dec_lut + E8F_LUT_SIZE);

    int slot  = blockIdx.y;
    int y_idx = (n_y_rows == 1) ? 0 : slot;
    const int32_t* xi32 = reinterpret_cast<const int32_t*>(x_rot_i8 + size_t(y_idx) * K);

    for (int i = threadIdx.x; i < K4; i += blockDim.x) sx[i] = xi32[i];
    for (int i = threadIdx.x; i < E8F_LUT_SIZE; i += blockDim.x) s_dec_lut[i] = dec_lut[i];
    for (int i = threadIdx.x; i < E8F_MAX_SYMS; i += blockDim.x) s_syms[i] = syms[i];
    __syncthreads();

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    int e = exp_ids[slot];
    int wid_in_exp = row >> 5;
    int lane = row & 31;

    const uint64_t* exp_offs = reinterpret_cast<const uint64_t*>(t_base);
    const half*     scales   = reinterpret_cast<const half*>(t_base + size_t(E) * 8);
    const uint8_t*  exp_ptr  = t_base + exp_offs[e];
    const uint32_t* warp_offs = reinterpret_cast<const uint32_t*>(exp_ptr);
    const uint32_t* st       = reinterpret_cast<const uint32_t*>(exp_ptr) + warp_offs[wid_in_exp] + lane;

    uint64_t buf = 0;
    int bits = 0;
    uint32_t pos = 0;
    int32_t acc = 0;
    int n_vecs = K >> 3;

    for (int v = 0; v < n_vecs; ++v) {
        uint32_t pk = e8f_bw_peek(st, buf, bits, pos);
        uint16_t ent = s_dec_lut[pk & (E8F_LUT_SIZE - 1)];
        int sym = ent >> 8, hlen = ent & 0xFF;
        buf >>= hlen; bits -= hlen;

        E8FSymInfo si = s_syms[sym];
        if (!si.is_zero) {
            int2 wv;
            if (si.is_esc) {
                uint32_t lo = e8f_bw_peek(st, buf, bits, pos); buf >>= 32; bits -= 32;
                uint32_t hi = e8f_bw_peek(st, buf, bits, pos); buf >>= 32; bits -= 32;
                wv = make_int2(int(lo), int(hi));
            } else {
                pk = e8f_bw_peek(st, buf, bits, pos);
                int kb = int(si.tb_bits);
                uint32_t thr = si.tb_thr;
                uint32_t idx = pk & ((1u << kb) - 1u);
                int consume = kb;
                if (idx >= thr) { idx = (idx << 1) + ((pk >> kb) & 1u) - thr; consume = kb + 1; }
                buf >>= consume; bits -= consume;

                pk = e8f_bw_peek(st, buf, bits, pos);
                int nb_s = int(si.nnz);
                uint32_t sbits = pk & ((1u << nb_s) - 1u);
                buf >>= nb_s; bits -= nb_s;

                uint32_t nip = __ldg(&flat_abs[si.base_off + idx]);
                uint32_t lo = nip & 0x0F0F0F0Fu;
                uint32_t hi = (nip >> 4) & 0x0F0F0F0Fu;

                int sa = __dp4a(int(lo), 0x01010101, __dp4a(int(hi), 0x01010101, 0));
                uint32_t s7 = ((uint32_t(sa) >> 1) ^ __popc(sbits & 0x7Fu)) & 1u;
                uint32_t s8_h = (sbits & 0x7Fu) | (s7 << 7);

                uint32_t s8_d = 0, ptr = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { uint32_t nz = (((lo >> (8 * i)) & 0xFFu) != 0); s8_d |= ((sbits >> ptr) & nz) << i; ptr += nz; }
                #pragma unroll
                for (int i = 0; i < 4; ++i) { uint32_t nz = (((hi >> (8 * i)) & 0xFFu) != 0); s8_d |= ((sbits >> ptr) & nz) << (i + 4); ptr += nz; }

                uint32_t s8 = si.is_h8 ? s8_h : s8_d;
                uint32_t m_lo = (((s8 & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
                uint32_t m_hi = ((((s8 >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u) * 0xFFu;
                wv = make_int2(int((lo ^ m_lo) + (m_lo & 0x01010101u)),
                               int((hi ^ m_hi) + (m_hi & 0x01010101u)));
            }
            acc = __dp4a(wv.x, sx[v * 2],     acc);
            acc = __dp4a(wv.y, sx[v * 2 + 1], acc);
        }
    }
    // 0.5f accounts for doubled integer coords u = 2*v!
    float sc = 0.5f * __half2float(scales[size_t(e) * M + row]) * x_scales[y_idx];
    y_rot[size_t(slot) * M + row] = float(acc) * sc;
}

} // namespace yogo
