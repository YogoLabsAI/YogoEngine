#pragma once
// YogoEngine — Universal Deterministic 4,096-Point E8-12b Codebook (32 KiB L1D-Resident LUT)
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Exact E8 lattice shells in doubled integer coords (all entries in [-4, 4] int8):
//   s0:     origin              (   1 vector,  norm^2 =  0)
//   s1:     minimal shell       ( 240 vectors, norm^2 =  8)
//   s2:     second shell        (2160 vectors, norm^2 = 16)
//   s3_422: (+-4, +-2^2, 0^5)   (1344 vectors, norm^2 = 24)
//   s3_26:  (+-2^6, 0^2) prefix ( 351 vectors, norm^2 = 24)
// Total = 4,096 vectors -> 12 bits / 8 weights = 1.500 bpw (+ 0.03125 bpw FP16/512 scale = 1.53125 bpw).
// Lookup table = 4,096 * 8 bytes = 32,768 bytes (fits 100% inside every Zen 3/x86/ARM L1D cache!).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace yogo {

struct E12SlotLayout {
    // Packed expert slot for D=4096, F=2048 (4 KiB page-aligned for direct I/O!)
    // Q_EXP = (2048 * 4096 / 8) * 1.5 = 1,572,864 B (1.50 MiB, exact 384 pages)
    // S_EXP = (2048 * 4096 / 512) * 2 =    32,768 B (32 KiB, exact 8 pages)
    static constexpr size_t Q_EXP_SZ   = 1572864; // 1.50 MiB
    static constexpr size_t S_EXP_SZ   = 32768;   // 32 KiB (group_size = 512)
    static constexpr size_t Q_GATE_OFF = 0;
    static constexpr size_t Q_UP_OFF   = Q_EXP_SZ;
    static constexpr size_t Q_DOWN_OFF = Q_EXP_SZ * 2;
    static constexpr size_t S_GATE_OFF = Q_EXP_SZ * 3;
    static constexpr size_t S_UP_OFF   = Q_EXP_SZ * 3 + S_EXP_SZ;
    static constexpr size_t S_DOWN_OFF = Q_EXP_SZ * 3 + S_EXP_SZ * 2;
    static constexpr size_t SLOT_BYTES = Q_EXP_SZ * 3 + S_EXP_SZ * 3; // 4,816,896 B (4.59375 MiB)
};

// Binary file header for YOGOE12A (.e12) universal cold-tier / MTP expert pack
struct YogoE12Header {
    char     magic[8];      // "YOGOE12A"
    uint32_t version;       // 1
    uint32_t n_layers;      // e.g. 42 (trunk) or 1 (blk.45 MTP)
    uint32_t n_experts;     // e.g. 288
    uint32_t D;             // 4096
    uint32_t F;             // 2048
    uint32_t group_size;    // 512
    uint64_t slot_bytes;    // 4,816,896
    uint64_t data_offset;   // 4096 (page-aligned!)
    uint64_t reserved[2];
};

// Deterministic generator: fills cb_i8[4096 * 8] and packed uint64_t lut64[4096]
inline void generate_e8_12b_table(int8_t* cb_i8, uint64_t* lut64 = nullptr) {
    int count = 0;
    auto push = [&](const std::array<int8_t, 8>& v) {
        if (count >= 4096) return;
        for (int j = 0; j < 8; ++j) cb_i8[count * 8 + j] = v[j];
        if (lut64) {
            uint64_t u = 0;
            for (int j = 0; j < 8; ++j) u |= (uint64_t)(uint8_t)v[j] << (j * 8);
            lut64[count] = u;
        }
        count++;
    };

    push({0, 0, 0, 0, 0, 0, 0, 0});

    auto add_orbit = [&](std::array<int8_t, 8> base, int max_add = 100000) {
        std::sort(base.begin(), base.end());
        int added = 0;
        do {
            int nz_idx[8], nz_cnt = 0;
            for (int i = 0; i < 8; ++i) if (base[i] != 0) nz_idx[nz_cnt++] = i;
            int nmask = 1 << nz_cnt;
            for (int m = 0; m < nmask; ++m) {
                std::array<int8_t, 8> v = base;
                int s = 0;
                for (int k = 0; k < nz_cnt; ++k) if ((m >> k) & 1) v[nz_idx[k]] = -v[nz_idx[k]];
                for (int i = 0; i < 8; ++i) s += v[i];
                if ((s & 3) == 0) {
                    push(v);
                    if (++added >= max_add) return;
                }
            }
        } while (std::next_permutation(base.begin(), base.end()));
    };

    // s1 (240)
    add_orbit({0, 0, 0, 0, 0, 0, 2, 2});
    add_orbit({1, 1, 1, 1, 1, 1, 1, 1});
    // s2 (2160)
    add_orbit({0, 0, 0, 0, 0, 0, 0, 4});
    add_orbit({0, 0, 0, 0, 2, 2, 2, 2});
    add_orbit({1, 1, 1, 1, 1, 1, 1, 3});
    // s3_422 (1344) + s3_26 prefix (351) -> exact 4096!
    add_orbit({0, 0, 0, 0, 0, 2, 2, 4});
    add_orbit({0, 0, 2, 2, 2, 2, 2, 2}, 4096 - count);
}

} // namespace yogo
