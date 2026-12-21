#pragma once
// YogoEngine — Universal Tiered MoE Expert Cache, Host-Shadow Ring & Cold-Only CORG
// Copyright (c) 2026 Yogo Labs (MIT License)
//
// Model-agnostic primitives for running 100B-760B+ Mixture-of-Experts (MoE) models
// on modest consumer desktops (e.g., 12-24 GB VRAM + 64 GB RAM):
//   1. Asymmetric Multi-GPU Split: slower PCIe GPU holds a static hot-expert vault
//      (zero PCIe 3.0 streaming); fast PCIe GPU owns the dynamic adaptive cache.
//   2. Adaptive Frequency-Prior Cache: decay (default 0.95) + calibration prior.
//   3. Host-Shadow Ring: keeps a small RAM duplicate FIFO only for recently-promoted
//      experts so evicted residents drop cleanly (0 outbound PCIe bytes).
//   4. Cold-Only Router-Weight Gating (CORG): never skips VRAM-resident experts;
//      optionally skips cold misses whose r_j^2 / sum(r^2) < eps (no renorm!).

#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace yogo {

struct TierCacheConfig {
    int n_layers = 0;
    int n_experts = 0;
    int vault_cap = 0;    // static pinned slots on slow-PCIe GPU (0 if single-GPU)
    int dyn_cap = 0;      // dynamic adaptive slots on fast-PCIe GPU
    int shadow_cap = 0;   // RAM Host-Shadow Ring entries (0 disables)
    float decay = 0.95f;  // recency decay per token
    float corg_eps = 0.0f; // cold-only r_j^2 / sum(r^2) threshold (recommended <= 0.03)
};

struct ExpertDecision {
    int  expert_id = -1;
    int  tier = 0;    // 0 = skip (CORG), 1 = static vault hit, 2 = dynamic VRAM hit, 3 = cold miss (stream)
    int  slot = -1;   // VRAM slot index (for tier 1 or 2)
};

class YogoTierCache {
public:
    TierCacheConfig cfg;

    // Flat [L * E] tables
    std::vector<int32_t> vault_slot;  // >= 0 if statically pinned in vault
    std::vector<int32_t> dyn_slot;    // >= 0 if currently resident in dynamic VRAM cache
    std::vector<uint8_t> in_shadow;   // 1 if a clean RAM duplicate currently exists
    std::vector<float>   prior;       // normalized routing frequency prior
    std::vector<float>   history;     // EWMA usage history

    std::vector<std::pair<int, int>> dyn_owner; // slot -> (layer, expert)
    std::deque<std::pair<int, int>>  shadow_fifo;

    // Telemetry
    uint64_t hits_vault = 0;
    uint64_t hits_dyn = 0;
    uint64_t misses_stream = 0;
    uint64_t skipped_corg = 0;
    uint64_t clean_drops = 0;
    uint64_t dirty_evicts = 0;

    void init(const TierCacheConfig& c, const std::vector<float>& freq_prior = {}) {
        cfg = c;
        size_t total = (size_t)cfg.n_layers * (size_t)cfg.n_experts;
        vault_slot.assign(total, -1);
        dyn_slot.assign(total, -1);
        in_shadow.assign(total, 0);
        history.assign(total, 0.0f);
        prior.assign(total, 0.0f);
        if (freq_prior.size() == total) prior = freq_prior;

        // Rank all (layer, expert) pairs globally by prior descending
        std::vector<size_t> order(total);
        for (size_t i = 0; i < total; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return prior[a] > prior[b];
        });

        size_t cursor = 0;
        // Put the #1..#dyn_cap HOTTEST experts on GPU 0 (fastest VRAM, 0 PCIe sync, fast GPU-0 self-draft!),
        // and #dyn_cap..#(dyn_cap+vault_cap-1) on GPU 1 static vault!
        dyn_owner.assign(std::max(0, cfg.dyn_cap), {-1, -1});
        for (int s = 0; s < cfg.dyn_cap && cursor < total; ++s, ++cursor) {
            size_t idx = order[cursor];
            dyn_slot[idx] = s;
            dyn_owner[s] = {(int)(idx / cfg.n_experts), (int)(idx % cfg.n_experts)};
        }
        for (int s = 0; s < cfg.vault_cap && cursor < total; ++s, ++cursor) {
            vault_slot[order[cursor]] = s;
        }
        shadow_fifo.clear();
    }

    inline size_t flat(int layer, int e) const {
        return (size_t)layer * (size_t)cfg.n_experts + (size_t)e;
    }

    // Decide vault hit / dynamic hit / cold miss / cold-only CORG skip for one layer's top-K.
    // Never skips a vault or dynamic VRAM-resident expert (those cost 0 PCIe bytes).
    void route_layer(
        int layer,
        const int32_t* exp_ids,
        const float*   exp_weights,
        int k_used,
        std::vector<ExpertDecision>& out
    ) {
        out.resize(k_used);
        float r2_sum = 1e-12f;
        for (int i = 0; i < k_used; ++i) r2_sum += exp_weights[i] * exp_weights[i];

        int kept = 0;
        int best_i = 0;
        float best_r2 = -1.0f;

        for (int i = 0; i < k_used; ++i) {
            int e = exp_ids[i];
            float r2 = exp_weights[i] * exp_weights[i];
            if (r2 > best_r2) { best_r2 = r2; best_i = i; }

            size_t idx = flat(layer, e);
            out[i].expert_id = e;
            if (vault_slot[idx] >= 0) {
                out[i].tier = 1;
                out[i].slot = vault_slot[idx];
                hits_vault++;
                kept++;
            } else if (dyn_slot[idx] >= 0) {
                out[i].tier = 2;
                out[i].slot = dyn_slot[idx];
                hits_dyn++;
                kept++;
            } else if (cfg.corg_eps > 0.0f && (r2 / r2_sum) < cfg.corg_eps) {
                out[i].tier = 0;
                out[i].slot = -1;
                skipped_corg++;
            } else {
                out[i].tier = 3;
                out[i].slot = -1;
                misses_stream++;
                kept++;
            }
        }
        // Safety guard: guarantee at least the highest-weight expert executes.
        if (kept == 0 && k_used > 0) {
            out[best_i].tier = 3;
            skipped_corg--;
            misses_stream++;
        }
    }

    // Update EWMA history after a layer executes and optionally promote one cold miss into
    // the dynamic VRAM cache (recording clean shadow drops vs dirty writebacks).
    // Returns true if a promotion occurred, populating eviction/admission slot info.
    bool update_and_promote(
        int layer,
        const int32_t* used_ids,
        int k_used,
        int& out_slot,
        int& out_evicted_layer,
        int& out_evicted_exp,
        bool& out_was_clean_drop,
        int& out_admitted_exp
    ) {
        for (int e = 0; e < cfg.n_experts; ++e) {
            history[flat(layer, e)] *= cfg.decay;
        }
        int best_cold = -1;
        float best_cold_score = -1e30f;
        for (int i = 0; i < k_used; ++i) {
            int e = used_ids[i];
            size_t idx = flat(layer, e);
            history[idx] += 1.0f;
            if (vault_slot[idx] < 0 && dyn_slot[idx] < 0) {
                float sc = history[idx] + prior[idx];
                if (sc > best_cold_score) { best_cold_score = sc; best_cold = e; }
            }
        }
        if (best_cold < 0 || cfg.dyn_cap <= 0) return false;

        // Find the globally coldest dynamic VRAM resident
        int worst_slot = -1;
        float worst_score = 1e30f;
        for (int s = 0; s < cfg.dyn_cap; ++s) {
            auto [ol, oe] = dyn_owner[s];
            if (ol < 0) { worst_slot = s; worst_score = -1e30f; break; }
            float sc = history[flat(ol, oe)] + prior[flat(ol, oe)];
            if (sc < worst_score) { worst_score = sc; worst_slot = s; }
        }
        if (worst_slot < 0 || best_cold_score <= worst_score) return false;

        auto [ol, oe] = dyn_owner[worst_slot];
        out_slot = worst_slot;
        out_evicted_layer = ol;
        out_evicted_exp = oe;
        out_admitted_exp = best_cold;

        if (ol >= 0) {
            size_t old_idx = flat(ol, oe);
            out_was_clean_drop = (in_shadow[old_idx] != 0);
            if (out_was_clean_drop) clean_drops++;
            else dirty_evicts++;
            dyn_slot[old_idx] = -1;
        } else {
            out_was_clean_drop = true;
        }

        size_t new_idx = flat(layer, best_cold);
        dyn_slot[new_idx] = worst_slot;
        dyn_owner[worst_slot] = {layer, best_cold};

        // Record clean RAM shadow copy for the newly promoted expert
        if (cfg.shadow_cap > 0 && !in_shadow[new_idx]) {
            in_shadow[new_idx] = 1;
            shadow_fifo.push_back({layer, best_cold});
            while ((int)shadow_fifo.size() > cfg.shadow_cap) {
                auto [sl, se] = shadow_fifo.front();
                shadow_fifo.pop_front();
                in_shadow[flat(sl, se)] = 0;
            }
        }
        return true;
    }

    double clean_drop_ratio() const {
        uint64_t tot = clean_drops + dirty_evicts;
        return tot ? (100.0 * (double)clean_drops / (double)tot) : 0.0;
    }
};

} // namespace yogo
