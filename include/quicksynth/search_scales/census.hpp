// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Census of gates modulo phase by level and cost, in closed form over normal forms. The
// stopping model (stopping_model.hpp) and the level gain (level_gain.hpp) turn its counts
// into expected savings (expected_saving).
#pragma once

#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace quicksynth {

// Scales past the scan's first that the census models hold (the stopping model's groups).
// Far beyond any point budget (work grows 256x per scale on Clifford+sqrt(T), 16x on
// Clifford+T), plus room for the split's prefix scale and +2 offset.
int model_span(const GateSet& gateset);

// Delta-adic exponent a syllable of `type` (0: T, 1: Q) adds to a normal form.
int syllable_exponent(bool sqrt_t, int type);

// Census cost cap to scale max_scale: gates of scale <= max_scale have exponent
// <= 4 max_scale (2 max_scale on Clifford+T), which bounds 2 n_T + 3 n_Q.
int64_t census_cost_cap(const GateSet& gateset, const Price& price, int max_scale);

// Largest census cost cap; tables hold cost_cap() + 1 doubles per depth. The cap
// is 98-134 at (1, 3) over 1e-3..1e-8. It is exceeded at 1e-8 by a sqrt(T)
// price above 372 (t = 1) or a Clifford+T price above 138 (511 and 204 at
// 1e-3); a sqrt(T) price of 1e9 would need terabytes.
constexpr int64_t kMaxCensusCosts = 1 << 14;

// Whether the census to model_span scales past `start`, or past epsilon's first scale, has
// a cost cap of at most kMaxCensusCosts. The model rule and the level search need it;
// without it QuickSynth uses the fixed stopping rule and skips the model's prefix sets.
bool has_census(const GateSet& gateset, const Price& price, int start);
bool has_census(const GateSet& gateset, const Price& price, double epsilon);

// Census N(l, c) of gates modulo phase, c = 0..cost_cap(), as doubles (counts exceed 1e40;
// exact below 2^53 via Pascal's rule). The levels are l = 0..L max_scale: the gate's
// delta-adic exponent, the first level that holds it (SearchRegion::first_level); scale K
// holds levels L(K - 1) + 1..L K, scale 0 level 0. A T syllable costs t_syllable_cost;
// Clifford+T ignores q. The census is complete: every gate of scale <= max_scale costs at
// most cost_cap(). With `first_syllable` (0: T, 1: Q) only the normal forms that start with a
// connector and a syllable of that type are counted: the remainders R of the split's U = P R.
class Census {
  public:
    Census(const GateSet& gateset, const Price& price, int max_scale,
           std::optional<int> first_syllable = std::nullopt);
    int max_scale() const { return max_scale_; }
    int levels() const { return levels_; }  // L max_scale + 1
    int64_t cost_cap() const { return cost_cap_; }
    double count(int level, int64_t cost) const { return counts_[index(level, cost)]; }

  private:
    // counts_ is a matrix with a row per level and a column per cost 0..cost_cap, stored row
    // after row.
    size_t columns() const { return static_cast<size_t>(cost_cap_) + 1; }
    size_t index(int level, int64_t cost) const {
        return static_cast<size_t>(level) * columns() + static_cast<size_t>(cost);
    }
    // Adds `forms` gates of delta-adic exponent `exponent` and cost `cost` at their level.
    void add(int exponent, int64_t cost, double forms);
    // Every normal form a_1 b_1 ... a_n b_n kappa (n >= 1) within the cost cap.
    void add_normal_forms();
    // Those of n syllables, n_q of them Q; binomials[r] = C(n - 2, r).
    void add_forms_with(int n, int n_q, const std::vector<double>& binomials);

    bool sqrt_t_;
    int64_t t_, q_;  // syllable costs; q_ = 0 on Clifford+T
    std::optional<int> first_syllable_;
    int max_scale_, levels_;
    int64_t cost_cap_;
    std::vector<double> counts_;  // levels x columns(), see index()
};

// The census to max_scale, cumulative over levels and costs: [l][c] counts the gates of
// level <= l and cost <= c (with `first_syllable`, as Census). Cached (LRU of 24); thread-safe.
using LevelCounts = std::vector<std::vector<double>>;
std::shared_ptr<const LevelCounts> level_counts(const GateSet& gateset, const Price& price,
                                                int max_scale,
                                                std::optional<int> first_syllable = std::nullopt);

// Gates of levels (lo, hi] and cost <= c in `counts`.
double count_range(const LevelCounts& counts, int lo, int hi, size_t c);

// Expected saving sum_{c < best} 1 - exp(-mean_hits(c)) of walks with best cost `best` in
// hand, whose hits within epsilon of cost <= c are Poisson with mean mean_hits(c): the
// expected excess of best over their cheapest hit. The census holds no costlier gate than
// cost_cap, so the mean stays at mean_hits(cost_cap) past it.
template <class MeanHits>
double expected_saving(int64_t best, int64_t cost_cap, const MeanHits& mean_hits) {
    const int64_t summed = std::clamp<int64_t>(best, 0, cost_cap + 1);
    double total = 0.0;
    // note: -expm1(-x) = -(e^-x -1) = 1-e^-x
    for (int64_t c = 0; c < summed; ++c) total -= std::expm1(-mean_hits(c));
    if (best > summed)
        total -= static_cast<double>(best - summed) * std::expm1(-mean_hits(cost_cap));
    return total;
}

}  // namespace quicksynth
