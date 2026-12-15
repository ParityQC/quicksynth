// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Census of gates modulo phase by depth and cost, in closed form over normal forms. The
// stopping model (stopping_model.hpp) and the level gain (level_gain.hpp) turn its counts
// into expected savings.
#pragma once

#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"

#include <cstddef>
#include <cstdint>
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

// A census depth: the least denominator scale, or the finer level (SearchRegion::first_level).
enum class CensusDepth { scale, level };

// Census N(depth, c) of gates modulo phase, c = 0..cost_cap(), as doubles (counts exceed
// 1e40; exact below 2^53 via Pascal's rule). The depths are the scales K = 0..max_scale, or
// the levels l = 0..L max_scale: the gate's delta-adic exponent, the first level that holds
// it. A T syllable costs t_syllable_cost; Clifford+T ignores q. The census is complete: every
// gate of scale <= max_scale costs at most cost_cap(). With `first_syllable` (0: T, 1: Q)
// only the normal forms that start with a connector and a syllable of that type are
// counted: the remainders R of the split's U = P R.
class Census {
  public:
    Census(const GateSet& gateset, const Price& price, int max_scale,
           CensusDepth depth = CensusDepth::scale,
           std::optional<int> first_syllable = std::nullopt);
    int max_scale() const { return max_scale_; }
    int depths() const { return depths_; }  // max_scale + 1, or L max_scale + 1 levels
    int64_t cost_cap() const { return cost_cap_; }
    double count(int depth, int64_t cost) const { return counts_[index(depth, cost)]; }

  private:
    // counts_ is a matrix with a row per depth and a column per cost 0..cost_cap, stored row
    // after row.
    size_t columns() const { return static_cast<size_t>(cost_cap_) + 1; }
    size_t index(int depth, int64_t cost) const {
        return static_cast<size_t>(depth) * columns() + static_cast<size_t>(cost);
    }
    // Adds `forms` gates of delta-adic exponent `exponent` and cost `cost` at their depth.
    void add(int exponent, int64_t cost, double forms);
    // Every normal form a_1 b_1 ... a_n b_n kappa (n >= 1) within the cost cap.
    void add_normal_forms();
    // Those of n syllables, n_q of them Q; binomials[r] = C(n - 2, r).
    void add_forms_with(int n, int n_q, const std::vector<double>& binomials);

    bool sqrt_t_;
    int64_t t_, q_;         // syllable costs; q_ = 0 on Clifford+T
    int levels_per_depth_;  // 1 by level, L by scale
    std::optional<int> first_syllable_;
    int max_scale_, depths_;
    int64_t cost_cap_;
    std::vector<double> counts_;  // depths x columns(), see index()
};

}  // namespace quicksynth
