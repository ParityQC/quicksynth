// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Lower bounds on the cost of any element of denominator scale K or deeper, at
// the price (t, q): t (2K - 3) on Clifford+T, and on Clifford+sqrt(T) the least
// t n_T + q n_Q with 2 n_T + 3 n_Q >= 4K - 7. On Clifford+T at two levels per
// scale the scan's bound is per level, t (l - 2). A scan stops, with an optimal
// answer, once the next level's bound reaches its best cost.
#pragma once

#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace quicksynth {

// Cost of a T syllable: min(t, 2q) on Clifford+sqrt(T) (Q Q = T), else t.
inline int64_t t_syllable_cost(const GateSet& gateset, const Price& price) {
    return gateset.is_clifford_sqrt_t() ? std::min(price.t, 2 * price.q) : price.t;
}

// Prefix-split bound: the Clifford+T scale bound; none on Clifford+sqrt(T), where the
// split stops on scale count and budget. Not the level bound: a split walk at level l
// also finds elements of lower levels that the split's walks there did not.
std::optional<double> split_scale_bound(const GateSet& gateset, const Price& price, int K);

// The scale bound c_int(K): t max(0, 2K - 3) on Clifford+T; on Clifford+sqrt(T)
// the least t n_T + q n_Q with 2 n_T + 3 n_Q >= 4K - 7 (t from t_syllable_cost).
int64_t integer_scale_bound(const GateSet& gateset, const Price& price, int K);

// The scan's bound at level l of L per scale: on Clifford+T at two levels per scale
// t max(0, l - 2), as an element new at level l needs l - 2 T gates (rotation_search.cpp);
// else the scale bound of l's scale.
int64_t integer_level_bound(const GateSet& gateset, const Price& price, int l, int L);

}  // namespace quicksynth
