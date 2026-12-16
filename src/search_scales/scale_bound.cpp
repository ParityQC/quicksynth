// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/scale_bound.hpp"

#include "quicksynth/enumerate_lattice/search_region.hpp"

#include <algorithm>
#include <limits>

namespace quicksynth {

std::optional<double> split_scale_bound(const GateSet& gateset, const Price& price, int K) {
    if (gateset.is_clifford_sqrt_t()) return std::nullopt;
    return static_cast<double>(price.t) * std::max(0, 2 * K - 3);
}

int64_t integer_scale_bound(const GateSet& gateset, const Price& price, int K) {
    if (gateset.is_clifford_t()) return price.t * std::max(0, 2 * K - 3);
    const int64_t t = t_syllable_cost(gateset, price);
    const int64_t need = 4 * static_cast<int64_t>(K) - 7;
    if (need <= 0) return 0;
    int64_t best = std::numeric_limits<int64_t>::max();
    // optimise the total price best = n_Q * p_Q + n_T * p_T to satisfy 2n_T + 3n_Q \geq 4K -7
    for (int64_t n_q = 0; n_q <= need / 3 + 1; ++n_q)
        best = std::min(best, price.q * n_q + t * ((std::max<int64_t>(0, need - 3 * n_q) + 1) / 2));
    return best;
}

int64_t integer_level_bound(const GateSet& gateset, const Price& price, int l, int L) {
    if (gateset.is_clifford_t() && L == 2) return price.t * std::max(0, l - 2);
    return integer_scale_bound(gateset, price, level_at(l, L).K);
}

}  // namespace quicksynth
