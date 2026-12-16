// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/time_model.hpp"

#include <array>
#include <cmath>

namespace quicksynth {

double reference_throughput(const GateSet& gateset) {
    return gateset.is_clifford_sqrt_t() ? kReferenceThroughputSqrtT : kReferenceThroughputCliffordT;
}

namespace {

// (estimated walk points, seconds) at decade knots
using Knots = std::array<std::array<double, 2>, 8>;
constexpr Knots kKnotsSqrtT{{{0.1, 21e-6},
                             {1, 30e-6},
                             {10, 56e-6},
                             {1e2, 163e-6},
                             {1e3, 685e-6},
                             {1e4, 3.5e-3},
                             {1e5, 18.5e-3},
                             {1e6, 123e-3}}};
constexpr Knots kKnotsCliffordT{{{0.1, 8.5e-6},
                                 {1, 9.0e-6},
                                 {10, 10.3e-6},
                                 {1e2, 16.8e-6},
                                 {1e3, 66.7e-6},
                                 {1e4, 372e-6},
                                 {1e5, 2.41e-3},
                                 {1e6, 26.1e-3}}};

}  // namespace

double walk_seconds(const GateSet& gateset, double est) {
    const bool sqrt_t = gateset.is_clifford_sqrt_t();
    const Knots& knots = sqrt_t ? kKnotsSqrtT : kKnotsCliffordT;
    const double slope_above = sqrt_t ? 0.75 : 0.95;
    if (!(est > knots[0][0])) return knots[0][1];
    for (size_t i = 1; i < knots.size(); ++i) {
        const auto& [x0, y0] = knots[i - 1];
        const auto& [x1, y1] = knots[i];
        if (est <= x1) return y0 * std::pow(y1 / y0, std::log(est / x0) / std::log(x1 / x0));
    }
    const auto& [x, y] = knots.back();
    return y * std::pow(est / x, slope_above);
}

}  // namespace quicksynth
