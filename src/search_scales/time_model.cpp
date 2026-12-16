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
    return gateset.step == 1 ? kReferenceThroughputSqrtT : kReferenceThroughputCliffordT;
}

double walk_seconds(double est) {
    // (estimated points, seconds) at decade knots
    static constexpr std::array<std::array<double, 2>, 8> kKnots{{{0.1, 21e-6},
                                                                  {1, 30e-6},
                                                                  {10, 56e-6},
                                                                  {1e2, 163e-6},
                                                                  {1e3, 685e-6},
                                                                  {1e4, 3.5e-3},
                                                                  {1e5, 18.5e-3},
                                                                  {1e6, 123e-3}}};
    constexpr double kSlopeAbove = 0.75;
    if (!(est > kKnots[0][0])) return kKnots[0][1];
    for (size_t i = 1; i < kKnots.size(); ++i) {
        const auto& [x0, y0] = kKnots[i - 1];
        const auto& [x1, y1] = kKnots[i];
        if (est <= x1) return y0 * std::pow(y1 / y0, std::log(est / x0) / std::log(x1 / x0));
    }
    const auto& [x, y] = kKnots.back();
    return y * std::pow(est / x, kSlopeAbove);
}

}  // namespace quicksynth
