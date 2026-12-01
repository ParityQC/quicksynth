// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/stopping_rule.hpp"

#include "quicksynth/data_structures/gate_set.hpp"

namespace quicksynth {

bool fixed_worth_it(double est, int64_t best_cost, double rate, double throughput) {
    const double det_classes = GateSet::kDeterminantClasses;
    const double best = static_cast<double>(best_cost);
    const double seconds = det_classes * est / throughput;
    return kScaleSaving * best > rate * seconds;
}

}  // namespace quicksynth
