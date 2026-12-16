// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The fixed stopping rule: past the first hit the scan walks extra_levels levels and the
// split kFixedSplitScales composite scales, each cut short by a rate rule that weighs a
// fixed saving, kScaleSaving x the best cost, against a level's predicted time. Both stop
// where the scale bound reaches the best cost or the incumbent.
#pragma once

#include "quicksynth/search_scales/search.hpp"

#include <cstdint>

namespace quicksynth {

// Predicted saving of a further scale, as a fraction of the best cost.
constexpr double kScaleSaving = 0.06;

// Composite scales the split walks from its first hit.
constexpr int kFixedSplitScales = 3;

// The scan's rate rule: whether kScaleSaving x best_cost exceeds `rate` x the predicted time
// of a scale with `est` estimated points per determinant class.
bool fixed_worth_it(double est, int64_t best_cost, double rate, double throughput);

// The scan's levels in order from the first that can hold an element within epsilon: it
// stops at the scale bound (certified) or the incumbent, where the rate rule finds a level
// not worth its time, over the point budget, or extra_levels levels past the first hit.
void scan_fixed(Search& search);

// The split: the prefix sets in order, the next only where the earlier found nothing. From
// the scan's first hit level, or past its last level on finer levels of Clifford+sqrt(T), it
// walks split.levels composite levels from its own first hit; it stops at the point budget,
// the scale bound, the incumbent, or where the rate rule affords no prefix, and after a
// level walked on only part of the prefixes (split.partial).
void split_fixed(Search& search);

}  // namespace quicksynth
