// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Stopping rules: how far the scan and the split search past their first answer.
// The fixed rule walks a fixed depth, cut short by a rate rule; the model rule
// decides from a counting model (stopping_model.hpp).
// QuickSynth uses the fixed stopping rule by default; with stopping_rule = model its
// first stage uses the model rule and later stages the fixed one.
#pragma once

#include <cstdint>

namespace quicksynth {

// fixed: past the first hit, the scan walks up to extra_scales scales while
// fixed_worth_it, the split kFixedSplitScales. model: the tests above.
enum class StoppingRule { fixed, model };

// Rate rule threshold, magic states saved per second of compile time.
constexpr double kDefaultRate = 0.3;

// Fast setting: the rate rule at this threshold in the scan and the split, so no
// walk past the first answer is predicted to take over kScaleSaving x best / kFastRate
// seconds (about 1 s at cost 50).
constexpr double kFastRate = 3.0;

// Fast setting with finer levels on Clifford+sqrt(T): LevelSearch's rate (level
// gain over walk_seconds), fine_fast_rate(epsilon). Chosen for the per-prefix split
// on 200 Haar targets at 31 epsilon from 1e-5 to 1e-8 against the level-wide split's
// fast setting: within 0.1 T of its mean cost at every epsilon but 1e-5, where no rate
// is, in 0.40x its CPU time. kFineFastRate, and kFineFastDipRate from kFineFastDipFrom
// up to kFineFastDipTo, where the scan's walk budget lets it answer first at a dearer
// level and the level-wide split walked more past its first answer.
constexpr double kFineFastRate = 35.0;
constexpr double kFineFastDipRate = 15.0;
constexpr double kFineFastDipFrom = 4e-8;
constexpr double kFineFastDipTo = 1e-7;

constexpr double fine_fast_rate(double epsilon) {
    return epsilon >= kFineFastDipFrom && epsilon < kFineFastDipTo ? kFineFastDipRate
                                                                   : kFineFastRate;
}

// Finer levels without fast: LevelSearch's rate. Chosen for the per-prefix split on
// 40 Haar targets at 1e-6, 1e-7 and 1e-8: the mean cost of the level-wide split at
// 0.2 (which was 0.3 below whole scales at kDefaultRate, at 0.7x their CPU time), in
// 34% less CPU time.
constexpr double kFineDefaultRate = 0.3;

// Fixed stopping rule: predicted saving of a further scale, as a fraction of best cost.
constexpr double kScaleSaving = 0.06;

// Composite scales the fixed-rule split walks from its first hit.
constexpr int kFixedSplitScales = 3;

// Rate rule of the fixed stopping rule: whether kScaleSaving x best_cost exceeds `rate` x the
// predicted time of a scale with `est` estimated points per determinant class.
bool fixed_worth_it(double est, int64_t best_cost, double rate, double throughput);

}  // namespace quicksynth
