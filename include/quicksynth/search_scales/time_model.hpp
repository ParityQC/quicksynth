// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Predicted walk times: the scan's reference throughput (the fixed stopping rule's
// rate rule), the model rule's fitted time model, and the finer levels' walk curve
// and LLL set-up costs.
#pragma once

#include "quicksynth/data_structures/gate_set.hpp"

namespace quicksynth {

// Single-thread walk throughput: estimated points per second on
// Clifford+sqrt(T), leaves per second on Clifford+T (~1 leaf per point).
constexpr double kReferenceThroughputSqrtT = 8.3e6;
constexpr double kReferenceThroughputCliffordT = 2.1e7;

double reference_throughput(const GateSet& gateset);

// Model-rule walk time, in seconds:
//   scan scale:      o + det_classes est / theta
//   split composite: det_classes M_k (a + est(K' - k) / theta_split)
// Least-squares fit (relative error) to quiet one-thread timings of
// tests/fixtures/calibration_targets.json, the three Clifford+sqrt(T) prices
// and Clifford+T, epsilon 1e-3..1e-8. Covers only walks made with an answer in
// hand; the first scale and per-call overhead (0.1-1.0 ms) are not modelled.
// Known error on Clifford+sqrt(T): large walks run at 7.7e6 points/s at 1e-7 vs
// 1.1e7 at 1e-3; split walks above 1e4 points run 2.2-2.9x faster than priced,
// those of 1e2-1e4 points take 1.1-1.3x their priced time.
struct TimeModel {
    double scan_throughput;   // theta, estimated points/s
    double scan_overhead;     // o, s per scale
    double split_overhead;    // a, s per prefix x class x composite
    double split_throughput;  // theta_split, estimated points/s
};
inline constexpr TimeModel kTimeModelSqrtT{9.61e6, 1.88e-3, 1.85e-4, 2.71e6};
inline constexpr TimeModel kTimeModelCliffordT{1.77e7, 1.78e-5, 5.28e-5, 1.94e7};

// Not constexpr: GateSet holds a vector.
inline const TimeModel& time_model(const GateSet& gateset) {
    return gateset.step == 1 ? kTimeModelSqrtT : kTimeModelCliffordT;
}

// Seconds of one walk with `est` estimated points and a cached set-up, on
// Clifford+sqrt(T): log-log between decade knots measured on one thread
// (21 us at 0.1 points, 3.5 ms at 1e4, 123 ms at 1e6), flat below the first
// and slope 0.75 above the last.
double walk_seconds(double est);

// LLL set-up per walk direction, on top of walk_seconds: a fresh reduction, and
// a finer level's basis derived from the next coarser one (next_sublattice_basis).
constexpr double kFreshSetupSeconds = 2e-4;
constexpr double kDerivedSetupSeconds = 6e-5;

}  // namespace quicksynth
