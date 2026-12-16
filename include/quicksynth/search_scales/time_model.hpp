// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Predicted walk times: the scan's reference throughput (the fixed stopping rule's rate
// rule), and the level search's walk curve and LLL set-up costs.
#pragma once

#include "quicksynth/data_structures/gate_set.hpp"

namespace quicksynth {

// Single-thread walk throughput: estimated points per second on
// Clifford+sqrt(T), leaves per second on Clifford+T (~1 leaf per point).
constexpr double kReferenceThroughputSqrtT = 8.3e6;
constexpr double kReferenceThroughputCliffordT = 2.1e7;

double reference_throughput(const GateSet& gateset);

// Seconds of one walk with `est` estimated walk points (SearchRegion::estimate_walk_points) and
// a cached set-up: log-log between decade knots, flat below the first and at a fixed slope
// above the last. Clifford+sqrt(T): measured on one thread (21 us at 0.1 points, 3.5 ms at 1e4,
// 123 ms at 1e6), slope 0.75; the level search's rates were chosen with it. Walks now run 1x
// (small) to 5x (large) faster than it. Clifford+T: that curve times the speed of Clifford+T
// walks relative to Clifford+sqrt(T) ones, per knot (cached one-thread walks of 10 Haar
// targets at 1e-3..1e-8, Dec 2026), slope 0.95, so the same rates apply.
double walk_seconds(const GateSet& gateset, double est);

// LLL set-ups per walk direction, on top of walk_seconds: a fresh reduction, and a finer
// level's basis derived from the next coarser one (next_sublattice_basis). Clifford+T: the
// Clifford+sqrt(T) costs times the measured ratio of their set-up times, 0.07.
struct SetupSeconds {
    double fresh, derived;
};
inline constexpr SetupSeconds kSetupSecondsSqrtT{2e-4, 6e-5};
inline constexpr SetupSeconds kSetupSecondsCliffordT{1.5e-5, 4e-6};

// Not constexpr: GateSet holds a vector.
inline const SetupSeconds& setup_seconds(const GateSet& gateset) {
    return gateset.is_clifford_sqrt_t() ? kSetupSecondsSqrtT : kSetupSecondsCliffordT;
}

}  // namespace quicksynth
