// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Clocks in seconds: steady for reported durations, wall (since the epoch) for
// time limits.
#pragma once

#include <chrono>

namespace quicksynth {

inline double steady_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double wall_seconds() {
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace quicksynth
