// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The walk-time curve and set-up costs of the level search.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/search_scales/time_model.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace quicksynth::test {

TEST_CASE("the walk-time curve passes through its knots and grows with the points") {
    const GateSet g = GateSet::sqrt_t();
    CHECK(walk_seconds(g, 0.0) == 21e-6);
    CHECK(walk_seconds(g, 0.05) == 21e-6);
    CHECK(close(walk_seconds(g, 1e4), 3.5e-3));
    CHECK(close(walk_seconds(g, 1e6), 0.123));
    // values of the replay's curve between and past the knots
    CHECK(close(walk_seconds(g, 3.0), 4.040666185385785e-05));
    CHECK(close(walk_seconds(g, 2e4), 0.0057775530676363865));
    CHECK(close(walk_seconds(g, 4e6), 0.3478965363437814));
    for (const GateSet& gateset : {GateSet::sqrt_t(), GateSet::clifford_t()}) {
        INFO(gateset.name());
        double before = 0.0;
        for (double est = 0.1; est < 1e9; est *= 1.7) {
            CHECK(walk_seconds(gateset, est) > before);
            before = walk_seconds(gateset, est);
        }
    }
}

TEST_CASE("Clifford+T walks are priced faster than Clifford+sqrt(T) ones") {
    for (double est = 0.1; est < 1e9; est *= 3.1)
        CHECK(walk_seconds(GateSet::clifford_t(), est) < walk_seconds(GateSet::sqrt_t(), est));
    CHECK(setup_seconds(GateSet::clifford_t()).fresh < setup_seconds(GateSet::sqrt_t()).fresh);
}

}  // namespace quicksynth::test
