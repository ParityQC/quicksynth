// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The finer levels' walk-time curve.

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
    CHECK(walk_seconds(0.0) == 21e-6);
    CHECK(walk_seconds(0.05) == 21e-6);
    CHECK(close(walk_seconds(1e4), 3.5e-3));
    CHECK(close(walk_seconds(1e6), 0.123));
    // values of the replay's curve between and past the knots
    CHECK(close(walk_seconds(3.0), 4.040666185385785e-05));
    CHECK(close(walk_seconds(2e4), 0.0057775530676363865));
    CHECK(close(walk_seconds(4e6), 0.3478965363437814));
    double before = 0.0;
    for (double est = 0.1; est < 1e9; est *= 1.7) {
        CHECK(walk_seconds(est) > before);
        before = walk_seconds(est);
    }
}

}  // namespace quicksynth::test
