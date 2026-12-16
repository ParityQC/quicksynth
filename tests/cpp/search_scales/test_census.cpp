// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The census against golden_window.json (tests/fixtures/make_window.py), the integer scale
// bound against the census, and the census by level against the census by scale.

#include "fixtures.hpp"
#include "oracles.hpp"

#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/search_scales/census.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

namespace quicksynth::test {

namespace {

GateSet gateset_of(int step) { return step == 1 ? GateSet::sqrt_t() : GateSet::clifford_t(); }

}  // namespace

TEST_CASE("the census equals the reference on the overlap") {
    for (const json& ref : golden("window")["census"]) {
        INFO(ref["step"].get<int>(), " ", ref["t"].get<int>(), ",", ref["q"].get<int>());
        const json& N = ref["N"];
        const Census census(gateset_of(ref["step"]), {ref["t"], ref["q"]},
                            static_cast<int>(N.size()) - 1);
        const size_t width = std::min<size_t>(N[0].size(), census.cost_cap() + 1);
        for (size_t K = 0; K < N.size(); ++K)
            for (size_t c = 0; c < width; ++c) {
                const double exact = number(N[K][c]);
                const double ours = census.count(static_cast<int>(K), static_cast<int64_t>(c));
                if (exact < 0x1p53)
                    CHECK(ours == exact);
                else
                    CHECK(close(ours, exact, 1e-12));
            }
    }
}

TEST_CASE("the integer bound is the census minimum") {
    for (const json& ref : golden("window")["bounds"]) {
        const int step = ref["step"];
        const Price price{ref["t"], ref["q"]};
        const GateSet g = gateset_of(step);
        for (size_t i = 0; i < ref["K"].size(); ++i)
            CHECK(integer_scale_bound(g, price, ref["K"][i]) == ref["c_min"][i]);
        // core census: least cost at scales >= K
        const int kmax = step == 1 ? 36 : 48;
        const Census census(g, price, kmax);
        std::vector<int64_t> least;
        for (int K = 0; K <= kmax; ++K) {
            int64_t c = 0;
            while (census.count(K, c) == 0) ++c;
            least.push_back(c);
        }
        for (int K = 0; K < kmax - 6; ++K)
            CHECK(integer_scale_bound(g, price, K) ==
                  *std::min_element(least.begin() + K, least.end()));
    }
}

TEST_CASE("a T price above two q counts as two q") {
    // QQ = T, so (3, 1) acts as (2, 1)
    const Census a(GateSet::sqrt_t(), {3, 1}, 14), b(GateSet::sqrt_t(), {2, 1}, 14);
    REQUIRE(a.cost_cap() == b.cost_cap());
    for (int K = 0; K <= 14; ++K)
        for (int64_t c = 0; c <= a.cost_cap(); ++c) CHECK(a.count(K, c) == b.count(K, c));
    for (int K = 0; K < 20; ++K)
        CHECK(integer_scale_bound(GateSet::sqrt_t(), {3, 1}, K) ==
              integer_scale_bound(GateSet::sqrt_t(), {2, 1}, K));
}

TEST_CASE("the census by level sums to the census by scale") {
    // no structured bindings: INFO's lambda cannot capture them in C++17 (Clang)
    for (const auto& entry :
         {std::pair{GateSet::sqrt_t(), Price{1, 3}}, std::pair{GateSet::sqrt_t(), Price{2, 3}},
          std::pair{GateSet::clifford_t(), Price{1, 1}}}) {
        const GateSet& g = entry.first;
        const Price& price = entry.second;
        INFO(g.name(), " ", price.t, ",", price.q);
        const int kmax = 6;
        const int L = levels_per_scale(g);
        const Census scales(g, price, kmax);
        const Census levels(g, price, kmax, CensusDepth::level);
        REQUIRE(levels.depths() == L * kmax + 1);
        CHECK(levels.cost_cap() == scales.cost_cap());
        for (int64_t c = 0; c <= scales.cost_cap(); ++c) {
            CHECK(levels.count(0, c) == scales.count(0, c));
            for (int K = 1; K <= kmax; ++K) {
                double sum = 0.0;
                for (int l = L * (K - 1) + 1; l <= L * K; ++l) sum += levels.count(l, c);
                CHECK(close(sum, scales.count(K, c), 1e-12, 0.0));
            }
        }
    }
}

}  // namespace quicksynth::test
