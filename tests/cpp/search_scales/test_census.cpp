// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The census against golden_window.json (tests/fixtures/make_window.py), the integer scale
// and level bounds against the census, the cumulative census against the census and its
// cache, and which prices have a census.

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

// N(K, c) by scale: the census's levels L(K - 1) + 1..L K, level 0 for K = 0.
double scale_count(const GateSet& g, const Census& census, int K, int64_t c) {
    if (K == 0) return census.count(0, c);
    const int L = levels_per_scale(g);
    double sum = 0.0;
    for (int l = L * (K - 1) + 1; l <= L * K; ++l) sum += census.count(l, c);
    return sum;
}

}  // namespace

TEST_CASE("the census equals the reference on the overlap") {
    for (const json& ref : golden("window")["census"]) {
        INFO(ref["step"].get<int>(), " ", ref["t"].get<int>(), ",", ref["q"].get<int>());
        const json& N = ref["N"];
        const GateSet g = gateset_of(ref["step"]);
        const Census census(g, {ref["t"], ref["q"]}, static_cast<int>(N.size()) - 1);
        const size_t width = std::min<size_t>(N[0].size(), census.cost_cap() + 1);
        for (size_t K = 0; K < N.size(); ++K)
            for (size_t c = 0; c < width; ++c) {
                const double exact = number(N[K][c]);
                const double ours =
                    scale_count(g, census, static_cast<int>(K), static_cast<int64_t>(c));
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
            while (scale_count(g, census, K, c) == 0) ++c;
            least.push_back(c);
        }
        for (int K = 0; K < kmax - 6; ++K)
            CHECK(integer_scale_bound(g, price, K) ==
                  *std::min_element(least.begin() + K, least.end()));
    }
}

TEST_CASE("on Clifford+T the level bound is the census minimum per level") {
    const GateSet g = GateSet::clifford_t();
    for (const int64_t t : {1, 3}) {
        const Price price = Price::clifford_t(t);
        const Census census(g, price, 20);
        for (int l = 0; l < census.levels(); ++l) {
            INFO("t ", t, " level ", l);
            int64_t c = 0;
            while (c <= census.cost_cap() && census.count(l, c) == 0) ++c;
            if (c > census.cost_cap()) continue;  // no gate is new at level 1
            CHECK(integer_level_bound(g, price, l, 2) == c);
        }
        // whole scales: the scale bound
        for (int K = 0; K < 20; ++K)
            CHECK(integer_level_bound(g, price, K, 1) == integer_scale_bound(g, price, K));
    }
}

TEST_CASE("a T price above two q counts as two q") {
    // QQ = T, so (3, 1) acts as (2, 1)
    const Census a(GateSet::sqrt_t(), {3, 1}, 14), b(GateSet::sqrt_t(), {2, 1}, 14);
    REQUIRE(a.cost_cap() == b.cost_cap());
    for (int l = 0; l < a.levels(); ++l)
        for (int64_t c = 0; c <= a.cost_cap(); ++c) CHECK(a.count(l, c) == b.count(l, c));
    for (int K = 0; K < 20; ++K)
        CHECK(integer_scale_bound(GateSet::sqrt_t(), {3, 1}, K) ==
              integer_scale_bound(GateSet::sqrt_t(), {2, 1}, K));
}

TEST_CASE("the cumulative census sums the census over levels and costs") {
    // no structured bindings: INFO's lambda cannot capture them in C++17 (Clang)
    for (const auto& entry :
         {std::pair{GateSet::sqrt_t(), Price{1, 3}}, std::pair{GateSet::sqrt_t(), Price{2, 3}},
          std::pair{GateSet::clifford_t(), Price{1, 1}}}) {
        const GateSet& g = entry.first;
        const Price& price = entry.second;
        INFO(g.name(), " ", price.t, ",", price.q);
        const int kmax = 6;
        const Census census(g, price, kmax);
        REQUIRE(census.levels() == levels_per_scale(g) * kmax + 1);
        const LevelCounts& counts = *level_counts(g, price, kmax);
        REQUIRE(counts.size() == static_cast<size_t>(census.levels()));
        REQUIRE(counts[0].size() == static_cast<size_t>(census.cost_cap()) + 1);
        for (int hi = 0; hi < census.levels(); ++hi)
            for (int lo = -1; lo < hi; lo += 3)
                for (int64_t c = 0; c <= census.cost_cap(); c += 2) {
                    double sum = 0.0;
                    for (int l = lo + 1; l <= hi; ++l)
                        for (int64_t d = 0; d <= c; ++d) sum += census.count(l, d);
                    CHECK(close(count_range(counts, lo, hi, static_cast<size_t>(c)), sum, 1e-12,
                                0.0));
                }
    }
}

TEST_CASE("Clifford+T ignores the price's q") {
    const auto a = level_counts(GateSet::clifford_t(), {1, 0}, 10);
    const auto b = level_counts(GateSet::clifford_t(), {1, 3}, 10);
    CHECK(*a == *b);
}

TEST_CASE("a cumulative census outlives the cache") {
    const auto held = level_counts(GateSet::sqrt_t(), {1, 3}, 8);
    const LevelCounts want = *held;
    for (int64_t q = 4; q < 30; ++q) level_counts(GateSet::sqrt_t(), {1, q}, 8);  // > 24 cached
    CHECK(*held == want);
    CHECK(*level_counts(GateSet::sqrt_t(), {1, 3}, 8) == want);
}

TEST_CASE("a price far above the catalysis price has no census") {
    // none at sqrt(T) price 1e9 or T price 1e6; always one at the catalysis price
    CHECK_FALSE(has_census(GateSet::sqrt_t(), Price{1, 1000000000}, 1e-3));
    CHECK_FALSE(has_census(GateSet::clifford_t(), Price{1000000, 3}, 1e-3));
    for (double eps : {1e-2, 1e-8, 1e-13}) {
        INFO(eps);
        CHECK(has_census(GateSet::sqrt_t(), Price{1, 3}, eps));
        CHECK(has_census(GateSet::clifford_t(), Price{1, 0}, eps));
    }
}

}  // namespace quicksynth::test
