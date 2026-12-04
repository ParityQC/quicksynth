// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The model stopping rule's model and coverage against golden_window.json
// (tests/fixtures/make_window.py).

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/data_structures/cyclotomic_matrix.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/search_scales/stopping_model.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace quicksynth::test {

namespace {

GateSet gateset_of(int step) { return step == 1 ? GateSet::sqrt_t() : GateSet::clifford_t(); }

// The model for a setting at the scan's first scale.
StoppingModel model_of(int step, int64_t t, int64_t q, double eps) {
    const GateSet g = gateset_of(step);
    return StoppingModel(g, {t, q}, eps, SearchRegion(eps, g).first_scale());
}

// Seconds of scale start + i; infinite if absent.
std::function<double(int)> timer(const StoppingModel& m,
                                 const std::vector<std::optional<double>>& s) {
    return [start = m.start(), s](int g) {
        const int i = g - start;
        if (i < 0 || i >= static_cast<int>(s.size()) || !s[static_cast<size_t>(i)])
            return std::numeric_limits<double>::infinity();
        return *s[static_cast<size_t>(i)];
    };
}

std::vector<std::optional<double>> seconds_of(const json& list) {
    std::vector<std::optional<double>> out;
    for (const json& x : list) out.push_back(x.is_null() ? std::nullopt : std::optional(number(x)));
    return out;
}

std::array<double, 3> phi_of(const json& phi) {
    return {number(phi[0]), number(phi[1]), number(phi[2])};
}

}  // namespace

// --- model tests ----------------------------------------------------------------------

TEST_CASE("the model equals the reference on a grid") {
    for (const json& s : golden("window")["settings"]) {
        INFO(s["step"].get<int>(), " ", s["t"].get<int>(), ",", s["q"].get<int>(), " ",
             number(s["epsilon"]));
        const StoppingModel m = model_of(s["step"], s["t"], s["q"], number(s["epsilon"]));
        CHECK(m.start() == s["start"]);
        CHECK(close(m.mu(), number(s["mu"]), 1e-14));
        const auto sec = timer(m, seconds_of(s["seconds"]));
        const double rate = number(s["rate"]);
        for (const json& g : s["grid"]) {
            INFO(g.dump());
            const int K = g["K"];
            const int64_t b = g["b"];
            CHECK(close(m.saving(K, b), number(g["saving"])));
            // the one-step test: walk group K+1 where its saving exceeds the rate times its time
            CHECK((m.saving(K, b) > rate * sec(K + 1)) == (number(g["one_step"]) > 0));
        }
        for (const json& sp : s["split"])
            CHECK(close(m.split_saving(sp["Kc"], phi_of(sp["phi"]), sp["b"], sp["L"]),
                        number(sp["saving"])));
    }
}

TEST_CASE("a split of complete coverage is valued as complete enumeration") {
    const StoppingModel m = model_of(1, 1, 3, 1e-4);
    for (int L = m.start(); L < m.start() + 4; ++L) {
        const int Kc = L + 1;
        for (int64_t b = 0; b < 60; b += 5) {
            INFO(L, " ", b);
            // phi = (1, 0, 0): next group only
            CHECK(close(m.split_saving(Kc, {1.0, 0.0, 0.0}, b, L), m.saving(L, b)));
            CHECK(close(m.split_p_cheaper(Kc, {1.0, 0.0, 0.0}, b, L),
                        -std::expm1(-m.mean_hits(Kc - m.start(), b - 1))));
            // phi = 1 two composites on: both groups in full
            long double want = 0;
            for (int64_t c = 0; c < b; ++c)
                want += -std::expm1(-(static_cast<long double>(m.mean_hits(Kc - m.start(), c)) +
                                      m.mean_hits(Kc + 1 - m.start(), c)));
            CHECK(close(m.split_saving(Kc + 1, {1.0, 1.0, 1.0}, b, L), static_cast<double>(want)));
        }
    }
}

TEST_CASE("the split's coverage keeps the plus-two offset") {
    // K(P) + K(R) = K(PR) + 2, after a T syllable with l(P) = l(R) = 1 mod 4
    const std::string P = "SHQSHQSHQSHT", R = "SHQSHTSHTSHTH";
    CHECK(word_matrix(P).denominator_exponent == 4);
    CHECK(word_matrix(R).denominator_exponent == 4);
    CHECK(word_matrix(P + R).denominator_exponent == 6);
    for (const Price& price : {Price{1, 1}, Price{1, 3}, Price{2, 3}, Price{1, 2}, Price{3, 6}}) {
        const std::array<double, 3> phi = split_coverage(GateSet::sqrt_t(), price, 3, 600);
        CHECK(phi[2] > 0);
        CHECK(phi[0] + phi[1] + phi[2] <= 1);
    }
    CHECK(split_coverage(GateSet::sqrt_t(), {3, 6}, 3, 600) ==
          split_coverage(GateSet::sqrt_t(), {1, 2}, 3, 600));
    CHECK(split_coverage(GateSet::sqrt_t(), {2, 6}, 2, 128) ==
          split_coverage(GateSet::sqrt_t(), {1, 3}, 2, 128));
}

TEST_CASE("the Clifford+T coverage is offset zero for its sets") {
    // 24, 96, 384 prefixes of scales 2, 3, 4, and larger sets
    for (const auto& [k, size] :
         std::vector<std::pair<int, int64_t>>{{2, 24}, {3, 96}, {4, 384}, {3, 600}})
        CHECK(split_coverage(GateSet::clifford_t(), {1, 3}, k, size) ==
              std::array<double, 3>{1.0, 0.0, 0.0});
    CHECK(split_coverage(GateSet::clifford_t(), {1, 3}, 3, 95) ==
          split_coverage(GateSet::sqrt_t(), {5, 7}, 3, 1));
}

TEST_CASE("a model outlives the census cache") {
    const StoppingModel held = model_of(1, 1, 3, 1.23e-4);
    std::vector<double> want;
    for (int64_t c = 0; c < 60; c += 7) want.push_back(held.saving(held.start(), c));
    for (int64_t q = 4; q < 34; ++q) model_of(1, 1, q, 1.23e-4);  // > 24 censuses cached
    const StoppingModel again = model_of(1, 1, 3, 1.23e-4);
    for (size_t i = 0; i < want.size(); ++i) {
        const int64_t c = static_cast<int64_t>(7 * i);
        CHECK(held.saving(held.start(), c) == want[i]);
        CHECK(again.saving(again.start(), c) == want[i]);
    }
}

}  // namespace quicksynth::test
