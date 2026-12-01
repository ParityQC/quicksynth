// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The model stopping rule's census, model and coverage against golden_window.json
// (tests/fixtures/make_window.py), and its fallback targets.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/data_structures/cyclotomic_matrix.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/stopping_model.hpp"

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

namespace {

GateSet gateset_of(int step) { return step == 1 ? GateSet::sqrt_t() : GateSet::clifford_t(); }

// Shared model for a setting at the scan's first scale.
std::shared_ptr<const StoppingModel> model_of(int step, int64_t t, int64_t q, double eps) {
    const GateSet g = gateset_of(step);
    return stopping_model(g, {t, q}, eps, SearchRegion(eps, g).first_scale());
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

// --- census and bound -----------------------------------------------------------------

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

// --- model tests ----------------------------------------------------------------------

TEST_CASE("the model equals the reference on a grid") {
    for (const json& s : golden("window")["settings"]) {
        INFO(s["step"].get<int>(), " ", s["t"].get<int>(), ",", s["q"].get<int>(), " ",
             number(s["epsilon"]));
        const auto m = model_of(s["step"], s["t"], s["q"], number(s["epsilon"]));
        CHECK(m->start() == s["start"]);
        CHECK(close(m->mu(), number(s["mu"]), 1e-14));
        const auto sec = timer(*m, seconds_of(s["seconds"]));
        const double rate = number(s["rate"]);
        for (const json& g : s["grid"]) {
            INFO(g.dump());
            const int K = g["K"];
            const int64_t b = g["b"];
            CHECK(close(m->saving(K, b), number(g["saving"])));
            // no per-scale overhead
            CHECK_FALSE(m->dp_needed(K, sec));
            const double one_step = number(g["one_step"]), want = number(g["dp"]);
            CHECK(m->walk(K, b, rate, sec) == (one_step > 0));
            const double dp = m->dp_value(K, b, rate, sec);
            if (std::isinf(want)) {
                CHECK(dp == want);
            } else {
                CHECK(close(dp, want, 1e-9, 1e-12));
                CHECK((dp > 0) == (one_step > 0));  // DP stops where the test does
            }
        }
        for (const json& sp : s["split"])
            CHECK(close(m->split_saving(sp["Kc"], phi_of(sp["phi"]), sp["b"], sp["L"]),
                        number(sp["saving"])));
    }
}

TEST_CASE("the dynamic programme replaces the one-step test under a large overhead") {
    const auto m = model_of(1, 1, 3, 1e-4);
    const Enumerator enumerator(1e-4, GateSet::sqrt_t(), {1, 3}, 1, {});
    std::vector<std::optional<double>> overhead;  // o = 0.2 s per scale
    for (int i = 0; i < 12; ++i) {
        const double base = 2 * enumerator.estimate_points(m->start() + i) / 7.9e6;
        overhead.push_back(base > 0.5 ? std::nullopt : std::optional(0.2 + base));
    }
    const auto sec = timer(*m, overhead);
    int checked = 0;
    for (int K = m->start(); K < m->start() + 3; ++K) {
        if (!overhead[static_cast<size_t>(K + 2 - m->start())]) continue;
        CHECK(m->dp_needed(K, sec));
        for (int64_t b = 15; b < 40; ++b) {
            CHECK(m->walk(K, b, 0.3, sec) == (m->dp_value(K, b, 0.3, sec) > 0));
            ++checked;
        }
    }
    CHECK(checked > 0);
}

TEST_CASE("a split of complete coverage is valued as complete enumeration") {
    const auto m = model_of(1, 1, 3, 1e-4);
    for (int L = m->start(); L < m->start() + 4; ++L) {
        const int Kc = L + 1;
        for (int64_t b = 0; b < 60; b += 5) {
            INFO(L, " ", b);
            // phi = (1, 0, 0): next group only
            CHECK(close(m->split_saving(Kc, {1.0, 0.0, 0.0}, b, L), m->saving(L, b)));
            CHECK(close(m->split_p_cheaper(Kc, {1.0, 0.0, 0.0}, b, L),
                        -std::expm1(-m->mean_hits_below(Kc - m->start())[static_cast<size_t>(b)])));
            // phi = 1 two composites on: both groups in full
            const std::vector<double>& one = m->mean_hits_below(Kc - m->start());
            const std::vector<double>& two = m->mean_hits_below(Kc + 1 - m->start());
            long double want = 0;
            for (int64_t c = 1; c <= b; ++c)
                want += -std::expm1(-(static_cast<long double>(one[static_cast<size_t>(c)]) +
                                      two[static_cast<size_t>(c)]));
            CHECK(close(m->split_saving(Kc + 1, {1.0, 1.0, 1.0}, b, L), static_cast<double>(want)));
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

TEST_CASE("the model is built once per setting and outlives the cache") {
    const auto a = model_of(1, 1, 3, 2e-4), b = model_of(1, 1, 3, 2e-4);
    CHECK(a == b);
    CHECK(model_of(1, 1, 3, 3e-4)->mu() != a->mu());
    const auto held = model_of(1, 1, 3, 1.23e-4);
    std::vector<double> want;
    for (int64_t c = 0; c < 60; c += 7) want.push_back(held->saving(held->start(), c));
    for (int i = 0; i < 40; ++i) model_of(1, 1, 3, 1e-4 * (1 + i / 100.0));  // > 32 cached
    const auto again = model_of(1, 1, 3, 1.23e-4);
    for (size_t i = 0; i < want.size(); ++i) {
        const int64_t c = static_cast<int64_t>(7 * i);
        CHECK(held->saving(held->start(), c) == want[i]);
        CHECK(again->saving(again->start(), c) == want[i]);
    }
}

// --- fallback -------------------------------------------------------------------------

TEST_CASE("the model falls back on targets with a stabiliser") {
    for (double theta : {0.3, 1.1, 2.9}) {
        for (char axis : {'x', 'y', 'z'})
            CHECK(stopping_fallback(unitary_of(rotation(theta, axis))));
        // Clifford conjugate of a diagonal, with a phase
        const Matrix D = rotation(theta, 'z');
        CHECK(stopping_fallback(unitary_of(mul(mul(mul(mul(kH, kS), D), dagger_of(kS)), kH))));
        CHECK(stopping_fallback(unitary_of(scaled(D, std::polar(1.0L, 0.7L)))));
    }
    // symmetric up to phase: V^T = V
    const Matrix A = mul(mul(rotation(0.4, 'z'), rotation(0.9, 'x')), rotation(0.4, 'z'));
    for (int i = 0; i < 4; ++i) CHECK(std::abs(transpose_of(A)[i] - A[i]) < 1e-15L);
    CHECK(stopping_fallback(unitary_of(A)));
    for (size_t i = 58; i < 78; ++i) CHECK_FALSE(stopping_fallback(calibration_targets()[i]));
}

TEST_CASE("the model falls back on an axis on a mirror plane") {
    // U -> C U^T C^-1 preserves cost and distance: hits come in pairs
    struct Case {
        double nx, ny, nz;
        Matrix C;
    };
    for (const Case& k : {Case{0.3, 0.0, 0.8, kI},                 // n_y = 0: V^T = V
                          Case{0.0, 0.6, 0.5, kZ},                 // n_x = 0
                          Case{0.7, 0.4, 0.0, kX},                 // n_z = 0
                          Case{0.5, 0.3, 0.5, kH},                 // |n_x| = |n_z|
                          Case{0.6, 0.6, 0.2, kS},                 // n_x = n_y
                          Case{0.6, -0.6, 0.2, dagger_of(kS)}}) {  // n_x = -n_y
        INFO(k.nx, " ", k.ny, " ", k.nz);
        const Matrix V = rotation(1.3, k.nx, k.ny, k.nz);
        CHECK(stopping_fallback(unitary_of(V)));
        Rng rng(2);
        for (int i = 0; i < 20; ++i) {
            const Matrix U = haar_unitary(rng);
            const Matrix W = mul(mul(k.C, transpose_of(U)), dagger_of(k.C));
            CHECK(std::abs(std::abs(trace_of(mul(dagger_of(W), V))) -
                           std::abs(trace_of(mul(dagger_of(U), V)))) < 1e-12L);
        }
    }
    CHECK_FALSE(stopping_fallback(unitary_of(rotation(1.3, 0.2, 0.5, 0.8))));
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
