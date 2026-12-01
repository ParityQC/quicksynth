// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The stopping rules in the scan: the fixed rule's default, the model rule's bound and
// value test, and the fixed rule where the price has no model.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/enumerate_lattice/enumerator.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/scan.hpp"
#include "quicksynth/search_scales/stopping_model.hpp"
#include "quicksynth/search_scales/stopping_rule.hpp"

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

ScaleScan scan_of(const GateSet& g, const Price& price, StoppingRule stopping_rule,
                  std::optional<double> throughput = std::nullopt) {
    ScaleScan::Settings s;
    s.stopping_rule = stopping_rule;
    s.throughput = throughput;
    return ScaleScan(1e-3, g, price, 1, s);
}

}  // namespace

TEST_CASE("the integer bound is never weaker than the fixed one") {
    for (const Price& price : {Price{1, 1}, Price{1, 3}, Price{2, 3}, Price{2, 5}, Price{1, 2}}) {
        const ScaleScan fixed = scan_of(GateSet::sqrt_t(), price, StoppingRule::fixed);
        const ScaleScan model = scan_of(GateSet::sqrt_t(), price, StoppingRule::model);
        for (int K = 2; K < 30; ++K) {
            CHECK(model.scale_lower_bound(K) >= fixed.scale_lower_bound(K));
            CHECK(model.scale_lower_bound(K) ==
                  static_cast<double>(integer_scale_bound(GateSet::sqrt_t(), price, K)));
        }
    }
}

TEST_CASE("Clifford+T ignores the price's q") {
    const auto a = model_of(2, 1, 0, 1e-3), b = model_of(2, 1, 3, 1e-3);
    CHECK(a->start() == b->start());
    CHECK(a->groups() == b->groups());
    CHECK(a->cost_cap() == b->cost_cap());
    for (int K = a->start(); K < a->start() + 5; ++K)
        for (int64_t c = 0; c < 40; c += 3) CHECK(a->saving(K, c) == b->saving(K, c));
    const Unitary& V = calibration_targets()[57];
    std::set<std::optional<int64_t>> costs;
    for (int64_t q : {0, 3})
        for (StoppingRule w : {StoppingRule::fixed, StoppingRule::model}) {
            const ScaleScan::Result r = scan_of(GateSet::clifford_t(), {1, q}, w).run(V);
            costs.insert(best_cost(r.best));
        }
    CHECK(costs.size() == 1);
}

// --- stopping rule in the scan --------------------------------------------------------

TEST_CASE("the scan's own default is the fixed stopping rule") {
    // QuickSynth's default is the model stopping rule (test_policy.cpp)
    CHECK(ScaleScan::Settings{}.stopping_rule == StoppingRule::fixed);
    CHECK(scan_of(GateSet::sqrt_t(), {1, 3}, StoppingRule::model).model() != nullptr);
    CHECK(scan_of(GateSet::sqrt_t(), {1, 3}, StoppingRule::fixed).model() == nullptr);
}

TEST_CASE("a price beyond the model's cost cap runs the fixed stopping rule") {
    // no model at sqrt(T) price 1e9 or T price 1e6; always one at the catalysis
    // price
    CHECK(model_of(1, 1, 1000000000, 1e-3) == nullptr);
    CHECK(model_of(2, 1000000, 3, 1e-3) == nullptr);
    CHECK_FALSE(has_stopping_model(GateSet::sqrt_t(), Price{1, 1000000000}, 1e-3));
    CHECK_FALSE(has_stopping_model(GateSet::clifford_t(), Price{1000000, 3}, 1e-3));
    for (double eps : {1e-2, 1e-8, 1e-13}) {
        INFO(eps);
        const auto m = model_of(1, 1, 3, eps);
        REQUIRE(m != nullptr);
        CHECK(has_stopping_model(GateSet::sqrt_t(), Price{1, 3}, eps));
        CHECK(m->cost_cap() <= kMaxModelCosts);
    }
    const Unitary& V = calibration_targets()[78];
    for (const GateSet& g : {GateSet::sqrt_t(), GateSet::clifford_t()}) {
        INFO(g.name());
        const Price price = g.step == 1 ? Price{1, 1000000000} : Price{1000000, 3};
        const ScaleScan::Result fixed = scan_of(g, price, StoppingRule::fixed).run(V);
        const ScaleScan::Result model = scan_of(g, price, StoppingRule::model).run(V);
        REQUIRE(fixed.best.has_value());
        REQUIRE(model.best.has_value());
        CHECK(model.best->cost.value == fixed.best->cost.value);
        REQUIRE(model.log.size() == fixed.log.size());
        for (size_t i = 0; i < fixed.log.size(); ++i)
            CHECK(model.log[i].scale == fixed.log[i].scale);
    }
}

TEST_CASE("the log records every walk of the scan") {
    const Unitary& V = calibration_targets()[79];
    for (const GateSet& g : {GateSet::sqrt_t(), GateSet::clifford_t()})
        for (StoppingRule w : {StoppingRule::fixed, StoppingRule::model}) {
            INFO(g.name(), " ", w == StoppingRule::model ? "model" : "fixed");
            const Price price = g.step == 1 ? Price{1, 3} : Price{1, 1};
            std::vector<Enumerator::Result> walks;
            const ScaleScan::Result r =
                scan_of(g, price, w).run(V, [&](const Enumerator::Result& walk, double) {
                    walks.push_back(walk);
                });
            REQUIRE(r.log.size() == walks.size());
            double estimated = 0;
            std::vector<int64_t> costs;
            for (size_t i = 0; i < r.log.size(); ++i) {
                const SearchLog& e = r.log[i];
                CHECK_FALSE(e.prefix_scale.has_value());
                CHECK(e.scale == walks[i].K);
                CHECK(e.det_class == walks[i].det_class);
                CHECK(e.points == walks[i].points);
                CHECK(e.seconds == walks[i].seconds);
                estimated += e.estimated;
                if (e.best_cost) costs.push_back(*e.best_cost);
            }
            CHECK(std::is_sorted(costs.rbegin(), costs.rend()));
            REQUIRE_FALSE(costs.empty());
            REQUIRE(r.best.has_value());
            CHECK(costs.back() == r.best->cost.value);
            CHECK(close(estimated, r.estimated_points, 1e-6));
        }
}

TEST_CASE("the model scan stops at the bound or the value test") {
    size_t i = 80;
    const std::vector<std::pair<GateSet, Price>> settings{
        {GateSet::sqrt_t(), {1, 1}}, {GateSet::sqrt_t(), {2, 3}}, {GateSet::clifford_t(), {1, 1}}};
    for (const auto& [g, price] : settings)
        for (int n = 0; n < 3; ++n, ++i) {
            const auto label = g.name();  // C++17: INFO cannot capture a binding
            INFO(label, " calibration target ", i);
            const Unitary& V = calibration_targets()[i];
            const ScaleScan::Result fixed = scan_of(g, price, StoppingRule::fixed, 7.9e6).run(V);
            const ScaleScan::Result model = scan_of(g, price, StoppingRule::model, 7.9e6).run(V);
            CHECK(model.first_hit_scale == fixed.first_hit_scale);
            REQUIRE(fixed.best.has_value());
            REQUIRE(model.best.has_value());
            if (model.certified) CHECK(model.best->cost.value <= fixed.best->cost.value);
            if (g.step == 2) {
                // stopped by the integer bound, as the fixed stopping rule
                CHECK(model.certified);
                CHECK(fixed.certified);
                CHECK(model.best->cost.value == fixed.best->cost.value);
            }
        }
}

}  // namespace quicksynth::test
