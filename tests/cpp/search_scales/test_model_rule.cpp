// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The model stopping rule: its bound, its scan against the fixed rule's, the fixed rule
// where the price has no model, the scan's log, and its split against complete enumeration.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/policy.hpp"
#include "quicksynth/search_scales/model_rule.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/search.hpp"
#include "quicksynth/search_scales/stopping_model.hpp"
#include "quicksynth/enumerate_lattice/enumerator.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/data_structures/cost_ball.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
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

StageSettings stage_with(const GateSet& g, const Price& price, StoppingRule stopping_rule,
                         std::optional<double> throughput = std::nullopt) {
    StageSettings s = stage_of(g, price);
    s.scan.stopping_rule = stopping_rule;
    s.scan.throughput = throughput;
    return s;
}

// The scan alone at 1e-3 around V.
Scanned scan_of(const GateSet& g, const Price& price, StoppingRule stopping_rule, const Unitary& V,
                std::optional<double> throughput = std::nullopt) {
    return scan_stage(stage_with(g, price, stopping_rule, throughput), 1e-3, V);
}

// A search at 1e-3, for its rule and bound.
Search search_of(const GateSet& g, const Price& price, StoppingRule stopping_rule) {
    return Search(stage_search(stage_with(g, price, stopping_rule), 1e-3, nullptr),
                  calibration_targets()[0]);
}

}  // namespace

TEST_CASE("the fixed and the model rule scan to the integer bound") {
    for (const Price& price : {Price{1, 1}, Price{1, 3}, Price{2, 3}, Price{2, 5}, Price{1, 2}}) {
        const Search fixed = search_of(GateSet::sqrt_t(), price, StoppingRule::fixed);
        const Search model = search_of(GateSet::sqrt_t(), price, StoppingRule::model);
        for (int K = 2; K < 30; ++K) {
            const double c_int =
                static_cast<double>(integer_scale_bound(GateSet::sqrt_t(), price, K));
            CHECK(fixed.scan_bound(K) == c_int);
            CHECK(model.scan_bound(K) == c_int);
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
        for (StoppingRule w : {StoppingRule::fixed, StoppingRule::model})
            costs.insert(best_cost(scan_of(GateSet::clifford_t(), {1, q}, w, V).scan.best));
    CHECK(costs.size() == 1);
}

TEST_CASE("the scan's own default is the fixed stopping rule") {
    // QuickSynth's default is the model stopping rule (test_policy.cpp)
    CHECK(StageSettings{}.scan.stopping_rule == StoppingRule::fixed);
    CHECK(search_of(GateSet::sqrt_t(), {1, 3}, StoppingRule::model).model() != nullptr);
    CHECK(search_of(GateSet::sqrt_t(), {1, 3}, StoppingRule::fixed).model() == nullptr);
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
        const Scanned fixed = scan_of(g, price, StoppingRule::fixed, V);
        const Scanned model = scan_of(g, price, StoppingRule::model, V);
        REQUIRE(fixed.scan.best.has_value());
        REQUIRE(model.scan.best.has_value());
        CHECK(model.scan.best->cost.value == fixed.scan.best->cost.value);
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
            const Scanned r =
                scan_stage(stage_with(g, price, w), 1e-3, V,
                           [&](const Enumerator::Result& walk, double) { walks.push_back(walk); });
            REQUIRE(r.log.size() == walks.size());
            double estimated = 0;
            std::vector<int64_t> costs;
            for (size_t i = 0; i < r.log.size(); ++i) {
                const SearchLog& e = r.log[i];
                CHECK_FALSE(e.prefix_scale.has_value());
                CHECK(e.scale == walks[i].level.K);
                CHECK(e.det_class == walks[i].det_class);
                CHECK(e.points == walks[i].points);
                CHECK(e.seconds == walks[i].seconds);
                estimated += e.estimated;
                if (e.best_cost) costs.push_back(*e.best_cost);
            }
            CHECK(std::is_sorted(costs.rbegin(), costs.rend()));
            REQUIRE_FALSE(costs.empty());
            REQUIRE(r.scan.best.has_value());
            CHECK(costs.back() == r.scan.best->cost.value);
            CHECK(close(estimated, r.scan.estimated_points, 1e-6));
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
            const ScanState fixed = scan_of(g, price, StoppingRule::fixed, V, 7.9e6).scan;
            const ScanState model = scan_of(g, price, StoppingRule::model, V, 7.9e6).scan;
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

TEST_CASE("a model split finds nothing cheaper than complete enumeration of its scales") {
    // 240 scale-2 prefixes, budget for L+1..L+3; complete enumeration of
    // L..L+3 is at least as cheap
    CostBall ball({1, 1});
    ball.build(6);
    int walked = 0;
    for (double eps : {3e-2, 1e-2}) {
        Enumerator enumerator(eps, GateSet::sqrt_t(), {1, 1}, 1, {});
        const int L = enumerator.first_scale();
        for (size_t i = 42; i < 46; ++i) {
            INFO(eps, " calibration target ", i);
            const Unitary& V = calibration_targets()[i];
            std::optional<Enumerator::Hit> complete;  // cheapest over L..L+3
            for (int K = L; K < L + 4; ++K)
                for (int det_class : {0, 1})
                    for (const Enumerator::Hit& h : enumerator.enumerate(V, {K, 0}, det_class).hits)
                        if (!complete || h.cost.value < complete->cost.value) complete = h;
            const PrefixSetList sets = ball.prefix_sets({2}, std::nullopt);
            REQUIRE(sets[0]->prefixes.size() == 240);
            const double walks = 2.0 * 240;
            SearchSettings s;
            s.epsilon = eps;
            s.price = {1, 1};
            s.rule = SearchRule::model;
            s.split.sets = sets;
            s.split.point_budget = walks * enumerator.estimate_points(L + 1) * 1.001;
            Search search(s, V);
            REQUIRE(search.model() != nullptr);
            search.walk_scan(L);  // scale L walked in full
            split_model(search, false);
            const SearchResult r = search.result();
            bool split = false;
            for (const SearchLog& e : r.log)
                if (e.prefix_scale) {
                    CHECK(std::set<int>{L + 1, L + 2, L + 3}.count(e.scale) == 1);
                    split = true;
                }
            if (split) ++walked;
            const std::optional<int64_t> final_cost = best_cost(r.best);
            if (!final_cost) continue;
            REQUIRE(complete.has_value());
            CHECK(complete->cost.value <= *final_cost);
        }
    }
    CHECK(walked > 0);
}

}  // namespace quicksynth::test
