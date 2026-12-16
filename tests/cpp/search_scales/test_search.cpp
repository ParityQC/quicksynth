// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// A stage's search: golden_combined.json replay, the cheaper answer, when the split runs,
// the summary, the scale bound, the defaults and the log of the split and the scan.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/policy.hpp"
#include "quicksynth/search_scales/fixed_rule.hpp"
#include "quicksynth/search_scales/search.hpp"
#include "quicksynth/enumerate_lattice/enumerator.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace quicksynth::test {

namespace {

// Rate rule at the recorded throughput. Split when uncertified, or below the
// default threshold for "split": "default".
void replay(const std::string& ring, int64_t t, int64_t q, const std::string& split, int count) {
    // "always" runs have no split field
    const std::vector<Recorded> runs =
        recorded_runs("combined", ring, {t, q}, "split", split == "always" ? json() : json(split));
    CHECK(runs.size() == count);
    for (const Recorded& record : runs) {
        const json& run = record.run;
        const json& want = record.want;
        INFO(run.dump());
        StageSettings s = stage_of(run_gateset(run), run_price(run));
        s.scan.throughput = recorded_throughput(ring);
        if (split == "always") s.split_below = std::numeric_limits<double>::infinity();
        const SearchResult r =
            run_stage(s, number(run["epsilon"]), record.V, recorded_prefix_ball(ring));
        const std::optional<CyclotomicMatrix> element =
            r.best ? std::optional<CyclotomicMatrix>(r.best->element) : std::nullopt;
        CHECK(best_cost(r.best) == optional_of(want["best_cost"]));
        const json source =
            r.best ? json(r.summary.source == Source::scan ? "scan" : "split") : json(nullptr);
        CHECK(source == want["source"]);
        CHECK(r.summary.scan_cost == optional_of(want["scan_cost"]));
        CHECK(r.summary.scan_certified == want["certified"]);
        if (!want["best_cost"].is_null()) check_same_circuit(run, want, element);
    }
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("combined sqrtT t=1 q=3 throughput") { replay("sqrtT", 1, 3, "always", 64); }
    TEST_CASE("combined T t=1 q=1 throughput") { replay("T", 1, 1, "always", 64); }
    TEST_CASE("combined sqrtT t=1 q=3 throughput split default") {
        replay("sqrtT", 1, 3, "default", 64);
    }
    TEST_CASE("combined T t=1 q=1 throughput split default") { replay("T", 1, 1, "default", 64); }
}

TEST_CASE("QuickSynth keeps the cheaper of the two searches") {
    for (const GateSet& gateset : {GateSet::sqrt_t(), GateSet::clifford_t()}) {
        INFO(gateset.name());
        const bool sqrt_t = gateset.is_clifford_sqrt_t();
        const StageSettings s = stage_of(gateset, sqrt_t ? Price{1, 3} : Price{1, 1});
        for (size_t i = 46; i < 49; ++i) {
            INFO("calibration target ", i);
            const Unitary& V = calibration_targets()[i];
            const SearchResult r =
                run_stage(s, 1e-2, V, recorded_prefix_ball(sqrt_t ? "sqrtT" : "T"));
            REQUIRE(r.best.has_value());
            if (r.summary.source == Source::split)
                CHECK((!r.summary.scan_cost || r.best->cost.value < *r.summary.scan_cost));
            else
                CHECK(r.best->cost.value == r.summary.scan_cost);
            const Matrix U = matrix_value(r.best->element);
            CHECK(unitarity_error(U) < 1e-9);
            CHECK(chord_diamond_distance(U, matrix_of(V)) <= 1e-2);
            if (sqrt_t)
                CHECK(Pricer::descent(1, 3).price(r.best->element).value == r.best->cost.value);
            else
                CHECK(Pricer::t_count(1).price(r.best->element).n_t == r.best->cost.value);
        }
    }
}

TEST_CASE("on Clifford+T a certified scan leaves out the split") {
    // certified by the T-count bound
    const StageSettings s = stage_of(GateSet::clifford_t(), {1, 1});
    int certified = 0;
    for (size_t i = 49; i < 53; ++i) {
        const SearchResult r =
            run_stage(s, 1e-2, calibration_targets()[i], recorded_prefix_ball("T"));
        if (!r.summary.scan_certified) continue;
        ++certified;
        CHECK_FALSE(r.summary.split_ran);
        REQUIRE(r.best.has_value());
        CHECK(r.summary.source == Source::scan);
    }
    CHECK(certified > 0);
}

TEST_CASE("without a ball the scan runs alone") {
    const SearchResult r =
        run_stage(stage_of(GateSet::sqrt_t(), {1, 3}), 1e-2, calibration_targets()[53]);
    CHECK_FALSE(r.summary.split_ran);
    REQUIRE(r.best.has_value());
    CHECK(r.summary.source == Source::scan);
    CHECK(r.best->cost.value == r.summary.scan_cost);
}

TEST_CASE("the result carries what the scan walked and whether the split ran") {
    // at fixed throughput a standalone scan walks the same scales
    for (const double eps : {1e-3, 1e-6}) {
        INFO("epsilon ", eps);
        StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
        s.scan.throughput = 7.9e6;
        for (size_t i = 0; i < 4; ++i) {
            INFO("calibration target ", i);
            const Unitary& V = calibration_targets()[i];
            const SearchResult r = run_stage(s, eps, V, recorded_prefix_ball("sqrtT"));
            const Scanned alone = scan_stage(s, eps, V);
            std::vector<int> scales;
            for (const SearchLog& e : alone.log) scales.push_back(e.scale);
            std::sort(scales.begin(), scales.end());
            scales.erase(std::unique(scales.begin(), scales.end()), scales.end());
            CHECK(r.summary.scales == scales);
            CHECK(r.summary.first_hit_scale == alone.scan.first_hit_scale);
            CHECK(r.summary.last_full_scale == alone.scan.last_full_scale);
            CHECK(r.summary.lower_bound == alone.scan.lower_bound);
            CHECK(r.summary.estimated_points == alone.scan.estimated_points);
            CHECK(r.summary.split_ran ==
                  (!alone.scan.certified && (!alone.scan.best || eps < s.split_below)));
        }
    }
}

TEST_CASE("prefix sets given after the scan split as those given at the start") {
    // the Clifford+T comparison's order: the scan, then the ball only for a split
    const auto ball = recorded_prefix_ball("sqrtT");
    int split_after = 0;
    StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
    s.split_below = std::numeric_limits<double>::infinity();
    for (size_t i = 57; i < 60; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        const SearchResult at_start = run_stage(s, 1e-3, V, ball);
        Search later(stage_search(s, 1e-3, nullptr), V);
        scan(later);
        if (split_wanted(later)) {
            later.set_prefix_sets(stage_prefix_sets(s, 1e-3, *ball));
            split(later);
            ++split_after;
        }
        const SearchResult r = later.result();
        CHECK(best_cost(r.best) == best_cost(at_start.best));
        CHECK(r.summary.source == at_start.summary.source);
        CHECK(r.summary.split_ran == at_start.summary.split_ran);
        REQUIRE(r.log.size() == at_start.log.size());
        for (size_t w = 0; w < r.log.size(); ++w) {
            CHECK(r.log[w].scale == at_start.log[w].scale);
            CHECK(r.log[w].prefix_scale == at_start.log[w].prefix_scale);
            CHECK(r.log[w].points == at_start.log[w].points);
            CHECK(r.log[w].best_cost == at_start.log[w].best_cost);
        }
    }
    CHECK(split_after > 0);
}

TEST_CASE("the scale bound follows the price") {
    // scale 10: the least t n_T + q n_Q with 2 n_T + 3 n_Q >= 33
    for (const auto& [price, bound] :
         std::vector<std::pair<Price, double>>{{{2, 3}, 33}, {{1, 3}, 17}, {{1, 1}, 11}}) {
        StageSettings s = stage_of(GateSet::sqrt_t(), price);
        s.scan.rate = std::nullopt;
        CHECK(Search(stage_search(s, 1e-3, nullptr), calibration_targets()[0]).scan_bound(10) ==
              bound);
    }
}

TEST_CASE("the defaults are the values the fixtures were recorded at") {
    // former Python wrapper defaults
    const StageSettings stage;
    CHECK(stage.scan.rate == 0.3);
    CHECK(stage.scan.extra_scales == 2);
    CHECK(stage.scan.point_budget == 3e6);
    CHECK(kScaleSaving == 0.06);
    CHECK(SearchSettings{}.split.point_budget == 3e7);
    CHECK(stage.max_prefixes == 600);
    CHECK(stage.split_below == 1e-5);
    CHECK(Enumerator::Settings{}.transform_cache == 4096);
}

TEST_CASE("a split entry of the log counts the scan's answer") {
    // a split entry's best cost is the search's, never above the scan's
    const auto ball = recorded_prefix_ball("sqrtT");
    int checked = 0;
    StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
    s.split_below = std::numeric_limits<double>::infinity();
    for (size_t i = 54; i < 57; ++i) {
        INFO("calibration target ", i);
        const SearchResult r = run_stage(s, 1e-3, calibration_targets()[i], ball);
        for (const SearchLog& e : r.log)
            if (e.prefix_scale && r.summary.scan_cost) {
                REQUIRE(e.best_cost.has_value());
                CHECK(*e.best_cost <= *r.summary.scan_cost);
                ++checked;
            }
        REQUIRE_FALSE(r.log.empty());
        CHECK(r.log.back().best_cost == best_cost(r.best));
    }
    CHECK(checked > 0);
}

TEST_CASE("the log records every walk of the scan") {
    const Unitary& V = calibration_targets()[79];
    for (const GateSet& g : {GateSet::sqrt_t(), GateSet::clifford_t()}) {
        INFO(g.name());
        const Price price = g.is_clifford_sqrt_t() ? Price{1, 3} : Price{1, 1};
        std::vector<Enumerator::Result> walks;
        const Scanned r =
            scan_stage(stage_of(g, price), 1e-3, V,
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

}  // namespace quicksynth::test
