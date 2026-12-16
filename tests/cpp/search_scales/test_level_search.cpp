// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The level search through run_search: answers, the scan's whole scales of Clifford+T
// before its first answer, stopping, the split without a scan answer, and the certificate of
// its model rule on Clifford+T.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/policy.hpp"
#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/search_scales/level_gain.hpp"
#include "quicksynth/search_scales/level_search.hpp"
#include "quicksynth/search_scales/search.hpp"
#include "quicksynth/search_scales/time_model.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace quicksynth::test {

namespace {

StageSettings level_settings(double rate) {
    StageSettings s;
    s.scan.fine_levels = true;
    s.scan.rate = rate;
    s.split_below = std::numeric_limits<double>::infinity();
    return s;
}

SearchResult search_at(double eps, StageSettings s, const Unitary& V,
                       const GateSet& gateset = GateSet::sqrt_t()) {
    const bool sqrt_t = gateset.is_clifford_sqrt_t();
    s.gateset = gateset;
    s.price = sqrt_t ? Price{1, 3} : Price{1, 1};
    return run_stage(s, eps, V, recorded_prefix_ball(sqrt_t ? "sqrtT" : "T"));
}

// Best cost after the walk that first found an element.
std::optional<int64_t> first_answer(const SearchResult& r) {
    for (const SearchLog& e : r.log)
        if (e.best_cost) return e.best_cost;
    return std::nullopt;
}

int level_of(const SearchLog& e) { return levels_per_scale(GateSet::sqrt_t()) * e.scale - e.sub; }

}  // namespace

TEST_CASE("the level search answers within epsilon and never above its first answer") {
    int split_walks = 0;
    for (const double eps : {1e-3, 1e-6}) {
        for (size_t i = 0; i < 4; ++i) {
            INFO("epsilon ", eps, " calibration target ", i);
            const Unitary& V = calibration_targets()[i];
            const SearchResult r = search_at(eps, level_settings(6.0), V);
            REQUIRE(r.best.has_value());
            const Matrix U = matrix_value(r.best->element);
            CHECK(chord_diamond_distance(U, matrix_of(V)) <= eps);
            CHECK(Pricer::descent(1, 3).price(r.best->element).value == r.best->cost.value);
            REQUIRE(first_answer(r).has_value());
            CHECK(r.best->cost.value <= *first_answer(r));
            // best costs only fall, and the last is the answer
            std::optional<int64_t> before;
            for (const SearchLog& e : r.log) {
                if (before) CHECK((e.best_cost && *e.best_cost <= *before));
                before = e.best_cost;
            }
            CHECK(r.log.back().best_cost == best_cost(r.best));
            if (r.summary.source == Source::split)
                CHECK((!r.summary.scan_cost || r.best->cost.value < *r.summary.scan_cost));
            else
                CHECK(r.best->cost.value == r.summary.scan_cost);
            // the scan walks its levels in increasing order; past the first answer each
            // split walk takes at most a batch of prefixes beyond that answer's level
            const SearchRegion region(eps, GateSet::sqrt_t());
            int scan_last = -1;
            std::optional<int> answered;
            for (const SearchLog& e : r.log) {
                if (!e.prefix_scale) {
                    if (level_of(e) != scan_last) CHECK(level_of(e) > scan_last);  // two classes
                    scan_last = level_of(e);
                } else {
                    ++split_walks;
                    if (answered) {
                        CHECK(level_of(e) > *answered);
                        const double est =
                            region.estimate_points({e.scale - *e.prefix_scale, e.sub});
                        CHECK(e.estimated <= 2.0 * kPrefixBatch * est * (1 + 1e-12));
                    }
                }
                if (!answered && e.best_cost) answered = level_of(e);
            }
        }
    }
    CHECK(split_walks > 0);
}

TEST_CASE(
    "before the first answer the scan walks whole scales of Clifford+T, the first holding "
    "a near-exact target's word") {
    const GateSet g = GateSet::clifford_t();
    for (size_t i = 0; i < 4; ++i) {
        INFO("calibration target ", i);
        const SearchResult r =
            search_at(1e-6, level_settings(kFineDefaultRate), calibration_targets()[i], g);
        for (const SearchLog& e : r.log) {
            if (e.prefix_scale) continue;
            CHECK(e.sub == 0);
            if (e.best_cost) break;
        }
    }
    // a 7-T word moved by eps / 3
    const double eps = 1e-10;
    const Unitary V =
        unitary_of(mul(letters_multiplied("SHTHTHTSHTHTHTSHT"), rotation(eps / 3, 'z')));
    const SearchResult r = search_at(eps, level_settings(kFineDefaultRate), V, g);
    const int L = levels_per_scale(g);
    const int first_scale = level_at(SearchRegion(eps, g).first_level(L), L).K;
    const auto hit = std::find_if(r.log.begin(), r.log.end(),
                                  [](const SearchLog& e) { return e.best_cost.has_value(); });
    REQUIRE(hit != r.log.end());
    CHECK(hit->scale == first_scale);
    CHECK(hit->sub == 0);
    CHECK(*hit->best_cost <= 7);
}

TEST_CASE(
    "the level search stops sooner at a higher rate and at its first answer at an "
    "unbounded one") {
    const Unitary& V = calibration_targets()[5];
    const SearchResult slow = search_at(1e-4, level_settings(0.6), V);
    const SearchResult fast = search_at(1e-4, level_settings(6.0), V);
    const SearchResult none = search_at(1e-4, level_settings(1e12), V);
    REQUIRE(none.best.has_value());
    CHECK(none.log.size() <= fast.log.size());
    CHECK(fast.log.size() <= slow.log.size());
    CHECK(best_cost(slow.best) <= best_cost(fast.best));
    CHECK(best_cost(fast.best) <= best_cost(none.best));
    // no walk past the level of the first answer
    CHECK(none.summary.source == Source::scan);
    const auto hit = std::find_if(none.log.begin(), none.log.end(),
                                  [](const SearchLog& e) { return e.best_cost.has_value(); });
    REQUIRE(hit != none.log.end());
    CHECK(level_of(none.log.back()) == level_of(*hit));
    CHECK(none.log.back().best_cost == first_answer(none));
}

TEST_CASE("without a scan answer the level search's split answers past the scan's levels") {
    StageSettings s = level_settings(6.0);
    // the scan stops short of any element
    s.scan.point_budget = 2.0;
    int answered = 0;
    for (size_t i = 0; i < 3; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        const SearchResult r = search_at(1e-6, s, V);
        CHECK_FALSE(r.summary.scan_cost.has_value());
        if (!r.best) continue;
        ++answered;
        CHECK(r.summary.source == Source::split);
        CHECK(chord_diamond_distance(matrix_value(r.best->element), matrix_of(V)) <= 1e-6);
        int scan_last = -1;
        for (const SearchLog& e : r.log)
            if (!e.prefix_scale) scan_last = std::max(scan_last, level_of(e));
        for (const SearchLog& e : r.log)
            if (e.prefix_scale) CHECK(level_of(e) > scan_last);
    }
    CHECK(answered > 0);
}

TEST_CASE("before the first answer the split leaves out levels its set-ups would dominate") {
    StageSettings walk_all = level_settings(6.0);
    walk_all.scan.point_budget = 2.0;
    walk_all.skip_setup_levels = false;
    StageSettings skip = walk_all;
    skip.skip_setup_levels = true;
    const GateSet g = GateSet::sqrt_t();
    const SearchRegion region(1e-6, g);
    const auto split_log = [](const SearchResult& r) {
        std::vector<SearchLog> out;
        for (const SearchLog& e : r.log)
            if (e.prefix_scale) out.push_back(e);
        return out;
    };
    for (size_t i = 0; i < 3; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        const std::vector<SearchLog> all = split_log(search_at(1e-6, walk_all, V));
        const std::vector<SearchLog> some = split_log(search_at(1e-6, skip, V));
        REQUIRE_FALSE(all.empty());
        REQUIRE_FALSE(some.empty());
        CHECK(level_of(some.front()) > level_of(all.front()));
        // the first walk builds every set-up afresh, so its walks take longer
        const SearchLog& first = some.front();
        CHECK(walk_seconds(g, region.estimate_points({first.scale - *first.prefix_scale,
                                                      first.sub})) >= setup_seconds(g).fresh);
        // with the next level over budget, the last one within it is walked
        StageSettings tight = skip;
        tight.split_budget = 2 * all.front().estimated;
        const SearchResult last = search_at(1e-6, tight, V);
        const std::vector<SearchLog> one = split_log(last);
        REQUIRE(one.size() == 1);
        CHECK(level_of(one.front()) == level_of(all.front()));
    }
}

TEST_CASE("on Clifford+T the model rule's level search certifies optimal answers") {
    // a certified answer is optimal, so it agrees with a certified answer of the fixed rule
    int certified = 0;
    for (size_t i = 0; i < 6; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        StageSettings model = level_settings(kDefaultRate);
        model.scan.stopping_rule = StoppingRule::model;
        StageSettings fixed;
        fixed.split_below = model.split_below;
        const SearchResult a = search_at(1e-3, model, V, GateSet::clifford_t());
        const SearchResult b = search_at(1e-3, fixed, V, GateSet::clifford_t());
        REQUIRE(a.best.has_value());
        REQUIRE(b.best.has_value());
        if (!a.summary.scan_certified) continue;
        ++certified;
        CHECK(a.best->cost.value <= b.best->cost.value);
        if (b.summary.scan_certified) CHECK(a.best->cost.value == b.best->cost.value);
    }
    CHECK(certified > 0);
}

}  // namespace quicksynth::test
