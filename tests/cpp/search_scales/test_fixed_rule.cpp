// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The fixed stopping rule: the scan against golden_scan.json, its rate rule, incumbent and
// power price; the split against golden_split.json and a complete scan, its budget, rate
// rule and start on finer levels.

#include "fixtures.hpp"
#include "oracles.hpp"
#include "search_scales/replay.hpp"

#include "quicksynth/search_scales/fixed_rule.hpp"
#include "quicksynth/search_scales/search.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace quicksynth::test {

namespace {

// --- the scan

// The stage of a recorded variant; rate rule at the recorded throughput or off.
StageSettings variant_stage(const json& run) {
    StageSettings s = stage_of(run_gateset(run), run_price(run));
    const std::string variant = run["variant"];
    if (variant == "throughput") s.scan.throughput = recorded_throughput(run["ring"]);
    // certify: no rate rule, no scale cap
    if (variant == "certify") s.scan.extra_scales = std::numeric_limits<int>::max();
    if (variant == "scales2") s.scan.extra_scales = 1;
    if (variant != "throughput") s.scan.rate = std::nullopt;
    return s;
}

// (K, determinant class, points, hit costs) per walk.
using Scale = std::tuple<int, int, int64_t, std::map<int64_t, int64_t>>;

std::vector<Scale> scales_of(const std::vector<Enumerator::Result>& walks) {
    std::vector<Scale> out;
    for (const Enumerator::Result& s : walks) {
        std::map<int64_t, int64_t> histogram;
        for (const Enumerator::Hit& h : s.hits) ++histogram[h.cost.value];
        out.emplace_back(s.level.K, s.det_class, s.points, histogram);
    }
    return out;
}

std::vector<Scale> scales_of(const json& want) {
    std::vector<Scale> out;
    for (const json& s : want["scales"]) {
        std::map<int64_t, int64_t> histogram;
        for (const auto& [cost, count] : s[3].items()) histogram[std::stoll(cost)] = count;
        out.emplace_back(s[0], s[1], s[2], histogram);
    }
    return out;
}

void check_scan(const json& run, const json& want, const ScanState& got,
                const std::vector<Enumerator::Result>& walks) {
    CHECK(scales_of(walks) == scales_of(want));
    CHECK(best_cost(got.best) == optional_of(want["best_cost"]));
    CHECK(got.first_hit_scale == optional_of(want["first_hit_scale"]));
    CHECK(got.certified == want["certified"]);
    CHECK(got.lower_bound == number(want["lower_bound"]));
    CHECK(got.last_full_scale == optional_of(want["last_full_scale"]));
    CHECK(got.estimated_points == number(want["estimated_points"]));
    if (want["best_cost"].is_null()) {
        CHECK_FALSE(got.best.has_value());
        return;
    }
    // same scales, same first cheapest hit; ties not accepted
    check_same_circuit(run, want, got.best->element);
}

// Runs of one gate set, price and variant: 12 targets 1e-2..1e-6, 4 at 1e-7.
void replay_scan(const std::string& ring, int64_t t, int64_t q, const std::string& variant) {
    const std::vector<Recorded> runs = recorded_runs("scan", ring, {t, q}, "variant", variant);
    CHECK(runs.size() == 64);
    for (const Recorded& r : runs) {
        INFO(r.run.dump());
        std::vector<Enumerator::Result> walks;
        const Scanned got =
            scan_stage(variant_stage(r.run), number(r.run["epsilon"]), r.V,
                       [&](const Enumerator::Result& w, double) { walks.push_back(w); });
        check_scan(r.run, r.want, got.scan, walks);
    }
}

// --- the split

// Leaves over all composite scales walked.
int64_t points_of(const SearchResult& r) {
    int64_t points = 0;
    for (const SearchLog& e : r.log) points += e.points;
    return points;
}

// Composite scales walked by the last prefix set tried.
std::vector<int> last_set_scales(const SearchResult& r) {
    std::vector<int> scales;
    for (auto e = r.log.rbegin(); e != r.log.rend() && e->prefix_scale == r.log.back().prefix_scale;
         ++e)
        scales.insert(scales.begin(), e->scale);
    return scales;
}

// A stage whose scan walks `scales` scales from its first hit, without the rate rule.
StageSettings fixed_scales(int scales) {
    StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
    s.scan.extra_scales = scales - 1;
    s.scan.rate = std::nullopt;
    return s;
}

// The split alone on `sets`, `levels` composite scales from its first hit.
SearchSettings split_on(double epsilon, const GateSet& gateset, const Price& price,
                        const PrefixSetList& sets, int levels) {
    SearchSettings s;
    s.epsilon = epsilon;
    s.gateset = gateset;
    s.price = price;
    s.split.sets = sets;
    s.split.levels = levels;
    return s;
}

// Split with shallower fallbacks, <= 600 prefixes each, 3 scales from the first hit.
void replay_split(const std::string& ring, int64_t t, int64_t q, int prefix_scale) {
    const std::shared_ptr<const CostBall> ball = recorded_prefix_ball(ring);
    const std::vector<Recorded> runs =
        recorded_runs("split", ring, {t, q}, "prefix_scale", prefix_scale);
    CHECK(runs.size() == 24);
    for (const Recorded& record : runs) {
        const json& run = record.run;
        const json& want = record.want;
        const Unitary& V = record.V;
        INFO(run.dump());
        const PrefixSetList& sets = ball->prefix_sets(prefix_scales(prefix_scale), 600);
        const SearchResult r = split_alone(
            split_on(number(run["epsilon"]), run_gateset(run), run_price(run), sets, 3), V);
        CHECK(best_cost(r.best) == optional_of(want["best_cost"]));
        CHECK(json(last_set_scales(r)) == want["scales"]);
        CHECK(points_of(r) == want["points"]);
        // one remainder per prefix, class and composite scale
        int64_t prefixes_tried = 0;
        for (const SearchLog& e : r.log)
            for (const auto& set : sets)
                if (set->scale == e.prefix_scale)
                    prefixes_tried +=
                        GateSet::kDeterminantClasses * static_cast<int64_t>(set->prefixes.size());
        CHECK(prefixes_tried == want["prefixes_tried"]);
        if (want["best_cost"].is_null()) {
            CHECK_FALSE(r.best.has_value());
            continue;
        }
        REQUIRE(r.best.has_value());
        check_same_circuit(run, want, r.best->element);
        // recompute the split's distance test
        CHECK(chord_distance(matrix_direction(r.best->element), su2_vector(V)) ==
              number(want["distance"]));
    }
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("scan sqrtT t=1 q=1 throughput") { replay_scan("sqrtT", 1, 1, "throughput"); }
    TEST_CASE("scan sqrtT t=1 q=1 certify") { replay_scan("sqrtT", 1, 1, "certify"); }
    TEST_CASE("scan sqrtT t=1 q=3 throughput") { replay_scan("sqrtT", 1, 3, "throughput"); }
    TEST_CASE("scan sqrtT t=1 q=3 certify") { replay_scan("sqrtT", 1, 3, "certify"); }
    TEST_CASE("scan sqrtT t=1 q=3 scales2") { replay_scan("sqrtT", 1, 3, "scales2"); }
    TEST_CASE("scan sqrtT t=1 q=3 rate_none") { replay_scan("sqrtT", 1, 3, "rate_none"); }
    TEST_CASE("scan sqrtT t=2 q=3 throughput") { replay_scan("sqrtT", 2, 3, "throughput"); }
    TEST_CASE("scan sqrtT t=2 q=3 certify") { replay_scan("sqrtT", 2, 3, "certify"); }
    TEST_CASE("scan T t=1 q=1 throughput") { replay_scan("T", 1, 1, "throughput"); }
    TEST_CASE("scan T t=1 q=1 certify") { replay_scan("T", 1, 1, "certify"); }
    TEST_CASE("scan T t=1 q=1 scales2") { replay_scan("T", 1, 1, "scales2"); }
    TEST_CASE("scan T t=1 q=1 rate_none") { replay_scan("T", 1, 1, "rate_none"); }
    TEST_CASE("split sqrtT t=1 q=3 prefix 1") { replay_split("sqrtT", 1, 3, 1); }
    TEST_CASE("split sqrtT t=1 q=3 prefix 2") { replay_split("sqrtT", 1, 3, 2); }
    TEST_CASE("split T t=1 q=1 prefix 2") { replay_split("T", 1, 1, 2); }
}

// --- the scan -------------------------------------------------------------------------

TEST_CASE("a larger rate stops sooner and never answers cheaper") {
    // rate in magic states/s; never stops before a hit
    for (size_t i = 34; i < 37; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        StageSettings patient = stage_of(GateSet::sqrt_t(), {}), hasty = patient;
        patient.scan.rate = 0.01;
        hasty.scan.rate = 1e6;
        const Scanned p = scan_stage(patient, 0.02, V);
        const Scanned h = scan_stage(hasty, 0.02, V);
        int64_t walked_p = 0, walked_h = 0;
        for (const SearchLog& e : p.log) walked_p += e.points;
        for (const SearchLog& e : h.log) walked_h += e.points;
        CHECK(walked_h <= walked_p);
        REQUIRE(h.scan.best.has_value());
        if (p.scan.best) CHECK(p.scan.best->cost.value <= h.scan.best->cost.value);
    }
}

TEST_CASE("an incumbent stops the scan where the scale bound reaches it") {
    const Unitary& V = calibration_targets()[0];
    const Price price = Price::clifford_t(1);
    const Scanned free = scan_stage(stage_of(GateSet::clifford_t(), price), 1e-3, V);
    REQUIRE(free.scan.best.has_value());
    REQUIRE(!free.log.empty());
    const int first = free.log.front().scale;
    const int64_t best = free.scan.best->cost.value;
    for (const int64_t incumbent : {int64_t{0}, int64_t{2 * first - 3}, best, best + 100}) {
        INFO("incumbent ", incumbent);
        StageSettings s = stage_of(GateSet::clifford_t(), price);
        s.scan.incumbent = incumbent;
        const Search bounds(stage_search(s, 1e-3, nullptr), V);
        const Scanned r = scan_stage(s, 1e-3, V);
        for (const SearchLog& e : r.log) CHECK(bounds.scan_bound(e.scale) < incumbent);
        if (incumbent <= bounds.scan_bound(first)) CHECK(r.log.empty());
        if (incumbent > best) CHECK(r.log.size() == free.log.size());
    }
}

TEST_CASE("the certified scan matches the certified optima at the power price" *
          doctest::test_suite("slow")) {
    // CertSynth optima at (2, 3), 1e-3
    const std::vector<int64_t> certified{28, 28, 27, 26, 27};
    StageSettings s = stage_of(GateSet::sqrt_t(), {2, 3});
    s.threads = 4;
    s.scan.extra_scales = std::numeric_limits<int>::max();
    s.scan.rate = std::nullopt;
    s.scan.point_budget = 2e8;
    for (size_t i = 0; i < certified.size(); ++i) {
        INFO("calibration target ", i);
        const Scanned r = scan_stage(s, 1e-3, calibration_targets()[i]);
        CHECK(r.scan.certified);
        REQUIRE(r.scan.best.has_value());
        CHECK(r.scan.best->cost.value == certified[i]);
    }
}

// --- the split ------------------------------------------------------------------------

TEST_CASE("the split never beats the complete scan and walks fewer points") {
    const auto ball = recorded_prefix_ball("sqrtT");
    for (size_t i = 38; i < 40; ++i) {
        INFO("calibration target ", i);
        const Unitary& V = calibration_targets()[i];
        const Scanned plain = scan_stage(fixed_scales(2), 0.02, V);
        const SearchResult r = split_alone(
            split_on(0.02, GateSet::sqrt_t(), {1, 3}, ball->prefix_sets({1}, std::nullopt), 2), V);
        if (!plain.scan.best || !r.best) continue;
        CHECK(r.best->cost.value >= plain.scan.best->cost.value);  // heuristic
        int64_t walked = 0;
        for (const SearchLog& e : plain.log) walked += e.points;
        if (walked > 5000) CHECK(points_of(r) < walked);  // small regions: no saving
        const Matrix U = matrix_value(r.best->element);
        CHECK(unitarity_error(U) < 1e-9);
        CHECK(chord_diamond_distance(U, matrix_of(V)) <= 0.02);
    }
}

TEST_CASE("prefix scale zero is the ordinary search") {
    const auto ball = recorded_prefix_ball("sqrtT");
    const Unitary& V = calibration_targets()[40];
    const SearchResult r = split_alone(
        split_on(0.05, GateSet::sqrt_t(), {1, 3}, ball->prefix_sets({0}, std::nullopt), 1), V);
    const Scanned plain = scan_stage(fixed_scales(1), 0.05, V);
    if (r.best && plain.scan.best) CHECK(r.best->cost.value <= plain.scan.best->cost.value);
}

TEST_CASE("a split budget past the leaf range is no cap") {
    const auto ball = recorded_prefix_ball("sqrtT");
    const Unitary& V = calibration_targets()[41];
    std::vector<json> results;
    for (double budget : {1e15, 1e30, std::numeric_limits<double>::infinity()}) {
        SearchSettings s =
            split_on(3e-2, GateSet::sqrt_t(), {1, 3}, ball->prefix_sets({2}, std::nullopt), 3);
        s.split.point_budget = budget;
        const SearchResult r = split_alone(s, V);
        REQUIRE(r.best.has_value());
        std::vector<int> scales;
        for (const SearchLog& e : r.log) scales.push_back(e.scale);
        results.push_back({r.best->cost.value, scales, points_of(r)});
    }
    CHECK(results[0] == results[1]);
    CHECK(results[1] == results[2]);
}

TEST_CASE("the split's rate rule at 0 walks the fixed scales and at 1e12 keeps the scan's answer") {
    const Unitary& V = calibration_targets()[46];
    const auto run = [&](std::optional<double> rate) {
        StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
        s.split_below = std::numeric_limits<double>::infinity();
        s.split_rate = rate;
        return run_stage(s, 1e-3, V, recorded_prefix_ball("sqrtT"));
    };
    const SearchResult none = run(std::nullopt);
    const SearchResult zero = run(0.0);
    const SearchResult huge = run(1e12);
    REQUIRE(none.best.has_value());
    CHECK(best_cost(zero.best) == best_cost(none.best));
    CHECK(zero.log.size() == none.log.size());
    // the scan answered, so no composite scale is worth its time
    REQUIRE(none.summary.scan_cost.has_value());
    const auto split_walks = [](const SearchResult& r) {
        return std::count_if(r.log.begin(), r.log.end(),
                             [](const SearchLog& e) { return e.prefix_scale.has_value(); });
    };
    CHECK(split_walks(none) > 0);
    CHECK(split_walks(huge) == 0);
    CHECK(best_cost(huge.best) == none.summary.scan_cost);
}

TEST_CASE("with finer levels on Clifford+sqrt(T) the split starts past the scan's last level") {
    StageSettings s = stage_of(GateSet::sqrt_t(), {1, 3});
    s.split_below = std::numeric_limits<double>::infinity();
    s.scan.fine_levels = true;
    s.split_levels = 2;
    s.level_search = false;
    const int L = levels_per_scale(GateSet::sqrt_t());
    int checked = 0;
    for (size_t i = 0; i < 4; ++i) {
        INFO("calibration target ", i);
        const SearchResult r =
            run_stage(s, 1e-3, calibration_targets()[i], recorded_prefix_ball("sqrtT"));
        REQUIRE(r.summary.scan_cost.has_value());
        int scan_last = 0;
        for (const SearchLog& e : r.log) {
            const int level = L * e.scale - e.sub;
            if (!e.prefix_scale) {
                scan_last = std::max(scan_last, level);
                continue;
            }
            CHECK(level > scan_last);
            ++checked;
        }
    }
    CHECK(checked > 0);
}

}  // namespace quicksynth::test
