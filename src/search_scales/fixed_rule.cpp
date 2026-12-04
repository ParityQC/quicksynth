// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/fixed_rule.hpp"

#include "quicksynth/search_scales/scale_bound.hpp"

#include <algorithm>
#include <optional>
#include <vector>

namespace quicksynth {

namespace {

// The split's rate rule prices a prefix's walk of `est` estimated points at
// overhead + est / throughput per determinant class: a least-squares fit to one-thread
// timings of the calibration targets.
struct SplitWalkPrice {
    double overhead, throughput;  // s per walk, estimated points/s
};
constexpr SplitWalkPrice kSplitWalkPriceSqrtT{1.85e-4, 2.71e6};
constexpr SplitWalkPrice kSplitWalkPriceCliffordT{5.28e-5, 1.94e7};

// The split's first composite level, none for the first that can hold an element: past the
// scan's last level, or its first hit level where levels are scales or the gate set is
// Clifford+T. A walked level without a hit holds no element within epsilon, and one with a
// hit every element the split would find there.
std::optional<int> split_start(const Search& search) {
    const ScanState& scan = search.scan();
    if (!scan.last_level) return std::nullopt;
    const SearchSettings& s = search.settings();
    const bool from_hit = s.levels == 1 || s.gateset.is_clifford_t();
    if (from_hit && scan.first_hit_level) return scan.first_hit_level;
    return *scan.last_level + 1;
}

// Whether the split stops before composite level l, whose walks enclose `points` estimated
// points in all: they exceed the point budget, or the scale bound at l's scale reaches the
// split's answer or the incumbent. Levels ascend, so no later level is walked either.
bool stops_before(const Search& search, int l, double points) {
    const SearchSettings& s = search.settings();
    if (points > s.split.point_budget) return true;
    const int K = level_at(l, s.levels).K;
    const std::optional<double> bound = split_scale_bound(s.gateset, s.price, K);
    if (!bound) return false;
    const std::optional<Enumerator::Hit>& best = search.split_best();
    if (best && *bound >= static_cast<double>(best->cost.value)) return true;
    return s.incumbent && *bound >= static_cast<double>(*s.incumbent);
}

// Prefixes of `prefixes` the rate rule affords per walk of `est` points with `best_cost` to
// beat: all, a part (split.partial), or none. All without the rate rule or a cost to beat.
size_t affordable_prefixes(const Search& search, double est, size_t prefixes,
                           std::optional<int64_t> best_cost) {
    const SearchSettings& s = search.settings();
    if (!s.split.rate || !best_cost) return prefixes;
    const SplitWalkPrice& price =
        s.gateset.is_clifford_sqrt_t() ? kSplitWalkPriceSqrtT : kSplitWalkPriceCliffordT;
    // time allowance kScaleSaving x best / rate over the per-prefix time
    const double per_prefix =
        GateSet::kDeterminantClasses * (price.overhead + est / price.throughput);
    const double allowance = kScaleSaving * static_cast<double>(*best_cost) / *s.split.rate;
    if (allowance > static_cast<double>(prefixes) * per_prefix) return prefixes;
    if (!s.split.partial) return 0;
    return std::min(prefixes, static_cast<size_t>(allowance / per_prefix));
}

// One prefix set's levels from `first` (none: the first that can hold an element).
void split_set(Search& search, size_t set, std::optional<int> first) {
    const SearchSettings& s = search.settings();
    const size_t prefixes = search.prefix_set(set).prefixes.size();
    // with no prefixes the budget test below never stops the loop
    if (prefixes == 0) return;
    const int k = search.prefix_set(set).scale;
    const int L = s.levels;
    const double walks = static_cast<double>(prefixes * GateSet::kDeterminantClasses);
    // composite level l = L K' - sub' of scale K'; its remainder is level l - L k
    const int start = first ? *first : search.first_level();
    const int l_max = start + L * kSplitScaleGuard;
    std::optional<int> first_hit;  // the first level that found an element within epsilon
    // levels below L k have no remainder
    for (int l = std::max(start, L * k); l <= l_max; ++l) {
        const SplitLevel at = search.split_level(set, l).value();
        if (stops_before(search, l, walks * at.est)) break;
        const size_t walked = affordable_prefixes(search, at.est, prefixes, search.best_cost());
        if (walked == 0) break;
        const bool found = search.walk_split(set, l, first_prefixes(walked));
        // a level the rate rule walks in part is the last
        if (walked < prefixes) break;
        if (found && !first_hit) first_hit = l;
        // split.levels levels walked from the first hit
        if (first_hit && l - *first_hit + 1 >= s.split.levels) break;
    }
}

}  // namespace

bool fixed_worth_it(double est, int64_t best_cost, double rate, double throughput) {
    const double det_classes = GateSet::kDeterminantClasses;
    const double best = static_cast<double>(best_cost);
    const double seconds = det_classes * est / throughput;
    return kScaleSaving * best > rate * seconds;
}

void scan_fixed(Search& search) {
    const SearchSettings& s = search.settings();
    int levels_after_hit = 0;
    for (int l = search.first_level();; ++l) {
        const LatticeLevel level = level_at(l, s.levels);
        const int K = level.K;  // the scale of every element not yet walked
        if (search.stop_scan_at(K)) break;
        const std::optional<Enumerator::Hit>& best = search.scan().best;
        const double est = search.lattice().estimate_points(level);
        if (s.scan.rate && best &&
            !fixed_worth_it(est, best->cost.value, *s.scan.rate, s.scan.throughput))
            break;
        if (est > s.scan.point_budget) break;
        search.walk_scan(l);
        if (search.scan().first_hit_scale && ++levels_after_hit > s.scan.extra_levels) break;
    }
    search.conclude_scan();
}

void split_fixed(Search& search) {
    const std::optional<int> first = split_start(search);
    for (size_t set = 0; set < search.prefix_sets(); ++set) {
        if (set > 0 && search.split_best()) break;
        split_set(search, set, first);
    }
}

}  // namespace quicksynth
