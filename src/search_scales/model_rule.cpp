// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/model_rule.hpp"

#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/time_model.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <vector>

namespace quicksynth {

namespace {

// Whether the model walks scale K from state (K - 1, best). A scale's time is
// o + det_classes est / theta, infinite over the point budget.
bool model_worth_it(const Search& search, int K) {
    const SearchSettings& s = search.settings();
    const TimeModel& time = time_model(s.gateset);
    const double theta = time.scan_throughput;
    const double det_classes = GateSet::kDeterminantClasses;
    const auto seconds = [&](int g) {
        const double est = search.lattice().estimate_points(g);
        if (est > s.scan.point_budget) return std::numeric_limits<double>::infinity();
        return time.scan_overhead + det_classes * est / theta;
    };
    // std::cref avoids a std::function allocation
    return search.model()->walk(K - 1, search.scan().best->cost.value, *s.scan.rate,
                                std::cref(seconds));
}

// A prefix set the split may walk: its index and scale, its walks over every prefix and its
// coverage phi (split_coverage).
struct Candidate {
    size_t set;
    int scale;
    double walks;
    std::array<double, 3> phi;
};

// The first set of each prefix scale k >= 2 that holds prefixes, by increasing k.
std::vector<Candidate> candidates(const Search& search) {
    std::vector<Candidate> out;
    std::set<int> scales_seen;
    for (size_t set = 0; set < search.prefix_sets(); ++set) {
        const PrefixSet& p = search.prefix_set(set);
        if (p.scale < 2 || p.prefixes.empty() || !scales_seen.insert(p.scale).second) continue;
        const double walks = static_cast<double>(p.prefixes.size() * GateSet::kDeterminantClasses);
        out.push_back({set, p.scale, walks,
                       split_coverage(search.settings().gateset, search.settings().price, p.scale,
                                      static_cast<int64_t>(p.prefixes.size()))});
    }
    std::sort(out.begin(), out.end(),
              [](const Candidate& a, const Candidate& b) { return a.scale < b.scale; });
    return out;
}

// The scan's last full scale, from which the model prices the split.
int last_full_scale(const Search& search) {
    const std::optional<int>& last = search.scan().last_full_scale;
    return last ? *last : search.model()->start() - 1;
}

// Predicted seconds of composite scale Kc on every prefix of `c`: per walk the time model's
// overhead plus est(Kc - k) points at its throughput.
double seconds(const Search& search, int Kc, const Candidate& c) {
    const TimeModel& time = time_model(search.settings().gateset);
    return c.walks * (time.split_overhead +
                      search.lattice().estimate_points(Kc - c.scale) / time.split_throughput);
}

// The value of composite scale Kc on `c`: with an answer of cost `best` in hand its expected
// saving less the rate times its seconds; without one its chance of a hit per second.
double value(const Search& search, int Kc, const Candidate& c, std::optional<int64_t> best) {
    const StoppingModel& model = *search.model();
    const int L = last_full_scale(search);
    if (best) {
        const double rate = search.settings().scan.rate.value_or(0.0);
        return model.split_saving(Kc, c.phi, *best, L) - rate * seconds(search, Kc, c);
    }
    return model.split_p_cheaper(Kc, c.phi, model.cost_cap() + 1, L) / seconds(search, Kc, c);
}

struct Pick {
    const Candidate* candidate;
    double value;
};

// The candidate of largest value at Kc, the first on a tie, among those with a remainder
// (scale <= Kc) within the point budget; none without one. `best`: the cost to beat.
std::optional<Pick> most_valuable(const Search& search, int Kc,
                                  const std::vector<Candidate>& candidates,
                                  std::optional<int64_t> best) {
    std::optional<Pick> pick;
    for (const Candidate& c : candidates) {
        const int remainder = Kc - c.scale;
        if (remainder < 0) continue;
        const double work = c.walks * search.lattice().estimate_points(remainder);
        if (work > search.settings().split.point_budget) continue;
        const double v = value(search, Kc, c, best);
        if (!pick || v > pick->value) pick = Pick{&c, v};
    }
    return pick;
}

}  // namespace

void scan_model(Search& search) {
    const SearchSettings& s = search.settings();
    for (int l = search.first_level();; ++l) {
        const LatticeLevel level = level_at(l, s.levels);
        const int K = level.K;  // the scale of every element not yet walked
        const std::optional<Enumerator::Hit>& best = search.scan().best;
        if (best && search.scan_bound(K) >= static_cast<double>(best->cost.value)) {
            search.certify_scan();
            break;
        }
        if (s.incumbent && search.scan_bound(K) >= static_cast<double>(*s.incumbent)) {
            search.reach_incumbent();
            break;
        }
        const double est = search.lattice().estimate_points(level);
        if (s.scan.rate && best && !model_worth_it(search, K)) break;
        if (est > s.scan.point_budget) break;
        search.walk_scan(l);
    }
    search.conclude_scan();
}

void split_model(Search& search, bool walk_first) {
    const std::vector<Candidate> sets = candidates(search);
    if (sets.empty()) return;
    const SearchSettings& s = search.settings();
    const int L = last_full_scale(search);
    // proved: nothing past the scan's scales is cheaper than c_int
    const int64_t c_int = integer_scale_bound(s.gateset, s.price, L + 1);
    // the first composite scale past the scan's with a remainder, that of the shallowest set
    const int from = std::max(L + 1, sets.front().scale);
    for (int Kc = from; Kc <= L + 1 + kSplitScaleGuard; ++Kc) {
        const std::optional<int64_t> best = search.best_cost();
        if (best && c_int >= *best) break;
        const std::optional<Pick> pick = most_valuable(search, Kc, sets, best);
        if (!pick) break;  // every set over the point budget
        // with an answer in hand, only a scale worth its time, or the first under walk_first
        const bool forced = walk_first && Kc == from;
        if (best && !forced && !(pick->value > 0.0)) break;
        const Candidate& c = *pick->candidate;
        search.walk_split(c.set, Kc, first_prefixes(search.prefix_set(c.set).prefixes.size()));
    }
}

}  // namespace quicksynth
