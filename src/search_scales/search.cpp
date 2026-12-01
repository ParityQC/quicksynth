// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/search.hpp"

#include "quicksynth/search_scales/fixed_rule.hpp"
#include "quicksynth/search_scales/level_search.hpp"
#include "quicksynth/search_scales/model_rule.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/support/clock.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <numeric>
#include <utility>

namespace quicksynth {

namespace {

// Each walk's share of `points` leaves, at least 1; 0 (no cap) for an infinite budget or a
// share >= 1e17 (the node cap is 64 leaf caps, int64).
int64_t leaf_cap(double points, double walks) {
    const double share = points / walks;
    if (!(share < 1e17)) return 0;
    return std::max<int64_t>(1, static_cast<int64_t>(share));
}

// Transform-cache size of the split: 4 set-ups per prefix of each distinct scale.
int64_t transform_cache_for(const PrefixSets& sets) {
    std::map<int, int64_t> sizes;  // per distinct scale
    for (const auto& s : sets) sizes[s->scale] = static_cast<int64_t>(s->prefixes.size());
    int64_t total = 0;
    for (const auto& [scale, n] : sizes) total += n;
    return std::max<int64_t>(kSplitTransformCache, 4 * total + 1024);
}

// The cheaper of two answers' costs; none without either.
std::optional<int64_t> cheaper_cost(const std::optional<Enumerator::Hit>& a,
                                    const std::optional<Enumerator::Hit>& b) {
    if (!a) return b ? std::optional<int64_t>(b->cost.value) : std::nullopt;
    if (!b) return a->cost.value;
    return std::min(a->cost.value, b->cost.value);
}

// The problems of `prefixes`, in the layout of Search::remainders: kDeterminantClasses per
// prefix.
std::vector<Enumerator::Problem> problems_of(const std::vector<Enumerator::Problem>& problems,
                                             const std::vector<size_t>& prefixes) {
    const size_t det_classes = GateSet::kDeterminantClasses;
    std::vector<Enumerator::Problem> chosen;
    chosen.reserve(prefixes.size() * det_classes);
    for (const size_t p : prefixes)
        chosen.insert(chosen.end(), problems.begin() + static_cast<std::ptrdiff_t>(p * det_classes),
                      problems.begin() + static_cast<std::ptrdiff_t>((p + 1) * det_classes));
    return chosen;
}

}  // namespace

Search::Search(SearchSettings settings, const Unitary& V, ScanProgress progress)
    : settings_(std::move(settings)),
      V_(V),
      direction_(su2_vector(V)),
      progress_(std::move(progress)),
      scan_lattice_(settings_.epsilon, settings_.gateset, settings_.price, settings_.threads,
                    Enumerator::Settings{}),
      pricer_(Pricer::for_gateset(settings_.gateset, settings_.price)) {
    if (settings_.rule == SearchRule::model)
        model_ = stopping_model(settings_.gateset, settings_.price, settings_.epsilon,
                                scan_lattice_.first_scale());
    if (settings_.rule == SearchRule::model && !model_) settings_.rule = SearchRule::fixed;
    prepare_split();
}

void Search::set_prefix_sets(PrefixSets sets) {
    settings_.split.sets = std::move(sets);
    prepare_split();
}

void Search::prepare_split() {
    remainders_.assign(settings_.split.sets.size(), std::nullopt);
    split_lattice_.reset();
    if (!settings_.split.sets.empty())
        split_lattice_.emplace(settings_.epsilon, settings_.gateset, settings_.price,
                               settings_.threads,
                               Enumerator::Settings{transform_cache_for(settings_.split.sets)});
}

int Search::first_level() const {
    const int L = settings_.levels;
    return L == 1 ? scan_lattice_.first_scale() : scan_lattice_.region().first_level(L);
}

void Search::walk_scan(int l) {
    const int det_classes = GateSet::kDeterminantClasses;
    const auto [K, sub] = level_at(l, settings_.levels);
    const double est = scan_lattice_.estimate_points(K, sub);
    bool hit_here = false;
    for (int det_class = 0; det_class < det_classes; ++det_class) {
        const Enumerator::Result result = scan_lattice_.enumerate(V_, K, det_class, sub);
        hit_here = hit_here || !result.hits.empty();
        for (const Enumerator::Hit& h : result.hits)
            if (!scan_.best || h.cost.value < scan_.best->cost.value) scan_.best = h;
        SearchLog entry;
        entry.scale = K;
        entry.sub = sub;
        entry.det_class = det_class;
        entry.seconds = result.seconds;
        entry.estimated = est;
        entry.points = result.points;
        entry.best_cost = best_cost();
        log_.push_back(entry);
        scan_.scales.push_back(K);
        if (progress_) progress_(result, est);
    }
    scan_.estimated_points += det_classes * est;
    // a level contains every element of the scales below K
    scan_.last_full_scale = sub == 0 ? K : K - 1;
    scan_.last_level = l;
    if (hit_here && !scan_.first_hit_scale) {
        scan_.first_hit_scale = K;
        scan_.first_hit_level = l;
    }
}

double Search::scan_bound(int K) const {
    if (model_)
        return static_cast<double>(integer_scale_bound(settings_.gateset, settings_.price, K));
    return scan_scale_bound(settings_.gateset, settings_.price, K);
}

void Search::conclude_scan() {
    if (!scan_.last_full_scale) return;
    const double bound_next = scan_bound(*scan_.last_full_scale + 1);
    if (!scan_.best) {
        scan_.lower_bound = bound_next;
        return;
    }
    const double best = static_cast<double>(scan_.best->cost.value);
    scan_.lower_bound = std::min(best, bound_next);
    scan_.certified = scan_.certified || bound_next >= best;
}

std::optional<SplitLevel> Search::split_level(size_t set, int l) const {
    const int L = settings_.levels;
    const PrefixSet& prefixes = prefix_set(set);
    const int r = l - L * prefixes.scale;
    if (r < 0) return std::nullopt;
    const LatticeLevel remainder = level_at(r, L);
    const double walks =
        static_cast<double>(prefixes.prefixes.size() * GateSet::kDeterminantClasses);
    return SplitLevel{remainder, walks, scan_lattice_.estimate_points(remainder.K, remainder.sub)};
}

const Search::Remainders& Search::remainders(size_t set) {
    std::optional<Remainders>& slot = remainders_[set];
    if (slot) return *slot;
    // a copy in memory allocated with the search, for locality
    auto copy = std::make_shared<const PrefixSet>(prefix_set(set));
    std::vector<Enumerator::Problem> problems;
    const size_t det_classes = GateSet::kDeterminantClasses;
    problems.reserve(copy->prefixes.size() * det_classes);
    // one problem per prefix and determinant class, targeting P^-1 V
    for (size_t p = 0; p < copy->prefixes.size(); ++p) {
        const Unitary rotated = matmul(copy->inverses[p], V_);
        for (size_t det_class = 0; det_class < det_classes; ++det_class)
            problems.push_back({rotated, static_cast<int>(det_class)});
    }
    // move into the slot to avoid copies
    slot = Remainders{std::move(copy), std::move(problems)};
    return *slot;
}

bool Search::walk_split(size_t set, int l, const std::vector<size_t>& prefixes) {
    split_ran_ = true;
    const Remainders& walked_set = remainders(set);
    const PrefixSet& prefix_set = *walked_set.set;
    const std::vector<Enumerator::Problem>& problems = walked_set.problems;
    const SplitLevel at = split_level(set, l).value();
    const int r = at.remainder.K;
    const size_t det_classes = GateSet::kDeterminantClasses;
    // every prefix: the problems as they are; else a copy of those of `prefixes`
    const bool every = prefixes.size() * det_classes == problems.size();
    const std::vector<Enumerator::Problem> chosen =
        every ? std::vector<Enumerator::Problem>{} : problems_of(problems, prefixes);
    const std::vector<Enumerator::Problem>& to_walk = every ? problems : chosen;
    const double start = steady_seconds();
    const std::vector<WalkResult> walks = split_lattice_->survivors_batch(
        to_walk, r, leaf_cap(settings_.split.point_budget, std::max(at.walks, 1.0)),
        at.remainder.sub);
    bool found = false;
    for (size_t w = 0; w < walks.size(); ++w) {
        const CyclotomicMatrix& prefix = prefix_set.prefixes[prefixes[w / det_classes]];
        if (keep_split_hits(prefix, walks[w], r, to_walk[w].det_class)) found = true;
    }
    log_split_walk(prefix_set.scale, at, walks, steady_seconds() - start);
    return found;
}

bool Search::keep_split_hits(const CyclotomicMatrix& prefix, const WalkResult& walk, int r,
                             int det_class) {
    const size_t n = static_cast<size_t>(settings_.gateset.dim());
    const std::vector<int64_t>& rows = walk.coefficients;
    bool found = false;
    for (const CyclotomicMatrix& e :
         split_lattice_->matrices(rows.data(), rows.size() / n, r, det_class)) {
        const CyclotomicMatrix composite = compose(prefix, e);
        if (chord_distance(matrix_direction(composite), direction_) > settings_.epsilon) continue;
        found = true;
        const Cost cost = pricer_.price(composite);
        if (!split_best_ || cost.value < split_best_->cost.value)
            split_best_ = Enumerator::Hit{cost, composite};
    }
    return found;
}

void Search::log_split_walk(int prefix_scale, const SplitLevel& at,
                            const std::vector<WalkResult>& walks, double seconds) {
    SearchLog entry;
    entry.scale = at.remainder.K + prefix_scale;
    entry.sub = at.remainder.sub;
    entry.prefix_scale = prefix_scale;
    entry.seconds = seconds;
    entry.estimated = static_cast<double>(walks.size()) * at.est;  // one walk per problem
    for (const WalkResult& walk : walks) entry.points += walk.visited;
    entry.best_cost = best_cost();
    log_.push_back(entry);
}

std::optional<int64_t> Search::best_cost() const { return cheaper_cost(scan_.best, split_best_); }

SearchResult Search::result() {
    conclude_scan();
    SearchResult out;
    out.best = scan_.best;
    SearchSummary& summary = out.summary;
    summary.scales = scan_.scales;
    std::sort(summary.scales.begin(), summary.scales.end());
    summary.scales.erase(std::unique(summary.scales.begin(), summary.scales.end()),
                         summary.scales.end());
    summary.first_hit_scale = scan_.first_hit_scale;
    summary.last_full_scale = scan_.last_full_scale;
    summary.lower_bound = scan_.lower_bound;
    summary.estimated_points = scan_.estimated_points;
    if (scan_.best) summary.scan_cost = scan_.best->cost.value;
    summary.scan_certified = scan_.certified;
    summary.split_ran = split_ran_;
    if (split_best_ && (!out.best || split_best_->cost.value < out.best->cost.value)) {
        out.best = split_best_;
        summary.source = Source::split;
    }
    out.log = std::move(log_);
    return out;
}

std::vector<size_t> first_prefixes(size_t n) {
    std::vector<size_t> out(n);
    std::iota(out.begin(), out.end(), size_t{0});
    return out;
}

void scan(Search& search) {
    if (search.model())
        scan_model(search);
    else
        scan_fixed(search);
}

bool split_wanted(const Search& search) {
    const SearchSettings& s = search.settings();
    const ScanState& scanned = search.scan();
    if (scanned.certified || scanned.incumbent_reached) return false;
    return search.model() || !scanned.best || s.epsilon < s.split.below;
}

void split(Search& search) {
    search.start_split();
    const SearchSettings& s = search.settings();
    if (search.model())
        split_model(search, s.epsilon < s.split.below);
    else
        split_fixed(search);
}

SearchResult run_search(const SearchSettings& settings, const Unitary& V, ScanProgress progress) {
    Search search(settings, V, std::move(progress));
    if (search.settings().rule == SearchRule::levels) {
        search_levels(search);
        return search.result();
    }
    scan(search);
    if (search.prefix_sets() > 0 && split_wanted(search)) split(search);
    return search.result();
}

}  // namespace quicksynth
