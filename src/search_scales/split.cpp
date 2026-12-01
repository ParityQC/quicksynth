// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/split.hpp"

#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/time_model.hpp"
#include "quicksynth/support/clock.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <utility>

namespace quicksynth {

namespace {

// Returns each walk's share of `points` leaves, at least 1. Returns 0 (no cap)
// for an infinite budget or a share >= 1e17 (node cap is 64 leaf caps, int64).
int64_t leaf_cap(double points, double walks) {
    const double share = points / walks;
    if (!(share < 1e17)) return 0;
    return std::max<int64_t>(1, static_cast<int64_t>(share));
}

// Indices 0..n-1: the n cheapest prefixes of a set.
std::vector<size_t> first_prefixes(size_t n) {
    std::vector<size_t> out(n);
    std::iota(out.begin(), out.end(), size_t{0});
    return out;
}

// Copies a set into memory allocated with the split, for locality.
std::shared_ptr<const PrefixSet> own_copy(const std::shared_ptr<const PrefixSet>& set) {
    return std::make_shared<const PrefixSet>(*set);
}

// Copies of the fixed sets, then the extra sets uncopied. run_model copies
// those lazily, since a certified scan never splits.
PrefixSets split_sets(const PrefixSets& fixed, const PrefixSets& extra) {
    PrefixSets out;
    for (const auto& set : fixed) out.push_back(own_copy(set));
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

// Transform-cache size: 4 set-ups per prefix of each distinct scale.
int64_t transform_cache_for(const PrefixSets& sets) {
    std::map<int, int64_t> sizes;  // per distinct scale
    for (const auto& s : sets) sizes[s->scale] = static_cast<int64_t>(s->prefixes.size());
    int64_t total = 0;
    for (const auto& [scale, n] : sizes) total += n;
    return std::max<int64_t>(kSplitTransformCache, 4 * total + 1024);
}

// One remainder problem per prefix and determinant class, targeting P^-1 V.
std::vector<Enumerator::Problem> remainders(const PrefixSet& set, const Unitary& V,
                                            int det_classes) {
    std::vector<Enumerator::Problem> problems;
    problems.reserve(set.prefixes.size() * static_cast<size_t>(det_classes));
    for (size_t p = 0; p < set.prefixes.size(); ++p) {
        const Unitary rotated = matmul(set.inverses[p], V);
        for (int det_class = 0; det_class < det_classes; ++det_class)
            problems.push_back({rotated, det_class});
    }
    return problems;
}

SearchLog composite_log(int scale, int prefix_scale, double seconds, double estimated,
                        int64_t points, std::optional<int64_t> best_cost, int sub = 0) {
    SearchLog e;
    e.scale = scale;
    e.sub = sub;
    e.prefix_scale = prefix_scale;
    e.seconds = seconds;
    e.estimated = estimated;
    e.points = points;
    e.best_cost = best_cost;
    return e;
}

// The cost of the cheaper of two answers; none without either.
std::optional<int64_t> cheaper_cost(const std::optional<Enumerator::Hit>& a,
                                    const std::optional<Enumerator::Hit>& b) {
    if (!a) return b ? std::optional<int64_t>(b->cost.value) : std::nullopt;
    if (!b) return a->cost.value;
    return std::min(a->cost.value, b->cost.value);
}

// A prefix set the model rule may walk: its coverage phi (split_coverage) and its remainder
// problems around the target.
struct ModelCandidate {
    const PrefixSet* set;
    std::array<double, 3> phi;
    std::vector<Enumerator::Problem> problems;
};

// The model rule's candidates: the first set of each prefix scale k >= 2 that holds prefixes,
// by increasing k.
std::vector<ModelCandidate> model_candidates(const PrefixSets& sets, const GateSet& gateset,
                                             const Price& price, const Unitary& V) {
    std::vector<ModelCandidate> out;
    std::set<int> scales_seen;
    for (const auto& set : sets) {
        if (set->scale < 2 || set->prefixes.empty() || !scales_seen.insert(set->scale).second)
            continue;
        out.push_back(
            {set.get(),
             split_coverage(gateset, price, set->scale, static_cast<int64_t>(set->prefixes.size())),
             remainders(*set, V, GateSet::kDeterminantClasses)});
    }
    std::sort(out.begin(), out.end(), [](const ModelCandidate& a, const ModelCandidate& b) {
        return a.set->scale < b.set->scale;
    });
    return out;
}

// The candidate the model rule walks at a composite scale, and its value.
struct ModelPick {
    const ModelCandidate* candidate;
    double value;
};

// The model rule's value of walking composite scale Kc on every prefix of a candidate, past the
// scan's last full scale L (PrefixSplit::run_model).
class ModelPricing {
  public:
    ModelPricing(const StoppingModel& model, const Enumerator& enumerator, double point_budget,
                 double rate, int L)
        : model_(model),
          enumerator_(enumerator),
          time_(time_model(enumerator.gateset())),
          point_budget_(point_budget),
          rate_(rate),
          L_(L) {}

    // The candidate of largest value at Kc, the first on a tie, among those with a remainder
    // (scale <= Kc) within the point budget; none without one. `best`: the cost to beat.
    std::optional<ModelPick> most_valuable(int Kc, const std::vector<ModelCandidate>& candidates,
                                           std::optional<int64_t> best) const {
        std::optional<ModelPick> pick;
        for (const ModelCandidate& c : candidates) {
            const int remainder = Kc - c.set->scale;
            if (remainder < 0) continue;
            const double work =
                static_cast<double>(c.problems.size()) * enumerator_.estimate_points(remainder);
            if (work > point_budget_) continue;
            const double v = value(Kc, c, best);
            if (!pick || v > pick->value) pick = ModelPick{&c, v};
        }
        return pick;
    }

  private:
    // Predicted seconds: per problem, the time model's overhead plus est(Kc - k) points at its
    // throughput.
    double seconds(int Kc, const ModelCandidate& c) const {
        return static_cast<double>(c.problems.size()) *
               (time_.split_overhead +
                enumerator_.estimate_points(Kc - c.set->scale) / time_.split_throughput);
    }
    // With an answer of cost `best` in hand, the expected saving less the rate times the
    // seconds; without one, the chance of a hit per second.
    double value(int Kc, const ModelCandidate& c, std::optional<int64_t> best) const {
        if (best) return model_.split_saving(Kc, c.phi, *best, L_) - rate_ * seconds(Kc, c);
        return model_.split_p_cheaper(Kc, c.phi, model_.cost_cap() + 1, L_) / seconds(Kc, c);
    }

    const StoppingModel& model_;
    const Enumerator& enumerator_;
    const TimeModel& time_;
    double point_budget_, rate_;
    int L_;
};

}  // namespace

PrefixSplit::PrefixSplit(double epsilon, GateSet gateset, Price price, int threads,
                         const PrefixSets& fixed, const PrefixSets& extra, Settings settings)
    : epsilon_(epsilon),
      price_(price),
      pricer_(Pricer::for_gateset(gateset, price)),
      settings_(settings),
      sets_(split_sets(fixed, extra)),
      fixed_(fixed.size()),
      copied_(fixed.size()),
      enumerator_(epsilon, std::move(gateset), price, threads,
                  Enumerator::Settings{transform_cache_for(sets_)}) {}

PrefixSplit::Result PrefixSplit::run(const Unitary& V, int scales, std::optional<int> first,
                                     std::optional<int64_t> best_cost) {
    Result out;
    for (size_t s = 0; s < fixed_; ++s) {
        if (s > 0 && out.best) break;
        Result more = run_one(V, *sets_[s], scales, first, best_cost);
        more.log.insert(more.log.begin(), out.log.begin(), out.log.end());
        out = std::move(more);
    }
    return out;
}

PrefixSplit::Result PrefixSplit::run_one(const Unitary& V, const PrefixSet& set, int scales,
                                         std::optional<int> first,
                                         std::optional<int64_t> best_cost) {
    Result out;
    const std::vector<CyclotomicMatrix>& prefixes = set.prefixes;
    // with no prefixes the budget test below never stops the loop
    if (prefixes.empty()) return out;
    const int k = set.scale;
    const int det_classes = GateSet::kDeterminantClasses;
    const int64_t walks = static_cast<int64_t>(det_classes) * static_cast<int64_t>(prefixes.size());
    // Per-walk leaf cap bounds work where a rotated region's volume estimate is
    // far off.
    const int64_t walk_budget =
        leaf_cap(settings_.point_budget, static_cast<double>(std::max<int64_t>(walks, 1)));
    // composite level l = L K' - sub' of scale K'; its remainder is level l - L k
    const int L = settings_.levels;
    const int start =
        first ? *first : (L == 1 ? enumerator_.first_scale() : enumerator_.region().first_level(L));
    const int l_max = start + L * kSplitScaleGuard;
    const Vec4 target = su2_vector(V);
    // construct the problem P^{-1} V
    const std::vector<Enumerator::Problem> problems = remainders(set, V, det_classes);
    std::optional<int> first_hit;  // the first level that found an element within epsilon
    // levels below L k have no remainder
    for (int l = std::max(start, L * k); l <= l_max; ++l) {
        const LatticeLevel remainder = level_at(l - L * k, L);
        const double est = enumerator_.estimate_points(remainder.K, remainder.sub);
        if (stops_before(l, static_cast<double>(walks) * est, out.best)) break;
        if (out.best && (!best_cost || out.best->cost.value < *best_cost))
            best_cost = out.best->cost.value;
        const size_t num_walkable_prefixes = affordable_prefixes(est, prefixes.size(), best_cost);
        if (num_walkable_prefixes == 0) break;
        const size_t count = num_walkable_prefixes * static_cast<size_t>(det_classes);
        const double composite_start = steady_seconds();
        const Composite c = walk_composite(set, problems, target, remainder.K + k, walk_budget,
                                           out.best, first_prefixes(num_walkable_prefixes), remainder.sub);
        const double spent = steady_seconds() - composite_start;
        const std::optional<int64_t> best =
            out.best ? std::optional<int64_t>(out.best->cost.value) : std::nullopt;
        out.log.push_back(composite_log(remainder.K + k, k, spent, static_cast<double>(count) * est,
                                        c.visited, best, remainder.sub));
        // a level the rate rule walks in part is the last
        if (num_walkable_prefixes < prefixes.size()) break;
        if (c.found && !first_hit) first_hit = l;
        // `scales` levels walked from the first hit
        if (first_hit && l - *first_hit + 1 >= scales) break;
    }
    return out;
}

bool PrefixSplit::stops_before(int l, double points,
                               const std::optional<Enumerator::Hit>& best) const {
    if (points > settings_.point_budget) return true;
    // Levels ascend, so stop once the bound at the scale K reached the best cost.
    const int K = level_at(l, settings_.levels).K;
    const std::optional<double> bound = split_scale_bound(enumerator_.gateset(), price_, K);
    if (!bound) return false;
    if (best && *bound >= static_cast<double>(best->cost.value)) return true;
    return settings_.incumbent && *bound >= static_cast<double>(*settings_.incumbent);
}

PrefixSplit::Prefixed PrefixSplit::prefixed(const Unitary& V, size_t set) const {
    const GateSet& gateset = enumerator_.gateset();
    return {sets_[set].get(), remainders(*sets_[set], V, GateSet::kDeterminantClasses),
            search_direction(V, 0, gateset)};
}

std::optional<PrefixSplit::Level> PrefixSplit::level(const Prefixed& p, int l) const {
    const int L = settings_.levels;
    const int r = l - L * p.set->scale;
    if (r < 0) return std::nullopt;
    const LatticeLevel remainder = level_at(r, L);
    return Level{remainder, static_cast<double>(p.problems.size()),
                 enumerator_.estimate_points(remainder.K, remainder.sub)};
}

SearchLog PrefixSplit::walk_level(const Prefixed& p, int l, const std::vector<size_t>& prefixes,
                                  std::optional<Enumerator::Hit>& best) {
    const Level at = level(p, l).value();
    const int k = p.set->scale;
    const double start = steady_seconds();
    const Composite c = walk_composite(*p.set, p.problems, p.target, at.remainder.K + k,
                                       leaf_cap(settings_.point_budget, std::max(at.walks, 1.0)),
                                       best, prefixes, at.remainder.sub);
    const double spent = steady_seconds() - start;
    const std::optional<int64_t> cost =
        best ? std::optional<int64_t>(best->cost.value) : std::nullopt;
    const double walks =
        static_cast<double>(prefixes.size() * static_cast<size_t>(GateSet::kDeterminantClasses));
    return composite_log(at.remainder.K + k, k, spent, walks * at.est, c.visited, cost,
                         at.remainder.sub);
}
// Select the prefixes that fit into the time budget. If partial is off and the number of prefixes
// does not fit, return 0. Otherwise return the part of the prefixes that fit into the time budget. If there is no time budget, return all
size_t PrefixSplit::affordable_prefixes(double est, size_t prefixes,
                                        std::optional<int64_t> best_cost) const {
    if (!settings_.rate || !best_cost) return prefixes;
    const TimeModel& time = time_model(enumerator_.gateset());
    // time allowance kScaleSaving x best / rate over the time model's per-prefix time
    const double per_prefix =
        GateSet::kDeterminantClasses * (time.split_overhead + est / time.split_throughput);
    const double allowance = kScaleSaving * static_cast<double>(*best_cost) / *settings_.rate;
    if (allowance > static_cast<double>(prefixes) * per_prefix) return prefixes;
    if (!settings_.partial) return 0;
    return std::min(prefixes, static_cast<size_t>(allowance / per_prefix));
}

PrefixSplit::Composite PrefixSplit::walk_composite(const PrefixSet& prefix_set,
                                                   const std::vector<Enumerator::Problem>& problems,
                                                   const Vec4& target, int K, int64_t leaf_cap,
                                                   std::optional<Enumerator::Hit>& best,
                                                   const std::vector<size_t>& prefix_indices, int sub) {
    Composite out;
    const int remainder_scale = K - prefix_set.scale;
    const size_t classes = GateSet::kDeterminantClasses;
    // every prefix: the problems as they are; else those of `prefixes`
    const bool every = prefix_indices.size() * classes == problems.size();
    std::vector<Enumerator::Problem> chosen;
    if (!every)
        for (const size_t p : prefix_indices)
            chosen.insert(chosen.end(), problems.begin() + static_cast<std::ptrdiff_t>(p * classes),
                          problems.begin() + static_cast<std::ptrdiff_t>((p + 1) * classes));
    const std::vector<Enumerator::Problem>& to_walk = every ? problems : chosen;
    const std::vector<WalkResult> walk_results = enumerator_.survivors_batch(to_walk, remainder_scale, leaf_cap, sub);
    const size_t n = static_cast<size_t>(enumerator_.gateset().dim());
    
    for (size_t w = 0; w < walk_results.size(); ++w) {
        out.visited += walk_results[w].visited;
        const std::vector<int64_t>& rows = walk_results[w].coefficients;
        const size_t p = prefix_indices[w / classes];
        for (const CyclotomicMatrix& e :
             enumerator_.matrices(rows.data(), rows.size() / n, remainder_scale, to_walk[w].det_class)) {
            const CyclotomicMatrix composite = compose(prefix_set.prefixes[p], e);
            const double distance = chord_distance(matrix_direction(composite), target);
            if (distance > epsilon_) continue;
            out.found = true;
            const Cost cost = pricer_.price(composite);
            if (!best || cost.value < best->cost.value) best = Enumerator::Hit{cost, composite};
        }
    }
    return out;
}

PrefixSplit::Result PrefixSplit::run_model(const Unitary& V, const StoppingModel& model,
                                           const ScaleScan::Result& scan, double rate,
                                           bool walk_first) {
    copy_extra_sets();
    Result out;
    const std::vector<ModelCandidate> candidates =
        model_candidates(sets_, enumerator_.gateset(), model.price(), V);
    if (candidates.empty()) return out;
    const int L = scan.last_full_scale ? *scan.last_full_scale : model.start() - 1;
    const ModelPricing pricing(model, enumerator_, settings_.point_budget, rate, L);
    const Vec4 target = su2_vector(V);
    // the first composite scale past the scan's with a remainder, that of the shallowest set
    const int from = std::max(L + 1, candidates.front().set->scale);
    for (int Kc = from; Kc <= L + 1 + kSplitScaleGuard; ++Kc) {
        const std::optional<int64_t> best = cheaper_cost(scan.best, out.best);
        // proved: nothing past the scan's scales is cheaper
        if (best && model.c_int(L + 1) >= *best) break;
        const std::optional<ModelPick> pick = pricing.most_valuable(Kc, candidates, best);
        if (!pick) break;  // every set over the point budget
        // with an answer in hand, only a scale worth its time, or the first under walk_first
        const bool forced = walk_first && Kc == from;
        if (best && !forced && !(pick->value > 0.0)) break;
        const ModelCandidate& c = *pick->candidate;
        out.log.push_back(walk_scale(*c.set, c.problems, target, Kc, out.best));
        count_other(out.log.back(), scan.best);
    }
    return out;
}

SearchLog PrefixSplit::walk_scale(const PrefixSet& set,
                                  const std::vector<Enumerator::Problem>& problems,
                                  const Vec4& target, int K, std::optional<Enumerator::Hit>& best) {
    const int k = set.scale;
    const double walks = static_cast<double>(problems.size());
    const double start = steady_seconds();
    const Composite c =
        walk_composite(set, problems, target, K, leaf_cap(settings_.point_budget, walks), best,
                       first_prefixes(set.prefixes.size()));
    const double spent = steady_seconds() - start;
    const std::optional<int64_t> cost =
        best ? std::optional<int64_t>(best->cost.value) : std::nullopt;
    return composite_log(K, k, spent, walks * enumerator_.estimate_points(K - k), c.visited, cost);
}

void PrefixSplit::copy_extra_sets() {
    for (; copied_ < sets_.size(); ++copied_) sets_[copied_] = own_copy(sets_[copied_]);
}

}  // namespace quicksynth
