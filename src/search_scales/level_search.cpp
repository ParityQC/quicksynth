// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/level_search.hpp"

#include "quicksynth/search_scales/level_gain.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/time_model.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace quicksynth {

namespace {

// Predicted LLL set-up seconds per walk for one search's directions. The
// enumerator reduces sub 0 afresh, derives each finer sub from the next coarser
// and keeps every sub on the way, so subs 0..finest are built.
class Setups {
  public:
    double seconds(int sub) const {
        if (sub <= finest_) return 0.0;
        const double fresh = finest_ < 0 ? kFreshSetupSeconds : 0.0;
        return fresh + kDerivedSetupSeconds * (sub - std::max(finest_, 0));
    }
    void built(int sub) { finest_ = std::max(finest_, sub); }
    int finest() const { return finest_; }

  private:
    int finest_ = -1;
};

// The candidates of a round after the first answer. A candidate's value is its expected saving
// (LevelGain) less the rate times its predicted seconds.
// The scan's: its level past cov.
struct ScanCandidate {
    int level;
    double value;
};
// One prefix's: its walk from its depth to composite level `level`.
struct PrefixCandidate {
    size_t prefix;
    int level;
    double seconds, value;
};
// The split's: prefix walks priced together, none where no prefix walk is worth its time.
struct Batch {
    std::vector<PrefixCandidate> walks;
    double value = 0.0;
};

// The level search's state on top of the search's walks: where each search stands, the
// set-ups built, and after the first answer the gain that prices the rounds.
class LevelSearchRun {
  public:
    explicit LevelSearchRun(Search& search) : search_(search) {}

    // Before the first answer: the scan's levels in order.
    void scan_until_answer();
    // Without a scan answer: the split's levels past the scan's, each prefix set in turn.
    void split_until_answer();
    bool answered() const { return first_answer_level_.has_value(); }
    // After it: the scan's most valuable level or the split's most valuable batch
    // of prefix walks, while one is worth its time.
    void walk_while_worth_it();

  private:
    void walk_scan(int l);
    // Points one walk encloses: of scan level l, or of split level `at` (its remainder's).
    double estimate_walk_points(int l) const;
    double estimate_walk_points(const SplitLevel& at) const;

    // Before the first answer: the current set's levels past the scan's, up to the split
    // budget, until one answers.
    void split_set_until_answer();
    bool skips_level(int y, const SplitLevel& at) const;

    // After it: the round's set-up, its candidates and their walks.
    void choose_set_after_answer();
    bool walk_round();
    std::optional<ScanCandidate> most_valuable_scan_level(int64_t best) const;
    std::optional<PrefixCandidate> most_valuable_prefix_walk(size_t p, int64_t best) const;
    std::vector<PrefixCandidate> prefix_walks(int64_t best) const;
    Batch most_valuable_batch(int64_t best) const;
    double batch_value(const std::vector<PrefixCandidate>& walks, int64_t best) const;
    void walk_batch(const std::vector<PrefixCandidate>& walks);

    Search& search_;
    std::optional<size_t> set_;  // the split's prefix set
    Setups scan_setups_, split_setups_;
    int cov_ = 0;        // the scan's last level
    int split_cov_ = 0;  // the split's; none while <= cov_
    std::optional<int> first_answer_level_;

    // after the first answer
    std::unique_ptr<LevelGain> gain_;
    LevelRates rates_{};
    std::vector<int> depths_;            // each prefix's last composite level
    std::vector<Setups> prefix_setups_;  // each prefix's set-ups
};

void LevelSearchRun::walk_scan(int l) {
    search_.walk_scan(l);
    scan_setups_.built(level_at(l, search_.settings().levels).sub);
}

// The budgets and prices count the points a walk encloses (estimate_walk_points()); the
// logs keep estimate_points().
double LevelSearchRun::estimate_walk_points(int l) const {
    const auto [K, sub] = level_at(l, search_.settings().levels);
    return search_.lattice().region().estimate_walk_points(K, sub);
}

double LevelSearchRun::estimate_walk_points(const SplitLevel& at) const {
    return search_.lattice().region().estimate_walk_points(at.remainder.K, at.remainder.sub);
}

void LevelSearchRun::scan_until_answer() {
    const SearchSettings& s = search_.settings();
    const SearchRegion& region = search_.lattice().region();
    const int first = region.first_level(s.levels);
    for (int l = first;; ++l) {
        if (estimate_walk_points(l) > s.scan.point_budget) break;
        walk_scan(l);
        if (search_.scan().best) break;
    }
    cov_ = search_.scan().last_level.value_or(first - 1);
    split_cov_ = cov_;
    first_answer_level_ = search_.scan().first_hit_level;
}

void LevelSearchRun::split_until_answer() {
    if (search_.scan().best) return;
    for (size_t set = 0; !search_.split_best() && set < search_.prefix_sets(); ++set) {
        set_ = set;
        split_setups_ = Setups{};
        split_cov_ = cov_;
        split_set_until_answer();
    }
}

void LevelSearchRun::split_set_until_answer() {
    const SearchSettings& settings = search_.settings();
    const size_t num_prefixes = search_.prefix_set(*set_).prefixes.size();
    if (num_prefixes == 0) return;
    for (int y = cov_ + 1; y <= cov_ + settings.levels * kSplitScaleGuard; ++y) {
        const std::optional<SplitLevel> at = search_.split_level(*set_, y);
        if (!at) continue;
        if (at->walks * estimate_walk_points(*at) > settings.split.point_budget) break;
        if (settings.level_search.skip_setup_levels && skips_level(y, *at)) continue;
        search_.walk_split(*set_, y, first_prefixes(num_prefixes));
        split_setups_.built(at->remainder.sub);
        split_cov_ = y;
        if (search_.split_best()) {
            first_answer_level_ = y;
            return;
        }
    }
}

// Whether the split leaves out level y before the first answer: its set-ups
// take longer than its walks and the next level, which holds its elements,
// stays a factor kSkipHeadroom under the split budget.
bool LevelSearchRun::skips_level(int y, const SplitLevel& at) const {
    if (!(split_setups_.seconds(at.remainder.sub) > walk_seconds(estimate_walk_points(at))))
        return false;
    const std::optional<SplitLevel> next = search_.split_level(*set_, y + 1);
    return next && !(next->walks * estimate_walk_points(*next) * kSkipHeadroom >
                     search_.settings().split.point_budget);
}

void LevelSearchRun::walk_while_worth_it() {
    const SearchSettings& s = search_.settings();
    choose_set_after_answer();
    const PrefixSet* prefix_set = set_ ? &search_.prefix_set(*set_) : nullptr;
    gain_ = level_gain(s.gateset, s.price, s.epsilon, search_.target(),
                       search_.lattice().first_scale(), *first_answer_level_, prefix_set);
    rates_ = gain_->rates(s.level_search.rate);
    const size_t prefixes = prefix_set ? prefix_set->prefixes.size() : 0;
    depths_.assign(prefixes, split_cov_);
    prefix_setups_.assign(prefixes, split_setups_);
    while (walk_round()) {
    }
}

// The split's prefix set after the first answer: the set that answered, else the first with
// prefixes; none without the split, which after a scan answer runs only below split.below.
void LevelSearchRun::choose_set_after_answer() {
    const SearchSettings& s = search_.settings();
    const bool split_after =
        search_.prefix_sets() > 0 && (!search_.scan().best || s.epsilon < s.split.below);
    if (!split_after) {
        set_.reset();
        return;
    }
    for (size_t set = 0; !set_ && set < search_.prefix_sets(); ++set)
        if (!search_.prefix_set(set).prefixes.empty()) set_ = set;
}

// Walks the more valuable of the scan's candidate and the split's; false where neither is
// worth its time.
bool LevelSearchRun::walk_round() {
    const int64_t best = search_.best_cost().value();
    const std::optional<ScanCandidate> scan = most_valuable_scan_level(best);
    const Batch batch = most_valuable_batch(best);
    // ties go to the scan
    if (scan && scan->value >= batch.value) {
        walk_scan(scan->level);
        cov_ = scan->level;
        return true;
    }
    if (batch.walks.empty()) return false;
    walk_batch(batch.walks);
    return true;
}

// The scan's level past cov of largest positive value, short of its point budget and of the
// scale whose bound reaches `best`.
std::optional<ScanCandidate> LevelSearchRun::most_valuable_scan_level(int64_t best) const {
    const SearchSettings& s = search_.settings();
    std::optional<ScanCandidate> pick;
    for (int a = cov_ + 1;; ++a) {
        const auto [K, sub] = level_at(a, s.levels);
        if (search_.scan_bound(K) >= static_cast<double>(best)) break;
        const double walk_est = estimate_walk_points(a);
        if (walk_est > s.scan.point_budget) break;
        const double seconds =
            GateSet::kDeterminantClasses * (walk_seconds(walk_est) + scan_setups_.seconds(sub));
        const double value = gain_->scan(cov_, a, depths_, best) - rates_.scan * seconds;
        if (value > (pick ? pick->value : 0.0)) pick = ScanCandidate{a, value};
    }
    return pick;
}

// Prefix p's composite level of largest positive value past both searches.
std::optional<PrefixCandidate> LevelSearchRun::most_valuable_prefix_walk(size_t p,
                                                                         int64_t best) const {
    const SearchSettings& s = search_.settings();
    std::optional<PrefixCandidate> pick;
    const int lo = std::max(cov_, depths_[p]);
    for (int y = lo + 1; y <= lo + s.levels * kSplitScaleGuard; ++y) {
        const std::optional<SplitLevel> at = search_.split_level(*set_, y);
        if (!at) continue;
        const double walk_est = estimate_walk_points(*at);
        if (at->walks * walk_est > s.split.point_budget) break;
        const std::optional<double> bound =
            split_scale_bound(s.gateset, s.price, level_at(y, s.levels).K);
        if (bound && *bound >= static_cast<double>(best)) break;
        const double seconds =
            GateSet::kDeterminantClasses *
            (walk_seconds(walk_est) + prefix_setups_[p].seconds(at->remainder.sub));
        const double value =
            gain_->split(cov_, {{p, depths_[p], y}}, best) - rates_.split * seconds;
        if (value > (pick ? pick->value : 0.0)) pick = PrefixCandidate{p, y, seconds, value};
    }
    return pick;
}

// Each prefix's most valuable walk, in prefix order, priced once per class and state: prefixes
// of one class with equal depths and set-ups gain alike.
std::vector<PrefixCandidate> LevelSearchRun::prefix_walks(int64_t best) const {
    std::map<std::tuple<int, int, int>, std::optional<PrefixCandidate>> priced;
    std::vector<PrefixCandidate> walks;
    for (size_t p = 0; p < depths_.size(); ++p) {
        const auto key =
            std::make_tuple(gain_->prefix_class(p), depths_[p], prefix_setups_[p].finest());
        auto it = priced.find(key);
        if (it == priced.end()) it = priced.emplace(key, most_valuable_prefix_walk(p, best)).first;
        if (it->second)
            walks.push_back({p, it->second->level, it->second->seconds, it->second->value});
    }
    return walks;
}

// The batch of the most valuable prefix walks, or the first alone where together they are not
// worth their time.
Batch LevelSearchRun::most_valuable_batch(int64_t best) const {
    std::vector<PrefixCandidate> walks = prefix_walks(best);
    std::stable_sort(
        walks.begin(), walks.end(),
        [](const PrefixCandidate& a, const PrefixCandidate& b) { return a.value > b.value; });
    walks.resize(std::min(walks.size(), gain_->batch(depths_.size())));
    if (walks.empty()) return {};
    const double together = batch_value(walks, best);
    if (together > 0.0) return {std::move(walks), together};
    walks.resize(1);
    const double alone = walks.front().value;
    return {std::move(walks), alone};
}

// The walks' saving together less the rate times their seconds.
double LevelSearchRun::batch_value(const std::vector<PrefixCandidate>& walks, int64_t best) const {
    std::vector<PrefixWalk> priced;
    double seconds = 0.0;
    for (const PrefixCandidate& w : walks) {
        priced.push_back({w.prefix, depths_[w.prefix], w.level});
        seconds += w.seconds;
    }
    return gain_->split(cov_, priced, best) - rates_.split * seconds;
}

// Walks the batch level by level, each level's prefixes in ascending order.
void LevelSearchRun::walk_batch(const std::vector<PrefixCandidate>& walks) {
    std::map<int, std::vector<size_t>> by_level;
    for (const PrefixCandidate& w : walks) by_level[w.level].push_back(w.prefix);
    for (auto& [level, walked] : by_level) {
        std::sort(walked.begin(), walked.end());
        search_.walk_split(*set_, level, walked);
        const int sub = search_.split_level(*set_, level)->remainder.sub;
        for (const size_t p : walked) {
            depths_[p] = level;
            prefix_setups_[p].built(sub);
        }
    }
}

}  // namespace

void search_levels(Search& search) {
    LevelSearchRun run(search);
    run.scan_until_answer();
    run.split_until_answer();
    if (run.answered()) run.walk_while_worth_it();
}

}  // namespace quicksynth
