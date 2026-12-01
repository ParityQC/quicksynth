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
#include "quicksynth/enumerate_lattice/search_region.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <numeric>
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

std::vector<size_t> every_prefix(const PrefixSplit::Prefixed& p) {
    std::vector<size_t> out(p.set->prefixes.size());
    std::iota(out.begin(), out.end(), size_t{0});
    return out;
}

// The candidates of a round after the first answer. A candidate's value is its expected saving
// (LevelGain) less the rate times its predicted seconds.
// The scan's: its level past cov, with the level's estimate_points() for the log.
struct ScanCandidate {
    int level;
    double est, value;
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

// One LevelSearch::run around V: what the scan and the split walked and found, and the
// pricing of the rounds after the first answer.
class LevelSearchRun {
  public:
    LevelSearchRun(ScaleScan& scan, PrefixSplit* split, const Price& price,
                   const LevelSearch::Settings& settings, const Unitary& V,
                   const ScaleScan::Progress& progress);

    // Before the first answer: the scan's levels in order.
    void scan_until_answer();
    // Without a scan answer: the split's levels past the scan's, each fixed set in turn.
    void split_until_answer();
    bool answered() const { return first_answer_level_.has_value(); }
    // After it: the scan's most valuable level or the split's most valuable batch
    // of prefix walks, while one is worth its time.
    void walk_while_worth_it();
    // The cheaper answer (the scan's on a tie) and the summary of what was walked.
    LevelSearch::Result finish();

  private:
    // Walks the scan's level l, `est` points per class, into the log.
    void walk_scan(int l, double est);
    // Walks composite level l on `prefixes`; returns the remainder's sub.
    int walk_split(int l, const std::vector<size_t>& prefixes);
    double walk_points(const PrefixSplit::Level& at) const;

    // Before the first answer: the current set's levels past the scan's, up to the split
    // budget, until one answers.
    void split_set_until_answer();
    bool skips_level(int y, const PrefixSplit::Level& at) const;

    // After it: the round's set-up, its candidates and their walks.
    const PrefixSet* prefix_set_after_answer();
    bool walk_round();
    int64_t best_cost() const;
    std::optional<ScanCandidate> most_valuable_scan_level(int64_t best) const;
    std::optional<PrefixCandidate> most_valuable_prefix_walk(size_t p, int64_t best) const;
    std::vector<PrefixCandidate> prefix_walks(int64_t best) const;
    Batch most_valuable_batch(int64_t best) const;
    double batch_value(const std::vector<PrefixCandidate>& walks, int64_t best) const;
    void walk_batch(const std::vector<PrefixCandidate>& walks);

    ScaleScan& scan_;
    PrefixSplit* split_;  // null: scan only
    const Price& price_;
    const LevelSearch::Settings& settings_;
    const Unitary& V_;
    const ScaleScan::Progress& progress_;
    const Enumerator& enumerator_;
    const SearchRegion& region_;
    const int L_;  // levels per scale
    const double scan_budget_, split_budget_;

    std::vector<SearchLog> log_;  // scan and split walks in the order walked
    ScaleScan::Result scanned_;  // the scan's walks, levels and answer
    std::optional<Enumerator::Hit> split_best_;
    std::optional<PrefixSplit::Prefixed> prefixed_;  // the split's prefix set
    Setups scan_setups_, split_setups_;
    bool split_ran_ = false;
    int cov_ = 0;        // the scan's last level
    int split_cov_ = 0;  // the split's; none while <= cov_
    std::optional<int> first_answer_level_;

    // after the first answer
    std::unique_ptr<LevelGain> gain_;
    LevelRates rates_{};
    std::vector<int> depths_;            // each prefix's last composite level
    std::vector<Setups> prefix_setups_;  // each prefix's set-ups
};

LevelSearchRun::LevelSearchRun(ScaleScan& scan, PrefixSplit* split, const Price& price,
                               const LevelSearch::Settings& settings, const Unitary& V,
                               const ScaleScan::Progress& progress)
    : scan_(scan),
      split_(split),
      price_(price),
      settings_(settings),
      V_(V),
      progress_(progress),
      enumerator_(scan.enumerator()),
      region_(enumerator_.region()),
      L_(scan.levels()),
      scan_budget_(scan.settings().point_budget),
      split_budget_(split ? split->settings().point_budget : 0.0) {}

void LevelSearchRun::walk_scan(int l, double est) {
    const size_t logged = scanned_.log.size();
    scan_.walk_level(V_, l, est, scanned_, progress_);
    scan_setups_.built(level_at(l, L_).sub);
    for (size_t i = logged; i < scanned_.log.size(); ++i) {
        log_.push_back(scanned_.log[i]);
        count_other(log_.back(), split_best_);
    }
}

int LevelSearchRun::walk_split(int l, const std::vector<size_t>& prefixes) {
    log_.push_back(split_->walk_level(*prefixed_, l, prefixes, split_best_));
    count_other(log_.back(), scanned_.best);
    split_ran_ = true;
    return log_.back().sub;
}

// The budgets and prices count the points a walk encloses (estimate_walk_points()); the
// logs keep estimate_points().
double LevelSearchRun::walk_points(const PrefixSplit::Level& at) const {
    return region_.estimate_walk_points(at.remainder.K, at.remainder.sub);
}

void LevelSearchRun::scan_until_answer() {
    const int first = region_.first_level(L_);
    for (int l = first;; ++l) {
        const auto [K, sub] = level_at(l, L_);
        if (region_.estimate_walk_points(K, sub) > scan_budget_) break;
        walk_scan(l, enumerator_.estimate_points(K, sub));
        if (scanned_.best) break;
    }
    cov_ = scanned_.last_level.value_or(first - 1);
    split_cov_ = cov_;
    first_answer_level_ = scanned_.first_hit_level;
}

void LevelSearchRun::split_until_answer() {
    if (scanned_.best || !split_) return;
    for (size_t set = 0; !split_best_ && set < split_->fixed_sets(); ++set) {
        prefixed_ = split_->prefixed(V_, set);
        split_setups_ = Setups{};
        split_cov_ = cov_;
        split_set_until_answer();
    }
}

void LevelSearchRun::split_set_until_answer() {
    if (prefixed_->problems.empty()) return;
    for (int y = cov_ + 1; y <= cov_ + L_ * kSplitScaleGuard; ++y) {
        const std::optional<PrefixSplit::Level> at = split_->level(*prefixed_, y);
        if (!at) continue;
        if (at->walks * walk_points(*at) > split_budget_) break;
        if (settings_.skip_setup_levels && skips_level(y, *at)) continue;
        split_setups_.built(walk_split(y, every_prefix(*prefixed_)));
        split_cov_ = y;
        if (split_best_) {
            first_answer_level_ = y;
            return;
        }
    }
}

// Whether the split leaves out level y before the first answer: its set-ups
// take longer than its walks and the next level, which holds its elements,
// stays a factor kSkipHeadroom under the split budget.
bool LevelSearchRun::skips_level(int y, const PrefixSplit::Level& at) const {
    if (!(split_setups_.seconds(at.remainder.sub) > walk_seconds(walk_points(at)))) return false;
    const std::optional<PrefixSplit::Level> next = split_->level(*prefixed_, y + 1);
    return next && !(next->walks * walk_points(*next) * kSkipHeadroom > split_budget_);
}

void LevelSearchRun::walk_while_worth_it() {
    const PrefixSet* prefix_set = prefix_set_after_answer();
    gain_ = level_gain(enumerator_.gateset(), price_, enumerator_.epsilon(), V_,
                       enumerator_.first_scale(), *first_answer_level_, prefix_set);
    rates_ = gain_->rates(settings_.rate);
    const size_t prefixes = prefix_set ? prefix_set->prefixes.size() : 0;
    depths_.assign(prefixes, split_cov_);
    prefix_setups_.assign(prefixes, split_setups_);
    while (walk_round()) {
    }
}

// The split's prefix set after the first answer: the set that answered, else the first fixed
// set with remainder problems. Null without the split, which after a scan answer runs only
// below split_below.
const PrefixSet* LevelSearchRun::prefix_set_after_answer() {
    const bool split_after =
        split_ && (!scanned_.best || enumerator_.epsilon() < settings_.split_below);
    if (!split_after) return nullptr;
    for (size_t set = 0; !prefixed_ && set < split_->fixed_sets(); ++set) {
        PrefixSplit::Prefixed p = split_->prefixed(V_, set);
        if (!p.problems.empty()) prefixed_ = std::move(p);
    }
    return prefixed_ ? prefixed_->set : nullptr;
}

// Walks the more valuable of the scan's candidate and the split's; false where neither is
// worth its time.
bool LevelSearchRun::walk_round() {
    const int64_t best = best_cost();
    const std::optional<ScanCandidate> scan = most_valuable_scan_level(best);
    const Batch batch = most_valuable_batch(best);
    // ties go to the scan
    if (scan && scan->value >= batch.value) {
        walk_scan(scan->level, scan->est);
        cov_ = scan->level;
        return true;
    }
    if (batch.walks.empty()) return false;
    walk_batch(batch.walks);
    return true;
}

int64_t LevelSearchRun::best_cost() const {
    if (!split_best_) return scanned_.best->cost.value;
    if (!scanned_.best) return split_best_->cost.value;
    return std::min(scanned_.best->cost.value, split_best_->cost.value);
}

// The scan's level past cov of largest positive value, short of its point budget and of the
// scale whose bound reaches `best`.
std::optional<ScanCandidate> LevelSearchRun::most_valuable_scan_level(int64_t best) const {
    std::optional<ScanCandidate> pick;
    for (int a = cov_ + 1;; ++a) {
        const auto [K, sub] = level_at(a, L_);
        if (scan_.scale_lower_bound(K) >= static_cast<double>(best)) break;
        const double walk_est = region_.estimate_walk_points(K, sub);
        if (walk_est > scan_budget_) break;
        const double seconds =
            GateSet::kDeterminantClasses * (walk_seconds(walk_est) + scan_setups_.seconds(sub));
        const double value = gain_->scan(cov_, a, depths_, best) - rates_.scan * seconds;
        if (value > (pick ? pick->value : 0.0))
            pick = ScanCandidate{a, enumerator_.estimate_points(K, sub), value};
    }
    return pick;
}

// Prefix p's composite level of largest positive value past both searches.
std::optional<PrefixCandidate> LevelSearchRun::most_valuable_prefix_walk(size_t p,
                                                                         int64_t best) const {
    std::optional<PrefixCandidate> pick;
    const int lo = std::max(cov_, depths_[p]);
    for (int y = lo + 1; y <= lo + L_ * kSplitScaleGuard; ++y) {
        const std::optional<PrefixSplit::Level> at = split_->level(*prefixed_, y);
        if (!at) continue;
        const double walk_est = walk_points(*at);
        if (at->walks * walk_est > split_budget_) break;
        const std::optional<double> bound =
            split_scale_bound(enumerator_.gateset(), price_, level_at(y, L_).K);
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
        const int sub = walk_split(level, walked);
        for (const size_t p : walked) {
            depths_[p] = level;
            prefix_setups_[p].built(sub);
        }
    }
}

LevelSearch::Result LevelSearchRun::finish() {
    scan_.conclude(scanned_);
    LevelSearch::Result out{scanned_.best, scan_summary(scanned_), std::move(log_)};
    out.summary.split_ran = split_ran_;
    if (split_best_ && (!out.best || split_best_->cost.value < out.best->cost.value)) {
        out.best = split_best_;
        out.summary.source = Source::split;
    }
    return out;
}

}  // namespace

LevelSearch::LevelSearch(ScaleScan& scan, PrefixSplit* split, Price price, Settings settings)
    : scan_(scan), split_(split), price_(price), settings_(settings) {}

LevelSearch::Result LevelSearch::run(const Unitary& V, const ScaleScan::Progress& progress) {
    LevelSearchRun run(scan_, split_, price_, settings_, V, progress);
    run.scan_until_answer();
    run.split_until_answer();
    if (run.answered()) run.walk_while_worth_it();
    return run.finish();
}

}  // namespace quicksynth
