// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/level_search.hpp"

#include "quicksynth/search_scales/fixed_rule.hpp"
#include "quicksynth/search_scales/level_gain.hpp"
#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/search_scales/time_model.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace quicksynth {

namespace {

// How far one walker has got, the scan or one prefix of the split: its last level and the
// finest sub its LLL set-ups reach. The enumerator reduces sub 0 afresh, derives each finer
// sub from the next coarser and keeps every sub on the way, so subs 0..finest_sub are built.
struct Progress {
    int level = 0;
    int finest_sub = -1;

    // Predicted LLL set-up seconds per walk at `sub`, at `cost` per set-up.
    double setup_seconds(int sub, const SetupSeconds& cost) const {
        if (sub <= finest_sub) return 0.0;
        const double fresh = finest_sub < 0 ? cost.fresh : 0.0;
        return fresh + cost.derived * (sub - std::max(finest_sub, 0));
    }
    void walked(int at, int sub) {
        level = at;
        finest_sub = std::max(finest_sub, sub);
    }
};

// The split's prefix set and each of its prefixes' progress. Before the first answer the
// prefixes walk together, so their progress is the same.
struct Split {
    size_t set;
    std::vector<Progress> prefixes;
};

// The candidates of a round after the first answer. A candidate's value is its expected saving
// (CensusGain) less the rate times its predicted seconds.
// The scan's: its level past cov.
struct ScanCandidate {
    int level;
    double value;
};
// One prefix's: its walk from its last level, and the walk's seconds.
struct PrefixCandidate {
    PrefixWalk walk;
    double seconds, value;
};
// The split's: prefix walks priced together, none where no prefix walk is worth its time.
struct Batch {
    std::vector<PrefixCandidate> walks;
    double value = 0.0;
};

// The level search's state on top of the search's walks: how far the scan and each of the
// split's prefixes have got, and after the first answer the gain that prices the rounds.
class LevelSearchRun {
  public:
    explicit LevelSearchRun(Search& search)
        : search_(search), setup_(setup_seconds(search.settings().gateset)) {}

    // Before the first answer: the scan's levels in order.
    void scan_until_answer();
    // Without a scan answer: the split's levels past the scan's, each prefix set in turn.
    void split_until_answer();
    bool answered() const { return first_answer_level_.has_value(); }
    // After it: the scan's most valuable level or the split's most valuable batch
    // of prefix walks, while one is worth its time.
    void walk_while_worth_it();
    // Then, on Clifford+T, whose answer carries a certificate: the scan's levels on to the
    // scale whose bound reaches its answer, while the fixed rule's rate test allows.
    void walk_to_certificate();

  private:
    void walk_scan(int l);
    // Points one walk encloses: of scan level l, or of split level `at` (its remainder's).
    double estimate_walk_points(int l) const;
    double estimate_walk_points(const SplitLevel& at) const;

    // Starts the split on `set`, every prefix where the scan stands.
    void start_split(size_t set);
    // Walks split level `level` on `prefixes` (ascending) and records their progress.
    void walk_prefixes(int level, const std::vector<size_t>& prefixes);

    // Before the first answer: the current set's levels past the scan's, up to the split
    // budget, until one answers.
    void split_set_until_answer();
    bool skips_level(int y, const SplitLevel& at) const;

    // After it: the round's set-up, its candidates and their walks.
    void choose_split_after_answer();
    std::vector<int> prefix_depths() const;
    bool walk_round();
    std::optional<ScanCandidate> most_valuable_scan_level(int64_t best) const;
    std::optional<PrefixCandidate> most_valuable_prefix_walk(size_t p, int64_t best) const;
    std::vector<PrefixCandidate> prefix_walks(int64_t best) const;
    Batch most_valuable_batch(int64_t best) const;
    double batch_value(const std::vector<PrefixCandidate>& walks, int64_t best) const;
    void walk_batch(const std::vector<PrefixCandidate>& walks);

    Search& search_;
    const SetupSeconds& setup_;   // per set-up, of the gate set
    Progress scan_;               // its level is cov
    std::optional<Split> split_;  // none before a set is tried, or without the split after
    std::optional<int> first_answer_level_;

    // after the first answer
    std::optional<CensusGain> gain_;
    LevelRates rates_{};
};

void LevelSearchRun::walk_scan(int l) {
    search_.walk_scan(l);
    scan_.walked(l, level_at(l, search_.settings().levels).sub);
}

void LevelSearchRun::start_split(size_t set) {
    const size_t prefixes = search_.prefix_set(set).prefixes.size();
    split_ = Split{set, std::vector<Progress>(prefixes, Progress{scan_.level})};
}

void LevelSearchRun::walk_prefixes(int level, const std::vector<size_t>& prefixes) {
    search_.walk_split(split_->set, level, prefixes);
    const int sub = search_.split_level(split_->set, level)->remainder.sub;
    for (const size_t p : prefixes) split_->prefixes[p].walked(level, sub);
}

// The budgets and prices count the points a walk encloses (estimate_walk_points()); the
// logs keep estimate_points().
double LevelSearchRun::estimate_walk_points(int l) const {
    return search_.lattice().region().estimate_walk_points(level_at(l, search_.settings().levels));
}

double LevelSearchRun::estimate_walk_points(const SplitLevel& at) const {
    return search_.lattice().region().estimate_walk_points(at.remainder);
}

void LevelSearchRun::scan_until_answer() {
    const SearchSettings& s = search_.settings();
    const SearchRegion& region = search_.lattice().region();
    const int first = region.first_level(s.levels);
    scan_ = Progress{first - 1};
    for (int l = first;; ++l) {
        if (estimate_walk_points(l) > s.scan.point_budget) break;
        walk_scan(l);
        if (search_.scan().best) break;
    }
    first_answer_level_ = search_.scan().first_hit_level;
}

void LevelSearchRun::split_until_answer() {
    if (search_.scan().best) return;
    for (size_t set = 0; !search_.split_best() && set < search_.prefix_sets(); ++set) {
        start_split(set);
        split_set_until_answer();
    }
}

void LevelSearchRun::split_set_until_answer() {
    const SearchSettings& settings = search_.settings();
    const size_t num_prefixes = split_->prefixes.size();
    if (num_prefixes == 0) return;
    const int cov = scan_.level;
    for (int y = cov + 1; y <= cov + settings.levels * kSplitScaleGuard; ++y) {
        const std::optional<SplitLevel> at = search_.split_level(split_->set, y);
        if (!at) continue;
        if (at->walks * estimate_walk_points(*at) > settings.split.point_budget) break;
        if (settings.level_search.skip_setup_levels && skips_level(y, *at)) continue;
        walk_prefixes(y, first_prefixes(num_prefixes));
        if (search_.split_best()) {
            first_answer_level_ = y;
            return;
        }
    }
}

// Whether the split leaves out level y before the first answer: its set-ups
// take longer than its walks and the next level, which holds its elements,
// stays a factor kSkipHeadroom under the split budget. The prefixes walk together, so the
// first's set-ups are every prefix's.
bool LevelSearchRun::skips_level(int y, const SplitLevel& at) const {
    const Progress& prefixes = split_->prefixes.front();
    if (!(prefixes.setup_seconds(at.remainder.sub, setup_) >
          walk_seconds(search_.settings().gateset, estimate_walk_points(at))))
        return false;
    const std::optional<SplitLevel> next = search_.split_level(split_->set, y + 1);
    return next && !(next->walks * estimate_walk_points(*next) * kSkipHeadroom >
                     search_.settings().split.point_budget);
}

void LevelSearchRun::walk_while_worth_it() {
    const SearchSettings& s = search_.settings();
    choose_split_after_answer();
    const PrefixSet* prefix_set = split_ ? &search_.prefix_set(split_->set) : nullptr;
    gain_.emplace(s.gateset, s.price, s.epsilon, search_.lattice().first_scale(), prefix_set);
    rates_ = gain_->rates(s.level_search.rate);
    while (walk_round()) {
    }
}

void LevelSearchRun::walk_to_certificate() {
    const SearchSettings& s = search_.settings();
    // does only concern the Clifford + T case
    if (s.gateset.is_clifford_sqrt_t() || !search_.scan().best) return;
    for (int l = scan_.level + 1;; ++l) {
        const LatticeLevel level = level_at(l, s.levels);
        if (search_.stop_scan_at(level.K)) return;
        const double est = search_.lattice().estimate_points(level);
        if (est > s.scan.point_budget) return;
        const int64_t best = search_.best_cost().value();
        if (s.scan.rate && !fixed_worth_it(est, best, *s.scan.rate, s.scan.throughput)) return;
        walk_scan(l);
    }
}

// The split after the first answer: on the set that answered, else on the first with
// prefixes; none without the split, which after a scan answer runs only below split.below.
void LevelSearchRun::choose_split_after_answer() {
    const SearchSettings& s = search_.settings();
    const bool split_after =
        search_.prefix_sets() > 0 && (!search_.scan().best || s.epsilon < s.split.below);
    if (!split_after) {
        split_.reset();
        return;
    }
    if (split_) return;
    for (size_t set = 0; set < search_.prefix_sets(); ++set)
        if (!search_.prefix_set(set).prefixes.empty()) {
            start_split(set);
            return;
        }
}

// Each prefix's last composite level, as the gain takes them; none without the split.
std::vector<int> LevelSearchRun::prefix_depths() const {
    std::vector<int> depths;
    if (split_)
        for (const Progress& p : split_->prefixes) depths.push_back(p.level);
    return depths;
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
    const int cov = scan_.level;
    const std::vector<int> depths = prefix_depths();
    std::optional<ScanCandidate> pick;
    for (int a = cov + 1;; ++a) {
        const auto [K, sub] = level_at(a, s.levels);
        if (search_.scan_bound(K) >= static_cast<double>(best)) break;
        const double walk_est = estimate_walk_points(a);
        if (walk_est > s.scan.point_budget) break;
        const double seconds = GateSet::kDeterminantClasses * (walk_seconds(s.gateset, walk_est) +
                                                               scan_.setup_seconds(sub, setup_));
        const double value = gain_->scan(cov, a, depths, best) - rates_.scan * seconds;
        if (value > (pick ? pick->value : 0.0)) pick = ScanCandidate{a, value};
    }
    return pick;
}

// Prefix p's composite level of largest positive value past both searches.
std::optional<PrefixCandidate> LevelSearchRun::most_valuable_prefix_walk(size_t p,
                                                                         int64_t best) const {
    const SearchSettings& s = search_.settings();
    const int cov = scan_.level;
    const Progress& prefix_progress = split_->prefixes[p];
    std::optional<PrefixCandidate> pick;
    const int lo = std::max(cov, prefix_progress.level);
    for (int y = lo + 1; y <= lo + s.levels * kSplitScaleGuard; ++y) {
        const std::optional<SplitLevel> at = search_.split_level(split_->set, y);
        if (!at) continue;
        const double walk_est = estimate_walk_points(*at);
        if (at->walks * walk_est > s.split.point_budget) break;
        // nullptr for Clifford + sqrtT
        const std::optional<double> bound =
            split_scale_bound(s.gateset, s.price, level_at(y, s.levels).K);
        if (bound && *bound >= static_cast<double>(best)) break;
        const double seconds = GateSet::kDeterminantClasses *
                               (walk_seconds(s.gateset, walk_est) +
                                prefix_progress.setup_seconds(at->remainder.sub, setup_));
        const PrefixWalk walk{p, prefix_progress.level, y};
        const double value = gain_->split(cov, {walk}, best) - rates_.split * seconds;
        if (value > (pick ? pick->value : 0.0)) pick = PrefixCandidate{walk, seconds, value};
    }
    return pick;
}

// Each prefix's most valuable walk, in prefix order, priced once per class and progress:
// prefixes of one class with equal progress gain alike.
std::vector<PrefixCandidate> LevelSearchRun::prefix_walks(int64_t best) const {
    std::map<std::tuple<int, int, int>, std::optional<PrefixCandidate>> priced;
    std::vector<PrefixCandidate> walks;
    for (size_t p = 0; p < split_->prefixes.size(); ++p) {
        const Progress& prefix = split_->prefixes[p];
        const auto key = std::make_tuple(gain_->prefix_class(p), prefix.level, prefix.finest_sub);
        auto it = priced.find(key);
        if (it == priced.end()) it = priced.emplace(key, most_valuable_prefix_walk(p, best)).first;
        if (!it->second) continue;
        PrefixCandidate candidate = *it->second;  // priced on the first prefix alike
        candidate.walk.prefix = p;
        walks.push_back(candidate);
    }
    return walks;
}

// The batch of the most valuable prefix walks, or the first alone where together they are not
// worth their time.
Batch LevelSearchRun::most_valuable_batch(int64_t best) const {
    if (!split_) return {};
    std::vector<PrefixCandidate> walks = prefix_walks(best);
    std::stable_sort(
        walks.begin(), walks.end(),
        [](const PrefixCandidate& a, const PrefixCandidate& b) { return a.value > b.value; });
    walks.resize(std::min(walks.size(), kPrefixBatch));
    if (walks.empty()) return {};
    const double collective_value = batch_value(walks, best);
    if (collective_value > 0.0) return {std::move(walks), collective_value};
    // if the collective value is negative, return just the very best prefix walk.
    walks.resize(1);
    const double alone = walks.front().value;
    return {std::move(walks), alone};
}

// The walks' saving together less the rate times their seconds.
double LevelSearchRun::batch_value(const std::vector<PrefixCandidate>& walks, int64_t best) const {
    std::vector<PrefixWalk> priced;
    double seconds = 0.0;
    for (const PrefixCandidate& c : walks) {
        priced.push_back(c.walk);
        seconds += c.seconds;
    }
    return gain_->split(scan_.level, priced, best) - rates_.split * seconds;
}

// Walks the batch level by level, each level's prefixes in ascending order.
void LevelSearchRun::walk_batch(const std::vector<PrefixCandidate>& walks) {
    // Sort the walks by their level into into a map then walk each level. The order does not really
    //  matter here.
    std::map<int, std::vector<size_t>> by_level;
    for (const PrefixCandidate& c : walks) by_level[c.walk.to].push_back(c.walk.prefix);
    for (auto& [level, to_walk] : by_level) {
        std::sort(to_walk.begin(), to_walk.end());
        walk_prefixes(level, to_walk);
    }
}

}  // namespace

void search_levels(Search& search) {
    LevelSearchRun run(search);
    run.scan_until_answer();
    run.split_until_answer();
    if (!run.answered()) return;
    run.walk_while_worth_it();
    run.walk_to_certificate();
}

}  // namespace quicksynth
