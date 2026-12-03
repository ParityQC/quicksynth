// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// One stage's search around one target: the scale scan and the prefix split.
//
// A Search walks levels and records what it finds; it decides nothing. The rules decide
// which level to walk next and when to stop: the fixed rule (fixed_rule.hpp), the model rule
// (model_rule.hpp) and the level search (level_search.hpp). run_search() runs a stage: the scan,
// then the split unless the scan settled the answer, or the level search, which interleaves
// them.
//
// The scan walks every determinant class of each level from the first that can hold an
// element within epsilon [paper: alg:synth]. The split factors an element U of scale K as
// P R, with P of scale k from a prefix set and R of scale K - k; since d(R, P^-1 V) = d(U, V),
// R is enumerated around the rotated target in a region 2^(deg k) times smaller. U need not
// factor through a prefix of the set's scale, so each composite is checked against epsilon.
// Levels are whole scales, or L per scale with finer levels (SearchRegion::first_level).
#pragma once

#include "quicksynth/search_scales/stopping_model.hpp"
#include "quicksynth/enumerate_lattice/enumerator.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"
#include "quicksynth/data_structures/su2.hpp"
#include "quicksynth/support/diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace quicksynth {

// The scan's point budget: estimated points per class walk.
constexpr double kPointBudget = 3e6;
// The split's point budget: estimated points per composite level, walks x est(K - k), split
// into per-walk leaf caps.
constexpr double kSplitPointBudget = 3e7;
// Minimum transform-cache size of the split; each prefix is a separate target and set-up.
constexpr int64_t kSplitTransformCache = 8192;
// Termination guard, not a setting: no budget reaches this many scales past the first.
constexpr int kSplitScaleGuard = 64;

// The rule that decides a search's walks.
enum class SearchRule { fixed, model, levels };

// One stage's search, every default resolved (stage_search, policy.hpp).
struct SearchSettings {
    double epsilon = 0.0;
    GateSet gateset = GateSet::sqrt_t();
    Price price;
    int threads = 1;
    // model: requires has_stopping_model(gateset, price, epsilon), else the fixed rule
    SearchRule rule = SearchRule::fixed;
    int levels = 1;  // levels per scale; 1: whole scales
    // cost to beat: the scan and the split stop where the scale bound reaches it
    std::optional<int64_t> incumbent;
    struct Scan {
        double point_budget = kPointBudget;
        // rate rule, magic states per predicted second; none: off
        std::optional<double> rate;
        double throughput = 0.0;  // the fixed rule's rate rule: estimated points per second
        int extra_levels = 0;     // fixed rule: levels walked past the first hit
    } scan;
    struct Split {
        // the prefix sets: tried in order by the fixed rule and the level search, chosen
        // by value by the model rule; none: no split
        PrefixSetList sets;
        double point_budget = kSplitPointBudget;
        // the fixed rule's rate rule, magic states per predicted second; none: off
        std::optional<double> rate;
        // rate rule: a level over its allowance is walked on the cheapest prefixes the
        // allowance covers, then the split stops; false: not walked
        bool partial = false;
        int levels = 1;  // fixed rule: composite levels walked from the first hit
        // with a scan answer the fixed rule and the level search split only below this
        // epsilon; below it the model rule walks its first composite scale regardless
        double below = 0.0;
    } split;
    struct LevelSearch {
        double rate = 0.0;  // magic states per predicted second; LevelGain::rates splits it
        // before the first answer, leave out a level whose set-ups take longer than its
        // walks (level_search.hpp)
        bool skip_setup_levels = true;
    } level_search;
};

// Called after each scan walk with the level's estimated points per class.
using ScanProgress = std::function<void(const Enumerator::Result&, double)>;

// What the scan has walked.
struct ScanState {
    std::optional<Enumerator::Hit> best;  // the first of the cheapest hits
    std::optional<int> first_hit_scale, first_hit_level;
    std::optional<int> last_full_scale;  // the deepest scale walked in full
    std::optional<int> last_level;
    bool certified = false;          // the scale bound reached the answer
    bool incumbent_reached = false;  // stopped where the scale bound reached the incumbent
    double lower_bound = 0.0;        // on the optimum, from the last full scale
    double estimated_points = 0.0;
    std::vector<int> scales;  // the scale of every walk
};

// A composite level of a prefix set: its remainder level, the walks over every prefix and
// the estimated points per walk.
struct SplitLevel {
    LatticeLevel remainder;
    double walks = 0.0;
    double est = 0.0;
};

// What a search found: the cheaper answer (the scan's on a tie), the summary and its walks
// in the order walked.
struct SearchResult {
    std::optional<Enumerator::Hit> best;
    SearchSummary summary;
    std::vector<SearchLog> log;
};

class Search {
  public:
    Search(SearchSettings settings, const Unitary& V, ScanProgress progress = {});

    const SearchSettings& settings() const { return settings_; }
    const Unitary& target() const { return V_; }
    // The scan's enumerator: its estimates, region and first scale.
    const Enumerator& lattice() const { return scan_enumerator_; }
    // The model rule's model; null under the other rules.
    const StoppingModel* model() const { return model_.get(); }
    // The first level that can hold an element within epsilon.
    int first_level() const;

    // --- the scan
    // Walks both determinant classes of level l.
    void walk_scan(int l);
    const ScanState& scan() const { return scan_; }
    // Lower bound on the cost of scale K and deeper: the model rule's integer bound, else
    // the fixed one (scale_bound.hpp).
    double scan_bound(int K) const;
    // Stops the scan before scale K where its bound reaches the best cost (certified) or the
    // incumbent (incumbent_reached); returns whether it did.
    bool stop_scan_at(int K);
    // The lower bound and certificate from the last full scale; repeatable.
    void conclude_scan();

    // --- the split
    // Gives the split its prefix sets where the settings left them out, so that the scan
    // can run first and the prefix ball be built only for a split (split_wanted).
    void set_prefix_sets(PrefixSetList sets);
    // Records that the split ran, though it may walk nothing.
    void start_split() { split_ran_ = true; }
    size_t prefix_sets() const { return settings_.split.sets.size(); }
    const PrefixSet& prefix_set(size_t set) const { return *settings_.split.sets[set]; }
    // Composite level l of a set; none below its prefix scale.
    std::optional<SplitLevel> split_level(size_t set, int l) const;
    // Walks composite level l of a set on `prefixes` (indices into it), each walk
    // capped at its share of the point budget over every prefix. Returns whether it found an
    // element within epsilon.
    bool walk_split(size_t set, int l, const std::vector<size_t>& prefixes);
    const std::optional<Enumerator::Hit>& split_best() const { return split_best_; }

    // The cheaper answer's cost; none without one.
    std::optional<int64_t> best_cost() const;
    // Concludes the scan and returns what the search found.
    SearchResult result();

  private:
    // A prefix set copied into the split's memory and its remainder problems around V.
    struct Remainders {
        std::shared_ptr<const PrefixSet> set;
        std::vector<Enumerator::Problem> problems;
    };
    // Built on the set's first walk.
    const Remainders& remainders(size_t set);
    // Whether the split's answer is the cheaper one; the scan's wins a tie.
    bool split_cheaper() const;
    // Keeps prefix R for each survivor R of a remainder walk within epsilon of V, the cheapest
    // as split_best_. Returns whether any was within epsilon.
    bool keep_split_hits(const CyclotomicMatrix& prefix,
                         const std::vector<CyclotomicMatrix>& remainders);
    // Logs a split walk at `at` of a set of `prefix_scale`.
    void log_split_walk(int prefix_scale, const SplitLevel& at,
                        const std::vector<Enumerator::Survivors>& walks, double seconds);
    // The split's enumerator and remainder slots for settings_.split.sets.
    void prepare_split();

    SearchSettings settings_;
    Unitary V_;
    Vec4 direction_;  // V's SU(2) vector, which composites are measured against
    ScanProgress progress_;
    Enumerator scan_enumerator_;
    std::optional<Enumerator> split_enumerator_;  // with prefix sets
    std::shared_ptr<const StoppingModel> model_;
    Pricer pricer_;
    std::vector<std::optional<Remainders>> remainders_;
    std::vector<SearchLog> log_;
    ScanState scan_;
    std::optional<Enumerator::Hit> split_best_;
    bool split_ran_ = false;
};

// Indices 0..n-1: the n cheapest prefixes of a set.
std::vector<size_t> first_prefixes(size_t n);

// The scan of the model rule, else of the fixed rule. The level search runs only whole
// (run_search).
void scan(Search& search);
// Whether the split runs after the scan: unless the scan settled the answer, certified,
// stopped by the incumbent (every deeper scale costs at least the incumbent), or, under the
// fixed rule, answered at or above split.below.
bool split_wanted(const Search& search);
// The split of the model rule, else of the fixed rule.
void split(Search& search);
// One stage: the level search, or the scan and then, unless it settled the answer, the split.
SearchResult run_search(const SearchSettings& settings, const Unitary& V,
                        ScanProgress progress = {});

}  // namespace quicksynth
