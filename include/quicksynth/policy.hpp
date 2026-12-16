// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Constants, stage settings and escalation stages of the one-call synthesis.
//
// A stage is what QuickSynth chooses for one search: its stopping rule, budgets, rates
// and prefix sets (StageSettings). stage_search() resolves it into the search's settings
// (search_scales/search.hpp), where every default is applied in one place.
#pragma once

#include "quicksynth/search_scales/search.hpp"
#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/cost_ball.hpp"
#include "quicksynth/data_structures/gate_set.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace quicksynth {

// Double-precision distances err by about 1e-16, so the searches run
// at epsilon minus this, and the final check of an answer at epsilon minus
// kDistanceError (5e-16, distance.hpp). It must exceed kDistanceError, or
// the check rejects search hits (static_assert in synthesise.cpp).
constexpr double kEpsilonMargin = 1e-15;
constexpr int kPrefixRadius = 6;  // split prefix ball radius down to 1e-7
// Last stage's split budget on Clifford+T below kDeeperEpsilon: composite scale
// 45 takes 4.1e9 points at 1e-9 and 1.3e10 at 1.47e-9.
constexpr double kDeeperLastBudget = 1.5e10;

// The stopping rule asked for: fixed (fixed_rule.hpp) or model (model_rule.hpp). QuickSynth
// uses the fixed stopping rule by default; with stopping_rule = model its first stage uses
// the model rule and later stages the fixed one.
enum class StoppingRule { fixed, model };

// Rate rule threshold, magic states saved per second of compile time.
constexpr double kDefaultRate = 0.3;

// Fast setting: the rate rule at this threshold in the scan and the split, so no
// walk past the first answer is predicted to take over kScaleSaving x best / kFastRate
// seconds (about 1 s at cost 50).
constexpr double kFastRate = 3.0;

// Fast setting with finer levels on Clifford+sqrt(T): the level search's rate (level
// gain over walk_seconds), fine_fast_rate(epsilon). Chosen for the per-prefix split
// against the level-wide split's fast setting on 200 Haar targets:
// - kFineFastRate: at (1, 3), within 0.1 T of its mean cost at every epsilon below 1e-5
//   of 31 from 1e-5 to 1e-8, in 0.40x its CPU time; at (2, 5), 0.27 T above it from
//   6.8e-6 to 1e-7, in 0.89x.
// - kFineFastDipRate from kFineFastDipFrom up to kFineFastDipTo, where the scan's walk
//   budget lets it answer first at a dearer level and the level-wide split walked more
//   past its first answer.
// - kFineFastScanOnlyRate from kFineFastScanOnlyFrom (kSplitBelow) up, where the split
//   does not walk past the first answer: at 13 epsilon from 1e-3 to 1e-5 and four
//   prices, 0.15 T above its mean cost (0.22 T at (2, 5), 0.25 T at (1, 3)) in 0.61x
//   its CPU time, a middle ground: 35 is 0.21 T above in 0.54x, 10 0.05 T in 0.82x.
constexpr double kFineFastRate = 35.0;
constexpr double kFineFastDipRate = 15.0;
constexpr double kFineFastDipFrom = 4e-8;
constexpr double kFineFastDipTo = 1e-7;
constexpr double kFineFastScanOnlyRate = 24.0;
constexpr double kFineFastScanOnlyFrom = 1e-5;

constexpr double fine_fast_rate(double epsilon) {
    if (epsilon >= kFineFastScanOnlyFrom) return kFineFastScanOnlyRate;
    if (epsilon >= kFineFastDipFrom && epsilon < kFineFastDipTo) return kFineFastDipRate;
    return kFineFastRate;
}

// Finer levels without fast: the level search's rate. Chosen for the per-prefix split on
// 40 Haar targets at 1e-6, 1e-7 and 1e-8: the mean cost of the level-wide split at
// 0.2 (which was 0.3 below whole scales at kDefaultRate, at 0.7x their CPU time), in
// 34% less CPU time.
constexpr double kFineDefaultRate = 0.3;

// Scales the fixed rule's scan walks after its first hit.
constexpr int kExtraScales = 2;

// The fixed rule splits below this epsilon, or when the scan finds nothing.
constexpr double kSplitBelow = 1e-5;
// Prefixes per prefix scale: the cheapest of the scale.
constexpr int64_t kMaxPrefixes = 600;

// Below this epsilon the split uses prefix scale 3 or 4, a 3e8 budget and a
// prefix ball of kMaxPrefixes prefixes (split_radius).
constexpr double kDeepEpsilon = 1e-7;

// Below this epsilon Clifford+T splits at prefix scale 6 with every coset of
// that scale (split_radius, no max_prefixes cap). A composite scale K costs
// 3 est(K) / 4^k points with all 1.5 4^k cosets of scale k. The first answer
// lies ~5 scales (10 T) deeper per decade; a fixed budget and prefix scale
// reach ~2.5 scales deeper, so scale 4 at 3e8 stops short below 1e-8.
constexpr double kDeeperEpsilon = 1e-8;

// Returns the prefix scale: 2 for epsilon >= kDeepEpsilon, else 3 on
// Clifford+sqrt(T) and 4 on Clifford+T. Scale k shrinks the remainder region by
// 2^(deg k) but needs ~16^k (sqrt(T)) or ~4^k (T) prefixes. Empirical
// thresholds. Clifford+T below kDeeperEpsilon: 6.
int prefix_scale_for(double epsilon, const GateSet& gateset);

// Returns the split's point budget: 3e7 for epsilon >= kDeepEpsilon, else 3e8.
// Below kDeepEpsilon the box is held at its minimum half-thickness, so 3e7 stops
// short of the first hit on most targets. Empirical.
double split_budget_for(double epsilon);

// What QuickSynth chooses for one stage's search; stage_search() applies the defaults.
struct StageSettings {
    GateSet gateset = GateSet::sqrt_t();
    Price price;
    int threads = 1;
    struct Scan {
        int extra_scales = kExtraScales;     // fixed rule: scales walked after the first hit
        double point_budget = kPointBudget;  // max estimated points per class walk
        // rate rule, magic states per second; none: off
        std::optional<double> rate = kDefaultRate;
        // fixed rule: estimated points per second; none: reference_throughput.
        // The model rule uses time_model instead.
        std::optional<double> throughput;
        // model: the model rule where the price has a model (has_stopping_model)
        StoppingRule stopping_rule = StoppingRule::fixed;
        // fixed rule: walk finer levels (SearchRegion::first_level), L per scale
        bool fine_levels = false;
        std::optional<int> extra_levels;  // levels past the first hit; none: L extra_scales
        // cost to beat: the scan and the split stop where the scale bound reaches it,
        // uncertified
        std::optional<int64_t> incumbent;
    } scan;
    std::optional<int> prefix_scale;     // none: prefix_scale_for(epsilon)
    std::optional<double> split_budget;  // split point budget; none: split_budget_for
    std::optional<int64_t> max_prefixes = kMaxPrefixes;  // per scale; none: no cap
    // false: no shallower fallback sets. They serve targets near a Clifford,
    // and with no cap each would walk up to split_budget per composite scale.
    bool fallback_scales = true;
    // fixed rule: split below this epsilon; level search: split after a scan answer only
    // below it; model rule: below it walk the first composite scale regardless
    double split_below = kSplitBelow;
    // fixed rule: the split's rate rule (fixed_rule.hpp); none: kFixedSplitScales
    std::optional<double> split_rate;
    bool split_partial = false;  // SearchSettings::Split::partial
    // finer levels (scan.fine_levels): composite levels walked from the first
    // hit; none: L (kFixedSplitScales - 1) + 1, the same depth
    std::optional<int> split_levels;
    // finer levels on Clifford+sqrt(T): the level search at level_search_rate (none:
    // scan.rate; neither: the fixed rule); false: the fixed rule
    bool level_search = true;
    std::optional<double> level_search_rate;
    bool skip_setup_levels = true;  // SearchSettings::LevelSearch
};

// The split's prefix scales: prefix_scales(scale), or `scale` alone without
// fallback_scales.
std::vector<int> split_scales(const StageSettings& stage, int scale);

// The split's prefix sets of `stage` at `epsilon` from `ball`: the max_prefixes cheapest of
// the prefix scale, then, with fallback_scales, every shallower scale. The model rule also
// takes stopping_extra_scales sets from `stopping_ball` (null: `ball`).
PrefixSetList stage_prefix_sets(const StageSettings& stage, double epsilon, const CostBall& ball,
                                const CostBall* stopping_ball = nullptr);

// The search of `stage` at `epsilon`, with the prefix sets from `ball` (null: the scan
// alone, or the sets given later, Search::set_prefix_sets).
SearchSettings stage_search(const StageSettings& stage, double epsilon, const CostBall* ball,
                            const CostBall* stopping_ball = nullptr);

// One stage's settings; `changes` is its diff from stage 1 as a Python dict,
// printed under verbose.
struct Stage {
    StageSettings settings;
    std::string changes;
};

// Returns the escalation stages; `first` is stage 1.
// 1. QuickSynth defaults.
// 2. Each deeper prefix scale up to 4 (on Clifford+T below 1e-7 one past the
//    split's: 5, or 7 below kDeeperEpsilon), split budget 3e8. Near a Clifford
//    the low scales hold no answer.
// 3. Default prefix scale, split budget 3e9, scan budget 1e9. Clifford+T below
//    kDeeperEpsilon: prefix scale 8 (98304 cosets), split budget kDeeperLastBudget.
// Stages 2+ use the fixed rule (no level search), the default point budget and no prefix cap.
std::vector<Stage> stages(double epsilon, const StageSettings& first);

}  // namespace quicksynth
