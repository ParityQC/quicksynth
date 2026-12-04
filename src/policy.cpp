// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/policy.hpp"

#include "quicksynth/search_scales/census.hpp"
#include "quicksynth/search_scales/fixed_rule.hpp"
#include "quicksynth/search_scales/time_model.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"
#include "quicksynth/support/host.hpp"

#include <limits>
#include <optional>
#include <string>

namespace quicksynth {

int prefix_scale_for(double epsilon, const GateSet& gateset) {
    if (epsilon >= kDeepEpsilon) return 2;
    if (gateset.is_clifford_sqrt_t()) return 3;
    return epsilon >= kDeeperEpsilon ? 4 : 6;
}

double split_budget_for(double epsilon) {
    return epsilon >= kDeepEpsilon ? kSplitPointBudget : 3e8;
}

std::vector<int> split_scales(const StageSettings& stage, int scale) {
    return stage.fallback_scales ? prefix_scales(scale) : std::vector<int>{scale};
}

namespace {

// Whether `stage` runs the model stopping rule at `epsilon`: asked for, and the price has a
// census.
bool model_rule(const StageSettings& stage, double epsilon) {
    return stage.scan.stopping_rule == StoppingRule::model &&
           has_census(stage.gateset, stage.price, epsilon);
}

}  // namespace

PrefixSetList stage_prefix_sets(const StageSettings& stage, double epsilon, const CostBall& ball) {
    const int prefix_scale =
        stage.prefix_scale ? *stage.prefix_scale : prefix_scale_for(epsilon, stage.gateset);
    return ball.prefix_sets(split_scales(stage, prefix_scale), stage.max_prefixes);
}

SearchSettings stage_search(const StageSettings& stage, double epsilon, const CostBall* ball) {
    const GateSet& gateset = stage.gateset;
    SearchSettings out;
    out.epsilon = epsilon;
    out.gateset = gateset;
    out.price = stage.price;
    out.threads = stage.threads;
    out.incumbent = stage.scan.incumbent;
    // The rule: the level search where the model stopping rule is asked for and the price has a
    // census, or on finer levels of Clifford+sqrt(T) with a rate; else the fixed rule. Search
    // runs the level search's levels under the fixed rule where the price has no census.
    const bool model = model_rule(stage, epsilon);
    out.levels = stage.scan.fine_levels ? levels_per_scale(gateset) : 1;
    const std::optional<double> level_rate =
        model || stage.level_search
            ? (stage.level_search_rate ? stage.level_search_rate : stage.scan.rate)
            : std::nullopt;
    if (model || (level_rate && out.levels > 1 && gateset.is_clifford_sqrt_t()))
        out.rule = SearchRule::levels;
    else
        out.rule = SearchRule::fixed;

    out.scan.point_budget = stage.scan.point_budget;
    out.scan.rate = stage.scan.rate;
    out.scan.throughput =
        stage.scan.throughput ? *stage.scan.throughput : reference_throughput(gateset);
    out.scan.extra_levels =
        stage.scan.extra_levels ? *stage.scan.extra_levels : out.levels * stage.scan.extra_scales;

    if (ball) out.split.sets = stage_prefix_sets(stage, epsilon, *ball);
    out.split.point_budget = stage.split_budget ? *stage.split_budget : split_budget_for(epsilon);
    out.split.rate = stage.split_rate;
    out.split.partial = stage.split_partial;
    out.split.levels =
        stage.split_levels ? *stage.split_levels : out.levels * (kFixedSplitScales - 1) + 1;
    // the model rule values the split after the scan's answer at every epsilon, as the census
    // prices it
    out.split.below = model ? std::numeric_limits<double>::infinity() : stage.split_below;

    out.level_search.rate = level_rate.value_or(0.0);
    out.level_search.skip_setup_levels = stage.skip_setup_levels;
    return out;
}

std::vector<Stage> stages(double epsilon, const StageSettings& first) {
    const GateSet& gateset = first.gateset;
    const int base = prefix_scale_for(epsilon, gateset);
    const int top = gateset.is_clifford_t() && base >= 4 ? base + 1 : 4;
    StageSettings later = first;
    // synthesise runs their scan, then their split: the fixed rule, on whole scales of Clifford+T
    later.scan.stopping_rule = StoppingRule::fixed;
    later.scan.fine_levels = first.scan.fine_levels && gateset.is_clifford_sqrt_t();
    later.level_search = false;
    later.scan.point_budget = kPointBudget;
    later.max_prefixes = std::nullopt;
    std::vector<Stage> out{{first, "{}"}};
    // a change only if stage 1 caps the prefixes
    const std::string uncapped = first.max_prefixes ? "'max_prefixes': None, " : "";
    for (int k = base + 1; k <= top; ++k) {
        Stage stage{later, "{" + uncapped + "'prefix_scale': " + std::to_string(k) +
                               ", 'split_budget': " + float_repr(3e8) + "}"};
        stage.settings.prefix_scale = k;
        stage.settings.split_budget = 3e8;
        out.push_back(stage);
    }
    // Clifford+T below kDeeperEpsilon: the last stage splits one prefix scale
    // past stage 2, at kDeeperLastBudget
    const bool deeper = gateset.is_clifford_t() && base > 4;
    const double last_budget = deeper ? kDeeperLastBudget : 3e9;
    Stage last{later, "{" + uncapped +
                          (deeper ? "'prefix_scale': " + std::to_string(top + 1) + ", " : "") +
                          "'split_budget': " + float_repr(last_budget) +
                          ", 'point_budget': " + float_repr(1e9) + "}"};
    if (deeper) last.settings.prefix_scale = top + 1;
    last.settings.split_budget = last_budget;
    last.settings.scan.point_budget = 1e9;
    out.push_back(last);
    return out;
}

}  // namespace quicksynth
