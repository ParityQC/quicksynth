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
#include "quicksynth/search_scales/stopping_model.hpp"
#include "quicksynth/search_scales/time_model.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"
#include "quicksynth/support/host.hpp"

#include <optional>
#include <string>

namespace quicksynth {

int prefix_scale_for(double epsilon, const GateSet& gateset) {
    if (epsilon >= kDeepEpsilon) return 2;
    if (gateset.step == 1) return 3;
    return epsilon >= kDeeperEpsilon ? 4 : 6;
}

double split_budget_for(double epsilon) {
    return epsilon >= kDeepEpsilon ? kSplitPointBudget : 3e8;
}

std::vector<int> split_scales(const StageSettings& stage, int scale) {
    return stage.fallback_scales ? prefix_scales(scale) : std::vector<int>{scale};
}

namespace {

// Whether `stage` runs the model rule at `epsilon`: asked for, and the price has a model.
bool model_rule(const StageSettings& stage, double epsilon) {
    return stage.scan.stopping_rule == StoppingRule::model &&
           has_census(stage.gateset, stage.price, epsilon);
}

}  // namespace

PrefixSetList stage_prefix_sets(const StageSettings& stage, double epsilon, const CostBall& ball,
                                const CostBall* stopping_ball) {
    const int prefix_scale =
        stage.prefix_scale ? *stage.prefix_scale : prefix_scale_for(epsilon, stage.gateset);
    PrefixSetList sets = ball.prefix_sets(split_scales(stage, prefix_scale), stage.max_prefixes);
    const std::vector<int> more = stopping_extra_scales(prefix_scale);
    if (model_rule(stage, epsilon) && !more.empty()) {
        const PrefixSetList& extra =
            (stopping_ball ? *stopping_ball : ball).prefix_sets(more, stage.max_prefixes);
        sets.insert(sets.end(), extra.begin(), extra.end());
    }
    return sets;
}

SearchSettings stage_search(const StageSettings& stage, double epsilon, const CostBall* ball,
                            const CostBall* stopping_ball) {
    const GateSet& gateset = stage.gateset;
    SearchSettings out;
    out.epsilon = epsilon;
    out.gateset = gateset;
    out.price = stage.price;
    out.threads = stage.threads;
    out.incumbent = stage.scan.incumbent;
    // The rule: the model rule where asked for and the price has a model, else the level
    // search on finer levels of Clifford+sqrt(T) with a rate, else the fixed rule. Search
    // runs the level search's finer levels under the fixed rule where the price has no census.
    const bool model = model_rule(stage, epsilon);
    out.levels = stage.scan.fine_levels && !model ? levels_per_scale(gateset) : 1;
    const std::optional<double> level_rate =
        stage.level_search ? (stage.level_search_rate ? stage.level_search_rate : stage.scan.rate)
                           : std::nullopt;
    if (model)
        out.rule = SearchRule::model;
    else if (level_rate && out.levels > 1 && gateset.step == 1)
        out.rule = SearchRule::levels;
    else
        out.rule = SearchRule::fixed;

    out.scan.point_budget = stage.scan.point_budget;
    out.scan.rate = stage.scan.rate;
    out.scan.throughput =
        stage.scan.throughput ? *stage.scan.throughput : reference_throughput(gateset);
    out.scan.extra_levels =
        stage.scan.extra_levels ? *stage.scan.extra_levels : out.levels * stage.scan.extra_scales;

    if (ball) out.split.sets = stage_prefix_sets(stage, epsilon, *ball, stopping_ball);
    out.split.point_budget = stage.split_budget ? *stage.split_budget : split_budget_for(epsilon);
    out.split.rate = stage.split_rate;
    out.split.partial = stage.split_partial;
    out.split.levels =
        stage.split_levels ? *stage.split_levels : out.levels * (kFixedSplitScales - 1) + 1;
    out.split.below = stage.split_below;

    out.level_search.rate = level_rate.value_or(0.0);
    out.level_search.skip_setup_levels = stage.skip_setup_levels;
    return out;
}

std::vector<Stage> stages(double epsilon, const StageSettings& first) {
    const GateSet& gateset = first.gateset;
    const int base = prefix_scale_for(epsilon, gateset);
    const int top = gateset.step != 1 && base >= 4 ? base + 1 : 4;
    StageSettings later = first;
    // synthesise runs their scan, then their split: the fixed rule
    later.scan.stopping_rule = StoppingRule::fixed;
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
    const bool deeper = gateset.step != 1 && base > 4;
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
