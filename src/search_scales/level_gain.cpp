// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/level_gain.hpp"

#include "quicksynth/data_structures/su2.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <tuple>
#include <utility>

namespace quicksynth {

CensusGain::CensusGain(const GateSet& gateset, const Price& price, double epsilon, int start,
                       const PrefixSet* split)
    : counts_(level_counts(gateset, price, start + model_span(gateset))),
      mu_(ball_measure(epsilon)) {
    if (!split) return;
    const int kmax = start + model_span(gateset);
    for (size_t type = 0; type < 2; ++type)
        remainder_counts_[type] = level_counts(gateset, price, kmax, static_cast<int>(type));
    const bool sqrt_t = gateset.is_clifford_sqrt_t();
    offset_ = (sqrt_t ? 4 : 2) * split->scale;
    std::map<std::tuple<int64_t, int, bool, bool>, int> shapes;
    for (const auto& prefix : split->prefixes) {
        const PrefixForm& form = prefix.form;
        const auto weight = [&](int type) { return syllable_exponent(sqrt_t, type); };
        const int shift = form.n_t * weight(0) + form.n_q * weight(1) -
                          (form.bare_first ? weight(*form.bare_first) : 0);
        const std::array<bool, 2> first{!form.extended[0], !form.extended[1]};
        const auto key = std::make_tuple(form.cost, shift, first[0], first[1]);
        const int shape = shapes.emplace(key, static_cast<int>(shapes.size())).first->second;
        prefixes_.push_back({form.cost, shift, first, shape});
    }
}

double CensusGain::intensity(int lo, int hi, size_t c) const {
    return mu_ * count_range(*counts_, lo, hi, c);
}

// This is the expected number of hits among the composites P·R that p finds first, with R of levels
// (lo, hi] and cost(P·R) ≤ c.
double CensusGain::reached(const Prefix& p, int lo, int hi, size_t c) const {
    if (static_cast<int64_t>(c) < p.cost) return 0.0;
    const size_t rest = c - static_cast<size_t>(p.cost);
    double n = 0.0;
    for (size_t type = 0; type < 2; ++type)
        if (p.first[type]) n += count_range(*remainder_counts_[type], lo, hi, rest);
    return mu_ * n;
}

double CensusGain::scan(int cov, int a, const std::vector<int>& depths, int64_t best) const {
    // prefixes of one shape at one depth reach the same gates: (shape, depth) ->
    // (a prefix, their number)
    std::map<std::pair<int, int>, std::pair<const Prefix*, int>> alike;
    for (size_t i = 0; i < depths.size(); ++i) {
        auto& [prefix, count] = alike[{prefixes_[i].shape, depths[i]}];
        prefix = &prefixes_[i];
        ++count;
    }
    return expected_saving(best, cost_cap(), [&](int64_t cost) {
        const size_t c = static_cast<size_t>(cost);
        double v = intensity(cov, a, c);
        // less the gates P R the prefixes reached: level(R) <= depth - L k
        for (const auto& [key, group] : alike) {
            const Prefix& p = *group.first;
            v -= group.second *
                 reached(p, cov - p.shift, std::min(a - p.shift, key.second - offset_), c);
        }
        return std::max(v, 0.0);
    });
}

double CensusGain::split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const {
    return expected_saving(best, cost_cap(), [&](int64_t cost) {
        const size_t c = static_cast<size_t>(cost);
        double v = 0.0;
        // remainders the walk newly reaches whose U lies past the scan's levels
        for (const PrefixWalk& w : walks) {
            const Prefix& p = prefixes_[w.prefix];
            v += reached(p, std::max(w.from - offset_, cov - p.shift), w.to - offset_, c);
        }
        return v;
    });
}

}  // namespace quicksynth
