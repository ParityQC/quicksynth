// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/level_gain.hpp"

#include "quicksynth/search_scales/census.hpp"
#include "quicksynth/search_scales/stopping_model.hpp"
#include "quicksynth/support/lru.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

namespace quicksynth {

namespace {

using LevelCounts = std::vector<std::vector<double>>;

// Census by level to scale `kmax`, cumulative over levels and costs: [l][c] counts
// the gates of level <= l and cost <= c (with `first_syllable`, the remainders that
// start with a connector and that syllable type). Cached (LRU of 24); thread-safe.
std::shared_ptr<const LevelCounts> level_counts(const GateSet& gateset, const Price& price,
                                                int kmax,
                                                std::optional<int> first_syllable = std::nullopt) {
    using Key = std::tuple<int, int64_t, int64_t, int, int>;
    static std::mutex mutex;
    static Lru<Key, std::shared_ptr<const LevelCounts>> cache(24);
    const Key key{gateset.step, price.t, gateset.step == 1 ? price.q : 1, kmax,
                  first_syllable.value_or(-1)};
    std::lock_guard<std::mutex> lock(mutex);
    if (auto* hit = cache.find(key)) return *hit;
    const Census census(gateset, price, kmax, CensusDepth::level, first_syllable);
    const size_t costs = static_cast<size_t>(census.cost_cap()) + 1;
    auto counts = std::make_shared<LevelCounts>(static_cast<size_t>(census.depths()),
                                                std::vector<double>(costs, 0.0));
    for (int l = 0; l < census.depths(); ++l) {
        std::vector<double>& row = (*counts)[static_cast<size_t>(l)];
        double below = 0.0;  // this level, cost <= c
        for (size_t c = 0; c < costs; ++c) {
            below += census.count(l, static_cast<int64_t>(c));
            row[c] = below + (l > 0 ? (*counts)[static_cast<size_t>(l) - 1][c] : 0.0);
        }
    }
    cache.put(key, counts);
    return counts;
}

// Gates of levels (lo, hi] and cost <= c in cumulative `counts`.
double count_range(const LevelCounts& counts, int lo, int hi, size_t c) {
    hi = std::min(hi, static_cast<int>(counts.size()) - 1);
    if (lo >= hi) return 0.0;
    const double below = lo >= 0 ? counts[static_cast<size_t>(lo)][c] : 0.0;
    return counts[static_cast<size_t>(hi)][c] - below;
}

}  // namespace

CensusGain::CensusGain(const GateSet& gateset, const Price& price, double epsilon, int start,
                       const PrefixSet* split)
    : counts_(level_counts(gateset, price, start + model_span(gateset))),
      mu_(ball_measure(epsilon)) {
    if (!split) return;
    const int kmax = start + model_span(gateset);
    for (size_t type = 0; type < 2; ++type)
        remainder_counts_[type] = level_counts(gateset, price, kmax, static_cast<int>(type));
    const bool sqrt_t = gateset.step == 1;
    offset_ = (sqrt_t ? 4 : 2) * split->scale;
    std::map<std::tuple<int64_t, int, bool, bool>, int> shapes;
    for (const auto& prefix : split->prefixes) {
        const PrefixForm& form = prefix.form;
        const auto weight = [&](int type) { return syllable_exponent(sqrt_t, type); };
        const int shift =
            form.n_t * weight(0) + form.n_q * weight(1) - (form.bare_first ? weight(*form.bare_first) : 0);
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

template <class Intensity>
double CensusGain::saving(int64_t best, const Intensity& at) const {
    const size_t last = counts_->front().size() - 1;
    double total = 0.0;
    for (int64_t c = 0; c < best; ++c)
        total -= std::expm1(-at(std::min(static_cast<size_t>(c), last)));
    return total;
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
    return saving(best, [&](size_t c) {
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
    return saving(best, [&](size_t c) {
        double v = 0.0;
        // remainders the walk newly reaches whose U lies past the scan's levels
        for (const PrefixWalk& w : walks) {
            const Prefix& p = prefixes_[w.prefix];
            v += reached(p, std::max(w.from - offset_, cov - p.shift), w.to - offset_, c);
        }
        return v;
    });
}

double DecayGain::reached(int l) const {
    const double o = std::max(0, l - first_);
    return kDecayFirstSaving * (1.0 - std::pow(kDecayPerLevel, o)) / (1.0 - kDecayPerLevel);
}

double DecayGain::scan(int cov, int a, const std::vector<int>& depths, int64_t best) const {
    double gain = reached(a) - reached(cov);
    // the split walks every prefix together, so their depths are equal
    const int scov = depths.empty() ? cov : depths.front();
    if (scov > cov) gain -= kDecaySplitCoverage * (reached(std::min(a, scov)) - reached(cov));
    return static_cast<double>(best) * gain;
}

double DecayGain::split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const {
    if (walks.empty()) return 0.0;
    // the walks share one level; each prefix saves its share of it
    const PrefixWalk& w = walks.front();
    const double share = static_cast<double>(walks.size()) / static_cast<double>(prefixes_);
    return static_cast<double>(best) * kDecaySplitCoverage *
           (reached(w.to) - reached(std::max(cov, w.from))) * share;
}

std::unique_ptr<LevelGain> level_gain(const GateSet& gateset, const Price& price, double epsilon,
                                      const Unitary& V, int start, int first_answer_level,
                                      const PrefixSet* split) {
    if (stopping_fallback(V) || !has_stopping_model(gateset, price, start))
        return std::make_unique<DecayGain>(first_answer_level, split ? split->prefixes.size() : 0);
    return std::make_unique<CensusGain>(gateset, price, epsilon, start, split);
}

}  // namespace quicksynth
