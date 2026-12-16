// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/data_structures/prefix_sets.hpp"

#include "quicksynth/support/host.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace quicksynth {

PrefixSet::PrefixSet(const CostBall& ball, int scale, const std::vector<BallPosition>& positions)
    : scale(scale) {
    for (const auto& [cost, at] : positions) {
        const CyclotomicMatrix e = ball.element(cost, at);
        if (e.denominator_exponent != scale)
            throw std::logic_error("prefixes: a coset's scale is stale");
        prefixes.push_back({e, dagger(matrix_unitary(e)), PrefixForm{}});
    }
    std::map<BallPosition, size_t> index;
    for (size_t i = 0; i < positions.size(); ++i) index[positions[i]] = i;
    for (size_t i = 0; i < positions.size(); ++i) {
        const auto [cost, at] = positions[i];
        const std::vector<CostBall::Syllable> syllables = ball.syllables(cost, at);
        PrefixForm& form = prefixes[i].form;
        form.cost = cost;
        for (const CostBall::Syllable& s : syllables) ++(s.type == 0 ? form.n_t : form.n_q);
        if (!syllables.empty() && syllables.front().bare) form.bare_first = syllables.front().type;
        const std::optional<BallPosition> parent = ball.parent(cost, at);
        if (parent && index.count(*parent))
            prefixes[index.at(*parent)].form.extended[static_cast<size_t>(syllables.back().type)] =
                true;
    }
}

std::vector<int> prefix_scales(int scale) {
    std::vector<int> scales{scale};
    for (int k = scale - 1; k > 0; --k) scales.push_back(k);
    return scales;
}

std::vector<PrefixSet> collect_prefixes(const CostBall& ball, const std::vector<int>& scales,
                                        std::optional<int64_t> cap) {
    const std::set<int> wanted(scales.begin(), scales.end());
    std::vector<std::vector<BallPosition>> positions(wanted.size());
    const auto slot = [&](int scale) {
        return static_cast<size_t>(std::distance(wanted.begin(), wanted.find(scale)));
    };
    for (int c = 0; c <= ball.radius(); ++c) {
        poll_interrupt();
        const Level& level = ball.level(c);
        for (size_t i = 0; i < level.size(); ++i) {
            const int scale = level.sqrt2_exponent[i];
            if (wanted.count(scale) == 0) continue;
            positions[slot(scale)].emplace_back(c, static_cast<int>(i));
        }
        if (cap && std::all_of(positions.begin(), positions.end(), [&](const auto& p) {
                return static_cast<int64_t>(p.size()) >= *cap;
            }))
            break;
    }
    std::vector<PrefixSet> out;
    for (int scale : scales) {
        std::vector<BallPosition> at = positions[slot(scale)];
        if (cap && static_cast<int64_t>(at.size()) > *cap) at.resize(static_cast<size_t>(*cap));
        out.emplace_back(ball, scale, at);
    }
    return out;
}

}  // namespace quicksynth
