// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/stopping_model.hpp"

#include "quicksynth/enumerate_lattice/search_region.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>

namespace quicksynth {

std::vector<int> stopping_extra_scales(int prefix_scale) {
    std::vector<int> out;
    for (int k = std::max(2, prefix_scale + 1); k <= 3; ++k) out.push_back(k);
    return out;
}

std::array<double, 3> split_coverage(const GateSet& gateset, const Price& price, int k,
                                     int64_t prefixes) {
    if (gateset.step == 1) {
        // Keyed by (t, q, k, prefixes) with (t, q) reduced; multiples order
        // prefixes alike. Study sets: radius 6 (k = 2), 7 (k = 3). First-stage
        // sets from larger balls: k = 3 radius 10 at (2, 3); k = 2 below 1e-7
        // radius 7 at (1, 3), 10 at (2, 3).
        using Set = std::tuple<int64_t, int64_t, int, int64_t>;
        // clang-format off
        static const std::map<Set, std::array<double, 3>> kMeasured{
            {{1, 1, 2, 240}, {0.4838, 0.5162, 0.0}},
            {{1, 1, 3, 600}, {0.1721, 0.5973, 0.0127}},
            {{1, 3, 2, 128}, {0.4349, 0.5310, 0.0}},
            {{1, 3, 2, 176}, {0.4368, 0.5613, 0.0}},
            {{1, 3, 3, 600}, {0.2637, 0.6184, 0.0126}},
            {{2, 3, 2, 48}, {0.4813, 0.4475, 0.0}},
            {{2, 3, 2, 240}, {0.6446, 0.3554, 0.0}},
            {{2, 3, 3, 32}, {0.0, 0.1969, 0.0179}},
            {{2, 3, 3, 600}, {0.2734, 0.6227, 0.0065}},
        };
        // clang-format on
        const int64_t g = std::gcd(price.t, price.q);
        const auto it = kMeasured.find(Set{price.t / g, price.q / g, k, prefixes});
        if (it != kMeasured.end()) return it->second;
    } else if (k >= 2 && k <= 4 && prefixes >= (int64_t{24} << (2 * (k - 2)))) {
        // Clifford+T deep optima (cost 2K - 3) split after 2k - 1 syllables at
        // offset 0. The 24, 96, 384 cheapest prefixes of scales 2, 3, 4
        // (radius 6, 6, 8) contain all such prefixes.
        return {1.0, 0.0, 0.0};
    }
    static const std::array<std::array<double, 3>, 2> kFallback{
        {{0.45, 0.5, 0.0}, {0.2, 0.6, 0.01}}};
    return kFallback[k <= 2 ? 0 : 1];
}

StoppingModel::StoppingModel(const GateSet& gateset, const Price& price, double epsilon, int start)
    : counts_(level_counts(gateset, price, start + model_span(gateset))),
      levels_(levels_per_scale(gateset)),
      start_(start),
      groups_(model_span(gateset) + 1),
      mu_(ball_measure(epsilon)) {}

double StoppingModel::mean_hits(int g, int64_t c) const {
    if (c < 0 || g < 0 || g >= groups_) return 0.0;
    // group 0: the levels of scales <= s; group g: those of scale s + g
    const int hi = levels_ * (start_ + g);
    const int lo = g == 0 ? -1 : hi - levels_;
    return mu_ * count_range(*counts_, lo, hi, static_cast<size_t>(std::min(c, cost_cap())));
}

double StoppingModel::saving(int K, int64_t best) const {
    const int g = std::max(K - start_ + 1, 0);
    if (g >= groups_) return 0.0;
    return expected_saving(best, cost_cap(), [&](int64_t c) { return mean_hits(g, c); });
}

double StoppingModel::split_intensity(int Kc, const std::array<double, 3>& phi, int64_t c,
                                      int last_full) const {
    double lambda = 0.0;
    for (int j = 0; j < 3; ++j)
        if (Kc - j > last_full)
            lambda += phi[static_cast<size_t>(j)] * mean_hits(Kc - j - start_, c);
    return lambda;
}

double StoppingModel::split_saving(int Kc, const std::array<double, 3>& phi, int64_t best,
                                   int last_full) const {
    return expected_saving(best, cost_cap(),
                           [&](int64_t c) { return split_intensity(Kc, phi, c, last_full); });
}

double StoppingModel::split_p_cheaper(int Kc, const std::array<double, 3>& phi, int64_t best,
                                      int last_full) const {
    // mean_hits holds the costs past the cap at the cap's
    return -std::expm1(-split_intensity(Kc, phi, best - 1, last_full));
}

}  // namespace quicksynth
