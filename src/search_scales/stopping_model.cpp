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
#include "quicksynth/search_scales/census.hpp"
#include "quicksynth/support/lru.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>
#include <utility>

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
    : start_(start) {
    const Census census(gateset, price, start + model_span(gateset));
    groups_ = census.max_scale() - start + 1;
    cost_cap_ = census.cost_cap();
    mu_ = ball_measure(epsilon);
    const size_t costs = static_cast<size_t>(cost_cap_) + 1;
    // compute the estimated number of points at a given scale using the census 
    mean_hits_below_.assign(static_cast<size_t>(groups_), std::vector<double>(costs + 1, 0.0));
    for (int g = 0; g < groups_; ++g) {
        std::vector<double>& mean_hits = mean_hits_below_[static_cast<size_t>(g)];
        for (size_t c = 0; c < costs; ++c) {
            double n = 0.0;
            if (g == 0)
                for (int K = 0; K <= start; ++K) n += census.count(K, static_cast<int64_t>(c));
            else
                n = census.count(start + g, static_cast<int64_t>(c));
            mean_hits[c + 1] = mean_hits[c] + n * mu_;
        }
    }
    // compute the probability to find a point cheaper than b: 
    // P(m \leq b) = 1 - exp(-mean_hits_below[g][b]) where , is the cost cost of the cheapest point
    //  in group g
    expected_saving_.assign(mean_hits_below_.size(), std::vector<double>(costs + 1, 0.0));
    for (size_t g = 0; g < mean_hits_below_.size(); ++g)
        for (size_t b = 0; b < costs; ++b)
            expected_saving_[g][b + 1] =
            // note: -expm1(-x) = -(e^-x -1) = 1-e^-x
            expected_saving_[g][b] - std::expm1(-mean_hits_below_[g][b + 1]);
}

int64_t StoppingModel::clamp(int64_t best) const {
    return std::clamp<int64_t>(best, 0, cost_cap_ + 1);
}

double StoppingModel::saving(int K, int64_t best) const {
    const int j = std::max(K - start_ + 1, 0);
    if (j >= groups_) return 0.0;
    return expected_saving_[static_cast<size_t>(j)][static_cast<size_t>(clamp(best))];
}

bool StoppingModel::walk(int K, int64_t best, double rate,
                         const std::function<double(int)>& seconds) const {
    return saving(K, best) > rate * seconds(K + 1);
}

double StoppingModel::split_intensity(int Kc, const std::array<double, 3>& phi, size_t c,
                                      int last_full) const {
    double lambda = 0.0;
    for (int j = 0; j < 3; ++j) {
        const int g = Kc - j - start_;
        if (Kc - j > last_full && g >= 0 && g < groups_)
            lambda += phi[static_cast<size_t>(j)] * mean_hits_below_[static_cast<size_t>(g)][c];
    }
    return lambda;
}

double StoppingModel::split_saving(int Kc, const std::array<double, 3>& phi, int64_t best,
                                   int last_full) const {
    const size_t b = static_cast<size_t>(clamp(best));
    double total = 0.0;
    for (size_t c = 0; c < b; ++c) total -= std::expm1(-split_intensity(Kc, phi, c + 1, last_full));
    return total;
}

double StoppingModel::split_p_cheaper(int Kc, const std::array<double, 3>& phi, int64_t best,
                                      int last_full) const {
    return -std::expm1(-split_intensity(Kc, phi, static_cast<size_t>(clamp(best)), last_full));
}

bool has_stopping_model(const GateSet& gateset, const Price& price, int start) {
    return census_cost_cap(gateset, price, start + model_span(gateset)) <= kMaxModelCosts;
}

bool has_stopping_model(const GateSet& gateset, const Price& price, double epsilon) {
    return has_stopping_model(gateset, price, SearchRegion(epsilon, gateset).first_scale());
}

std::shared_ptr<const StoppingModel> stopping_model(const GateSet& gateset, const Price& price,
                                                    double epsilon, int start) {
    Price priced = price;
    // q is unused on Clifford+T
    if (gateset.step != 1) priced.q = 1;
    using Key = std::tuple<int, int64_t, int64_t, double, int>;
    static std::mutex mutex;
    static Lru<Key, std::shared_ptr<const StoppingModel>> models(32);
    if (!has_stopping_model(gateset, price, start)) return nullptr;
    const Key key{gateset.step, priced.t, priced.q, epsilon, start};
    std::lock_guard<std::mutex> lock(mutex);
    if (auto* hit = models.find(key)) return *hit;
    auto model = std::make_shared<const StoppingModel>(gateset, priced, epsilon, start);
    models.put(key, model);
    return model;
}

bool stopping_fallback(const Unitary& V) {
    // Check if V is on a mirror plane of the Clifford+T group, where the stopping model is
    // inaccurate. In this case there are symmetries that make the number of independent words 
    // smaller than the model predicts.

    // V = cos(theta/2) - i s n.sigma up to phase: Im a = -s n_z, Re b = s n_y,
    // Im b = -s n_x. Mirror planes: n_i = 0, |n_i| = |n_j|; s = 0 lies on all.
    constexpr double kTolerance = 1e-12;
    const Vec4 u = su2_vector(V);
    const double x = std::abs(u[3]), y = std::abs(u[2]), z = std::abs(u[1]);
    const auto same = [](double a, double b) { return std::abs(a - b) <= kTolerance; };
    return std::min({x, y, z}) <= kTolerance || same(x, y) || same(y, z) || same(x, z);
}

}  // namespace quicksynth
