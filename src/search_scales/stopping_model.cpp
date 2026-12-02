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
#include "quicksynth/support/lru.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace quicksynth {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Census cost cap to scale max_scale: gates of scale <= max_scale have exponent
// <= 4 max_scale (2 max_scale on Clifford+T), which bounds 2 n_T + 3 n_Q.
int64_t census_cost_cap(const GateSet& gateset, const Price& price, int max_scale) {
    const int64_t t = t_syllable_cost(gateset, price);
    if (gateset.step != 1) return t * (2 * max_scale + 4);
    return std::max<int64_t>(t * (2 * max_scale + 4), (price.q * (4 * max_scale + 8) + 2) / 3) + 2;
}

// The one-step test is optimal while sec(K+2) >= this x sec(K+1): the largest
// census growth A_{K+1}(<= c) / A_K(<= c), against 256x (16x) the work.
double one_step_ratio(const GateSet& gateset) { return gateset.step == 1 ? 16.2 : 4.0; }

// Number of orders of n_t T's and n - n_t Q's in n syllables that start with type `first` and
// end with type `last` (0: T, 1: Q). The ends are fixed because the exponent depends on them
// (Census::add_forms_with); over the four pairs (first, last) the orders sum to C(n, n_q).
// The middle n - 2 syllables hold the T's and Q's the ends leave, in C(n - 2, Q's left)
// orders, read from `binomials` (Pascal row n - 2); none if the ends take more of a type than
// there are. A single syllable is both ends.
double type_sequences(int n, int n_t, int first, int last, const std::vector<double>& binomials) {
    const int n_q = n - n_t;
    if (n == 1) return (first == last) && ((first == 0) == (n_t == 1)) ? 1.0 : 0.0;
    const int r_t = n_t - (first == 0) - (last == 0);  // T's left for the middle
    const int r_q = n_q - (first == 1) - (last == 1);  // Q's left for the middle
    return r_t >= 0 && r_q >= 0 ? binomials[static_cast<size_t>(r_q)] : 0.0;
}

}  // namespace

int model_span(const GateSet& gateset) { return gateset.step == 1 ? 16 : 28; }

int syllable_exponent(bool sqrt_t, int type) { return sqrt_t ? (type == 0 ? 2 : 3) : 1; }

std::vector<int> stopping_extra_scales(int prefix_scale) {
    std::vector<int> out;
    for (int k = std::max(2, prefix_scale + 1); k <= 3; ++k) out.push_back(k);
    return out;
}

Census::Census(const GateSet& gateset, const Price& price, int max_scale, CensusDepth depth,
               std::optional<int> first_syllable)
    : sqrt_t_(gateset.step == 1),
      t_(t_syllable_cost(gateset, price)),
      q_(sqrt_t_ ? price.q : 0),
      levels_per_depth_(depth == CensusDepth::level ? 1 : levels_per_scale(gateset)),
      first_syllable_(first_syllable),
      max_scale_(max_scale),
      depths_(levels_per_scale(gateset) * max_scale / levels_per_depth_ + 1),
      cost_cap_(census_cost_cap(gateset, price, max_scale)) {
    if (price.t < 1 || (sqrt_t_ && price.q < 1) || max_scale < 1)
        throw std::invalid_argument("census: a positive price and max_scale");
    counts_.assign(static_cast<size_t>(depths_) * columns(), 0.0);
    // 24 Cliffords: 8 in <S, X> at exponent 0, 16 at scale 1
    if (!first_syllable_) {
        add(0, 0, 8);
        add(levels_per_scale(gateset), 0, 16);
    }
    add_normal_forms();
}

void Census::add(int exponent, int64_t cost, double forms) {
    if (forms == 0.0) return;
    // the first depth that holds the exponent: the exponent itself by level, its scale by scale
    const int depth = (exponent + levels_per_depth_ - 1) / levels_per_depth_;
    if (depth < depths_) counts_[index(depth, cost)] += forms;
}

void Census::add_normal_forms() {
    const int max_q = sqrt_t_ ? static_cast<int>(cost_cap_ / q_) : 0;
    const int max_syllables = static_cast<int>(cost_cap_ / (sqrt_t_ ? std::min(t_, q_) : t_));
    std::vector<double> binomials(static_cast<size_t>(max_q) + 1, 0.0);  // up to r = max_q
    binomials[0] = 1.0;
    for (int n = 1; n <= max_syllables; ++n) {
        if (n >= 3)  // Pascal row n - 3 to n - 2
            for (int r = std::min(n - 2, max_q); r > 0; --r)
                binomials[static_cast<size_t>(r)] += binomials[static_cast<size_t>(r) - 1];
        for (int n_q = 0; n_q <= std::min(n, max_q); ++n_q) add_forms_with(n, n_q, binomials);
    }
}

void Census::add_forms_with(int n, int n_q, const std::vector<double>& binomials) {
    const int n_t = n - n_q;
    const int64_t cost = t_ * n_t + q_ * n_q;
    if (cost > cost_cap_) return;
    // Delta-adic exponent: 4 + 2 n_T + 3 n_Q (2 + n_T on Clifford+T), less the first
    // syllable's exponent where a_1 = 1 and the last's where kappa is in <S, X>
    const auto syllable = [&](int type) { return syllable_exponent(sqrt_t_, type); };
    // the exponent when neither end lowers it (i.e. no additional powers of delta in the numerator
    // due to the first syllable being 1 or the last being in <S, X>)
    const int full_exponent = (sqrt_t_ ? 4 : 2) + n_t * syllable(0) + n_q * syllable(1);
    // 2^(n - 1) later connectors; Q and XQ per Q syllable; in total 2^(n - 1 + n_q)
    const int doublings = n - 1 + n_q;
    const int syllable_types = sqrt_t_ ? 2 : 1;
    for (int first = 0; first < syllable_types; ++first) {
        if (first_syllable_ && first != *first_syllable_) continue;
        for (int last = 0; last < syllable_types; ++last) {
            // compute all the sequences of n syllables with n_t T's and n_q Q's with th e first and
            // last syllables fixed.
            const double sequences = type_sequences(n, n_t, first, last, binomials);
            if (sequences == 0.0) continue;
            // a_1 = 1 (one way) or SH, HS^-1 (two); kappa in <S, X> (8) or not (16)
            for (const bool a1_is_one : {true, false})
                for (const bool kappa_in_sx : {true, false}) {
                    if (first_syllable_ && a1_is_one) continue;
                    const int lowered = full_exponent - (a1_is_one ? syllable(first) : 0) -
                                        (kappa_in_sx ? syllable(last) : 0);
                    // one syllable with both is monomial
                    const int exponent = n == 1 && a1_is_one && kappa_in_sx ? 0 : lowered;
                    const double forms = sequences * (a1_is_one ? 1 : 2) * (kappa_in_sx ? 8 : 16);
                    add(exponent, cost, std::ldexp(forms, doublings));
                }
        }
    }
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
    : gateset_(gateset), price_(price), start_(start) {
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
    p_none_below_.assign(static_cast<size_t>(groups_), std::vector<double>(costs + 1));
    p_cheapest_at_.assign(static_cast<size_t>(groups_), std::vector<double>(costs, 0.0));
    for (size_t g = 0; g < static_cast<size_t>(groups_); ++g) {
        const std::vector<double>& mean_hits = mean_hits_below_[g];
        for (size_t c = 0; c <= costs; ++c) p_none_below_[g][c] = std::exp(-mean_hits[c]);
        for (size_t c = 0; c < costs; ++c)
            // P(m = c) = P(no hit cheaper than c) · P(at least one hit at cost c)
            //             = e^(-Λ_c)               · (1 - e^(-(Λ_{c+1} - Λ_c)))  
            // equivalent to P(none below c) - P(none below c + 1) but the above is numerically 
            // more stable for tiny Λ_c
            p_cheapest_at_[g][c] =
                std::exp(-mean_hits[c]) * -std::expm1(-(mean_hits[c + 1] - mean_hits[c]));
    }
}

int64_t StoppingModel::clamp(int64_t best) const {
    return std::clamp<int64_t>(best, 0, cost_cap_ + 1);
}

double StoppingModel::saving(int K, int64_t best) const {
    const int j = std::max(K - start_ + 1, 0);
    if (j >= groups_) return 0.0;
    return expected_saving_[static_cast<size_t>(j)][static_cast<size_t>(clamp(best))];
}

bool StoppingModel::dp_needed(int K, const std::function<double(int)>& seconds) const {
    if (K + 2 - start_ >= groups_) return false;
    return seconds(K + 2) < one_step_ratio(gateset_) * seconds(K + 1);
}

bool StoppingModel::walk(int K, int64_t best, double rate,
                         const std::function<double(int)>& seconds) const {
    if (dp_needed(K, seconds)) return dp_value(K, best, rate, seconds) > 0.0;
    return saving(K, best) > rate * seconds(K + 1);
}

double StoppingModel::dp_value(int K, int64_t best, double rate,
                               const std::function<double(int)>& seconds) const {
    // Backward induction, V(i, b) = max(0, Q(i, b)), V = 0 past the last group:
    //   Q(i, b) = -rate sec(i+1) + sum_{c<b} P(m = c) (b - c + V(i+1, c))
    //             + P(m >= b) V(i+1, b)
    // m: least cost in group i+1. Q = -inf where the next scale is over budget.
    const int first = std::max(K - start_, -1);
    // Start below the first group over budget, where V = 0.
    int over = first;
    while (over <= groups_ - 2 && std::isfinite(seconds(start_ + over + 1))) ++over;
    if (over == first) return -kInf;
    const size_t costs = static_cast<size_t>(cost_cap_) + 1;
    const size_t b = static_cast<size_t>(clamp(best));
    std::vector<double> after(costs + 1, 0.0), q(costs + 1);
    for (int i = over - 1;; --i) {
        const std::vector<double>& p_none_below = p_none_below_[static_cast<size_t>(i + 1)];
        const std::vector<double>& p_cheapest_at = p_cheapest_at_[static_cast<size_t>(i + 1)];
        const double sec = seconds(start_ + i + 1);
        double a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (size_t v = 0; v <= costs; ++v) {
            q[v] = -rate * sec + static_cast<double>(v) * a1 - a2 + a3 + p_none_below[v] * after[v];
            if (v == costs) break;
            const double pm = p_cheapest_at[v];
            a1 += pm;
            a2 += pm * static_cast<double>(v);
            a3 += pm * after[v];
        }
        if (i == first) return q[b];
        for (size_t v = 0; v <= costs; ++v) after[v] = std::max(0.0, q[v]);
    }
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
