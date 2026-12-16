// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

#include "quicksynth/search_scales/census.hpp"

#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/enumerate_lattice/search_region.hpp"
#include "quicksynth/support/lru.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace quicksynth {

namespace {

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

int model_span(const GateSet& gateset) { return gateset.is_clifford_sqrt_t() ? 16 : 28; }

int syllable_exponent(bool sqrt_t, int type) { return sqrt_t ? (type == 0 ? 2 : 3) : 1; }

int64_t census_cost_cap(const GateSet& gateset, const Price& price, int max_scale) {
    const int64_t t = t_syllable_cost(gateset, price);
    if (gateset.is_clifford_t()) return t * (2 * max_scale + 4);
    return std::max<int64_t>(t * (2 * max_scale + 4), (price.q * (4 * max_scale + 8) + 2) / 3) + 2;
}

bool has_census(const GateSet& gateset, const Price& price, int start) {
    return census_cost_cap(gateset, price, start + model_span(gateset)) <= kMaxCensusCosts;
}

bool has_census(const GateSet& gateset, const Price& price, double epsilon) {
    return has_census(gateset, price, SearchRegion(epsilon, gateset).first_scale());
}

Census::Census(const GateSet& gateset, const Price& price, int max_scale,
               std::optional<int> first_syllable)
    : sqrt_t_(gateset.is_clifford_sqrt_t()),
      t_(t_syllable_cost(gateset, price)),
      q_(sqrt_t_ ? price.q : 0),
      first_syllable_(first_syllable),
      max_scale_(max_scale),
      levels_(levels_per_scale(gateset) * max_scale + 1),
      cost_cap_(census_cost_cap(gateset, price, max_scale)) {
    if (price.t < 1 || (sqrt_t_ && price.q < 1) || max_scale < 1)
        throw std::invalid_argument("census: a positive price and max_scale");
    counts_.assign(static_cast<size_t>(levels_) * columns(), 0.0);
    // 24 Cliffords: 8 in <S, X> at exponent 0, 16 at scale 1
    if (!first_syllable_) {
        add(0, 0, 8);
        add(levels_per_scale(gateset), 0, 16);
    }
    add_normal_forms();
}

void Census::add(int exponent, int64_t cost, double forms) {
    if (forms == 0.0) return;
    // the first level that holds the gate is its exponent
    if (exponent < levels_) counts_[index(exponent, cost)] += forms;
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

std::shared_ptr<const LevelCounts> level_counts(const GateSet& gateset, const Price& price,
                                                int max_scale, std::optional<int> first_syllable) {
    using Key = std::tuple<int, int64_t, int64_t, int, int>;
    static std::mutex mutex;
    static Lru<Key, std::shared_ptr<const LevelCounts>> cache(24);
    const Key key{gateset.step, price.t, gateset.is_clifford_sqrt_t() ? price.q : 1, max_scale,
                  first_syllable.value_or(-1)};
    std::lock_guard<std::mutex> lock(mutex);
    if (auto* hit = cache.find(key)) return *hit;
    const Census census(gateset, price, max_scale, first_syllable);
    const size_t costs = static_cast<size_t>(census.cost_cap()) + 1;
    auto counts = std::make_shared<LevelCounts>(static_cast<size_t>(census.levels()),
                                                std::vector<double>(costs, 0.0));
    for (int l = 0; l < census.levels(); ++l) {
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

double count_range(const LevelCounts& counts, int lo, int hi, size_t c) {
    hi = std::min(hi, static_cast<int>(counts.size()) - 1);
    if (lo >= hi) return 0.0;
    const double below = lo >= 0 ? counts[static_cast<size_t>(lo)][c] : 0.0;
    return counts[static_cast<size_t>(hi)][c] - below;
}

}  // namespace quicksynth
