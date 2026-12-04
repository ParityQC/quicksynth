// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Model stopping rule: decides how far the scan and the split search past their first
// answer from a counting model instead of a fixed number of scales.
//
// Census N(K, c) (census.hpp): gates modulo phase of least denominator scale K and cost c,
// the census's levels summed per scale. For a Haar target, the gates of cell
// (K, c) within epsilon are modelled as independent Poisson with mean
// N(K, c) mu(epsilon), mu the epsilon-ball measure (ball_measure). Walking
// scale K finds all gates of least scale <= K, so group 0 holds every K <= s
// (s: first scale) and each later group a single scale.
//
// State (K, b): groups up to K walked, best cost b. A_g(c): gates of group g
// with cost <= c.
//   S_1(K, b) = sum_{c<b} 1 - exp(-mu A_{K+1}(c))   expected saving of group K+1
//   P(K, b)   = 1 - exp(-mu A_{K+1}(b - 1))         chance of a cheaper gate
// The scan walks group K+1 iff S_1(K, b) > rate sec(K+1). c_int(K) is the
// proved stop.
//
// The split values composite scale K' with prefix scale k as
// S_split(K', k, b) - rate sec_split(K', k). The saving counts gates of scale
// K' - j first found at K', a fraction phi_k[j] (j = 0, 1, 2), over scales the
// scan did not walk. U = P R has K(P) + K(R) = K(U) + j; j = 2 only after a T
// syllable.
//
#pragma once

#include "quicksynth/search_scales/census.hpp"
#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"
#include "quicksynth/data_structures/su2.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace quicksynth {

// Prefix scales the model-rule split adds to the fixed ones: those up to 3.
std::vector<int> stopping_extra_scales(int prefix_scale);

// Returns phi_k[0..2] for the `prefixes` cheapest prefixes of scale k (sets
// are nested, so the count identifies the set). Sampled from normal forms in
// the cells of the 1e-4..1e-6 optima. Measured for first-stage sets at (1, 1),
// (1, 3), (2, 3) and multiples on Clifford+sqrt(T), and on Clifford+T; other
// sets get a default, k >= 4 uses k = 3.
std::array<double, 3> split_coverage(const GateSet& gateset, const Price& price, int k,
                                     int64_t prefixes);

// The model for one (gate set, price, epsilon), over the scales a search can walk; it reads
// the cached census (level_counts).
class StoppingModel {
  public:
    // `start` is the scan's first scale; requires has_census(gateset, price, start). Clifford+T
    // ignores q.
    StoppingModel(const GateSet& gateset, const Price& price, double epsilon, int start);

    int start() const { return start_; }  // s, scale of group 0
    // A group is the set of gates that one walk adds to the search. Group 0 holds every scale up to
    // the start scale s. After that, group g is just scale s + g.
    int groups() const { return groups_; }
    int64_t cost_cap() const {  // costs >= this mean "none"
        return static_cast<int64_t>(counts_->front().size()) - 1;
    }
    // mu(epsilon) for the Haar measure of the epsilon-ball (epsilon surface portion of the 
    // 3-sphere).
    double mu() const { return mu_; }

    // S_1(K, best), the expected saving of walking group K+1 from (K, best); 0 past the last
    // group.
    double saving(int K, int64_t best) const;

    // Expected saving of composite scale Kc with coverage `phi`, over scales
    // past `last_full`.
    double split_saving(int Kc, const std::array<double, 3>& phi, int64_t best,
                        int last_full) const;
    // Chance of a hit cheaper than `best`; best = cost_cap() + 1 gives the
    // chance of any hit.
    double split_p_cheaper(int Kc, const std::array<double, 3>& phi, int64_t best,
                           int last_full) const;

    // Expected hits of group g within epsilon of cost <= c, mu A_g(c); 0 for c < 0, and
    // A_g(cost_cap()) past the cap.
    double mean_hits(int g, int64_t c) const;

  private:
    // Expected hits of cost <= c at composite scale Kc:
    // sum_j phi[j] mu A_{Kc-j}(c) over groups past last_full.
    double split_intensity(int Kc, const std::array<double, 3>& phi, int64_t c,
                           int last_full) const;
    std::shared_ptr<const LevelCounts> counts_;  // to scale start + model_span
    int levels_;                                 // per scale
    int start_;
    int groups_;
    double mu_;
};

}  // namespace quicksynth
