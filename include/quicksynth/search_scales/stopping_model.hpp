// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// Model stopping rule: decides how far the scan and the split search past their first
// answer from a counting model instead of a fixed number of scales.
//
// Census N(K, c) (census.hpp): gates modulo phase of least denominator scale K and cost c,
// in closed form over normal forms. For a Haar target, the gates of cell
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

// Grouped intensities and their sums for one (gate set, price, epsilon), over
// the scales a search can walk. Cached by stopping_model.
class StoppingModel {
  public:
    StoppingModel(const GateSet& gateset, const Price& price, double epsilon, int start);

    int start() const { return start_; }  // s, scale of group 0
    // A group is the set of gates that one walk adds to the search. Group 0 holds every scale up to
    // the start scale s. After that, group g is just scale s + g.
    int groups() const { return groups_; }
    int64_t cost_cap() const { return cost_cap_; }  // costs >= this mean "none"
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

    // Expected hits of group g cheaper than c, Lambda_g(<= c - 1), for c = 0..cost_cap() + 1.
    const std::vector<double>& mean_hits_below(int g) const {
        return mean_hits_below_[static_cast<size_t>(g)];
    }

  private:
    int64_t clamp(int64_t best) const;
    // Expected hits cheaper than c at composite scale Kc:
    // sum_j phi[j] Lambda_{Kc-j}(<= c - 1) over groups past last_full.
    double split_intensity(int Kc, const std::array<double, 3>& phi, size_t c, int last_full) const;
    int start_;
    int groups_;
    int64_t cost_cap_;
    double mu_;
    // [g][c]: expected gates of group g within epsilon that cost less than c, mu A_g(c - 1)
    std::vector<std::vector<double>> mean_hits_below_;
    // [g][b]: expected saving of walking group g with best b, S_1 =
    // sum_{c<b} 1 - exp(-mean_hits_below_[g][c + 1])
    std::vector<std::vector<double>> expected_saving_;
};

// Largest model cost cap; tables hold cost_cap() + 1 doubles per scale. The cap
// is 98-134 at (1, 3) over 1e-3..1e-8. It is exceeded at 1e-8 by a sqrt(T)
// price above 372 (t = 1) or a Clifford+T price above 138 (511 and 204 at
// 1e-3); a sqrt(T) price of 1e9 would need terabytes.
constexpr int64_t kMaxModelCosts = 1 << 14;

// Whether the model's cost cap is at most kMaxModelCosts, for a scan starting at
// `start` or at epsilon's first scale. Otherwise QuickSynth uses the fixed
// stopping rule and skips the model's prefix sets.
bool has_stopping_model(const GateSet& gateset, const Price& price, int start);
bool has_stopping_model(const GateSet& gateset, const Price& price, double epsilon);

// Returns the cached model, built on first use (LRU of 32). `start` is the
// scan's first scale; Clifford+T ignores q. Null if the cost cap would exceed
// kMaxModelCosts. Thread-safe.
std::shared_ptr<const StoppingModel> stopping_model(const GateSet& gateset, const Price& price,
                                                    double epsilon, int start);

// Whether V has a Clifford symmetry: fixed by a nontrivial U -> C U C^-1 or
// U -> C U^T C^-1 (C Clifford), so its epsilon-ball holds multi-gate orbits.
// Detected as an axis n on an octahedral mirror plane (a zero component or two
// equal magnitudes). Covers diagonal V, symmetric V (n_y = 0), and their
// Clifford conjugates. Under the model stopping rule such V run stage 1 under the
// fixed rule, on Clifford+sqrt(T) the level search. Not for the model's accuracy (the
// model rule fares on them as on Haar targets) but for speed: on 96 such targets the
// level search matched its cost in 1.4-2x less time at default settings.
bool stopping_fallback(const Unitary& V);

}  // namespace quicksynth
