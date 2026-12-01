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
// Census N(K, c): gates modulo phase of least denominator scale K and cost c,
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
// The scan walks group K+1 iff S_1(K, b) > rate sec(K+1). Where per-scale work
// grows too slowly against the overhead, a dynamic programme over the groups
// replaces this one-step test. c_int(K) is the proved stop.
//
// The split values composite scale K' with prefix scale k as
// S_split(K', k, b) - rate sec_split(K', k). The saving counts gates of scale
// K' - j first found at K', a fraction phi_k[j] (j = 0, 1, 2), over scales the
// scan did not walk. U = P R has K(P) + K(R) = K(U) + j; j = 2 only after a T
// syllable.
//
#pragma once

#include "quicksynth/search_scales/scale_bound.hpp"
#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"
#include "quicksynth/data_structures/su2.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace quicksynth {

// Groups past the first scale. Far beyond any point budget (work grows 256x per
// scale on Clifford+sqrt(T), 16x on Clifford+T), plus room for the split's
// prefix scale and +2 offset.
int model_span(const GateSet& gateset);

// Delta-adic exponent a syllable of `type` (0: T, 1: Q) adds to a normal form.
int syllable_exponent(bool sqrt_t, int type);

// Prefix scales the model-rule split adds to the fixed ones: those up to 3.
std::vector<int> stopping_extra_scales(int prefix_scale);

// A census depth: the least denominator scale, or the finer level (SearchRegion::first_level).
enum class CensusDepth { scale, level };

// Census N(depth, c) of gates modulo phase, c = 0..cost_cap(), as doubles (counts exceed
// 1e40; exact below 2^53 via Pascal's rule). The depths are the scales K = 0..max_scale, or
// the levels l = 0..L max_scale: the gate's delta-adic exponent, the first level that holds
// it. A T syllable costs t_syllable_cost; Clifford+T ignores q. The census is complete: every
// gate of scale <= max_scale costs at most cost_cap(). With `first_syllable` (0: T, 1: Q)
// only the normal forms that start with a connector and a syllable of that type are
// counted: the remainders R of the split's U = P R.
class Census {
  public:
    Census(const GateSet& gateset, const Price& price, int max_scale,
           CensusDepth depth = CensusDepth::scale,
           std::optional<int> first_syllable = std::nullopt);
    int max_scale() const { return max_scale_; }
    int depths() const { return depths_; }  // max_scale + 1, or L max_scale + 1 levels
    int64_t cost_cap() const { return cost_cap_; }
    double count(int depth, int64_t cost) const { return counts_[index(depth, cost)]; }

  private:
    // counts_ is a matrix with a row per depth and a column per cost 0..cost_cap, stored row
    // after row.
    size_t columns() const { return static_cast<size_t>(cost_cap_) + 1; }
    size_t index(int depth, int64_t cost) const {
        return static_cast<size_t>(depth) * columns() + static_cast<size_t>(cost);
    }
    // Adds `forms` gates of delta-adic exponent `exponent` and cost `cost` at their depth.
    void add(int exponent, int64_t cost, double forms);
    // Every normal form a_1 b_1 ... a_n b_n kappa (n >= 1) within the cost cap.
    void add_normal_forms();
    // Those of n syllables, n_q of them Q; binomials[r] = C(n - 2, r).
    void add_forms_with(int n, int n_q, const std::vector<double>& binomials);

    bool sqrt_t_;
    int64_t t_, q_;         // syllable costs; q_ = 0 on Clifford+T
    int levels_per_depth_;  // 1 by level, L by scale
    std::optional<int> first_syllable_;
    int max_scale_, depths_;
    int64_t cost_cap_;
    std::vector<double> counts_;  // depths x columns(), see index()
};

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

    const GateSet& gateset() const { return gateset_; }
    const Price& price() const { return price_; }
    int start() const { return start_; }  // s, scale of group 0
    // A group is the set of gates that one walk adds to the search. Group 0 holds every scale up to
    // the start scale s. After that, group g is just scale s + g.
    int groups() const { return groups_; }
    int64_t cost_cap() const { return cost_cap_; }  // costs >= this mean "none"
    // mu(epsilon) for the Haar measure of the epsilon-ball (epsilon surface portion of the 
    // 3-sphere).
    double mu() const { return mu_; }
    int64_t c_int(int K) const { return integer_scale_bound(gateset_, price_, K); }

    // S_1(K, best); 0 past the last group.
    double saving(int K, int64_t best) const;

    // Whether to walk group K+1 from (K, best). `seconds(g)` is scale g's time,
    // infinite over the point budget. Uses the dynamic programme when
    // dp_needed (next two scales' times too close for the one-step test).
    bool walk(int K, int64_t best, double rate, const std::function<double(int)>& seconds) const;
    bool dp_needed(int K, const std::function<double(int)>& seconds) const;
    // Q(K, best): value of walking group K+1 then stopping optimally, minus
    // value of stopping now. Walk iff > 0.
    double dp_value(int K, int64_t best, double rate,
                    const std::function<double(int)>& seconds) const;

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
    GateSet gateset_;
    Price price_;
    int start_;
    int groups_;
    int64_t cost_cap_;
    double mu_;
    // [g][c]: expected gates of group g within epsilon that cost less than c, mu A_g(c - 1)
    std::vector<std::vector<double>> mean_hits_below_;
    // [g][b]: expected saving of walking group g with best b, S_1 =
    // sum_{c<b} 1 - exp(-mean_hits_below_[g][c + 1])
    std::vector<std::vector<double>> expected_saving_;
    // The dynamic programme's tables, m the least cost of a hit in group g:
    // p_none_below_[g][c] = P(m >= c) = exp(-mean_hits_below_[g][c]),
    // p_cheapest_at_[g][c] = P(m = c)
    std::vector<std::vector<double>> p_none_below_, p_cheapest_at_;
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

// Whether V is outside the model: fixed by a nontrivial U -> C U C^-1 or
// U -> C U^T C^-1 (C Clifford), so its epsilon-ball holds multi-gate orbits.
// Detected as an axis n on an octahedral mirror plane (a zero component or two
// equal magnitudes). Covers diagonal V, symmetric V (n_y = 0), and their
// Clifford conjugates.
bool stopping_fallback(const Unitary& V);

}  // namespace quicksynth
