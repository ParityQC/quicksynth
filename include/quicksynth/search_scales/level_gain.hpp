// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The finer levels' gain (level_search.hpp): the expected saving of walking further
// levels of the scan and the split, and the rates that price their time.
#pragma once

#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace quicksynth {

// Magic states per predicted second for scan and split levels.
struct LevelRates {
    double scan, split;
};

// A walk of the split's prefix `prefix` (an index into its set) from composite
// level `from`, the last it walked, to `to`.
struct PrefixWalk {
    size_t prefix;
    int from, to;
};

// Expected saving, in cost units, of walking further finer levels with best cost
// `best` in hand. Levels nest, so walking level a walks every level up to a. Each
// of the split's prefixes has its own depth, the last composite level it walked.
//
// Census gain: gates of level l and cost c within epsilon as Poisson with mean
// N(l, c) mu(epsilon) (census.hpp, by level). Walks save
//   sum_{c<best} 1 - exp(-mu A(c)),
// A(c) the gates of cost <= c they reach first. Prefix P of scale k reaches
// U = P R, R a normal form starting with a connector, at composite level
// level(R) + L k, with cost(U) = cost(P) + cost(R) and level(U) = level(R) + W(P),
// W(P) the exponent of P's syllables less the overlap of a bare first syllable.
// Of those, P reaches first the U whose R starts with a syllable type b for which
// the set holds no child P C b. The scan saves the gates of its levels no prefix
// has reached. The split walks the kPrefixBatch most valuable prefixes at a time.
// Rates: scan at the search's rate, split at the rate over
// kCensusSplitRateDivisor, fitted with the earlier level gain on the 20-target
// fine-level sweep logs.
constexpr size_t kPrefixBatch = 16;
constexpr double kCensusSplitRateDivisor = 4.0;
class CensusGain {
  public:
    // Levels up to L (start + model span), start the scan's first scale; requires
    // has_stopping_model(gateset, price, start). `split`: the split's prefix set,
    // null for none.
    CensusGain(const GateSet& gateset, const Price& price, double epsilon, int start,
               const PrefixSet* split = nullptr);
    // Scan levels (cov, a], the split's prefixes at `depths`.
    double scan(int cov, int a, const std::vector<int>& depths, int64_t best) const;
    // The split's `walks` together; gates of levels <= cov are the scan's.
    double split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const;
    // Prefixes of one class gain alike from equal depths.
    int prefix_class(size_t prefix) const { return prefixes_[prefix].shape; }
    // Scan and split rates for the search's rate.
    LevelRates rates(double rate) const { return {rate, rate / kCensusSplitRateDivisor}; }

  private:
    using Counts = std::vector<std::vector<double>>;  // [l][c], cumulative
    struct Prefix {
        int64_t cost;
        int shift;                  // W(P) = level(U) - level(R)
        std::array<bool, 2> first;  // R's first syllable types it reaches first
        int shape;                  // prefix_class
    };
    // mu x gates of levels (lo, hi] and cost <= c
    double intensity(int lo, int hi, size_t c) const;
    // mu x gates P R of cost <= c that `p` reaches first, R of levels (lo, hi]
    double reached(const Prefix& p, int lo, int hi, size_t c) const;
    template <class Intensity>
    double saving(int64_t best, const Intensity& at) const;
    std::shared_ptr<const Counts> counts_;
    // the remainders' census, by first syllable T, Q
    std::array<std::shared_ptr<const Counts>, 2> remainder_counts_;
    std::vector<Prefix> prefixes_;
    int offset_ = 0;  // L k: composite level - remainder level
    double mu_;
};

}  // namespace quicksynth
