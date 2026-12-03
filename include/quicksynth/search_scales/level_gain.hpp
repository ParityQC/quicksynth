// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (c) 2026 Parity Quantum Computing GmbH
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The finer levels' gain models (level_search.hpp): the expected saving of walking
// further levels of the scan and the split, and the rates that price their time.
#pragma once

#include "quicksynth/price_candidates/price.hpp"
#include "quicksynth/data_structures/gate_set.hpp"
#include "quicksynth/data_structures/prefix_sets.hpp"
#include "quicksynth/data_structures/su2.hpp"

#include <algorithm>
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
class LevelGain {
  public:
    virtual ~LevelGain() = default;
    // Scan levels (cov, a], the split's prefixes at `depths`.
    virtual double scan(int cov, int a, const std::vector<int>& depths, int64_t best) const = 0;
    // The split's `walks` together; gates of levels <= cov are the scan's.
    virtual double split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const = 0;
    // Prefixes of one class gain alike from equal depths.
    virtual int prefix_class(size_t prefix) const = 0;
    // Prefixes walked per split step, of the set's `prefixes`.
    virtual size_t batch(size_t prefixes) const = 0;
    // Scan and split rates for the search's rate, fitted with the gain.
    virtual LevelRates rates(double rate) const = 0;
};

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
class CensusGain final : public LevelGain {
  public:
    // Levels up to L (start + model span), start the scan's first scale; requires
    // has_stopping_model(gateset, price, start). `split`: the split's prefix set,
    // null for none.
    CensusGain(const GateSet& gateset, const Price& price, double epsilon, int start,
               const PrefixSet* split = nullptr);
    double scan(int cov, int a, const std::vector<int>& depths, int64_t best) const override;
    double split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const override;
    int prefix_class(size_t prefix) const override { return prefixes_[prefix].shape; }
    size_t batch(size_t prefixes) const override { return std::min(prefixes, kPrefixBatch); }
    LevelRates rates(double rate) const override { return {rate, rate / kCensusSplitRateDivisor}; }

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

// Decay gain, for targets the census does not describe (stopping_fallback, or no
// model for the price): level o past the first answer's saves
// best kDecayFirstSaving kDecayPerLevel^o; the split covers kDecaySplitCoverage.
// It tells no prefixes apart: each saves its share of the level, and the split
// walks them all together.
// Rates: the search's rate over kDecayScanRateDivisor and kDecaySplitRateDivisor.
constexpr double kDecayFirstSaving = 0.026;
constexpr double kDecayPerLevel = 0.8;
constexpr double kDecaySplitCoverage = 0.6;
constexpr double kDecayScanRateDivisor = 2.0;
constexpr double kDecaySplitRateDivisor = 6.0;
class DecayGain final : public LevelGain {
  public:
    // `prefixes`: the split's prefixes
    DecayGain(int first_answer_level, size_t prefixes)
        : first_(first_answer_level), prefixes_(prefixes) {}
    double scan(int cov, int a, const std::vector<int>& depths, int64_t best) const override;
    double split(int cov, const std::vector<PrefixWalk>& walks, int64_t best) const override;
    int prefix_class(size_t) const override { return 0; }
    size_t batch(size_t prefixes) const override { return prefixes; }
    LevelRates rates(double rate) const override {
        return {rate / kDecayScanRateDivisor, rate / kDecaySplitRateDivisor};
    }

  private:
    // saving fraction of levels up to l
    double reached(int l) const;
    int first_;
    size_t prefixes_;
};

// CensusGain, or DecayGain where stopping_fallback(V) or the price has no model.
// `split`: the split's prefix set, null for none.
std::unique_ptr<LevelGain> level_gain(const GateSet& gateset, const Price& price, double epsilon,
                                      const Unitary& V, int start, int first_answer_level,
                                      const PrefixSet* split);

}  // namespace quicksynth
