// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The level search: the scan and the prefix split on finer levels
// (SearchRegion::first_level), interleaved level by level.
//
// Before the first answer the scan walks its levels in order. On Clifford+T it walks
// whole scales (sub 0), each holding its finer levels' elements, and a finer level only
// where its whole scale is over the point budget: walked first, a finer level answers
// too seldom to repay its walk (on 146 targets 14-25% at 1e2..1e4 points, for 35-45%
// of the scale's walk time).
// Without a scan answer the split walks the levels past the scan's last,
// trying the prefix sets in order as the fixed rule's split does. With
// skip_setup_levels it leaves out a level whose LLL set-ups would take longer than
// its walks, since the next level holds its elements, unless the next level is
// within a factor kSkipHeadroom of the point budget.
//
// After the first answer each round prices the scan's levels past its last (cov)
// and, for each of the split's prefixes, the composite levels past its own last
// and cov. A candidate's value is its expected saving (CensusGain) minus a rate
// times its predicted seconds: walk_seconds per walk plus the LLL set-ups of subs
// not yet built. The split's candidate is a batch: the kPrefixBatch prefixes
// of largest positive value, each to its most valuable level, priced together.
// The round walks the scan's level or the batch, whichever is worth more (ties
// to the scan); the search stops when neither is worth its time. Candidates stop
// at the point budgets and where a bound reaches the best cost: the scan's level
// bound, the split's scale bound (scale_bound.hpp). Split candidates after a scan
// answer only below split.below.
//
// Every answer is a walked element, checked against epsilon.
#pragma once

#include "quicksynth/search_scales/search.hpp"

namespace quicksynth {

// A skipped level's next level stays this far under the split budget, so its
// per-walk leaf cap leaves head-room over a low rotated-region estimate.
constexpr double kSkipHeadroom = 4.0;

// The level search of `search`, whose levels are finer levels (levels > 1) and whose price
// has a census (has_census).
void search_levels(Search& search);

}  // namespace quicksynth
