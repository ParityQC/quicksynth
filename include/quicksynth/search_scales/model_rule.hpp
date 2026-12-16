// ===----------------------------------------------------------------------===//
//
// Part of QuickSynth, under the MIT License.
// See <repo-root>/LICENSE.txt for license information.
// Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
// SPDX-License-Identifier: MIT
//
// ===----------------------------------------------------------------------===//

// The model stopping rule: the scan and the split walk past their first answer while the
// counting model (stopping_model.hpp) values a walk above the rate times its predicted time
// (time_model.hpp), and stop at the integer scale bound c_int.
#pragma once

#include "quicksynth/search_scales/search.hpp"

namespace quicksynth {

// The scan's scales in order from the first that can hold an element within epsilon: it
// stops at c_int (certified) or the incumbent, where the model finds the next scale not worth
// its time, or over the point budget.
void scan_model(Search& search);

// The split from the scan's first scale not walked in full: per composite scale K', the
// prefix set of scale k >= 2 (one per scale, the first holding prefixes) that maximises
// S_split - rate sec_split among those with det_classes x M_k x est(K' - k) within the
// budget; sec_split = det_classes x M_k (a + est(K' - k) / theta_split). It walks while that
// value is positive and c_int(L + 1) is below the best cost (L: the scan's last full scale);
// a one-scale look-ahead (next scale 16-256x dearer) gave the same scales on the calibration
// set. With no answer yet it walks every affordable scale, with the set of highest hit chance
// per second; `walk_first` walks the first composite scale regardless of value.
void split_model(Search& search, bool walk_first);

}  // namespace quicksynth
