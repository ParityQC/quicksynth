#  ===----------------------------------------------------------------------===//
#
#  Part of QuickSynth, under the MIT License.
#  See <repo-root>/LICENSE.txt for license information.
#  Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
#  SPDX-License-Identifier: MIT
#
#  ===----------------------------------------------------------------------===//

"""QuickSynth settings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, get_args

GateSetName = Literal["sqrt_t", "clifford_t"]
StoppingRule = Literal["model", "fixed"]


@dataclass(frozen=True)
class SynthesisConfig:
    """Settings of :class:`quicksynth.QuickSynth`; frozen.

    QuickSynth minimises ``t_cost * n_T + q_cost * n_sqrtT`` in magic states
    (Weiden et al.: 1 and 3 under catalysis).
    """

    gateset: GateSetName = "sqrt_t"
    """``"clifford_t"`` restricts words to Clifford+T; cost is ``t_cost`` per T."""
    t_cost: int = 1
    """Price of a ``T`` gate; positive integer."""
    q_cost: int = 3
    """Price of a ``sqrt(T)`` gate; positive integer. Not used on Clifford+T."""
    extra_scales: int | None = None
    """Fixed stopping rule on whole scales: scan scales past the first answer
    (default: rate rule). No effect with ``fine_levels``."""
    point_budget: float | None = None
    """Scan entry price in estimated lattice points per determinant class; larger
    scales are skipped."""
    workers: int = 1
    """Lattice-walk threads; the walk is split over its top coordinates."""
    time_limit: float | None = None
    """Seconds after which no new stage starts (then :class:`TimeoutError`). Stage
    0 counts against it and stops at it; the first stage starts unless stage 0
    left a word within epsilon, which is then the answer, and a running stage
    always finishes."""
    verbose: bool = False
    """Print a line per scan walk and per stage to ``sys.stdout``."""
    stopping_rule: StoppingRule = "fixed"
    """How far the first stage searches past its first answer.

    - ``"fixed"``: with ``fine_levels`` (the default) the search walks the
      level of best expected value past the first answer. On
      whole scales the scan continues while a fixed fraction of the best cost
      saved is worth the time, at most ``extra_scales`` past the first hit;
      below ``POLICY.split_below`` the split walks a fixed number of composite
      scales. Later stages always use it.
    - ``"model"``: the level search on either gate set
      (``search_scales/level_search.hpp``): a census of the gates within
      ``epsilon`` values each scan or split level past the first answer, walked
      while it is worth ``rate`` times its time. This is the default's search,
      except that it values the split after a scan answer at every
      ``epsilon``, not only below ``POLICY.split_below``. Prices in the
      hundreds (census too large) use the fixed stopping rule."""
    fast: bool = False
    """Rate rule at ``POLICY.fast_rate`` instead of ``POLICY.rate`` magic states a
    second, in the scan and, under the fixed stopping rule, the split: on whole
    scales no walk past the first answer whose predicted time exceeds about 1 s at
    cost 50. Faster near a split scale's point budget, at a slightly higher cost.
    With ``fine_levels`` the level search's rate on Clifford+sqrt(T) is
    ``POLICY.fine_fast_rate(epsilon)``; on Clifford+T it stays
    ``POLICY.fine_rate``, as no rate there buys time without dearer answers."""
    rate: float | None = None
    """Magic states a walk past the first answer must save per second of its
    predicted time; a positive number. Sets the trade between cost and runtime
    directly, in place of the rates of the default and of ``fast``: larger is
    faster and dearer. It is the level search's rate (default
    ``POLICY.fine_rate``; with ``fast`` on Clifford+sqrt(T)
    ``POLICY.fine_fast_rate(epsilon)``) and the rate rule's on whole scales
    (``POLICY.rate``, ``POLICY.fast_rate``); a value tuned for one does not carry
    over to the other. ``fast`` still sets stage 0's ``rotation_solvable``."""
    fine_levels: bool | None = None
    """Search the finer levels of each denominator scale, four on
    Clifford+sqrt(T) (sublattices delta^sub, delta = 1 - zeta16) and two on
    Clifford+T, and, past the first answer, walk the scan or split level whose
    expected saving most exceeds the rate times its predicted time,
    ``POLICY.fine_rate`` (``POLICY.fine_fast_rate(epsilon)`` with ``fast`` on
    Clifford+sqrt(T)). ``None`` is on; ``False`` walks whole scales only, at
    ``POLICY.rate`` (``POLICY.fast_rate`` with ``fast``). On Clifford+T only the
    first stage walks finer levels, its scan whole scales up to the first answer,
    and the answer is certified once the scan's level bound reaches it."""
    rotation_path: bool = True
    """A target within ``rotation_tolerance * epsilon`` of a Clifford-equivalent
    z-rotation is first searched on the z-rotation path (stage 0,
    ``include/quicksynth/synthesise_rotation/``): its diagonal entries level by
    level, with the norm equation solved exactly. On Clifford+T the answer to an
    exact one is certified T-optimal; on Clifford+sqrt(T) the search stops by
    ``rotation_solvable``. No answer falls through to the stages; a
    Clifford+sqrt(T) word found before a cap stopped the search is returned if
    the stages find nothing cheaper."""
    rotation_tolerance: float = 1e-2
    """Largest off-axis part, in units of ``epsilon``, that stage 0 takes; it
    searches at ``epsilon`` less that part. Exact targets, whose off-axis part
    is rounding, are taken at any value. A target just beyond it goes to the
    stages, which are far slower on near-diagonal targets at small epsilon."""
    rotation_solvable: int | None = None
    """Clifford+sqrt(T) count rule of stage 0: whole levels are searched until
    this many diagonal entries had a solvable norm equation (default
    ``POLICY.rotation_solvable``, ``POLICY.rotation_solvable_fast`` with
    ``fast``). More costs proportionally more time for a slightly lower mean
    cost."""

    def __post_init__(self) -> None:
        if self.t_cost < 1 or self.q_cost < 1:
            raise ValueError("gate prices must be positive integers")
        if self.gateset not in get_args(GateSetName):
            raise ValueError(f"unknown gateset {self.gateset!r}")
        if self.stopping_rule not in get_args(StoppingRule):
            raise ValueError(f"unknown stopping rule {self.stopping_rule!r}")
        if self.time_limit is not None and not self.time_limit > 0:
            raise ValueError("time_limit must be positive")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if not 0 <= self.rotation_tolerance < 1:
            raise ValueError("rotation_tolerance must lie in [0, 1)")
        if self.rotation_solvable is not None and self.rotation_solvable < 1:
            raise ValueError("rotation_solvable must be at least 1")
        if self.rate is not None:
            if not (math.isfinite(self.rate) and self.rate > 0):
                raise ValueError("rate must be a positive number")
            object.__setattr__(self, "rate", float(self.rate))
        object.__setattr__(self, "verbose", bool(self.verbose))
        object.__setattr__(self, "fast", bool(self.fast))
        if self.fine_levels is not None:
            object.__setattr__(self, "fine_levels", bool(self.fine_levels))
        object.__setattr__(self, "rotation_path", bool(self.rotation_path))
