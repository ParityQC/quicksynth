#  ===----------------------------------------------------------------------===//
#
#  Part of QuickSynth, under the MIT License.
#  See <repo-root>/LICENSE.txt for license information.
#  Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
#  SPDX-License-Identifier: MIT
#
#  ===----------------------------------------------------------------------===//

"""Record the window study's census values as a golden fixture.

    uv run --no-sync python tests/fixtures/make_window.py REFERENCE_DIR

``REFERENCE_DIR`` holds the scripts of the window study: ``census.py`` and
``census.json`` (the closed-form census N(K, c) and its exact table) and
``window_rule.py`` (``Census``, ``ball_measure``). It writes
``tests/fixtures/golden_window.json`` with

* ``census``: N(K, c) for K <= 20 and c <= 40 at (1, 1), (1, 3) and (2, 3) on
  Clifford+sqrt(T) and on Clifford+T, exact integers from ``census.json``;
* ``bounds``: the least cost of any gate of scale >= K (``Census.cmin_from``) at
  nine prices, K = 3..31 (Clifford+sqrt(T)) and 3..43 (Clifford+T);
* ``ball_measure`` at 1e-2..1e-9.

tests/cpp/search_scales/test_census.cpp, tests/cpp/data_structures/test_su2.cpp and
tests/python/test_counting.py compare the core with it. Nothing here is timed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

CENSUS_KEYS = {
    "clifford+sqrt(t)|(1, 1)": (1, 1, 1),
    "clifford+sqrt(t)|(1, 3)": (1, 1, 3),
    "clifford+sqrt(t)|(2, 3)": (1, 2, 3),
    "clifford+t|(1, 1)": (2, 1, 1),
}
CENSUS_K, CENSUS_C = 20, 40
BOUND_PRICES = [(2, 1), (1, 1), (2, 3), (1, 2), (2, 5), (1, 3), (1, 4), (1, 5)]


def main() -> None:
    ref = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(ref))
    import window_rule as wr

    out: dict = {"census": [], "bounds": [], "ball_measure": []}
    table = json.loads((ref / "census.json").read_text())
    for key, (step, t, q) in CENSUS_KEYS.items():
        c = table[key]
        out["census"].append(
            {
                "step": step,
                "t": t,
                "q": q,
                "N": [row[: CENSUS_C + 1] for row in c["N"][: CENSUS_K + 1]],
            }
        )
    for gs, prices in (("Q", BOUND_PRICES), ("T", [(1, 1)])):
        for p in prices:
            cen = wr.Census(gs, p)
            out["bounds"].append(
                {
                    "step": 1 if gs == "Q" else 2,
                    "t": p[0],
                    "q": p[1],
                    "K": list(range(3, wr.KMAX[gs] - 2)),
                    "c_min": [int(cen.cmin_from[K]) for K in range(3, wr.KMAX[gs] - 2)],
                }
            )
    for e in range(2, 10):
        out["ball_measure"].append([10.0**-e, wr.ball_measure(10.0**-e)])
    path = HERE / "golden_window.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
