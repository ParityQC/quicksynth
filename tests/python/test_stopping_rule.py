#  ===----------------------------------------------------------------------===//
#
#  Part of QuickSynth, under the MIT License.
#  See <repo-root>/LICENSE.txt for license information.
#  Copyright (C) 2026 Parity Quantum Computing GmbH (ParityQC)
#  SPDX-License-Identifier: MIT
#
#  ===----------------------------------------------------------------------===//

"""Model stopping rule through the one-call API: price check, a price without a census,
default, the level search on both gate sets and worker independence. Unit tests:
tests/cpp/test_policy.cpp and tests/cpp/search_scales/test_level_search.cpp.
"""

from __future__ import annotations

import numpy as np
import pytest

import quicksynth as sq
from oracles import haar_random_unitary
from quicksynth.cli import build_parser

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)


def _rotation(theta: float, n: tuple[float, float, float]) -> np.ndarray:
    """exp(-i theta/2 n.sigma), n normalised."""
    x, y, z = np.asarray(n, dtype=float) / np.linalg.norm(n)
    return np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * (
        x * X + y * Y + z * Z
    )


def _walks(r: sq.SynthesisResult, points: bool = False) -> list[tuple]:
    """Search, scales and optionally points of each logged walk."""
    return [
        (e["search"], e["scale"], e.get("prefix_scale"))
        + ((e["points"],) if points else ())
        for e in r.log
    ]


# --- the price ------------------------------------------------------------------------


def test_the_model_stopping_rule_refuses_a_t_price_above_two_q() -> None:
    with pytest.raises(ValueError, match="t_cost"):
        sq.synthesise(np.eye(2), 1e-3, t_cost=3, q_cost=1, stopping_rule="model")


# --- the census -----------------------------------------------------------------------


def test_a_price_without_a_census_synthesises_as_under_the_fixed_stopping_rule(
    calibration_targets: list[np.ndarray],
) -> None:
    # the census would need over 1e10 costs per scale at this price
    V = calibration_targets[2]
    runs = [
        sq.synthesise(V, 1e-4, q_cost=10**9, stopping_rule=w)
        for w in ("fixed", "model")
    ]
    assert runs[0].word == runs[1].word
    assert _walks(runs[0], points=True) == _walks(runs[1], points=True)


# --- the stopping rule in the searches ------------------------------------------------


def test_fixed_is_the_default_and_unknown_stopping_rules_raise() -> None:
    assert sq.SynthesisConfig().stopping_rule == "fixed"
    assert sq.QuickSynth().config.stopping_rule == "fixed"
    assert build_parser().parse_args(["1", "1e-3"]).stopping_rule == "fixed"
    with pytest.raises(ValueError, match="stopping rule"):
        sq.SynthesisConfig(stopping_rule="adaptive")  # type: ignore[arg-type]


def test_below_split_below_the_model_rule_is_the_sqrt_t_default_search(
    calibration_targets: list[np.ndarray],
) -> None:
    # above it the model rule also splits after the scan's answer
    V = _rotation(0.7, (0.0, 0.6, 0.5))
    for U in (V, calibration_targets[1]):
        runs = [sq.synthesise(U, 1e-6, stopping_rule=w) for w in ("fixed", "model")]
        assert runs[0].word == runs[1].word
        assert _walks(runs[0], points=True) == _walks(runs[1], points=True)


def test_on_clifford_t_the_level_search_walks_finer_levels_past_its_first_answer(
    calibration_targets: list[np.ndarray],
) -> None:
    """Whole scales up to the first answer, then finer levels where worth it: target 10
    at 1e-4 walks one."""
    V = calibration_targets[10]
    whole = sq.synthesise(V, 1e-4, gateset="clifford_t", fine_levels=False)
    assert not any("sub" in e for e in whole.log)
    for rule in ("fixed", "model"):
        r = sq.synthesise(V, 1e-4, gateset="clifford_t", stopping_rule=rule)
        assert r.distance <= 1e-4 and r.n_q == 0
        if r.certified and whole.certified:
            assert r.cost == whole.cost
        scans = [e for e in r.log if e["search"] == "scan"]
        assert scans and all(e["stage"] == 1 for e in r.log)
        first = next(k for k, e in enumerate(scans) if e["best_cost"] is not None)
        assert not any("sub" in e for e in scans[: first + 1])
        assert any("sub" in e for e in scans[first + 1 :])
    # log is not serialised
    assert "log" not in r.as_dict()


@pytest.mark.slow
@pytest.mark.parametrize("eps", [1e-4, 1e-6])
def test_model_stopping_rule_is_deterministic(
    eps: float, calibration_targets: list[np.ndarray]
) -> None:
    for V in calibration_targets[:3]:
        runs = [
            sq.synthesise(V, eps, stopping_rule="model", workers=w) for w in (1, 1, 4)
        ]
        assert len({r.word for r in runs}) == 1
        assert _walks(runs[0]) == _walks(runs[1]) == _walks(runs[2])
        assert runs[0].distance <= eps


@pytest.mark.slow
def test_model_stopping_rule_on_clifford_t_below_1e_7_answers() -> None:
    V = haar_random_unitary(np.random.default_rng(2))
    r = sq.synthesise(V, 1e-8, gateset="clifford_t", stopping_rule="model")
    assert r.distance <= 1e-8 and r.n_q == 0
    assert any(e["search"] == "split" for e in r.log)
