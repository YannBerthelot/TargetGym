"""Two policies' suites keep their common random numbers when the suite mixes
MC and RQMC scenarios (re-audit 1 of 2026-12-26, item 3; glass_furnace and
battery run so).

Contract (``combine`` and ``ratio`` docstrings, docs "Comparing two runs"):
values run on the same ``seed`` share their seeds scenario by scenario, so a
sum or ratio of two suites pairs each scenario with its twin. Within one
method family the scenarios' blocks align; across the two families nothing is
known of the correlation, so the error adds the families' errors, a bound that
holds whatever the correlation. So, with policy B costing policy A plus a
constant on every episode (a pure shift), on identical draws:

- ``combine({"b": B, "a": A}, {"b": 1, "a": -1})`` has error 0, where the
  unpaired bound ``se_A + se_B`` is far from 0;
- ``ratio(C, A)`` with C twice A on every episode is 2 with error 0;
- with B's draws independent of A's, the error is the sum over the families
  of each family's own paired error, computed here from the blocks by hand.

Oracle: the shift and the scale make the true error 0; the by-hand family
errors use only ``sd / sqrt(n)`` on each family's weighted block sums.
"""

from __future__ import annotations

import numpy as np
import pytest

from target_gym import certified

W = {"steady": 0.7, "upset": 0.3}


def _value(blocks, method):
    b = np.asarray(blocks, float)
    se = float(b.std(ddof=1) / np.sqrt(b.size))
    return certified.Value(float(b.mean()), se, b.size, method, df=b.size - 1,
                           blocks=tuple(b.tolist()))  # fmt: skip


def _suite(mc_blocks, rqmc_blocks):
    """One policy's suite: an MC scenario (episode costs) and an RQMC one
    (replicate means), weighted by ``W``."""
    parts = {"steady": _value(mc_blocks, "mc"), "upset": _value(rqmc_blocks, "rqmc")}
    return certified.combine(parts, W)


RNG = np.random.default_rng(0)
MC = RNG.normal(1.0, 0.3, 64)
RQ = RNG.normal(2.0, 0.05, 8)


def test_a_mixed_suite_alone_has_no_aligned_blocks():
    # The premise: without pairing scenario by scenario, the suite's error
    # falls back to the bound over its scenarios.
    a = _suite(MC, RQ)
    assert a.blocks is None
    assert a.se == pytest.approx(0.7 * _value(MC, "mc").se + 0.3 * _value(RQ, "r").se)


def test_a_pure_shift_between_two_mixed_suites_has_no_error():
    a, b = _suite(MC, RQ), _suite(MC + 0.1, RQ + 0.1)
    d = certified.combine({"b": b, "a": a}, {"b": 1.0, "a": -1.0})
    assert d.mean == pytest.approx(0.1)
    assert d.se == pytest.approx(0.0, abs=1e-12)
    assert a.se + b.se > 0.01  # what the unpaired bound would have given


def test_a_pure_scale_between_two_mixed_suites_has_an_exact_ratio():
    a, c = _suite(MC, RQ), _suite(2.0 * MC, 2.0 * RQ)
    r = certified.ratio(c, a)
    assert r.mean == pytest.approx(2.0)
    assert r.se == pytest.approx(0.0, abs=1e-12)


def test_independent_draws_add_the_families_own_paired_errors():
    rng = np.random.default_rng(1)
    mc_b, rq_b = rng.normal(1.2, 0.3, 64), rng.normal(2.1, 0.05, 8)
    a, b = _suite(MC, RQ), _suite(mc_b, rq_b)
    d = certified.combine({"b": b, "a": a}, {"b": 1.0, "a": -1.0})
    # By hand: each family's weighted difference block by block, its sd over
    # the root of its count, then the two families' errors added.
    steady = 0.7 * (mc_b - MC)
    upset = 0.3 * (rq_b - RQ)
    want = steady.std(ddof=1) / np.sqrt(steady.size) + upset.std(ddof=1) / np.sqrt(
        upset.size
    )
    assert d.se == pytest.approx(want, rel=1e-9)
    assert d.df == 7  # the fewer of the two families' degrees of freedom
