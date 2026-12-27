"""Combining certified values: sums, ratios and family means with honest errors.

Contract (``certified.combine``, ``certified.ratio``, ``certified.across``;
audit items oracle-2, s2r-8 and s2r-9):

- ``combine(values, weights)`` is ``sum_k w_k v_k`` with the error of that sum.
  Values run on the same ``seed`` share their seeds and scrambles, so their
  errors are correlated: the error comes from the aligned blocks (as a suite's
  does), and without blocks from the bound ``sum_k |w_k| se_k``.
- ``ratio(num, den)`` is ``num / den`` (a saving is ``1 - ratio(policy,
  reference)``) with its delta-method error from the aligned blocks.
- ``across(values)`` is the mean of values measured on a random sample of
  plants (or members), as an estimate of the mean over the whole family: its
  error adds the spread between plants to the noise the plants share, its
  ``df`` the two parts' Welch-Satterthwaite df (owner, re-audit 2).

Oracles: closed-form integrals over the unit cube, with a term drawn from the
seed so values on one seed share noise as plants on one seed share step noise,
and the chi-square and Student t laws of the z-scores over 200 seeds.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from target_gym import certified

SEEDS = range(200)


def _noise(seeds):
    return np.array([np.random.default_rng(int(s)).standard_normal() for s in seeds])


def _value(k, a, b, c=0.0, method="mc", episodes=256):
    """``a sum_j u_j^2 + b x_seed + c`` over [0,1)^4 on seed ``k``: mean
    ``4a/3 + c``. Values with the same ``k`` share ``x_seed`` episode by episode."""

    def f(u, seeds):
        return a * np.sum(np.asarray(u) ** 2, axis=1) + b * _noise(seeds) + c

    return certified.integrate(f, 4, method, episodes, replicates=8, seed=k)


def _within(z, method, df=None):
    n = len(z)
    if method == "mc" and df is None:
        lo, hi = stats.chi2.ppf([5e-5, 1 - 5e-5], n)
        return lo / n < np.mean(np.square(z)) < hi / n
    d = 7 if df is None else df  # Student t: E t^2 = d/(d-2), Var t^2 below
    m = d / (d - 2)
    var = 3 * d**2 / ((d - 2) * (d - 4)) - m**2
    return m - 4 * np.sqrt(var / n) < np.mean(np.square(z)) < m + 4 * np.sqrt(var / n)


METHODS = ["mc", pytest.param("rqmc", marks=pytest.mark.medium)]


@pytest.mark.parametrize("method", METHODS)
def test_a_weighted_sum_of_values_on_one_seed_has_a_calibrated_error(method):
    z = []
    for k in SEEDS:
        a, b = _value(k, 1.0, 1.0, method=method), _value(k, 2.0, -0.5, method=method)
        v = certified.combine({"a": a, "b": b}, {"a": 1.0, "b": -3.0})
        z.append((v.mean - (4.0 / 3.0 - 3.0 * 8.0 / 3.0)) / v.se)
    assert _within(z, method)


def test_without_blocks_a_sums_error_is_the_bound_for_any_correlation():
    a, b = certified.Value(1.0, 0.1, 10, "mc"), certified.Value(2.0, 0.3, 10, "mc")
    v = certified.combine({"a": a, "b": b}, {"a": 2.0, "b": -1.0})
    assert v.mean == pytest.approx(0.0)
    assert v.se == pytest.approx(2.0 * 0.1 + 1.0 * 0.3)


@pytest.mark.parametrize("method", METHODS)
def test_a_ratio_of_values_on_one_seed_has_a_calibrated_error(method):
    # num = sum u^2 + x (mean 4/3), den = sum u^2 + 0.5 x + 2 (mean 10/3).
    z = []
    for k in SEEDS:
        num = _value(k, 1.0, 1.0, method=method)
        den = _value(k, 1.0, 0.5, 2.0, method=method)
        r = certified.ratio(num, den)
        z.append((r.mean - 0.4) / r.se)
    assert _within(z, method)


def test_a_family_mean_counts_the_spread_between_plants():
    # Eight plants drawn from a family whose plant means spread with sd 0.3
    # around 4/3; every plant runs on the same seeds, so their noise is shared.
    rng = np.random.default_rng(7)
    z, P = [], 8
    for k in SEEDS:
        shifts = rng.normal(0.0, 0.3, P)
        plants = [_value(k, 1.0, 0.5, c, episodes=64) for c in shifts]
        v = certified.across(plants)
        s2, c = certified.across_parts(plants)  # Satterthwaite, 64 blocks: 63 df
        assert v.df == pytest.approx(
            (s2 / P + c) ** 2 / ((s2 / P) ** 2 / (P - 1) + c**2 / 63)
        )
        z.append((v.mean - 4.0 / 3.0) / v.se)
    assert _within(z, "t", df=P - 1)


def test_a_family_mean_without_spread_keeps_the_shared_noise():
    # Identical plants: the spread between them is 0, and the error is that of
    # one plant, whose noise every plant shares.
    one = _value(0, 1.0, 1.0)
    v = certified.across([one] * 8)
    assert v.mean == pytest.approx(one.mean)
    assert v.se == pytest.approx(one.se, rel=1e-6)


def test_a_constant_value_joins_the_alignment_whatever_its_method():
    # A scenario that costs the same on every episode (boiler_drum's normal
    # day costs exactly 0) has no error, so measured by MC it still adds only
    # a constant to every aligned block of RQMC values. Here f_b = -f_a point
    # by point on one seed's shared scrambles and noise, so a + b + 5 is 5 with
    # no error: the aligned sum sees it, the bound se_a + se_b would not.
    a = _value(3, 1.0, 1.0, method="rqmc")
    b = _value(3, -1.0, -1.0, method="rqmc")
    const = _value(3, 0.0, 0.0, c=5.0, method="mc")
    v = certified.combine({"a": a, "b": b, "c": const}, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert a.se > 0
    assert v.mean == pytest.approx(5.0)
    assert v.se == pytest.approx(0.0, abs=1e-9)
    assert v.df == 7
