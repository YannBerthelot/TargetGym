"""Whether certified standard errors mean what they say (audit 2026-12-25:
tests-4, oracle-2, oracle-11, oracle-13, oracle-16).

Contract:

- ``se`` is the standard deviation of ``mean`` as an estimator: over many
  independent seeds, ``(mean - exact) / se`` has variance 1 under ``"mc"``
  (a z-score) and ``df / (df - 2)`` under ``"rqmc"``, whose ``se`` rests on
  ``replicates`` replicate means (Student t with ``df = replicates - 1``).
- ``df`` is the degrees of freedom of that error: ``n - 1`` under ``"mc"``,
  ``replicates - 1`` under ``"rqmc"``. ``interval(level)`` is the Student t
  interval ``mean +- t_{df} se``. RQMC refuses fewer than 4 replicates, where
  the error itself is too noisy to use.
- A suite's ``se`` holds when its scenarios run on the same seeds and points
  (so their errors are correlated): it is computed from the aligned
  per-replicate (RQMC) or per-episode (MC) suite sums. Without those draws it
  is the bound that holds whatever the correlation, ``sum w_s se_s``.
- ``trip_rate`` is the share of rollouts that tripped: an episode made of two
  rollouts (an antithetic pair) reports the share of its two.
- One call draws at most 100 000 seeds, the stride between two ``seed``
  values, so blocks of different ``seed`` never overlap.

Oracles: closed-form integrals over the unit cube, the chi-square and Student t
laws of the z-scores, and hand counts.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from target_gym import certified

SEEDS = range(200)  # independent estimates, fixed so the test is deterministic


def _quadratic(u, seeds):
    return np.sum(np.asarray(u) ** 2, axis=1)


def _indicator(u, seeds):
    u = np.asarray(u)
    return (u[:, 0] + u[:, 1] < 0.6).astype(float)


# E[sum_j u_j^2] over [0,1)^4 = 4/3; E[1{u_0 + u_1 < 0.6}] = 0.6^2 / 2 = 0.18,
# a triangle. (A cut along one axis would not do for RQMC: a net's points are
# stratified along each axis, so its count below the cut barely varies, and
# eight replicates can agree exactly, se 0.)
EXACT = {_quadratic: 4.0 / 3.0, _indicator: 0.18}


def _band(method):
    """Bounds on the mean of 200 squared z-scores, at about 4 sd of that mean.

    MC: z is standard normal, z^2 is chi-square(1), mean 1, variance 2. RQMC:
    z is Student t with 7 df, E[t^2] = 7/5 and E[t^4] = 3 * 49 / (5 * 3)
    = 9.8, so Var[t^2] = 9.8 - 1.96 = 7.84."""
    n = len(SEEDS)
    if method == "mc":
        lo, hi = stats.chi2.ppf([5e-5, 1 - 5e-5], n)
        return lo / n, hi / n
    mean, sd = 7.0 / 5.0, np.sqrt(7.84 / n)
    return mean - 4 * sd, mean + 4 * sd


# Under RQMC each of the 200 estimates scrambles 8 Sobol nets: 1 600 for a
# calibration and 8 000 for the suite's five scenarios, which takes those cases
# past the small tier's 1 s a test (pytest --durations). Fewer seeds or
# replicates would widen the bands, so the RQMC cases run in the medium tier.
METHODS = ["mc", pytest.param("rqmc", marks=pytest.mark.medium)]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("f", [_quadratic, _indicator], ids=["quadratic", "indicator"])
def test_the_error_is_calibrated_on_a_closed_form_integral(method, f):
    z = []
    for k in SEEDS:
        v = certified.integrate(f, 4, method, episodes=256, replicates=8, seed=k)
        z.append((v.mean - EXACT[f]) / v.se)
    lo, hi = _band(method)
    assert lo < np.mean(np.square(z)) < hi


def _scenario_values(method, k):
    """One value per cstr scenario on seed ``k``: each scenario's integrand over
    its weight, so every weighted term is the quadratic plus a small part of its
    own, and the terms share their points (the same seed and dimension)."""
    w = certified.weights("cstr")
    values = {}
    for i, s in enumerate(w):

        def f(u, seeds, i=i, s=s):
            return (_quadratic(u, seeds) + 0.1 * i * np.asarray(u)[:, 1]) / w[s]

        values[s] = certified.integrate(f, 4, method, 256, replicates=8, seed=k)
    # Each weighted term's mean: 4/3 + 0.1 i / 2.
    exact = sum(4.0 / 3.0 + 0.05 * i for i in range(len(w)))
    return values, exact


@pytest.mark.parametrize("method", METHODS)
def test_a_suites_error_holds_when_its_scenarios_share_seeds(method):
    z = []
    for k in SEEDS:
        values, exact = _scenario_values(method, k)
        v = certified.suite("cstr", values)
        z.append((v.mean - exact) / v.se)
    lo, hi = _band(method)
    assert lo < np.mean(np.square(z)) < hi


def test_without_its_draws_a_suites_error_is_the_bound_for_any_correlation():
    w = certified.weights("cstr")
    values = {s: certified.Value(1.0, 0.1 * (i + 1), 10, "mc") for i, s in enumerate(w)}
    v = certified.suite("cstr", values)
    assert v.se == pytest.approx(sum(w[s] * values[s].se for s in w))


@pytest.mark.parametrize("method, df", [("mc", 255), ("rqmc", 7)])
def test_a_value_carries_its_degrees_of_freedom(method, df):
    v = certified.integrate(_quadratic, 4, method, episodes=256, replicates=8)
    assert v.df == df
    values, _ = _scenario_values(method, 0)
    assert certified.suite("cstr", values).df == df


def test_the_interval_is_students_t_on_those_degrees_of_freedom():
    v = certified.integrate(_quadratic, 4, "rqmc", episodes=256, replicates=8)
    lo, hi = v.interval(0.95)
    half = 2.364624 * v.se  # t_{7, 0.975}, from a table
    assert lo == pytest.approx(v.mean - half, rel=1e-6)
    assert hi == pytest.approx(v.mean + half, rel=1e-6)


@pytest.mark.parametrize("replicates", [1, 2, 3])
def test_rqmc_refuses_fewer_than_four_replicates(replicates):
    with pytest.raises(ValueError, match="replicates"):
        certified.integrate(_quadratic, 4, "rqmc", episodes=64, replicates=replicates)


def test_an_episode_of_two_rollouts_reports_the_share_that_tripped():
    # Four episodes of two rollouts: one twin tripped, none, both, one twin.
    def f(u, seeds):
        return np.zeros(len(seeds)), np.array([0.5, 0.0, 1.0, 0.5] * (len(seeds) // 4))

    v = certified.integrate(f, 2, "mc", episodes=64)
    assert v.trip_rate == pytest.approx(4.0 / 8.0)


def test_one_call_draws_at_most_the_stride_between_seed_blocks():
    def f(u, seeds):
        return np.zeros(len(seeds))

    assert certified.integrate(f, 0, "mc", episodes=100_000).episodes == 100_000
    with pytest.raises(ValueError, match="100"):
        certified.integrate(f, 0, "mc", episodes=100_001)
