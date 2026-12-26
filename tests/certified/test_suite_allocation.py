"""Episodes per scenario (audit item oracle-22).

Contract (``certified.value``, ``certified.gap``, ``certified.Evaluator``):
``episodes`` is one count for every scenario, or a mapping from scenario to its
own count, so a scenario of small weight need not cost as much as the one
that carries the suite. The suite's error stays calibrated: scenarios of one
call share seeds (and, under RQMC, scrambles) episode by episode, whatever
their counts, and the suite's error is built from blocks that are
independent of each other.

Oracle: as in ``test_se_calibration.py``, a closed-form integral over the unit
cube, here with a term drawn from the seed itself, so two scenarios meeting the
same seed share that term as two scenarios of a task share step noise. Over
200 independent seeds the squared z-scores average 1 (MC) or 7/5 (Student t
on 7 degrees of freedom, RQMC's 8 replicates).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import target_gym as tg
from target_gym import certified

SEEDS = range(200)
METHODS = ["mc", pytest.param("rqmc", marks=pytest.mark.medium)]


def _band(method):
    n = len(SEEDS)
    if method == "mc":
        lo, hi = stats.chi2.ppf([5e-5, 1 - 5e-5], n)
        return lo / n, hi / n
    mean, sd = 7.0 / 5.0, np.sqrt(7.84 / n)  # t_7: E t^2 = 7/5, Var t^2 = 7.84
    return mean - 4 * sd, mean + 4 * sd


def _noise(seeds):
    """A standard normal per seed, the same wherever the seed is met."""
    return np.array([np.random.default_rng(int(s)).standard_normal() for s in seeds])


def _values(method, k, counts):
    """One value per cstr scenario on seed ``k``, scenario ``i`` on
    ``counts[i]`` episodes: each weighted term is ``sum u_j^2`` plus the seed's
    normal, means 4/3 and 0."""
    w = certified.weights("cstr")
    values = {}
    for i, s in enumerate(w):

        def f(u, seeds, s=s):
            return (np.sum(np.asarray(u) ** 2, axis=1) + _noise(seeds)) / w[s]

        values[s] = certified.integrate(f, 4, method, counts[i], replicates=8, seed=k)
    return values, len(w) * 4.0 / 3.0


@pytest.mark.parametrize("method", METHODS)
def test_a_suites_error_holds_when_its_scenarios_run_different_episodes(method):
    counts = [64, 128, 256, 64, 512]
    z = []
    for k in SEEDS:
        values, exact = _values(method, k, counts)
        v = certified.suite("cstr", values)
        z.append((v.mean - exact) / v.se)
    lo, hi = _band(method)
    assert lo < np.mean(np.square(z)) < hi


@pytest.mark.medium
@pytest.mark.parametrize("method", ["mc", "rqmc"])
def test_value_runs_each_scenario_on_its_own_episodes(method):
    w = certified.weights("cstr")
    counts = dict(zip(w, [16, 32, 16, 64, 16][: len(w)]))
    v = certified.value("cstr", tg.make_reference("cstr"), method=method,
                        episodes=counts, replicates=4)  # fmt: skip
    assert {s: x.episodes for s, x in v.scenarios.items()} == counts
    assert v.episodes == sum(counts.values())
    assert v.blocks is not None  # the suite's error comes from aligned blocks


@pytest.mark.medium
def test_the_evaluator_runs_each_scenario_on_its_own_episodes():
    w = certified.weights("cstr")
    counts = dict(zip(w, [8, 16, 8, 32, 8][: len(w)]))
    ev = certified.Evaluator("cstr", tg.make_reference("cstr"), None,
                             method="rqmc", episodes=counts, replicates=4)  # fmt: skip
    out = ev(None, seed=0)
    assert {s: x.episodes for s, x in out["scenarios"].items()} == counts
    assert out["design"].blocks is not None


def test_a_count_mapping_must_name_every_scenario():
    w = certified.weights("cstr")
    first = next(iter(w))
    with pytest.raises(KeyError):
        certified.value("cstr", tg.make_reference("cstr"), episodes={first: 16})
