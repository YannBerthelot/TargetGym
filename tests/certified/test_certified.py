"""Certified values (docs/proposals/sim-to-real-0.8.0.md, section 1).

Contract:

- ``certified.integrate(f, dim, method, episodes, replicates, seed)`` is the
  mean of ``f(u, seeds)`` over the unit cube ``[0, 1)^dim`` with its standard
  error. ``"mc"``: independent points, ``se`` the sample standard deviation over
  ``sqrt(n)``. ``"rqmc"``: ``replicates`` independently scrambled Sobol nets,
  ``se`` the replicate means' standard deviation over ``sqrt(replicates)``.
  Each episode also gets its own fresh seed.
- ``certified.value(task, policy, scenario)`` is the expectation of the
  per-seed cost ``tg.score`` averages in that scenario. With no scenario it is
  the scenarios weighted by their share of operating time
  (``tg.list_scenarios``), the error from the per-episode suite sums, since
  every scenario runs on the same seeds. With
  ``seeds``, ``"mc"`` runs exactly those seeds, so on a v1 record's seeds it
  is the record.
- ``certified.gap(task, policy, plant=plant)`` is the value on the plant less the
  value on the design model, paired seed for seed.
- Policies run compiled; one that runs on the host takes ``"mc"`` or
  ``"seed_set"`` only (tests/certified/test_host_policies.py).
- ``scorecard.rollouts(env=...)`` with the design env is the same run; with
  ``uniforms``, each episode's reset reads its own row (``scripted_draws``).

Oracles: closed-form integrals, the v1 records' per-scenario J (recorded by
``tg.score``), and identities (a plant equal to the design has no gap).
"""

from __future__ import annotations

import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, scorecard
from target_gym.registry import REGISTRY

RECORDS = pathlib.Path(certified.__file__).parent / "data" / "v1_records"


def _quadratic(u, seeds):
    return np.sum(np.asarray(u) ** 2, axis=1)


# E[sum_j u_j^2] over [0,1)^4 = 4/3; Var = 4 (1/5 - 1/9) = 16/45 per point.
EXACT, VAR = 4.0 / 3.0, 16.0 / 45.0


def test_mc_integral_of_a_quadratic_has_its_closed_form_and_textbook_error():
    v = certified.integrate(_quadratic, 4, "mc", episodes=4096, seed=3)
    assert abs(v.mean - EXACT) < 4 * v.se
    # The sample sd of 4096 points is within a few % of the true one.
    assert v.se == pytest.approx(np.sqrt(VAR / 4096), rel=0.1)
    assert v.episodes == 4096 and v.method == "mc"


def test_rqmc_integral_is_unbiased_and_far_tighter_than_mc_on_a_smooth_integrand():
    v = certified.integrate(_quadratic, 4, "rqmc", episodes=4096, replicates=8, seed=3)
    assert abs(v.mean - EXACT) < 4 * v.se
    # Scrambled nets on a smooth integrand: variance well below MC's 1/n.
    assert v.se < np.sqrt(VAR / 4096) / 10
    assert v.episodes == 4096 and v.method == "rqmc"


def test_each_episode_gets_its_own_seed():
    seen = []

    def f(u, seeds):
        seen.extend(seeds)
        return np.zeros(len(seeds))

    certified.integrate(f, 2, "rqmc", episodes=64, replicates=4, seed=0)
    assert len(seen) == len(set(seen)) == 64


@pytest.mark.parametrize("method", ["mc", "rqmc"])
def test_the_trip_rate_is_the_share_of_episodes_that_tripped(method):
    # One episode in four trips: those on a seed divisible by 4 (the seeds are
    # consecutive), whatever its cost.
    def f(u, seeds):
        return np.zeros(len(seeds)), np.asarray(seeds) % 4 == 0

    v = certified.integrate(f, 2, method, episodes=64, replicates=4)
    assert v.trip_rate == 0.25
    assert certified.integrate(_quadratic, 2, method, episodes=64).trip_rate is None


def test_rqmc_needs_power_of_two_nets():
    with pytest.raises(ValueError):
        certified.integrate(_quadratic, 4, "rqmc", episodes=96, replicates=8)


def _cstr_rollouts(seeds, **kw):
    spec = REGISTRY["cstr"]
    params = spec.make_test_params(max_steps_in_episode=40)
    return scorecard.rollouts(spec, params, tg.make_expert("cstr"), seeds, **kw)


def test_rollouts_on_the_design_env_passed_explicitly_are_the_same_episodes():
    want = _cstr_rollouts((200, 201, 202))
    got = _cstr_rollouts((200, 201, 202), env=REGISTRY["cstr"].make_env())
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])


def test_rollouts_resets_read_their_row_of_uniforms():
    rng = np.random.default_rng(0)
    a, b = rng.random(4096), rng.random(4096)
    # Episodes on one seed share their step keys: only the reset rows differ.
    out = _cstr_rollouts((500, 500, 500), uniforms=jnp.asarray(np.stack([a, a, b])))
    again = _cstr_rollouts((500, 500, 500), uniforms=jnp.asarray(np.stack([a, a, b])))
    np.testing.assert_array_equal(out["reward"][0], out["reward"][1])
    assert np.any(out["reward"][0] != out["reward"][2])
    np.testing.assert_array_equal(out["reward"], again["reward"])


@pytest.mark.medium
def test_value_leaves_the_callers_compiled_functions_cached():
    f = jax.jit(lambda x: x * 3.0)
    f(1.0)
    certified.value(
        "cstr", tg.make_reference("cstr"), "normal", method="rqmc", episodes=16
    )
    assert f._cache_size() == 1


# --- on the scored runs (compiles at full length) ------------------------------


def _record(task):
    return json.loads((RECORDS / f"{task}.json").read_text())


@pytest.mark.medium
@pytest.mark.records
@pytest.mark.parametrize("task", ["cstr", "reactor"])
def test_mc_on_a_records_seeds_is_the_record(task):
    rec = _record(task)
    ref = tg.make_reference(task)
    v = certified.value(task, ref, method="mc", seeds=rec["seeds"])
    for row in rec["lines"]["expert"]["scenarios"]:
        got = v.scenarios[row["scenario"]]
        assert got.mean == pytest.approx(row["J_reference"], rel=1e-5), row["scenario"]
        assert got.trip_rate == row["reference_trips"] / len(rec["seeds"])
    assert v.mean == pytest.approx(rec["lines"]["expert"]["J_reference"], rel=1e-5)


@pytest.mark.medium
@pytest.mark.records
def test_mc_on_a_records_seeds_reproduces_its_do_nothing_line():
    # The record's own policy: actuators held where the reset left them, read
    # from the state once (scripts/record_v1.py), one per scenario.
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "scripts"))
    from record_v1 import nothing

    rec = _record("cstr")
    v = certified.value("cstr", nothing("cstr"), method="mc", seeds=rec["seeds"])
    # The record ran these episodes one at a time, the evaluator runs them in
    # one batch, and XLA orders the float32 sums differently. On bob
    # (2026-12-02), one at a time reproduced every scenario to 1e-10, while the
    # batch moved catalyst_loss's J by 1.2e-4 (a stiff upset) and the others
    # by 1e-7. At catalyst_loss's weight of 0.1, the suite moves by 1.5e-5.
    assert v.mean == pytest.approx(rec["lines"]["nothing"]["J"], rel=5e-5)


@pytest.mark.medium
def test_the_suite_weights_the_scenarios_by_operating_time():
    v = certified.value("cstr", tg.make_reference("cstr"), method="mc", episodes=8)
    w = tg.list_scenarios("cstr")
    assert set(v.scenarios) == set(w)
    assert v.mean == pytest.approx(sum(w[s] * v.scenarios[s].mean for s in w))
    # Every scenario runs on the same 8 seeds, so episode i of each is drawn
    # together: the suite's error is that of the 8 per-episode suite sums
    # (owner, 2026-12-25, replacing the independence formula pinned here).
    sums = sum(w[s] * np.asarray(v.scenarios[s].blocks) for s in w)
    assert v.se == pytest.approx(sums.std(ddof=1) / np.sqrt(8))
    assert v.df == 7
    assert v.episodes == 8 * len(w)


@pytest.mark.medium
def test_rqmc_agrees_with_mc_on_cstr_and_is_tighter():
    ref = tg.make_reference("cstr")
    mc = certified.value(ref.task, ref, "normal", method="mc", episodes=1024, seed=1)
    q = certified.value(ref.task, ref, "normal", method="rqmc", episodes=1024, seed=2)
    assert abs(mc.mean - q.mean) < 4 * np.hypot(mc.se, q.se)
    assert q.se < mc.se


@pytest.mark.medium
def test_runs_on_different_seeds_are_not_paired():
    ref = tg.make_reference("cstr")
    kw = dict(method="mc", episodes=4)
    a = certified.sample("cstr", ref, "normal", seed=1, **kw)
    b = certified.sample("cstr", ref, "normal", seed=2, **kw)
    with pytest.raises(ValueError):
        certified.paired(a, b)
    assert certified.paired(a, a).mean == 0.0


@pytest.mark.medium
@pytest.mark.parametrize("method", ["mc", "rqmc"])
def test_a_plant_equal_to_the_design_has_no_gap_beyond_float32_rounding(method):
    # Bit for bit on the locked stack; on JAX 0.11 the plant's program rounds
    # apart from the design's by at most about N * 2**-24 of an episode's cost,
    # N the window's steps (the reasoning is in test_evaluator.py's twin).
    same = certified.Plant(REGISTRY["cstr"].make_env(), lambda params: params)
    ref = tg.make_reference("cstr")
    g = certified.gap("cstr", ref, "normal", plant=same, method=method, episodes=64)
    v = certified.value("cstr", ref, "normal", method=method, episodes=64)
    bound = int(ref.params("normal").max_steps_in_episode) * 2.0**-24 * v.mean
    assert abs(g.mean) <= bound and g.se <= bound


#: The estimators docs/certified-evaluation.md offers.
_OFFERED = {"mc", "rqmc", "rqmc+anti", "rqmc+kl", "seed_set"}


@pytest.mark.parametrize("task", sorted(certified.AUTO))
def test_auto_names_an_offered_method_for_scenarios_the_task_has(task):
    # Contract: AUTO maps a task to a method, or each of its scenarios to one
    # with "*" for the rest. A key naming no scenario of the task would leave
    # that scenario on "*" without a word.
    pick = certified.AUTO[task]
    picks = pick if isinstance(pick, dict) else {"*": pick}
    assert set(picks) <= set(tg.list_scenarios(task)) | {"*"}
    assert set(picks.values()) <= _OFFERED
    assert isinstance(pick, str) or "*" in pick
