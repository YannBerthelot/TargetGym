"""certified's calling conventions (audit 2026-12-25: oracle-3, oracle-4,
oracle-5, oracle-6, oracle-15, oracle-19, oracle-20).

Contract (docs/certified-evaluation.md):

- ``seeds=`` runs ``"mc"`` on exactly those seeds; under ``"auto"`` it runs
  ``"mc"`` there too, and any other method refuses them (ValueError) rather
  than dropping them.
- ``jit=False`` runs a plain ``policy(obs)`` on the host, one episode at a
  time, as ``tg.score(jit=False)`` does, so NumPy code that cannot be traced
  works; on the same seeds it scores as the same law compiled.
- ``Evaluator`` under ``"auto"`` builds on every scored task; a task whose
  ``auto`` is its seed set runs ``"mc"`` there.
- A plant whose reset makes other draws than the design model's cannot be
  paired under RQMC: ``gap`` and ``Evaluator`` refuse it (ValueError) before
  anything runs.
- An ``Evaluator`` call takes other plants of the same split as data: they
  give what an Evaluator built on them gives, and nothing compiles. Plants of
  another split are refused (ValueError).
- A suite whose scenarios ran different methods is labelled ``"auto"``.
- ``window(task, scenario)`` is the scored window ``(a, b)`` and the episode's
  length ``T``; ``differential`` is ``(b - a) v_at - (b - clip(t, a, b)) rho``.

Oracles: hvac's declared window (hvac/scenarios.py: three unscored days, seven
scored, two tail days, of 96 steps each), hand arithmetic, and runs of the same
episodes by another path.
"""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import monitoring

import target_gym as tg
from target_gym import certified, transfer
from target_gym.registry import REGISTRY

COMPILES: list = []
monitoring.register_event_duration_secs_listener(
    lambda name, secs, **kw: (
        COMPILES.append(name) if name.endswith("backend_compile_duration") else None
    )
)


@pytest.mark.parametrize("method", ["rqmc+kl", "seed_set"])
def test_seeds_are_refused_by_a_method_that_cannot_run_them(method):
    ref = tg.make_reference("hvac")
    with pytest.raises(ValueError, match="seeds"):
        certified.value("hvac", ref, "normal", method=method, seeds=[200], episodes=16)


@pytest.mark.medium
def test_auto_with_seeds_runs_mc_on_exactly_those_seeds():
    ref = tg.make_reference("hvac")  # auto: rqmc+kl
    got = certified.value("hvac", ref, "normal", seeds=[200, 201], episodes=16)
    want = certified.value("hvac", ref, "normal", method="mc", seeds=[200, 201])
    assert got.method == "mc" and got.episodes == 2
    assert got.mean == want.mean


def _mid():
    space = REGISTRY["cstr"].make_env().action_space(tg.make("cstr")[1])
    return (np.asarray(space.low) + np.asarray(space.high)) / 2.0


@pytest.mark.medium
def test_a_numpy_policy_runs_on_the_host_with_jit_false():
    mid = _mid()

    def numpy_policy(obs):  # np.asarray of a tracer raises: it cannot be traced
        return mid + 0.0 * np.asarray(obs)[: mid.size]

    kw = dict(method="mc", seeds=[200])
    host = certified.value("cstr", numpy_policy, "normal", jit=False, **kw)
    compiled = certified.value("cstr", lambda obs: jnp.asarray(mid), "normal", **kw)
    # One jitted step a call against a scanned rollout, float32 both: the same
    # bound as test_host_policies.py's.
    assert host.mean == pytest.approx(compiled.mean, rel=5e-5)


# No task's auto is its seed set since wind_turbine's moved to MC (2026-12-25),
# so the test gives cstr one, as wind_turbine's was from 2026-12-06.
@pytest.mark.medium
def test_an_auto_evaluator_on_a_seed_set_task_builds_and_runs_mc(monkeypatch):
    monkeypatch.setitem(certified.AUTO, "cstr", "seed_set")
    ev = certified.Evaluator(
        "cstr", tg.make_reference("cstr"), None, scenarios=["normal"], episodes=4
    )
    out = ev(None, seed=0)["design"]
    assert out.method == "mc" and out.episodes == 4 and np.isfinite(out.mean)


def _extra_draw_plant():
    """cstr with one more reset draw than the design model, otherwise the same."""
    env = REGISTRY["cstr"].make_env()

    class ExtraDraw(type(env)):
        def reset_env(self, key, params):
            jax.random.uniform(jax.random.fold_in(key, 99))
            return super().reset_env(key, params)

    plant_env = copy.copy(env)
    plant_env.__class__ = ExtraDraw
    return certified.Plant(plant_env, lambda p: p)


@pytest.mark.parametrize("method", ["rqmc", "rqmc+anti"])
def test_rqmc_refuses_a_plant_whose_reset_draws_differ(method):
    ref = tg.make_reference("cstr")
    with pytest.raises(ValueError, match="draws"):
        certified.gap(
            "cstr", ref, "normal", plant=_extra_draw_plant(), method=method, episodes=16
        )


@pytest.mark.medium
def test_the_evaluator_refuses_a_plant_whose_reset_draws_differ():
    with pytest.raises(ValueError, match="draws"):
        certified.Evaluator(
            "cstr", tg.make_reference("cstr"), None, scenarios=["normal"],
            plants=[_extra_draw_plant()], episodes=16, method="rqmc",
        )  # fmt: skip


@pytest.mark.medium
def test_an_evaluator_call_takes_other_plants_of_its_split_as_data():
    ref = tg.make_reference("cstr")
    dev = transfer.list_plants("cstr", "dev", 1)
    kw = dict(scenarios=["normal"], episodes=8, method="mc")
    ev = certified.Evaluator("cstr", ref, None, plants=[dev[0]], **kw)
    alone = certified.Evaluator("cstr", ref, None, plants=[dev[1]], **kw)
    COMPILES.clear()
    got = ev(None, seed=2, plants=[dev[1]])["plants"][0]["value"]
    assert COMPILES == []
    want = alone(None, seed=2)["plants"][0]["value"]
    assert got.mean == pytest.approx(want.mean, rel=1e-6)
    test = transfer.list_plants("cstr", "test", 1)
    with pytest.raises(ValueError, match="split"):
        ev(None, seed=2, plants=[test[0]])


def test_a_suite_of_mixed_methods_is_labelled_auto():
    def f(u, seeds):
        return np.sum(np.asarray(u), axis=1)

    w = certified.weights("cstr")
    values = {
        s: certified.integrate(f, 2, "mc" if i % 2 else "rqmc", 64, seed=1)
        for i, s in enumerate(w)
    }
    assert certified.suite("cstr", values).method == "auto"


def test_hvacs_window_is_its_scored_days():
    assert certified.window("hvac", "normal") == (3 * 96, 10 * 96, 12 * 96)


@pytest.mark.parametrize(
    "t, want",
    [
        (100, 672 * 0.5 - 672 * 0.4),  # before the window: all of it is left
        (500, 672 * 0.5 - 460 * 0.4),  # 960 - 500 steps left
        (960, 672 * 0.0 - 0 * 0.4),  # at its end nothing is left (V = 0)
    ],
)
def test_the_differential_value_takes_rho_for_each_step_left(t, want):
    v = 0.0 if t >= 960 else 0.5
    got = certified.differential("hvac", "normal", v, t, 0.4)
    assert got == pytest.approx(want)
