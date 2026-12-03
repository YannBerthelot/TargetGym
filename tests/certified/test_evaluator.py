"""The compiled evaluator (``certified.Evaluator``), for use beside training.

Contract (owner, 2026-12-03: the query must be "stupidly efficient", compiled
once, no recompile per evaluation):

- everything is compiled when the evaluator is built; a call with new policy
  weights, a new seed, or any of its plants compiles nothing;
- building and calling it leaves the caller's own compiled functions cached;
- its values estimate what ``certified.value`` estimates (same expectation,
  its own episodes): they agree within their errors;
- its plants' gaps are paired with the design model on common random numbers:
  a plant equal to the design has a gap of exactly 0;
- a population of weights runs in one call and gives each member what a call
  with that member alone gives.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import monitoring

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY

COMPILES: list = []
monitoring.register_event_duration_secs_listener(
    lambda name, secs, **kw: (
        COMPILES.append(name) if name.endswith("backend_compile_duration") else None
    )
)


def _linear(theta, memory, obs):
    """cstr's two moves as an affine map of the observation: weights to vary."""
    return jnp.tanh(theta["w"] @ obs + theta["b"]), memory


def _theta(scale):
    return {"w": jnp.zeros((2, 5)) + scale, "b": jnp.zeros(2)}


def _policy():
    return certified.Policy(_linear, lambda theta: jnp.zeros(()))


def _obs_size():
    env = REGISTRY["cstr"].make_env()
    return env.observation_space(REGISTRY["cstr"].make_test_params()).shape[0]


@pytest.fixture(scope="module")
def cstr_ev():
    assert _obs_size() == 5  # _linear's weights read cstr's five channels
    return certified.Evaluator(
        "cstr", _policy(), _theta(0.0), scenarios=["normal"], episodes=8,
        method="mc",
    )  # fmt: skip


@pytest.mark.medium
def test_calls_compile_nothing_after_the_build(cstr_ev):
    COMPILES.clear()
    a = cstr_ev(_theta(0.0), seed=0)
    b = cstr_ev(_theta(0.01), seed=1)
    c = cstr_ev(_theta(0.02), seed=2)
    assert COMPILES == []
    assert len({a["design"].mean, b["design"].mean, c["design"].mean}) == 3


@pytest.mark.medium
def test_the_callers_compiled_functions_stay_cached():
    f = jax.jit(lambda x: x * 3.0)
    f(1.0)
    ref = tg.make_reference("cstr")
    ev = certified.Evaluator(
        "cstr", ref, None, scenarios=["normal"], episodes=16, method="rqmc"
    )
    ev(None, seed=0)
    assert f._cache_size() == 1


@pytest.mark.medium
@pytest.mark.parametrize("method", ["mc", "rqmc"])
def test_it_estimates_what_value_estimates(method):
    ref = tg.make_reference("cstr")
    ev = certified.Evaluator(
        "cstr", ref, None, scenarios=["normal"], episodes=512, method=method
    )
    got = ev(None, seed=3)["design"]
    want = certified.value("cstr", ref, "normal", method=method, episodes=512)
    assert abs(got.mean - want.mean) < 4 * np.hypot(got.se, want.se) + 1e-6


@pytest.mark.medium
def test_a_plant_equal_to_the_design_has_no_gap():
    ref = tg.make_reference("cstr")
    same = certified.Plant(REGISTRY["cstr"].make_env(), lambda p: p)
    ev = certified.Evaluator(
        "cstr", ref, None, scenarios=["normal"], plants=[same, same], episodes=16,
        method="rqmc",
    )  # fmt: skip
    out = ev(None, seed=0)
    for plant in out["plants"]:
        assert plant["gap"].mean == 0.0 and plant["gap"].se == 0.0


@pytest.mark.medium
def test_a_population_runs_as_its_members_do():
    thetas = jax.tree.map(lambda *x: jnp.stack(x), _theta(0.0), _theta(0.02))
    ev = certified.Evaluator(
        "cstr", _policy(), thetas, scenarios=["normal"], episodes=8, method="mc",
        population=2,
    )  # fmt: skip
    one = certified.Evaluator(
        "cstr", _policy(), _theta(0.0), scenarios=["normal"], episodes=8,
        method="mc",
    )  # fmt: skip
    both = ev(thetas, seed=4)
    for i, scale in enumerate((0.0, 0.02)):
        alone = one(_theta(scale), seed=4)["design"].mean
        assert both[i]["design"].mean == pytest.approx(alone, rel=1e-6)
