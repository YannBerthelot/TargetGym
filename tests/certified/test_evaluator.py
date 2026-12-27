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
def test_a_plant_equal_to_the_design_has_no_gap_beyond_float32_rounding():
    # The design and the plants run as two compiled programs (the plants with a
    # batch axis more), so XLA may round them differently: bit for bit on the
    # locked stack (py3.11), up to 16 ulps of an episode's cost on JAX 0.11.2
    # (bob, 2026-12-08). An episode's cost is a float32 sum over the window's
    # N steps of non-negative costs, over N; evaluated in another order, it
    # moves by at most about N * 2**-24 of itself. So the gap's mean and se
    # stay within N * 2**-24 of the design's value. A plant that differs at
    # all (its first error at level 1) moves it by orders of magnitude more.
    ref = tg.make_reference("cstr")
    same = certified.Plant(REGISTRY["cstr"].make_env(), lambda p: p)
    ev = certified.Evaluator(
        "cstr", ref, None, scenarios=["normal"], plants=[same, same], episodes=16,
        method="rqmc",
    )  # fmt: skip
    out = ev(None, seed=0)
    n = int(ref.params("normal").max_steps_in_episode)  # cstr scores every step
    bound = n * 2.0**-24 * out["design"].mean
    for plant in out["plants"]:
        assert abs(plant["gap"].mean) <= bound and plant["gap"].se <= bound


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


# --- antithetic pairs on the steps' noise ("rqmc+anti") ---------------------------
# Contract: each episode also runs with every normal step draw mirrored (x to
# -x, a truncated normal about its mean), the pair averaged; the reset is
# shared. The pair's mean is the episode's expectation, so the estimate is
# unbiased. Where step noise carries the variance (distillation's normal days,
# instrument noise), the pair cancels its odd part. If mirroring missed the
# plant's draws (a jitted helper replaying an earlier trace), the pair would be
# two copies and its error bar RQMC's own.


@pytest.mark.medium
def test_antithetic_pairs_are_unbiased_and_cancel_step_noise():
    ref = tg.make_reference("distillation")
    kw = dict(scenarios=["normal"], episodes=256)
    anti = certified.Evaluator("distillation", ref, None, method="rqmc+anti", **kw)
    plain = certified.Evaluator("distillation", ref, None, method="rqmc", **kw)
    a, p = anti(None, seed=1)["design"], plain(None, seed=1)["design"]
    mc = certified.value("distillation", ref, "normal", method="mc", episodes=2048)
    assert abs(a.mean - mc.mean) < 4 * np.hypot(a.se, mc.se)
    assert a.se < p.se / 3


@pytest.mark.medium
def test_value_takes_the_antithetic_method():
    ref = tg.make_reference("distillation")
    v = certified.value("distillation", ref, "normal", method="rqmc+anti", episodes=64)
    mc = certified.value("distillation", ref, "normal", method="mc", episodes=2048)
    assert v.method == "rqmc+anti"
    assert abs(v.mean - mc.mean) < 4 * np.hypot(v.se, mc.se)


# --- KL-ordered slow noise ("rqmc+kl", hvac's weather) ------------------------------
# Contract: the weather's AR(1) path, its reset value and every step's
# innovation, is rebuilt from all its Karhunen-Loeve coordinates, read from the
# RQMC points after the reset's other draws; every other step draw stays on its
# key. That is an exact reparametrisation, so the value is unbiased; RQMC then
# meets the path's few slow modes first, so the error falls.


@pytest.mark.medium
def test_kl_ordered_weather_is_unbiased_and_tighter_on_hvac():
    ref = tg.make_reference("hvac")
    kw = dict(scenarios=["normal"], episodes=128)
    kl = certified.Evaluator("hvac", ref, None, method="rqmc+kl", **kw)
    plain = certified.Evaluator("hvac", ref, None, method="rqmc", **kw)
    a, p = kl(None, seed=1)["design"], plain(None, seed=1)["design"]
    mc = certified.value("hvac", ref, "normal", method="mc", episodes=4096)
    assert abs(a.mean - mc.mean) < 4 * np.hypot(a.se, mc.se)
    # Tighter, but not by the 27 to 58x the study measured with instruments off:
    # as scored, 19 other noise draws a step carry most of what is left. At
    # this budget (128 episodes, 8 replicates) bob measured 1.7x in se, 2.9x in
    # variance (2026-12-03); at 1 024 episodes and 32 replicates the variance
    # gain is 20 [10, 42] on normal days (evidence/certified_compare/hvac.json):
    # an RQMC gain grows with the episodes.
    assert a.se < p.se


# --- state values compiled once (StateEvaluator) -------------------------------------
# Contract: built for a batch size, a call with new weights, new states of that
# batch and new seeds compiles nothing; a population runs each member on every
# state as that member alone would.


def _states(n, key=0):
    env, params = (
        REGISTRY["cstr"].make_env(),
        tg.make_reference("cstr").params("normal"),
    )
    keys = jax.random.split(jax.random.PRNGKey(key), n)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    return states, obs


@pytest.mark.medium
def test_state_values_compile_once_and_run_a_population():
    states, obs = _states(4)
    thetas = jax.tree.map(lambda *x: jnp.stack(x), _theta(0.0), _theta(0.02))
    pop = certified.StateEvaluator(
        "cstr", _policy(), thetas, "normal", states, obs, t_min=900, episodes=4,
        population=2,
    )  # fmt: skip
    one = certified.StateEvaluator(
        "cstr", _policy(), _theta(0.0), "normal", states, obs, t_min=900, episodes=4
    )
    COMPILES.clear()
    states2, obs2 = _states(4, key=1)
    both = pop(thetas, states2, obs2, 900, seed=3)[0]
    a = one(_theta(0.0), states2, obs2, 900, seed=3)[0]
    b = one(_theta(0.02), states2, obs2, 900, seed=3)[0]
    assert COMPILES == []
    np.testing.assert_allclose(both[0], a, rtol=1e-6)
    np.testing.assert_allclose(both[1], b, rtol=1e-6)
    assert np.any(a != b)
