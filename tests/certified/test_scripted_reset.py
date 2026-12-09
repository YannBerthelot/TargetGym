"""RQMC's scripted reset and held readings (lens program Rulings, item 4).

Contract: RQMC scripts the reset's draws, but the observation a scripted
reset returns is the observation of the state it returns, as the env reads
that state at any step (``env.get_obs``). A reading held over an interval
then reads the same value at the reset as at step 1. On wake_surf the station
error is held for 1 800 s; scripting its noise at the reset gave 31 false
trips in 512 episodes against 0 by plain MC (2026-12-05).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY

FROZEN = ("cstr", "hvac", "reactor", "wind_turbine", "distillation")


def _same(a, b):
    return jax.tree.all(jax.tree.map(lambda x, y: bool(np.all(x == y)), a, b))


@pytest.mark.parametrize("task", sorted(REGISTRY))
def test_a_reset_observes_its_own_state(task):
    # The premise: unscripted, a reset's observation is its state's.
    env, params = tg.make(task)
    obs, state = env.reset_env(jax.random.PRNGKey(3), params)
    assert _same(obs, env.get_obs(state, params))


@pytest.mark.parametrize("task", ["wake_surf", *FROZEN])
def test_a_scripted_reset_observes_its_own_state(task):
    env, params = tg.make(task)
    width = sum(d["size"] for d in certified.reset_draws(env, params))
    u = np.random.default_rng(0).uniform(size=max(width, 1)).astype(np.float32)
    obs, state = certified.scripted_reset(env)(u, jax.random.PRNGKey(3), params)
    assert _same(obs, env.get_obs(state, params))


def test_distillations_held_analysers_keep_their_reset_reading_at_step_1():
    # The two analysers (obs 0 and 1, readings 0 and 2 on x) are sampled every
    # 5 s and held: step 1 still reports the reset's sample, noise included.
    env, params = tg.make("distillation")
    width = sum(d["size"] for d in certified.reset_draws(env, params))
    u = np.random.default_rng(1).uniform(size=width).astype(np.float32)
    obs, state = certified.scripted_reset(env)(u, jax.random.PRNGKey(5), params)
    action = tg.make_reference("distillation").step(
        tg.make_reference("distillation").reset(), obs
    )[0]
    obs1 = env.step_env(jax.random.PRNGKey(6), state, action, params)[0]
    np.testing.assert_array_equal(np.asarray(obs1)[:2], np.asarray(obs)[:2])


@pytest.mark.parametrize("task", ["reactor"])  # the tasks with a scoring-run protocol
def test_a_scripted_reset_of_a_scoring_stream_observes_its_own_state(task):
    # The functional record path (scoring_runs.run_functional) resets a stream
    # pinned to a scenario; its observation is the plant's, read under the
    # params of the scenario the stream runs.
    from target_gym import scenarios
    from target_gym.registry import REGISTRY as R
    from target_gym.scoring_runs import stream

    first = scenarios.suite(R[task])[0].name
    s, params = stream(task, first, steps=2)
    width = sum(d["size"] for d in certified.reset_draws(s, params))
    u = np.random.default_rng(0).uniform(size=max(width, 1)).astype(np.float32)
    obs, state = certified.scripted_reset(s)(u, jax.random.PRNGKey(3), params)
    p = s.scenario_params(params, state.scenario)
    assert _same(obs, s.env.get_obs(state.env, p))
