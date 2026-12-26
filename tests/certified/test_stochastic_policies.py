"""A policy that draws its own noise gets a key of its own per episode
(re-audit 1 of 2026-12-26, item 8).

Contract (``episode_key`` docstring, docs "Stochastic policies"):
``Policy.reset`` takes no key, so a policy that draws its noise from a key
fixed at its reset repeats the same noise in every episode, and the error
then leaves the action noise out. ``certified.episode_key(state)``, read in
the policy's ``start`` at the reset, gives a key that

- is the same for the same state (the same ``seed`` reruns the same noise);
- differs between reset states drawn on different episode keys, on every
  task: from the state's ``sensor_key`` where the state holds one, from the
  reset state's values where not (the reactor's stream);

so the episodes of one call carry independent action noise, and the error
includes it: independent noise in each episode adds its own variance to the
plant's, so the error on episode keys exceeds the error on one key held fixed.

Oracles: two reset keys by hand; the variance of a sum of independent parts
exceeding that of one part alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, scoring_runs
from target_gym.registry import get


def _resets(task):
    if task in scoring_runs.PROTOCOLS:
        env, params = scoring_runs.stream(task, next(iter(certified.weights(task))))
    else:
        params, env = tg.make_reference(task).params("normal"), get(task).make_env()
    return [env.reset_env(jax.random.PRNGKey(k), params)[1] for k in (0, 1)]


@pytest.mark.parametrize("task", ["cstr", "reactor"])
def test_an_episode_key_follows_the_reset_state(task):
    a, b = _resets(task)
    ka, kb = certified.episode_key(a), certified.episode_key(b)
    np.testing.assert_array_equal(ka, certified.episode_key(a))
    assert not np.array_equal(ka, kb)


def _noisy(per_episode: bool):
    """cstr's reference with a large normal kick added to every action, the
    kick's key fixed at the reset or taken from the episode's reset state."""
    ref = tg.make_reference("cstr")

    def reset(theta):
        return ref.reset(), jax.random.PRNGKey(0), jnp.int32(0)

    def start(theta, memory, state):
        inner, key, k = memory
        return inner, certified.episode_key(state) if per_episode else key, k

    def step(theta, memory, obs):
        inner, key, k = memory
        action, inner = ref.step(inner, obs)
        kick = 0.5 * jax.random.normal(jax.random.fold_in(key, k), jnp.shape(action))
        return action + kick, (inner, key, k + 1)

    return certified.Policy(step, reset, start)


@pytest.mark.medium
def test_per_episode_keys_put_the_action_noise_into_the_error():
    kw = dict(scenarios=["normal"], method="mc", episodes=64)
    fixed = certified.Evaluator("cstr", _noisy(False), None, **kw)(None, seed=4)
    own = certified.Evaluator("cstr", _noisy(True), None, **kw)(None, seed=4)
    assert own["design"].se > fixed["design"].se
