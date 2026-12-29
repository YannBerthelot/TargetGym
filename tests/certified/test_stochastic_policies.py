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

Re-audit 2 (2026-12-26), items 1 and 2:

- the key is the episode's own for the policy, apart from the instruments'
  noise: the documented pattern (noise ``fold_in(key, k)`` at step ``k``)
  never repeats a reading's noise, which ``base._noisy`` keys as
  ``fold_in(fold_in(sensor_key, stream), update)``;
- under ``resample_noise=True`` each run from one state draws its own
  ``sensor_key``, and the policy's ``start`` reads that run's state, so a
  policy keyed by ``episode_key`` takes a different action path in each run:
  the runs' costs differ (se > 0) on a plant whose step keys alone leave
  them equal.

Oracles: two reset keys by hand; the variance of a sum of independent parts
exceeding that of one part alone; the readings' own keys rebuilt from the
documented ``base._noisy`` rule.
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


def test_an_episode_keys_noise_repeats_no_readings_noise():
    env = get("cstr").make_env()
    params = tg.make_reference("cstr").params("normal")
    state = env.reset_env(jax.random.PRNGKey(3), params)[1]
    K = 32
    steps = jnp.arange(K)

    def path(key):
        return np.asarray(
            jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(key, k)))(steps)
        )

    readings = np.concatenate([
        path(jax.random.fold_in(state.sensor_key, s)) for s in range(len(env.readings))
    ])  # fmt: skip
    for salt in (0, 1, 7):
        policy = path(certified.episode_key(state, salt))
        assert not np.isin(policy, readings).any()


def _kicks():
    """Actions drawn from the episode key alone, one per step."""

    def reset(theta):
        return jax.random.PRNGKey(0), jnp.int32(0)

    def start(theta, memory, state):
        return certified.episode_key(state), jnp.int32(0)

    def step(theta, memory, obs):
        key, k = memory
        action = jnp.clip(
            0.5 * jax.random.normal(jax.random.fold_in(key, k), (2,)), -1, 1
        )
        return action, (key, k + 1)

    return certified.Policy(step, reset, start)


def test_resampled_noise_reaches_a_policy_keyed_by_its_episode():
    env = get("cstr").make_env()
    params = tg.make_reference("cstr").params("normal")
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)
    v = certified.value_at("cstr", _kicks(), state, obs, 0, "normal",
                           episodes=8, resample_noise=True)  # fmt: skip
    assert v.se > 0
