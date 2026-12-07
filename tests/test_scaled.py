"""The optional scaling wrapper (``target_gym.scaled``).

Contract, from the owner's decision of 2026-11-25 (picker, "Documented
wrapper, score unchanged"), not from the code:

- an optional gymnax wrapper scales observations and rewards by fixed per-task
  constants taken from each plant's documented ranges;
- it never touches the scored return: a policy's return read through the
  wrapper (``info["raw_reward"]``) is the one the env gives without it, to the
  bit, and ``score_policy`` and the charter records read the raw reward; on
  plane3d_racetrack, plane and glass_furnace to 2 float32 steps (owner,
  2026-12-07, "Bound these two at 2 ulp" and "Add glass to the 2 ulp list",
  ``RAW_REWARD_TOL``);
- stated range: a plant inside its documented ranges gives scaled observations
  in [-1, 1], so the shipped expert's short rollout on each of the five suite
  tasks stays there;
- the scaled reward is the raw one over the task's constant, so its sign and
  ordering are the score's.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import scaled
from target_gym.charter import FLAGSHIP

STEPS = 100

#: The tasks whose raw reward through the wrapper may differ from the env's by
#: 2 float32 steps, and that bound (owner, 2026-12-07, "Bound these two at 2
#: ulp", then "Add glass to the 2 ulp list" for glass_furnace); every other
#: task is held to the bit. Their states through the wrapper
#: are bit-identical, but XLA's compilation sets the reward's float32 rounding:
#: plane3d_racetrack's reward recomputed from the same states in a third
#: program differs from the env's in 43 of 100 steps (one step in 13 of 100
#: through the wrapper, 1.1e-7 relative, 2026-12-07); the aircraft session found
#: the same on plane. A task not listed here that drifts still fails. The
#: racetrack's bound is relative (its rewards sit near its 0.65 kg/s of fuel);
#: plane's is absolute, 2 float32 steps at 1.0, the fuel term's scale, since
#: its rewards just under 1 have half that step (the aircraft session measured
#: up to 2.46e-7 relative, 2.38e-7 absolute, through its plant path);
#: glass_furnace's, below, is the glass build session's.
RAW_REWARD_TOL = {
    "plane3d_racetrack": {"rtol": 2.4e-7, "atol": 0.0},
    "plane": {"rtol": 0.0, "atol": 2.4e-7},
    # glass_furnace: one float32 step on 18 of 100 steps through the wrapper (at
    # most 3.8e-6 on rewards near 45 EUR, 8.5e-8 relative, 2026-12-07). Any second
    # use of the reward inside the compiled step, even returning it twice, changes
    # how XLA's CPU compiler emits a reduction in it; the plain replay is
    # bit-identical and the dynamics are identical. Relative, since its rewards sit
    # near 45 EUR, never near zero (owner, 2026-12-07, "Add glass to the 2 ulp list").
    "glass_furnace": {"rtol": 2.4e-7, "atol": 0.0},
}
EXACT = {"rtol": 0.0, "atol": 0.0}


def _rollouts(name: str):
    """The expert on the raw env, then its actions replayed through the wrapper
    on the same keys: raw rewards, wrapped rewards, wrapped info, scaled obs
    and raw obs, one row per step."""
    env, params = tg.make(name)
    wrapped = scaled.ScaledEnv(env, name)
    expert = tg.make_expert(name)
    keys = jax.random.split(jax.random.PRNGKey(0), STEPS + 1)

    def raw(carry, key):
        obs, state, memory = carry
        action, memory = expert.step(memory, obs)
        obs2, state, reward, *_ = env.step(key, state, action, params)
        return (obs2, state, memory), (action, reward, obs)

    obs0, state0 = env.reset(keys[0], params)
    _, (actions, rewards, raw_obs) = jax.lax.scan(
        raw, (obs0, state0, expert.reset()), keys[1:]
    )

    def replay(carry, xs):
        obs, state = carry
        key, action = xs
        obs2, state, reward, _, _, info = wrapped.step(key, state, action, params)
        return (obs2, state), (reward, info["raw_reward"], obs)

    z0, w0 = wrapped.reset(keys[0], params)
    _, (w_rewards, w_raw, z) = jax.lax.scan(replay, (z0, w0), (keys[1:], actions))
    return rewards, w_rewards, w_raw, z, raw_obs


@pytest.fixture(scope="module", params=FLAGSHIP)
def rollout(request):
    return request.param, _rollouts(request.param)


def test_every_suite_task_has_documented_constants():
    assert set(FLAGSHIP) <= set(scaled.SCALES)
    for name in FLAGSHIP:
        env, params = tg.make(name)
        obs, _ = env.reset(jax.random.PRNGKey(0), params)
        s = scaled.SCALES[name]
        assert len(s.low) == len(s.high) == obs.shape[-1], name
        assert all(lo < hi for lo, hi in zip(s.low, s.high)), name
        assert s.reward > 0, name


@pytest.mark.medium
def test_the_return_read_through_the_wrapper_is_the_scored_one(rollout):
    name, (rewards, _, w_raw, _, _) = rollout
    np.testing.assert_allclose(
        np.asarray(w_raw), np.asarray(rewards), **RAW_REWARD_TOL.get(name, EXACT)
    )


@pytest.mark.medium
def test_the_scaled_reward_is_the_raw_one_over_the_tasks_constant(rollout):
    name, (rewards, w_rewards, _, _, _) = rollout
    # float32 division: one rounding, under 1e-6 relative.
    np.testing.assert_allclose(
        np.asarray(w_rewards) * scaled.SCALES[name].reward,
        np.asarray(rewards),
        rtol=1e-6,
    )


@pytest.mark.medium
def test_the_experts_scaled_observations_stay_in_the_stated_range(rollout):
    name, (_, _, _, z, _) = rollout
    z = np.asarray(z)
    assert np.all(np.isfinite(z)), name
    worst = np.abs(z).max(axis=0)
    assert np.all(worst <= 1.0), (name, worst.round(3).tolist())


@pytest.mark.medium
def test_unscaling_gives_back_the_plants_observation(rollout):
    name, (_, _, _, z, raw_obs) = rollout
    back = scaled.unscale_obs(name, jnp.asarray(z))
    s = scaled.SCALES[name]
    # float32: the affine map loses about 1e-7 of the documented span.
    atol = 1e-5 * (np.asarray(s.high) - np.asarray(s.low))
    assert np.all(np.abs(np.asarray(back) - np.asarray(raw_obs)) <= atol), name


def test_a_policy_on_scaled_observations_reads_the_raw_ones_through_raw_policy():
    """``raw_policy`` hands ``score_policy`` a policy on the plant's own
    observation: what it passes on is the scaled observation."""
    seen = []
    policy = scaled.raw_policy("cstr", lambda z: seen.append(z) or jnp.zeros(2))
    s = scaled.SCALES["cstr"]
    low, high = jnp.asarray(s.low), jnp.asarray(s.high)
    policy(low)
    policy(high)
    np.testing.assert_allclose(np.asarray(seen[0]), -1.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(seen[1]), 1.0, atol=1e-6)
