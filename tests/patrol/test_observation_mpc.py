"""The patrol tasks' observation-only MPC, the line scripts/record_v1.py records
("finished", the owner, 2026-12-08).

Contract (record_v1.py, ``mpc``; estimation.ObservationOnly's host form):
- ``observation_only_mpc(env, params, plan)`` in ``target_gym/observing/<task>.py``
  gives a host policy: ``policy.reset()`` at an episode's start, then
  ``action = policy(obs)``, reading the observation only. Its actions lie in the
  action box.
- It plans on a belief rebuilt from each observation: the lead is placed where
  the observation puts it (patrol: the relative position in the lead's frame;
  patrol_range_bearing: range, azimuth and elevation, and the broadcast
  velocity), so with the noise off the belief's lead is the plant's, relative
  to the follower.
- Over the expert's law it flies an episode's first half minute without a trip.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.registry import get

TASKS = ("patrol", "patrol_range_bearing")


def _policy(name, params):
    import importlib

    build = importlib.import_module(f"target_gym.observing.{name}")
    env = tg.make(name)[0]
    return env, build.observation_only_mpc(env, params, plan_params(get(name), params))


@pytest.mark.medium
@pytest.mark.parametrize("name", TASKS)
def test_the_belief_places_the_lead_where_the_observation_does(name):
    _, params = tg.make(name)
    quiet = params.replace(sensor_noise_scale=0.0)
    env, policy = _policy(name, quiet)
    obs, state = env.reset_env(jax.random.PRNGKey(3), quiet)
    policy.reset()
    action = np.asarray(policy(obs))
    assert action.shape == (3,) and np.all(np.abs(action) <= 1.0)
    b = policy.belief
    rel_belief = np.array(
        [b.lead.x - b.follower.x, b.lead.y - b.follower.y, b.lead.z - b.follower.z]
    )
    rel_plant = np.array(
        [
            state.lead.x - state.follower.x,
            state.lead.y - state.follower.y,
            state.lead.z - state.follower.z,
        ]
    )
    np.testing.assert_allclose(rel_belief, rel_plant, atol=0.05)
    np.testing.assert_allclose(
        [float(b.lead.x_dot), float(b.lead.y_dot)],
        [float(state.lead.x_dot), float(state.lead.y_dot)],
        atol=0.05,
    )


@pytest.mark.medium
@pytest.mark.parametrize("name", TASKS)
def test_it_flies_the_first_half_minute_without_a_trip(name):
    env, params = tg.make(name)
    env, policy = _policy(name, params)
    obs, state = env.reset_env(jax.random.PRNGKey(201), params)
    policy.reset()
    step = jax.jit(env.step_env)
    for t in range(30):
        action = jnp.asarray(policy(obs))
        assert np.all(np.abs(np.asarray(action)) <= 1.0)
        obs, state, _, _, info = step(jax.random.PRNGKey(t), state, action, params)
        assert not bool(info["tripped"]), f"tripped at step {t}"
