"""Where the patrol family's reset leaves the follower's controls (doing nothing).

Contract (base.canonical_reset, record_v1.Hold): ``initial_action(state,
params)`` is the action at which the reset left the plant's controls, which
doing nothing then holds. A follower spawns with its throttle at its power, its
attitude and its bank (``make_cruise_state``; the patrol's spawn matches the
lead's velocity and heading but is not trimmed), so the action is its throttle
at its power, its pitch demand at its attitude and its bank demand at its bank,
in the patrol's [-1, 1] units (``decode_action``: pitch over 15 deg, bank over
45 deg). formation's has a row per aircraft, the lead's first. The reset's
actuator memory is not observed, so the observation a policy starts from does
not depend on it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg


def _want(aircraft):
    return np.stack(
        [
            2.0 * np.asarray(aircraft.power) - 1.0,
            np.asarray(aircraft.theta) / np.deg2rad(15.0),
            np.asarray(aircraft.phi) / np.deg2rad(45.0),
        ],
        axis=-1,
    )


@pytest.mark.parametrize("task", ["patrol", "patrol_range_bearing", "wake_surf"])
def test_it_is_the_followers_controls_as_the_reset_left_them(task):
    env, params = tg.make(task)
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    held = env.initial_action(state, params)
    np.testing.assert_allclose(np.asarray(held), _want(state.follower), atol=1e-6)


def test_formation_gives_every_aircraft_the_lead_first():
    env, params = tg.make("formation")
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    held = np.asarray(env.initial_action(state, params))
    want = np.concatenate([_want(state.lead)[None], _want(state.wingmen)])
    np.testing.assert_allclose(held, want.reshape(-1), atol=1e-6)


@pytest.mark.parametrize("task", ["patrol", "wake_surf", "formation"])
def test_the_reset_observation_does_not_depend_on_it(task):
    env, params = tg.make(task)
    obs, state = env.reset_env(jax.random.PRNGKey(4), params)
    blank = state.replace(actuator_held=jnp.zeros_like(state.actuator_held))
    np.testing.assert_array_equal(
        np.asarray(obs), np.asarray(env.get_obs(blank, params))
    )
