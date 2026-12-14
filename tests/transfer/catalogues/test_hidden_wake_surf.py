"""wake_surf's hidden deviation: the wind estimate's error moves over a window.

Contract (patrol/PHYSICS.md, "Known deviations from the record"): the design
model holds the follower's wind-estimate error over a 30-minute window, where
the sources show it moving without giving a rate (NASA's ride paper: crossings
followed "variations in winds or navigation data"). The hidden plant lets the
error grow at ``wind_estimate_drift`` m/s an hour. The station it gives moves
across the track by that error times the pair's assigned time in trail (its
distance at the lead's scheduled speed), as the held error's does, and the
follower's offset from it moves the other way. Only the observation moves: the
plant's own state is the design model's. At drift 0 the plant is the design
model bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.patrol.env import lead_cruise_speed
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.wake_surf import (
    DriftingEstimate,
    DriftingEstimateParams,
)

#: Level 3's rate: the design's one-sigma error, 1 m/s, gained over the window.
RATE = 2.0  # m/s an hour


def _actions(n):
    return jax.random.uniform(jax.random.PRNGKey(1), (n, 3), minval=-0.2, maxval=0.2)


@pytest.mark.parametrize("traced", [True, False])
def test_no_drift_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("wake_surf")
    hidden = widen(params, DriftingEstimateParams)
    same_as_design(design, params, DriftingEstimate(), hidden, _actions(6), traced)


def _after(steps, rate, noise):
    """The hidden plant's state and observation after ``steps`` steps."""
    _, params = tg.make("wake_surf")
    params = widen(
        params.replace(sensor_noise_scale=noise),
        DriftingEstimateParams,
        wind_estimate_drift=rate,
    )
    env, key = DriftingEstimate(), jax.random.PRNGKey(3)
    obs, state = env.reset_env(key, params)
    for action in _actions(steps):
        obs, state, *_ = env.step_env(key, state, action, params)
    return env, params, state, np.asarray(obs)


def test_the_station_given_moves_by_the_drift_times_the_time_in_trail():
    # Noise off, so the design gives the true station (slot_right) and the
    # follower's true offset from it. After 60 s at 2 m/s an hour the error is
    # 2 * 60 / 3600 = 1/30 m/s; times the assigned time in trail.
    env, params, state, obs = _after(60, RATE, 0.0)
    in_trail = float(state.slot_back) / float(
        lead_cruise_speed(state.lead.target_altitude, params)
    )
    moved = RATE * 60.0 / 3600.0 * in_trail
    design = np.asarray(env.get_obs(state, params.replace(wind_estimate_drift=0.0)))
    # float32 offsets of tens of metres: a few ulp.
    np.testing.assert_allclose(obs[17], design[17] + moved, atol=1e-4)
    np.testing.assert_allclose(obs[11], design[11] - moved, atol=1e-4)
    np.testing.assert_allclose(obs[24], np.hypot(obs[11], obs[12]), atol=1e-3)


def test_only_the_observation_moves():
    drifted = _after(30, RATE, 1.0)[2]
    held = _after(30, 0.0, 1.0)[2]
    for a, b in zip(
        jax.tree_util.tree_leaves(drifted), jax.tree_util.tree_leaves(held)
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_the_drift_never_reaches_the_observation_at_the_reset():
    _, params = tg.make("wake_surf")
    env, key = DriftingEstimate(), jax.random.PRNGKey(2)
    first = [
        env.reset_env(
            key, widen(params, DriftingEstimateParams, wind_estimate_drift=r)
        )[0]
        for r in (0.0, RATE)
    ]
    np.testing.assert_array_equal(np.asarray(first[0]), np.asarray(first[1]))
    assert jnp.shape(first[1]) == (26,)
