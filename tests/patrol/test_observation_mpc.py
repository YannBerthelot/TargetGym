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
- patrol_range_bearing: the lead's ADS-B fix lands on a 5.1 m grid, so the
  belief weighs it against the broadcast velocity by their documented spreads.
- patrol_range_bearing: what no channel carries of the lead (its attitude,
  engine and autopilot memory) is modelled from what is observed, so over the
  planner's horizon the belief's lead flies as the scripted lead does: its
  height and speed held (patrol/PHYSICS.md).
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


def _relative(s):
    """The lead's place from the follower, east and north (m)."""
    return np.array([s.lead.x - s.follower.x, s.lead.y - s.follower.y], float)


def _relative_fix(obs):
    """The lead's place from the follower as one observation gives it: range,
    azimuth and elevation in the follower's frame (get_obs_range_bearing)."""
    rng, az, el, psi = (float(obs[i]) for i in (10, 11, 12, 9))
    fwd, right = (
        np.array([np.cos(psi), np.sin(psi)]),
        np.array([np.sin(psi), -np.cos(psi)]),
    )
    return rng * np.cos(el) * (np.cos(az) * fwd + np.sin(az) * right)


@pytest.mark.medium
def test_the_belief_weighs_the_leads_adsb_fix_against_its_broadcast_velocity():
    """ADS-B places the lead on a 5.1 m grid (patrol/PHYSICS.md, readings): with
    the scatter of both fixes, one relative fix is off by 1.52 m RMS an axis
    (sqrt(5.1**2 / 12 + 2 * 0.27**2)). The broadcast velocity, to 1 kt, and the
    follower's own carry the lead a second ahead to 0.16 m RMS
    (sqrt(0.514**2 / 12 + 0.064**2 / 12 + 2 * 0.03**2)). A belief that weighs the
    two by those spreads (a steady-state Kalman filter on a random walk) is off
    by 0.47 m, 0.31 of the raw fix. Asserted: at most half of it, which leaves
    room for the model's own one-step error."""
    name = "patrol_range_bearing"
    env, params = tg.make(name)
    env, policy = _policy(name, params)
    obs, state = env.reset_env(jax.random.PRNGKey(201), params)
    policy.reset()
    step = jax.jit(env.step_env)
    raw, kept = [], []
    for t in range(40):
        action = jnp.asarray(policy(obs))
        if t >= 10:  # past the first fix, which the belief takes whole
            truth = _relative(state)
            raw.append(_relative_fix(obs) - truth)
            kept.append(_relative(policy.belief) - truth)
        obs, state, _, _, _ = step(jax.random.PRNGKey(t), state, action, params)
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    assert rms(kept) <= 0.5 * rms(raw), (rms(kept), rms(raw))


def _height_and_speed(env, s, params, steps):
    """The lead's height and speed over ``steps`` of ``env.step_env`` on
    ``params``, the follower's controls held at zero (the lead's motion does
    not depend on them)."""

    def body(s, k):
        _, s, _, _, _ = env.step_env(k, s, jnp.zeros((3,)), params)
        v = jnp.sqrt(s.lead.x_dot**2 + s.lead.y_dot**2 + s.lead.z_dot**2)
        return s, (s.lead.z, v)

    keys = jax.random.split(jax.random.PRNGKey(7), steps)
    return [np.asarray(x) for x in jax.lax.scan(body, s, keys)[1]]


@pytest.mark.medium
def test_the_beliefs_lead_holds_its_height_and_speed_as_the_scripted_lead_does():
    """The scripted lead holds its height to 2 m and its schedule to 1 m/s in
    still air (patrol/PHYSICS.md; test_the_scripted_lead_holds_its_level_on_
    the_schedule). A belief that models what no channel carries of it (attitude,
    engine, autopilot memory) from what is observed flies it the same way, so
    over the planner's 30 steps the belief's lead stays within those of the
    plant's: mean |height gap| <= 2 m and mean |speed gap| <= 1 m/s, from two
    points of an episode with the readings' noise on (no turbulence, so the
    plant's lead is the scripted one alone)."""
    name = "patrol_range_bearing"
    env, params = tg.make(name)
    params = params.replace(turbulence_sigma=0.0)
    env, policy = _policy(name, params)
    plan = plan_params(get(name), params)
    obs, state = env.reset_env(jax.random.PRNGKey(201), params)
    policy.reset()
    step = jax.jit(env.step_env)
    gaps = []
    for t in range(46):
        action = jnp.asarray(policy(obs))
        if t in (20, 45):
            zb, vb = _height_and_speed(env, policy.belief, plan, 30)
            zs, vs = _height_and_speed(env, state, params, 30)
            gaps.append((np.abs(zb - zs).mean(), np.abs(vb - vs).mean()))
        obs, state, _, _, _ = step(jax.random.PRNGKey(t), state, action, params)
    for height, speed in gaps:
        assert height <= 2.0 and speed <= 1.0, gaps
