"""The racetrack's observation-only MPC (``plane3d.oracle_hold``): the
expert's set points planned on the closed loop, from the shared estimator's
belief (owner, 2026-12-05: it counts, documented as such).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.registry import get

RACETRACK = "plane3d_racetrack"


# -- The filter (``observing_filter``) ------------------------------------------
#
# Contract: the belief is the flight the readings show. The reset draws the
# pattern's heading uniformly, so the reset's mean flies nowhere (its mean
# velocity is near zero); the belief starts from the first observation
# instead, which reads every flight field (``env.readings``). Each reading's
# error is its noise and its rounding (plane/dynamics.py, INSTRUMENTS): x_dot
# 0.03 m/s and an eighth of a knot (0.064 m/s), z 0.2 m and a foot. So after
# the first observation and after a minute under the expert, the belief's
# speeds are within 0.2 m/s and its height within 2 m of the plant's, on a
# low hold in still air and on a high one in a 50 kt wind.


# Seed 200 of the high hold made the compiled first correction NaN on JAX
# 0.11.2 (an ill-conditioned gain where the mean already equals the readings).
@pytest.mark.parametrize(
    "scenario, seed", [("normal", 10_000), ("high_hold_wind", 200)]
)
def test_the_belief_is_the_flight_the_readings_show(scenario, seed):
    from target_gym.plane3d.oracle_hold import FILTERED, observing_filter

    env, params = tg.make(RACETRACK, scenario=scenario)
    plan = plan_params(get(RACETRACK), params)
    est = observing_filter(env, params, plan)
    expert, memory = tg.make_expert(RACETRACK), None
    memory = expert.reset()
    key = jax.random.PRNGKey(seed)
    obs, s = env.reset_env(key, params)
    belief = est.reset(obs)
    for t in range(61):
        b = belief.state
        assert np.all(np.isfinite([float(getattr(b, f)) for f in FILTERED]))
        if t in (0, 60):
            for f in ("x_dot", "y_dot", "z_dot"):
                assert abs(float(getattr(b, f) - getattr(s, f))) < 0.2, (t, f)
            assert abs(float(b.z - s.z)) < 2.0, t
        action, memory = expert.step(memory, obs)
        obs, s, _, _, _ = env.step_env(jax.random.fold_in(key, t), s, action, params)
        belief = est.update(belief, action, obs)


# -- The set-point planner (``SetpointMPC``) ------------------------------------
#
# Contract: the planner moves two set points of the expert's own loops, which
# the expert reads off its observation: the speed it holds, up to
# ``SPEED_SPAN`` (30 kt) of CAS under the assigned one, and how far outside the
# pattern it flies, up to ``OFFSET_SPAN`` (1 200 m, inside the 0.75 NM path
# band), on concentric turns. Its model is the closed loop: the expert on the
# shaped observation, the plant on the planner's params; a plan is charged
# what the plant charges for flying it, minus the reward plus the flight energy
# it spends (``env.stored_value``, the store the evaluation charges).
#
# Hand-derived shaping: moves (0, 0) are 15 kt under and 600 m out. On a turn
# of radius 4 000 m (curvature 1 / 4 000 m^-1) 600 m out is a radius of
# 4 600 m, curvature 1 / 4 600; the cross-track reads 600 m less; the assigned
# speed's true airspeed is the TAS of its CAS less 15 kt.


def test_the_expert_flies_the_shaped_set_points():
    from target_gym.plane.dynamics import calibrated_airspeed, scheduled_airspeed
    from target_gym.plane3d.oracle_hold import shaped

    _, params = tg.make(RACETRACK)
    obs = jnp.zeros(25).at[2].set(5000.0).at[18].set(120.0)
    obs = obs.at[20].set(1.0 / 4000.0).at[22].set(150.0)
    out = shaped(obs, jnp.zeros(2), params)
    cas = calibrated_airspeed(5000.0, 150.0) - 15.0 * 1852.0 / 3600.0
    tas = scheduled_airspeed(5000.0, cas, params.target_mach)
    assert float(out[20]) == pytest.approx(1.0 / 4600.0, rel=1e-5)
    assert float(out[18]) == pytest.approx(120.0 - 600.0, rel=1e-6)
    assert float(out[22]) == pytest.approx(float(tas), rel=1e-5)
    untouched = [i for i in range(25) if i not in (18, 20, 22)]
    np.testing.assert_array_equal(
        np.asarray(out)[untouched], np.asarray(obs)[untouched]
    )


def test_a_set_point_plan_is_charged_what_the_plant_charges_for_flying_it():
    from target_gym.plane3d.oracle_hold import SetpointMPC, shaped

    env, params = tg.make(RACETRACK, scenario="moderate_wind")
    plan = plan_params(get(RACETRACK), params)
    expert = tg.make_expert(RACETRACK)
    mpc = SetpointMPC(env, plan, stages=3, block=2)
    obs, s = env.reset_env(jax.random.PRNGKey(3), plan)
    memory = expert.reset()
    moves = jnp.array([[-1.0, -1.0], [0.0, 0.5], [1.0, -0.5]])
    want, m = 0.0, memory
    for k in range(6):
        action, m = expert.step(m, shaped(env.get_obs(s, plan), moves[k // 2], plan))
        _, s1, r, _, _ = env.step_env(jax.random.PRNGKey(k), s, action, plan)
        want += float(-r + env.stored_value(s, plan) - env.stored_value(s1, plan))
        s = s1
    _, s0 = env.reset_env(jax.random.PRNGKey(3), plan)
    assert float(mpc.objective(moves, s0, memory)) == pytest.approx(want, rel=1e-4)


# Contract (scripts/record_v1.py, v1 machinery): the MPC line is the package
# oracle's ``observation_only_mpc(env, params, plan)``; on the hold it is the
# set-point planner on the shared estimator. The other 3D tasks have none.


def test_the_record_finds_the_holds_observation_only_mpc():
    from target_gym.estimation import ObservationOnly
    from target_gym.plane3d import oracle
    from target_gym.plane3d.oracle_hold import SetpointMPC

    env, params = tg.make(RACETRACK, scenario="calm")
    plan = plan_params(get(RACETRACK), params)
    policy = oracle.observation_only_mpc(env, params, plan)
    assert isinstance(policy, ObservationOnly)
    assert isinstance(policy.policy, SetpointMPC)
    heading, hp = tg.make("plane3d_heading")
    with pytest.raises(LookupError):
        oracle.observation_only_mpc(heading, hp, hp)
