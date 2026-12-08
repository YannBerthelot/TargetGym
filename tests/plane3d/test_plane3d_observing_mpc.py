"""The observation-only MPCs of plane3d_heading, plane3d_circle and
plane3d_figure8 (a finished task's item 4; pilot, 2026-12-08), each in
``target_gym/observing/<task>.py``, where ``scripts/record_v1.py`` looks after
the package's oracle: the 3D planner on full control
(``plane3d.oracle.make_plane3d_mpc``), fed the shared estimator's belief in
place of the true state.
"""

import importlib

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.registry import get

TASKS = ("plane3d_heading", "plane3d_circle", "plane3d_figure8")


def _builders(task):
    return importlib.import_module(f"target_gym.observing.{task}")


# -- The filter (``observing_filter``) ------------------------------------------
#
# Contract: the belief is the flight the readings show, as on the racetrack
# (tests/plane3d/test_plane3d_oracle_hold.py). Each reading's error is its noise
# and its rounding (plane/dynamics.py, INSTRUMENTS): x_dot 0.03 m/s and an
# eighth of a knot (0.064 m/s), z 0.2 m and a foot. So after the first
# observation and after a minute under the expert, the belief's speeds are
# within 0.2 m/s and its height within 2 m of the plant's.
#
# The path tasks read the GNSS, 0.27 m an axis: the belief's position is within
# 10 m. The figure-8 reads its position only as the offset to the nearest point
# of a curve whose orientation the reset draws over +-0.26 rad, +-9.6 km at its
# 37 km radius, so a belief left on the reset's mean misses by kilometres; the
# reset puts the aircraft on the curve's tip, on its tangent, which the
# observation reads.
#
# The heading task's vectors come every 150 s, and its capture allowance reads
# the turn each was cleared for and when (``heading_change``,
# ``clearance_time``): a controller sees both, the new heading on the
# observation and the heading it flies at that moment (the IRS reading, 0.01
# rad at most off on its velocity readings). After the first vector the belief
# carries both.


def _fly(task, seed, steps, check):
    env, params = tg.make(task, scenario="normal")
    plan = plan_params(get(task), params)
    est = _builders(task).observing_filter(env, params, plan)
    expert, key = tg.make_expert(task), jax.random.PRNGKey(seed)
    memory = expert.reset()
    obs, s = env.reset_env(key, params)
    belief = est.reset(obs)
    for t in range(steps + 1):
        assert np.all(
            np.isfinite([float(getattr(belief.state, f)) for f in est.fields])
        )
        check(t, belief.state, s)
        action, memory = expert.step(memory, obs)
        obs, s, _, _, _ = env.step_env(jax.random.fold_in(key, t), s, action, params)
        belief = est.update(belief, action, obs)


def _flight_matches(fields):
    def check(t, b, s):
        if t not in (0, 60):
            return
        for f in ("x_dot", "y_dot", "z_dot"):
            assert abs(float(getattr(b, f) - getattr(s, f))) < 0.2, (t, f)
        assert abs(float(b.z - s.z)) < 2.0, t
        for f in fields:
            assert abs(float(getattr(b, f) - getattr(s, f))) < 10.0, (t, f)

    return check


@pytest.mark.parametrize(
    "task, position",
    [
        ("plane3d_heading", ()),
        ("plane3d_circle", ("x", "y")),
        ("plane3d_figure8", ("x", "y")),
    ],
)
def test_the_belief_is_the_flight_the_readings_show(task, position):
    _fly(task, 10_000, 60, _flight_matches(position))


def test_the_belief_carries_the_vector_the_aircraft_was_given():
    seen = []

    def check(t, b, s):
        if t in (0, 151):  # the reset's vector, then the one at 150 s
            assert float(b.target_heading) == float(s.target_heading), t
            assert float(b.clearance_time) == float(s.clearance_time), t
            assert abs(float(b.heading_change - s.heading_change)) < 0.01, t
            seen.append(float(s.clearance_time))

    _fly("plane3d_heading", 10_000, 151, check)
    assert seen == [0.0, 150.0]


# -- The MPC (``observation_only_mpc``) -----------------------------------------
#
# Contract (scripts/record_v1.py, ``mpc``): ``observation_only_mpc(env, params,
# plan)`` is a host policy, ``policy.reset()`` then ``policy(obs)``, reading the
# observation alone; its action is the three demands in their box [-1, 1]. The
# racetrack's is its own (``plane3d.oracle``): a task's module builds only its
# own task's.


@pytest.mark.parametrize("task", TASKS)
def test_the_mpc_acts_on_the_observation_alone(task):
    env, params = tg.make(task, scenario="normal")
    policy = _builders(task).observation_only_mpc(
        env, params, plan_params(get(task), params), horizon=2, n_iter=1
    )
    policy.reset()
    obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
    action = np.asarray(policy(obs))
    assert action.shape == (3,)
    assert np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1.0)


def test_the_racetrack_keeps_its_own_mpc():
    env, params = tg.make("plane3d_racetrack")
    with pytest.raises(LookupError):
        _builders("plane3d_heading").observation_only_mpc(env, params, params)
