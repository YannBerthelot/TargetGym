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


# -- Through a hard turn entry (pilot, 2026-12-08) --------------------------------
#
# Contract: the belief stays the flight the readings show whatever the controller
# flies, not only under the expert, finite and within 10 m of the plant's
# position (the GNSS's 0.27 m on circle; the figure-8's offsets, read exactly).
# figure8's offsets to the curve and its distance to it are four readings that
# fewer noise sources drive, and each also carries the float32 rounding of the
# coordinates it is a difference of, about 0.004 m at the curve's 37 km. Left
# out, the compiled update divided by a singular matrix: under a 0.6 bank demand
# from the reset, seeds 5 to 7 went NaN within two steps (bob, 2026-12-08), and
# the line's planner then held its plan for the whole episode.


@pytest.mark.parametrize("task", ["plane3d_circle", "plane3d_figure8"])
def test_the_belief_holds_through_a_hard_turn_entry(task):
    env, params = tg.make(task, scenario="normal")
    est = _builders(task).observing_filter(env, params, plan_params(get(task), params))
    action = np.array([0.1, 0.0, 0.6], np.float32)
    for seed in range(8):
        key = jax.random.PRNGKey(seed)
        obs, s = env.reset_env(key, params)
        belief = est.reset(obs)
        for t in range(30):
            obs, s, _, _, _ = env.step_env(
                jax.random.fold_in(key, t), s, action, params
            )
            belief = est.update(belief, action, obs)
            assert np.all(np.isfinite(np.asarray(est.vector(belief.state)))), (seed, t)
        miss = np.hypot(float(belief.state.x - s.x), float(belief.state.y - s.y))
        assert miss < 10.0, (seed, miss)


# -- Through the figure-8's crossing (2026-12-09) ----------------------------------
#
# Contract: the same, over the lobe the reset starts the figure-8 on, through
# its crossing at the curve's centre. The curve's points are its radius times
# sines and cosines about that centre, so their float32 rounding is the radius's
# wherever the aircraft is, the centre included. A rounding sized by the
# aircraft's own coordinates alone left the compiled update singular 2 to 3 km
# from the centre: under the expert, the belief went NaN at 205 to 243 s on
# seeds 200 to 203 and at 230 s on seed 10 000, within 1.3 m of the plant until
# then, and the scored line's planner then held its plan off the curve
# (bob, 2026-12-09).


def test_the_belief_holds_through_the_figure8_crossing():
    task = "plane3d_figure8"
    misses = []

    def check(t, b, s):
        misses.append(np.hypot(float(b.x - s.x), float(b.y - s.y)))

    _fly(task, 10_000, 300, check)
    assert max(misses) < 10.0, max(misses)


# -- How the MPC engages (pilot, 2026-12-08) ---------------------------------------
#
# Contract: the planner engages from where the reset leaves the actuators, the
# trim that holds the established level (``trim_action``), as a deployed MPC
# takes over from the autopilot, and its first solve converges before the first
# action is sent. From all-zero demands and a step's 200 iterations, circle's
# full-state planner cost 72 a step over its first 120 s against the
# reference's 19; from the trim, 0.48, and 0.35 with a first solve ten times as
# long, which a further 800 iterations improve by 0.07 a step and move the first
# action by 0.002 (seed 200, bob, 2026-12-08).
#
# With a step of 1e-4 and one iteration a solve, the first action is the warm
# start to within 2e-3 (the first solve's ten iterations move it at most 1e-3),
# and the belief's trim is the plant's to within the readings' error: 0.02.


@pytest.mark.parametrize("task", TASKS)
def test_the_mpc_engages_from_the_trim(task):
    env, params = tg.make(task, scenario="normal")
    policy = _builders(task).observation_only_mpc(
        env, params, plan_params(get(task), params),
        horizon=2, n_iter=1, lr=1e-4, lr_end=1e-4,
    )  # fmt: skip
    policy.reset()
    obs, s = env.reset_env(jax.random.PRNGKey(0), params)
    np.testing.assert_allclose(
        np.asarray(policy(obs)), np.asarray(env.trim_action(s, params)), atol=0.02
    )


@pytest.mark.large
def test_the_first_solve_has_converged():
    # A first solve twice as long sends the same first action, to 0.01 of the
    # demand's range [-1, 1], at the scored horizon and step budget.
    task = "plane3d_circle"
    env, params = tg.make(task, scenario="normal")
    plan = plan_params(get(task), params)
    obs, _ = env.reset_env(jax.random.PRNGKey(200), params)
    first = []
    for longer in (1, 2):
        policy = _builders(task).observation_only_mpc(env, params, plan)
        if longer == 2:
            policy = _builders(task).observation_only_mpc(
                env, params, plan, first_iter=2 * policy.policy.first_iter
            )
        policy.reset()
        first.append(np.asarray(policy(obs)))
    np.testing.assert_allclose(first[1], first[0], atol=0.01)
