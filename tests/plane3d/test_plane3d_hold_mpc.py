"""The racetrack's planner model on the shared solver (room probe, 2026-12-05).

Contract, from ``oracles.controller.TaskModel``'s docstring and v1 item 5:

- The planner's model is the plant without its noise: one model step from a
  state under a raw move lands where ``env.step_env`` lands on the planner's
  params (``experts.mpc.plan_params``: the turbulence zeroed).
- What the model charges a step, its smooth cost plus its hinges at the env's
  prices, is what the env charges it (minus the reward), plus the price of the
  flight energy the step spends. The hold's bands and its speed cap are
  hinges, each ``(max(|e| - tol, 0) / floor) ** 2`` (``reward.tracking_cost``).
  The energy spent is the aircraft's mass at the step's start times the
  specific energy ``g z + V^2 / 2`` it loses, V the true airspeed: the fuel
  burned lightens the aircraft but is not energy the controller spent.
- Energy has a price so that a finite plan does not cash in the aircraft's
  speed and height as free fuel: the fuel the engines burn for a joule of
  thrust work, ``fuel per newton-second / true airspeed``. The fuel per
  newton-second is the A320's law, ``3.38e-8 V + 1.04e-5 sqrt(T / T0)``
  (plane/PHYSICS.md; HAMMAMI eq. 2.1 and 2.2). The replay K8 runs charges the
  same price, so a plan the plant flies as planned has no replay gap.

Hand-derived: at 120 m/s and 5 000 m (ISA, T = 255.65 K, T0 = 288.15 K),
sqrt(T / T0) = 0.941918, so 3.38e-8 x 120 + 1.04e-5 x 0.941918 = 1.385195e-5
kg/(N s), and over 120 m/s 1.154329e-7 kg/J.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.oracles.controller import float64, hinge_costs
from target_gym.plane3d.env import airspeed_3d
from target_gym.registry import get

try:
    from jax import enable_x64
except ImportError:  # JAX 0.6
    from jax.experimental import enable_x64

RACETRACK = "plane3d_racetrack"


def _planner(scenario="moderate_wind"):
    """The env, the planner's params and its model, in float64 as the Oracle
    runs it."""
    from target_gym.plane3d.hold_mpc import hold_model

    env, params = tg.make(RACETRACK, scenario=scenario)
    plan = float64(plan_params(get(RACETRACK), params))
    return env, plan, hold_model(env, plan)


def _turning(env, plan, steps=30):
    """A state some way into a banked, throttled-back turn off the reset."""
    _, s = env.reset_env(jax.random.PRNGKey(3), plan)
    move = jnp.array([-0.2, 0.1, 0.5])
    for t in range(steps):
        s = env.step_env(jax.random.PRNGKey(t), s, move, plan)[1]
    return float64(s)


def test_the_energy_price_is_the_fuel_for_a_joule_of_thrust_work():
    from target_gym.plane3d.hold_mpc import energy_price

    with enable_x64():
        env, plan, _ = _planner()
        price = float(energy_price(120.0, 5000.0, plan))
    assert price == pytest.approx(1.154329e-7, rel=1e-5)


def test_the_planner_steps_where_the_plant_steps():
    with enable_x64():
        env, plan, model = _planner()
        s = _turning(env, plan)
        u = jnp.array([0.3, -0.05, -0.4])
        d = {"task": model.data(s), "end": 4}
        x1 = model.step(d, model.state_x(s), u, 0)[0]
        s1 = env.step_env(jax.random.PRNGKey(99), s, u, plan)[1]
        np.testing.assert_allclose(x1, model.state_x(s1), rtol=1e-9, atol=1e-9)


def test_the_planner_charges_what_the_env_charges_plus_the_energy_spent():
    with enable_x64():
        env, plan, model = _planner()
        s = _turning(env, plan)
        u = jnp.array([-1.0, 0.0, 0.6])  # idle in a turn: the energy runs down
        d = {"task": model.data(s), "end": 4}
        _, cost, y, _, _ = model.step(d, model.state_x(s), u, 0)
        charged = float(cost + hinge_costs(model.hinges, y))
        _, s1, reward, _, _ = env.step_env(jax.random.PRNGKey(99), s, u, plan)
        replay = float(model.replay_cost(s, s1, reward))

        def energy(state):  # g z + V^2 / 2 a kilogram, V the true airspeed
            v = airspeed_3d(state, plan)
            return plan.gravity * state.z + 0.5 * v**2

        # At the step's starting mass: the fuel burned is not energy spent.
        spent = float(s.m * (energy(s) - energy(s1)))
        price = float(model.data(s)[1])
    assert spent > 0.0
    assert charged == pytest.approx(replay, rel=1e-9)
    assert replay == pytest.approx(-float(reward) + price * spent, rel=1e-6)


# -- The receding planner (``HoldMPC``): single shooting on ``hold_model`` ------
#
# Contract: a plan of ``stages`` moves, each held ``block`` steps, is charged
# what the plant charges for flying it (K8's replay cost: minus the reward,
# plus the energy spent at the energy price), summed over the steps that fall
# inside the window; steps past the window's end cost nothing, as no plant
# runs past it (the shared solver's G9).

_MOVES = jnp.array([[0.2, 0.0, 0.3], [-0.4, 0.05, 0.1], [0.0, -0.02, -0.2]])


def _replayed(env, plan, model, s, moves, block, steps):
    """What the plant charges for flying ``moves``, each held ``block`` steps,
    over ``steps`` steps from ``s``."""
    total = 0.0
    for k in range(steps):
        u = moves[k // block]
        _, s1, r, _, _ = env.step_env(jax.random.PRNGKey(k), s, u, plan)
        total += float(model.replay_cost(s, s1, r))
        s = s1
    return total


def _receding(stages=3, block=2):
    from target_gym.plane3d.hold_mpc import HoldMPC

    env, params = tg.make(RACETRACK, scenario="moderate_wind")
    plan = plan_params(get(RACETRACK), params)
    return env, plan, HoldMPC(env, plan, stages=stages, block=block)


def test_a_plan_is_charged_what_the_plant_charges_for_flying_it():
    env, plan, mpc = _receding()
    _, s = env.reset_env(jax.random.PRNGKey(3), plan)
    for t in range(30):
        s = env.step_env(jax.random.PRNGKey(t), s, jnp.array([-0.2, 0.1, 0.5]), plan)[1]
    want = _replayed(env, plan, mpc.model, s, _MOVES, 2, 6)
    assert float(mpc.objective(_MOVES, s)) == pytest.approx(want, rel=1e-4)


def test_steps_past_the_window_cost_nothing():
    env, plan, mpc = _receding()
    _, s = env.reset_env(jax.random.PRNGKey(3), plan)
    s = s.replace(time=jnp.asarray(int(plan.max_steps_in_episode) - 3, s.time.dtype))
    want = _replayed(env, plan, mpc.model, s, _MOVES, 2, 3)
    assert float(mpc.objective(_MOVES, s)) == pytest.approx(want, rel=1e-4)


# -- The filter (``HoldEstimator``) ---------------------------------------------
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
    from target_gym.plane3d.hold_mpc import FILTERED, observing_filter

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


# Contract: the planner minimises the plant's charge plus move suppression, a
# price on each planned move's squared change from the one before (the first
# from the move in force), which picks one plan among those the charge leaves
# nearly equal (the energy price makes speed and height nearly free to trade).
# Hand-derived for _MOVES from the move in force 0: the changes square to
# 0.13, 0.4025 and 0.2549, 0.7874 in all; at 0.1 kg each, 0.07874 kg.


def test_the_planner_adds_move_suppression_to_the_plants_charge():
    from target_gym.plane3d.hold_mpc import HoldMPC

    env, params = tg.make(RACETRACK, scenario="moderate_wind")
    plan = plan_params(get(RACETRACK), params)
    mpc = HoldMPC(env, plan, stages=3, block=2, suppress=0.1)
    _, s = env.reset_env(jax.random.PRNGKey(3), plan)
    held = jnp.zeros(3)
    extra = float(mpc.planned(_MOVES, s, held) - mpc.objective(_MOVES, s))
    assert extra == pytest.approx(0.07874, rel=1e-4)


# -- The set-point planner (``SetpointMPC``) ------------------------------------
#
# Contract: the planner moves two set points of the expert's own loops, which
# the expert reads off its observation: the speed it holds, up to
# ``SPEED_SPAN`` (30 kt) of CAS under the assigned one, and how far outside the
# pattern it flies, up to ``OFFSET_SPAN`` (1 200 m, inside the 0.75 NM path
# band), on concentric turns. Its model is the closed loop: the expert on the
# shaped observation, the plant on the planner's params; a plan is charged
# what the plant charges for flying it (K8's replay cost).
#
# Hand-derived shaping: moves (0, 0) are 15 kt under and 600 m out. On a turn
# of radius 4 000 m (curvature 1 / 4 000 m^-1) 600 m out is a radius of
# 4 600 m, curvature 1 / 4 600; the cross-track reads 600 m less; the assigned
# speed's true airspeed is the TAS of its CAS less 15 kt.


def test_the_expert_flies_the_shaped_set_points():
    from target_gym.plane.dynamics import calibrated_airspeed, scheduled_airspeed
    from target_gym.plane3d.hold_mpc import shaped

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
    from target_gym.plane3d.hold_mpc import SetpointMPC, shaped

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
        want += float(mpc.model.replay_cost(s, s1, r))
        s = s1
    _, s0 = env.reset_env(jax.random.PRNGKey(3), plan)
    assert float(mpc.objective(moves, s0, memory)) == pytest.approx(want, rel=1e-4)
