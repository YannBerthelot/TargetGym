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
