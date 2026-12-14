"""The kiln's MPC on the money score (v1 items 4 and 5).

Contract (docs/proposals/v1-cement-kiln.md):
- the planner charges a step what the score charges a step that stays under
  the day's limit: the coal and its CO2, in EUR;
- the day's free-lime limit is a limit of the plan (off-spec clinker), read
  from the state the plan starts from, not a fixed number;
- the observation-only MPC (``oracle.observation_only_mpc``) is a host policy:
  ``reset()``, then ``policy(obs)`` gives a raw move in the action box, and it
  re-plans every ``every`` steps, holding the plan's moves in between.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.cement_kiln.env import CementKilnParams
from target_gym.cement_kiln.env_jax import CementKiln
from target_gym.cement_kiln.oracle import kiln_model
from target_gym.oracles.controller import enable_x64, float64


@pytest.fixture(scope="module")
def setup():
    env, p = CementKiln(), CementKilnParams()
    _, state = env.reset_env(jax.random.PRNGKey(5), p)
    return env, p, state


def _planned(env, p, state, u):
    with enable_x64():
        p64, s64 = float64(p), float64(state)
        model = kiln_model(env, p64)
        d = {"task": model.data(s64), "widths": jnp.zeros(1), "end": 20}
        x1, cost, y, _, _ = model.step(d, model.state_x(s64), jnp.asarray(u), 0)
        return model, float(cost), np.asarray(y)


def test_the_plan_charges_a_step_its_coal_and_the_coals_co2(setup):
    env, p, state = setup
    u = np.array([0.2, 0.0])  # fuel at 60 % of its span, speed mid-range
    _, cost, _ = _planned(env, p, state, u)
    fuel = float(p.fuel_min) + 0.6 * (float(p.fuel_max) - float(p.fuel_min))
    coal_kg = fuel * 30.0
    eur_per_kg = 113.0 / 25.1208 / 1.0824 * 0.026 + 0.026 * 94.6 * 64.8 / 1000.0
    assert cost == pytest.approx(coal_kg * eur_per_kg, rel=1e-6)


def test_the_days_limit_bounds_the_plans_free_lime(setup):
    env, p, state = setup
    low = state.replace(target_lime=jnp.asarray(0.010))
    high = state.replace(target_lime=jnp.asarray(0.019))
    model, _, y_low = _planned(env, p, low, np.zeros(2))
    _, _, y_high = _planned(env, p, high, np.zeros(2))
    # The last limited quantity is free lime less the day's limit, bounded
    # above by 0: moving the limit up by 0.9 % moves it down by as much.
    assert model.limits[-1].hi == 0.0
    assert y_low[-1] - y_high[-1] == pytest.approx(0.009, abs=1e-9)


@pytest.mark.medium
def test_the_observing_mpc_moves_inside_the_box_and_replans_on_its_interval(setup):
    from target_gym.cement_kiln.oracle import observation_only_mpc
    from target_gym.experts.mpc import plan_params
    from target_gym.registry import REGISTRY

    env, p, _ = setup
    spec = REGISTRY["cement_kiln"]
    params = spec.make_test_params()
    policy = observation_only_mpc(env, params, plan_params(spec, params), every=3)
    policy.reset()
    obs, state = env.reset_env(jax.random.PRNGKey(7), params)
    for t in range(4):
        a = np.asarray(policy(obs))
        assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
        obs, state, *_ = env.step_env(
            jax.random.PRNGKey(t), state, jnp.asarray(a), params
        )
    assert policy.policy.solves == 2  # at steps 0 and 3
