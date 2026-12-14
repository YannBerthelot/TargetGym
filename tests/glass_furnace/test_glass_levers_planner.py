"""The planner on the four levers (2026-12-08), written before the code.

Contract (docs/proposals/glass-furnace-levers.md; oracle.py's docstring): the plan is the
env's own episode, so a plan's levers, played step by step through the env with its
valve, cost what the plan says; the levers stay inside their ranges; and the oracle and
the observation-only MPC hand the env a whole action, the four raw values.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import oracle as O
from target_gym.registry import REGISTRY

SPEC = REGISTRY["glass_furnace"]
# Each test compiles the 2D plant's rollout, and the solve its Jacobian.
pytestmark = pytest.mark.medium


def _replayed(env, p, state, keys, valve, levers):
    """Mean cost a step of ``valve`` and ``levers`` played through ``env.step_env``."""
    step = jax.jit(env.step_env)
    costs = []
    for t in range(len(keys)):
        b, tilt, c = levers[t]
        a = E.to_action(valve[t], p, boost=b, tilt=tilt, cullet=c)
        _, state, r, _, _ = step(keys[t], state, a, p)
        costs.append(-float(r))
    return float(np.mean(costs))


def test_a_rollout_with_levers_is_the_envs_own_episode():
    # Tolerance: float32 rounding over 8 steps of a ~58 EUR cost.
    env = SPEC.make_env()
    p = SPEC.make_test_params(max_steps_in_episode=8, gas_swing=0.06)
    reset, keys = O.episode_keys(3, 8)
    _, state = env.reset_env(reset, p)
    valve = np.array([0.30, 0.30, 0.70, 0.70, 0.45, 0.45, 0.60, 0.60], np.float32)
    levers = np.array([[2.4e6 * (t % 3) / 2, 0.3 - 0.075 * t, 0.10 + 0.04 * t]
                       for t in range(8)], np.float32)  # fmt: skip
    cost = O.rollout(env, p, state, keys, jnp.asarray(valve), jnp.asarray(levers))[0]
    planned = float(jnp.mean(cost))
    assert planned == pytest.approx(
        _replayed(env, p, state, keys, valve, levers), rel=1e-5
    )


def test_a_plan_on_the_levers_keeps_their_ranges_and_costs_its_replay():
    env = SPEC.make_env()
    p = SPEC.make_test_params(max_steps_in_episode=30)
    reset, keys = O.episode_keys(5, 30)
    _, state = env.reset_env(reset, p)
    plan = O.solve(env, p, state, keys, knot_steps=10, tail_hours=1.0, levers=True)
    lo, hi = O.lever_range(p)
    assert plan.levers.shape == (30, 3)
    assert np.all(plan.levers >= lo - 1e-3 * np.abs(lo)) and np.all(
        plan.levers <= hi + 1e-3 * np.abs(hi)
    )
    assert plan.cost == pytest.approx(
        _replayed(env, p, state, keys, plan.valve, plan.levers), rel=1e-5
    )


@pytest.mark.parametrize("levers", [False, True])
def test_the_oracle_hands_the_env_a_whole_action(levers):
    # The registered oracle plans the valve, the levers at design; with ``levers`` it
    # plans all four. Either way the env gets the four raw values its plan asks.
    env = SPEC.make_env()
    p = SPEC.make_test_params(max_steps_in_episode=30)
    oracle = O.GlassOracle(env, p, seed=5, knot_hours=1.0 / 3.0, levers=levers)
    reset, _ = O.episode_keys(5, 30)
    obs, state = env.reset_env(reset, p)
    action = np.asarray(oracle.step(obs, state))
    assert action.shape == (4,)
    plan = oracle.plans[0]
    if levers:
        b, tilt, c = plan.levers[0]
        want = E.to_action(plan.valve[0], p, boost=b, tilt=tilt, cullet=c)
    else:
        want = E.to_action(plan.valve[0], p)
    np.testing.assert_allclose(action, np.clip(np.asarray(want), -1, 1), atol=1e-6)


def test_without_a_seed_the_lever_oracle_plans_again_from_the_plan_in_force():
    # Forty minutes on 20 min knots, the oracle shown no future draw: at the second
    # knot it plans again, its solve started from the rest of the plan in force (a
    # valve path and a lever path), and hands the env a whole action. The observation-
    # only MPC re-plans this way every 4 h knot (its probe failed there, 2026-12-08).
    env = SPEC.make_env()
    p = SPEC.make_test_params(max_steps_in_episode=20)
    oracle = O.GlassOracle(
        env, p, knot_hours=1.0 / 3.0, spread=np.full(1, 0.002), levers=True
    )
    reset, _ = O.episode_keys(5, 20)
    obs, state = env.reset_env(reset, p)
    oracle.step(obs, state)
    action = np.asarray(oracle.step(obs, state.replace(time=state.time + 10)))
    assert len(oracle.plans) == 2 and action.shape == (4,)
    assert oracle.plans[1].levers.shape == (10, 3)
