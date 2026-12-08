"""compressor_surge's observation-only MPC (v1 item 5; a finished task has one,
owner 2026-12-08).

Contract:

- The planner is the registry's MPC (``make_compressor_surge_mpc``'s problem)
  fed the shared estimator's belief (``estimation.ObservationOnly``).
- The controller knows no schedule's future: in its plan's and its filter's
  model the consumers' scheduled opening and the header setpoint hold, at every
  time in an episode, the values they have at its start.
- The live demand level, which no reading shows on its own, walks by what the
  schedule's switches add over an episode: ``N_DEMAND_BLOCKS - 1`` switches,
  each the difference of two levels uniform over the scenario's
  ``demand_range`` (variance w^2 / 6), spread over the episode's steps.
- The belief carries a demand switch that has held in its level, not in the
  deviation, whose model reverts it: two of the deviation's correlation times
  after the ramp, its scheduled opening is the plant's within the deviation's
  own spread (``demand_sigma``).

Expected values by hand, and the plant's own state.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.compressor_surge.env import (
    CompressorSurgeParams,
    schedule_ramp,
    scheduled_demand,
    scheduled_setpoint,
)
from target_gym.compressor_surge.env_jax import CompressorSurge

P = CompressorSurgeParams()
LEVELS = jnp.array([0.5, 0.9, 0.3, 0.8, 0.4, 0.7])
SETPOINTS = jnp.array([24.0e3, 26.0e3, 22.0e3, 25.0e3])


@pytest.mark.parametrize("tau", [0.0, 25.0, 60.0, 119.9])
def test_in_the_controllers_model_no_schedule_ever_switches(tau):
    from target_gym.observing.compressor_surge import as_seen

    seen = as_seen(P)
    assert float(scheduled_demand(LEVELS, tau, seen)) == pytest.approx(0.5)
    assert float(scheduled_setpoint(SETPOINTS, 0.0, tau, seen)) == pytest.approx(24e3)


def test_the_plants_own_schedule_does_switch():
    # The check above can fail: on the plant's params block 2 holds at 25 s.
    assert float(scheduled_demand(LEVELS, 25.0, P)) == pytest.approx(0.9)


@pytest.mark.parametrize(
    "demand_range, want",
    [
        ((0.7, 0.95), math.sqrt(5 * 0.25**2 / 6 / 1200)),  # 0.006588
        ((0.25, 0.6), math.sqrt(5 * 0.35**2 / 6 / 1200)),  # 0.009223
    ],
)
def test_the_demand_level_walks_by_what_the_schedules_switches_add(demand_range, want):
    from target_gym.observing.compressor_surge import demand_walk

    assert demand_walk(P.replace(demand_range=demand_range)) == pytest.approx(want)


@pytest.fixture(scope="module")
def estimator():
    from target_gym.experts.mpc import plan_params
    from target_gym.observing.compressor_surge import compressor_estimator
    from target_gym.registry import get

    env = CompressorSurge()
    return env, compressor_estimator(env, P, plan_params(get("compressor_surge"), P))


def test_the_belief_carries_a_held_demand_switch_in_its_level(estimator):
    """The plant run by the shipped expert through block 2's start (step 200),
    its 5 s ramp and two of the deviation's correlation times (10 s): the
    belief's scheduled opening is then the plant's within ``demand_sigma``, so
    its model no longer expects the switch to revert as the deviation does.
    Held valves would surge the plant on seed 7's drop, and a trip's restart is
    no switch."""
    import target_gym as tg
    from target_gym.observing.compressor_surge import as_seen

    env, est = estimator
    expert = tg.make_expert("compressor_surge")
    obs, s = env.reset_env(jax.random.PRNGKey(7), P)
    step = jax.jit(lambda k, s, a: env.step_env(k, s, a, P))
    b, memory = est.reset(obs), expert.reset()
    for t in range(350):
        a, memory = expert.step(memory, obs)
        obs, s, _, done, *_ = step(jax.random.PRNGKey(1000 + t), s, a)
        assert not bool(done), f"the expert tripped at step {t}"
        b = est.update(b, a, obs)

    tau = float(s.block_clock * P.delta_t)
    plant = float(scheduled_demand(s.demand_levels, tau, P, ramp=schedule_ramp(s, P)))
    belief = float(scheduled_demand(b.state.demand_levels, tau, as_seen(P)))
    assert abs(float(s.demand_levels[1] - s.demand_levels[0])) > 2 * P.demand_sigma
    assert abs(belief - plant) < P.demand_sigma


@pytest.mark.medium
def test_the_policy_returns_a_finite_action_in_its_space():
    from target_gym.experts.mpc import plan_params
    from target_gym.observing.compressor_surge import observation_only_mpc
    from target_gym.registry import get

    env = CompressorSurge()
    policy = observation_only_mpc(env, P, plan_params(get("compressor_surge"), P))
    obs, _ = env.reset_env(jax.random.PRNGKey(0), P)
    policy.reset()
    action = np.asarray(policy(obs))
    assert action.shape == (2,)
    assert np.all(np.isfinite(action))
    assert np.all((action >= -1.0) & (action <= 1.0))
