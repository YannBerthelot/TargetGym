"""The column's MPC on the observation (v1 item 5, as the owner read it on 2026-11-28).

Contract, written before the code:

- the record command builds it as ``observation_only_mpc(env, params, plan)``:
  ``params`` the scenario's configuration, noise included, ``plan`` the planner's,
  its process noise zeroed; it returns a policy with ``reset()`` and
  ``__call__(obs)`` that is handed the observation and nothing else;
- it is the column's planner fed the shared estimator's belief in place of the true
  state (``estimation.ObservationOnly``);
- the belief runs on the feed the plant meters (FC 1 [D4, p. 5], obs 7): after a
  feed-rate step its feed in force is the meter's, within the minute the meter
  reports it late;
- the feed composition, which no analyser reads (PHYSICS.md, observation table),
  is learned from the tray temperature and the two analysers: an hour after a
  sourced step of 0.1 [D1, Fig. 18] the belief holds it within a fifth of the
  step, and its error is inside three of the spreads it states;
- on a short episode with that step it runs the column: every action in the box.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.registry import REGISTRY
from target_gym.runners.runners import reads_state


def _built(scenario, steps, step_at=5):
    from target_gym.pc_gym.distillation.oracle import observation_only_mpc

    spec = REGISTRY["distillation"]
    env, params = tg.make(
        "distillation",
        scenario=scenario,
        step_window=(step_at, step_at + 1),
        max_steps_in_episode=steps,
    )
    return env, params, observation_only_mpc(env, params, plan_params(spec, params))


def _feed_now(state, p):
    """The feed rate and composition the plant's next step runs on."""
    from target_gym.pc_gym.distillation.oracle import feed_in_force

    return np.asarray(feed_in_force(state, p), float)


def _filtered(env, params, policy, steps, key):
    """The plant held at its reset flows, the policy's estimator following it."""
    est = policy.estimator
    obs, state = env.reset_env(key, params)
    hold = env.initial_action(state, params)
    belief = est.reset(obs)
    step = jax.jit(env.step_env)
    for t in range(steps):
        obs, state, _, _, _ = step(jax.random.fold_in(key, t), state, hold, params)
        belief = est.update(belief, hold, obs)
    return state, belief


@pytest.mark.medium
def test_the_belief_runs_on_the_metered_feed():
    env, params, policy = _built("feed_rate_step", 30)
    state, belief = _filtered(env, params, policy, 30, jax.random.PRNGKey(3))
    true_F = _feed_now(state, params)[0]
    assert abs(true_F - 1.0) == pytest.approx(0.2, abs=1e-6)  # the step came
    assert _feed_now(belief.state, policy.estimator.model)[0] == pytest.approx(
        true_F, abs=1e-6
    )


@pytest.mark.medium
def test_an_unmeasured_composition_step_is_learned_within_the_hour():
    env, params, policy = _built("feed_composition_step", 65)
    state, belief = _filtered(env, params, policy, 65, jax.random.PRNGKey(4))
    true_zF = _feed_now(state, params)[1]
    assert abs(true_zF - 0.5) == pytest.approx(0.1, abs=1e-6)  # the step came
    seen_zF = _feed_now(belief.state, policy.estimator.model)[1]
    spread = float(policy.estimator.std(belief)["zF_size"])
    assert abs(seen_zF - true_zF) < 0.02
    assert abs(seen_zF - true_zF) < 3.0 * spread


@pytest.mark.medium
def test_a_short_episode_on_the_observation_keeps_every_action_in_the_box():
    env, params, policy = _built("feed_composition_step", 12)
    assert not reads_state(policy)
    policy.reset()
    key = jax.random.PRNGKey(5)
    obs, state = env.reset_env(key, params)
    step, actions = jax.jit(env.step_env), []
    for t in range(12):
        u = np.asarray(policy(obs), float)
        actions.append(u)
        obs, state, _, _, _ = step(
            jax.random.fold_in(key, t), state, jnp.asarray(u, jnp.float32), params
        )
    assert np.all(np.abs(np.asarray(actions)) <= 1.0)
    assert np.all(np.isfinite(np.asarray(actions)))
