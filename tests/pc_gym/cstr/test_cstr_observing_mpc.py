"""The CSTR's MPC on the observation (v1 item 5, as the owner read it on 2026-11-28).

Contract, written before the code:

- the record command builds it as ``observation_only_mpc(env, params, plan)``:
  ``params`` the run's own configuration, noise included, ``plan`` the planner's;
  it returns a policy with ``reset()`` and ``__call__(obs)`` that is handed the
  observation and nothing else (``scripts/record_v1.py``);
- the scenario's event is a disturbance the controller does not foresee: built on
  any scenario's configuration it acts the same on the same observations, since
  the expert it is compared with knows no scenario either;
- its filter reads the hidden plant honestly: on S1's 40 % activity loss [S1,
  Fig. 3; p. 6], once the decay is over, the activity it holds and the reactant it
  holds are each within two of its own stated spreads of the truth, and the stated
  spread is tighter than the loss itself; on the normal day the reactant, which no
  analyser reads [REALITY.md], is within two stated spreads too.

The actions held where the reset left them drive the plant in the filter's tests,
so they test the filter alone, on any input.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.experts.mpc import plan_params
from target_gym.pc_gym.cstr import env as E
from target_gym.registry import REGISTRY
from target_gym.runners.runners import reads_state


def _built(scenario, **kwargs):
    from target_gym.pc_gym.cstr.oracle import observation_only_mpc

    env, params = tg.make("cstr", scenario=scenario, sensor_noise_scale=1.0)
    plan = plan_params(REGISTRY["cstr"], params)
    return env, params, observation_only_mpc(env, params, plan, **kwargs)


def _filtered(scenario, seed, steps):
    """The filter of the scenario's MPC fed a held-actuator run: the last true
    state, the belief and the filter."""
    env, params, policy = _built(scenario)
    est = policy.estimator
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset_env(key, params)
    held = env.initial_action(state, params)
    step = jax.jit(env.step_env)
    belief = est.reset(obs)
    for t in range(steps):
        obs, state, _, _, _ = step(jax.random.fold_in(key, t), state, held, params)
        belief = est.update(belief, held, obs)
    return state, params, belief, est


@pytest.mark.medium
def test_it_reads_the_observation_only():
    _, _, policy = _built("normal")
    assert not reads_state(policy)
    assert callable(policy.reset)


@pytest.mark.medium
def test_built_on_any_scenario_it_acts_the_same_on_the_same_observations():
    env, params = tg.make("cstr", scenario="normal", sensor_noise_scale=1.0)
    key = jax.random.PRNGKey(3)
    obs, state = env.reset_env(key, params)
    held = env.initial_action(state, params)
    seen = [obs]
    for t in range(6):
        obs, state, _, _, _ = env.step_env(
            jax.random.fold_in(key, t), state, held, params
        )
        seen.append(obs)
    acted = {}
    for scenario in ("normal", "catalyst_loss", "feed_buildup", "setpoint_move"):
        _, _, policy = _built(scenario, maxiter=20)
        policy.reset()
        acted[scenario] = np.stack([np.asarray(policy(o)) for o in seen])
    for scenario, actions in acted.items():
        np.testing.assert_array_equal(actions, acted["normal"], err_msg=scenario)


@pytest.mark.medium
def test_the_filter_holds_a_catalyst_loss_within_its_stated_spread():
    state, params, belief, est = _filtered("catalyst_loss", seed=100, steps=960)
    minute = float(state.time) * float(params.delta_t)
    assert minute > float(state.event_at) + float(params.k0_decay)  # decay over
    _, _, k0, _ = E.events(state, params, minute)
    lost = 1.0 - float(k0 / params.k0)
    sd = est.std(belief)
    assert abs(lost - 0.4) < 1e-6
    held_lost, spread = float(belief.state.event_size[1]), float(sd["event_size[1]"])
    assert spread < 0.4
    assert abs(held_lost - lost) < 2.0 * spread
    assert abs(float(belief.state.C_a - state.C_a)) < 2.0 * float(sd["C_a"])


@pytest.mark.medium
def test_on_the_normal_day_the_filter_holds_the_reactant_within_its_stated_spread():
    state, _, belief, est = _filtered("normal", seed=100, steps=480)
    sd = est.std(belief)
    assert abs(float(belief.state.C_a - state.C_a)) < 2.0 * float(sd["C_a"])
