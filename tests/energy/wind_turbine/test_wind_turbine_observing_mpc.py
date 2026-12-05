"""The wind turbine's MPC on the observation (v1 item 5).

Contract, written before the code moved into the package (the probe's, from
docs/proposals/v1-wind-turbine.md):

- the record command builds it as ``observation_only_mpc(env, params, plan)``:
  ``params`` the run's own configuration, noise included, ``plan`` the planner's;
  it returns a policy with ``reset()`` and ``__call__(obs)`` that is handed the
  observation and nothing else (``scripts/record_v1.py``);
- it plans 30 s ahead, the probe's horizon, and leaves the horizon file's 66.5 s
  to every other reader;
- it solves once every 4 steps (1 s) and holds its first move over them (owner,
  2026-12-05, "Re-plan every 4 steps (1 s)"), and rides the extreme operating
  gust without a trip;
- its filter reads the hidden plant honestly: under S1's controller with its
  published gains on the normal scenario, once the filter has settled, the error
  on the rotor's speed and on the tower top's position, each in units of the
  spread the filter states for it, has an RMS under 2. The probe measured 0.97
  and 0.86 over whole windows.

It is built on the scenario's configuration, as ``tg.score`` runs each one, and
its filter's prior is that scenario's reset draws, as for every task on the
shared estimator: a window's mean wind is drawn from the scenario's range.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.energy.wind_turbine.experts import (
    NRELBaselineParams,
    NRELBaselineState,
    nrel_baseline_step,
)
from target_gym.experts.mpc import plan_params
from target_gym.registry import REGISTRY
from target_gym.runners.runners import reads_state


def _built(scenario):
    from target_gym.energy.wind_turbine.oracle import observation_only_mpc

    env, params = tg.make("wind_turbine", scenario=scenario, sensor_noise_scale=1.0)
    plan = plan_params(REGISTRY["wind_turbine"], params)
    return env, params, observation_only_mpc(env, params, plan)


def _s1(p):
    """S1's baseline controller with its published gains (Table 7-2)."""
    return NRELBaselineParams(
        Kp=0.01882681,
        Ki=0.008068634,
        theta_K_deg=6.302336,
        schedule_lo_deg=0.0,
        schedule_hi_deg=90.0,
        N_gear=float(p.N_gear),
        eta_gen=float(p.eta_gen),
        torque_max_plant=float(p.torque_max),
        pitch_max_deg=float(p.pitch_max),
        dt=float(p.delta_t),
    )


@pytest.mark.medium
def test_it_reads_the_observation_only():
    _, _, policy = _built("normal")
    assert not reads_state(policy)
    assert callable(policy.reset)


@pytest.mark.medium
def test_it_re_plans_every_second_30_s_ahead_and_leaves_the_horizon_file_as_it_was():
    """The probe's horizon, 120 steps of 0.25 s, as 30 moves each held 4 steps,
    in place of the horizon file's 266 moves of one step, which every other
    reader still gets."""
    from target_gym import records

    _, _, policy = _built("normal")
    oracle = policy.policy.o
    assert oracle.tc == 4
    assert oracle.P * oracle.tc == 120
    row = records.load_row("oracle_horizons", "wind_turbine")
    assert (row["P"], row["T_c_steps"]) == (266, 1)


@pytest.mark.medium
def test_it_rides_the_extreme_gust_without_a_trip_solving_once_a_second():
    """The extreme operating gust (10.5 s) starting 1 s into a window of the
    scenario that draws it, under the MPC for 12 s: no trip, and one solve
    every 4 steps, so 12."""
    env, params, policy = _built("extreme_gust")
    key = jax.random.PRNGKey(200)
    obs, state = env.reset_env(key, params)
    dt = float(params.delta_t)
    start = (state.time - state.gust_c0) * dt + 1.0
    state = state.replace(gust_t0=jnp.asarray(start, state.gust_t0.dtype))
    step = jax.jit(env.step_env)
    policy.reset()
    tripped = []
    for t in range(48):
        action = jnp.asarray(policy(obs))
        obs, state, _, _, info = step(jax.random.fold_in(key, t), state, action, params)
        tripped.append(bool(info["tripped"]))
    assert not any(tripped)
    solves = [
        c for c in policy.policy.certificates if c["applies"] and not c["retried"]
    ]
    assert len(solves) == 12


@pytest.mark.medium
def test_its_filter_states_honest_spreads_on_the_rotor_and_the_tower():
    env, params, policy = _built("normal")
    est = policy.estimator
    key = jax.random.PRNGKey(100)
    obs, state = env.reset_env(key, params)
    gains, memory = _s1(params), NRELBaselineState()
    step = jax.jit(env.step_env)
    belief = est.reset(obs)
    z = {"omega": [], "x_tower": []}
    for t in range(400):
        action, memory = nrel_baseline_step(gains, memory, obs)
        obs, state, _, _, _ = step(jax.random.fold_in(key, t), state, action, params)
        belief = est.update(belief, action, obs)
        if t >= 200:  # settled: after 50 s, some 16 of the tower's periods
            sd = est.std(belief)
            for f in z:
                err = float(getattr(belief.state, f) - getattr(state, f))
                z[f].append(err / float(sd[f]))
    for f, zs in z.items():
        assert float(np.sqrt(np.mean(np.square(zs)))) < 2.0, f
