"""The aircraft family's observation-only set-point MPC (room probe, 2026-12-05).

Contract (``observing/aircraft_setpoint.py``'s docstring, from the v1 protocol's
item 5 and the racetrack session's SetpointMPC, probe/plane3d-racetrack):

- The planner's params are the plant's with every noise zeroed, no restart,
  and no ATC vector drawn inside a plan: the plan assumes the vector in force
  persists (``plan_for``).
- A move ``u`` in [-1, 1] per lever shifts the observation channel the expert
  reads by ``u`` times the lever's span; ``u = 0`` leaves the observation as
  it is (``shaped``).
- With moves at zero and no energy price, the planner's charge over its
  horizon is the plant's own: the sum of minus the reward the env pays when
  the expert flies it on the planner's params.
- A solve never keeps a plan that charges more, in the planner's model, than
  the expert's own set points held over the horizon.
- The filter starts at the first observation's readings, and the MPC flies on
  readings only (``estimation.ObservationOnly``).

Every test compiles a closed-loop scan with gradients: medium.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.observing import aircraft_setpoint as sp
from target_gym.registry import get

pytestmark = pytest.mark.medium

FT, KT = 0.3048, 1852.0 / 3600.0


def _start(task, seed=0):
    env, params = tg.make(task)
    obs, state = env.reset_env(jax.random.PRNGKey(seed), params)
    return env, params, obs, state


def test_the_plan_draws_no_vector_and_no_noise():
    env, params, _, state = _start("plane3d_heading")
    plan = sp.plan_for("plane3d_heading", params)
    assert plan.heading_clearance_period == 0.0
    assert plan.turbulence_sigma == 0.0 and plan.sensor_noise_scale == 0.0
    assert not plan.continuing
    # 160 s of the expert on the plan: the vector due at 150 s never comes.
    expert = tg.make_expert("plane3d_heading")

    def fly(carry, t):
        m, s = carry
        a, m = expert.step(m, env.get_obs(s, plan))
        _, s, _, _, _ = env.step_env(jax.random.PRNGKey(t), s, a, plan)
        return (m, s), s.target_heading

    _, headings = jax.jit(
        lambda s: jax.lax.scan(fly, (expert.reset(), s), jnp.arange(160))
    )(state)
    np.testing.assert_array_equal(np.asarray(headings), float(state.target_heading))


def test_a_move_shifts_each_lever_by_its_span():
    _, _, obs, _ = _start("plane")
    np.testing.assert_array_equal(sp.shaped("plane", obs, jnp.zeros(2)), obs)
    moved = sp.shaped("plane", obs, jnp.array([1.0, -1.0]))
    # plane's levers: the assigned level (obs 6) and speed (obs 9), backed off
    # to half their bands (owner, 2026-12-06: "Yes, MPC backs off to half
    # band"): half of +-65 ft [RVSM] and of +-10 kt [AIM 4-4-12].
    # float32: the level is about 10 km, where a float32 step is 1 mm, and the
    # shift is the difference of two rounded values: 2 mm. The speed, 0.2 mm/s.
    np.testing.assert_allclose(moved[6] - obs[6], 32.5 * FT, atol=2e-3)
    np.testing.assert_allclose(moved[9] - obs[9], -5.0 * KT, atol=2e-4)
    untouched = [i for i in range(obs.shape[0]) if i not in (6, 9)]
    np.testing.assert_array_equal(
        np.asarray(moved)[untouched], np.asarray(obs)[untouched]
    )


def test_the_plan_charges_the_energy_it_spends_at_the_scores_store():
    # plane charges its end energy (env.stored_value), so a plan's charge is
    # the plant's cost plus the store it spends over the horizon: one price
    # for the plan and the score.
    env, params, _, state = _start("plane", seed=3)
    plan = sp.plan_for("plane", params)
    mpc = sp.SetpointMPC("plane", env, plan, stages=2, block=8)
    expert = tg.make_expert("plane")
    m, s, paid = expert.reset(), state, 0.0
    for t in range(16):
        a, m = expert.step(m, env.get_obs(s, plan))
        _, s, r, _, _ = env.step_env(jax.random.PRNGKey(t), s, a, plan)
        paid += -float(r)
    paid += float(env.stored_value(state, plan) - env.stored_value(s, plan))
    charged = float(mpc.objective(jnp.zeros((2, mpc.n_moves)), state, expert.reset()))
    np.testing.assert_allclose(charged, paid, rtol=1e-5)


def test_plane_hands_record_v1_its_observation_only_mpc():
    from target_gym.experts.mpc import plan_params
    from target_gym.observing import plane as observing

    env, params, obs, _ = _start("plane", seed=5)
    pol = observing.observation_only_mpc(env, params, plan_params(get("plane"), params))
    pol.reset()
    a = np.asarray(pol(jnp.asarray(obs)))
    assert a.shape == env.action_space(params).shape and np.all(np.abs(a) <= 1.0)


@pytest.mark.parametrize("task", ["plane", "plane3d_circle"])
def test_the_planners_charge_is_the_plants_at_no_move(task):
    env, params, _, state = _start(task, seed=3)
    mpc = sp.SetpointMPC(task, env, sp.plan_for(task, params), stages=2, block=8,
                         energy=False)  # fmt: skip
    plan = sp.plan_for(task, params)
    expert = tg.make_expert(task)
    m, s, paid = expert.reset(), state, 0.0
    for t in range(16):
        a, m = expert.step(m, env.get_obs(s, plan))
        _, s, r, _, _ = env.step_env(jax.random.PRNGKey(t), s, a, plan)
        paid += -float(r)
    charged = float(mpc.objective(jnp.zeros((2, mpc.n_moves)), state, expert.reset()))
    np.testing.assert_allclose(charged, paid, rtol=1e-5)


def test_a_solve_never_charges_more_than_the_experts_set_points():
    env, params, _, state = _start("plane", seed=1)
    mpc = sp.SetpointMPC("plane", env, sp.plan_for("plane", params), stages=2,
                         block=8, maxiter=5)  # fmt: skip
    mpc.reset()
    mpc._solve(state)
    kept = jnp.asarray(np.vstack([mpc.move[None], mpc.z[:-1]]), jnp.float32)
    held = jnp.zeros_like(kept)
    assert float(mpc.objective(kept, state, mpc.memory)) <= float(
        mpc.objective(held, state, mpc.memory)
    )


@pytest.mark.parametrize("task", ["plane", "plane_sine"])
def test_the_filter_reads_the_profiles_base_off_the_observed_target(task):
    # The 2D level is a published shape about a base the reset draws
    # (plane/env.py, commanded_altitude); the observation shows the level, so
    # the base follows, and the plan's future levels are the plant's.
    env, params, obs, state = _start(task, seed=4)
    est = sp.observing_filter(task, env, params, sp.plan_for(task, params))
    belief = est.reset(jnp.asarray(obs))
    np.testing.assert_allclose(
        float(belief.state.base_target_altitude),
        float(state.base_target_altitude),
        atol=2e-3,  # float32 at about 10 km, as above
    )


@pytest.mark.parametrize("task", ["plane", "plane3d_heading"])
def test_the_filter_starts_at_the_readings_and_the_mpc_flies(task):
    env, params, obs, _ = _start(task, seed=2)
    pol = sp.observation_only_mpc(task, env, params, stages=2, block=4, maxiter=3)
    pol.reset()
    belief = pol.estimator.reset(jnp.asarray(obs))
    z_channel = get(task).make_env().obs_value_index
    np.testing.assert_allclose(float(belief.state.z), float(obs[z_channel]), rtol=1e-6)
    s = None
    _, s = env.reset_env(jax.random.PRNGKey(2), params)
    for t in range(8):
        a = np.asarray(pol(obs))
        assert a.shape == env.action_space(params).shape
        assert np.all(np.abs(a) <= 1.0)
        obs, s, _, done, _ = env.step_env(jax.random.PRNGKey(100 + t), s, a, params)
        assert not bool(done)
