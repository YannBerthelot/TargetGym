"""The plant at full firing (issue 310): its explicit step stays inside its limit.

Contract, from the scheme and the issue, not from the code:

- the along-tank transport is explicit, and its flux limiter is total-variation-
  diminishing only up to a Courant number of 1 (Sweby; ``physical.carried``). A step
  whose current would carry glass further than a cell is split into equal pieces that
  each stay under 1, so any valve inside the action box keeps the plant finite;
- issue 310's repro, a valve held full open on seed 209 through ``run_policy``'s keys,
  ran the current from 27 m/h to 85 m/h, past the limit from step 2054, and went NaN at
  step 2153: through the whole 7-day window every observation and reward is finite;
- a step under the limit is the plain step, to the bit: the guard changes nothing on
  the paths the reference and the MPC run (their Courant number stays near 0.5).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.benchmark import episode_keys, seed_params
from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import physical as P


@pytest.mark.medium
def test_a_valve_held_full_open_stays_finite_through_the_window():
    env, params = tg.make("glass_furnace")
    params = seed_params(env, params, 209)
    n = int(params.max_steps_in_episode)
    resets, steps = episode_keys(jax.random.PRNGKey(209), 1, n)
    obs0, state0 = env.reset(resets[0], params)
    # The valve full open, the levers at design (owner, 2026-12-08).
    full = E.to_action(jnp.asarray(params.fuel_max), params)

    def f(state, key):
        obs, state, reward, _, _ = env.step_env(key, state, full, params)
        return state, (obs, reward)

    _, (obs, rewards) = jax.jit(lambda s, k: jax.lax.scan(f, s, k))(state0, steps[:, 0])
    assert np.isfinite(np.asarray(obs)).all()
    assert np.isfinite(np.asarray(rewards)).all()


def test_a_step_under_the_courant_limit_is_the_plain_step():
    env, params = tg.make("glass_furnace")
    _, state = env.reset(jax.random.PRNGKey(3), params)
    p = params.plant.replace(delta_t=params.delta_t)
    args = (
        state.plant, state.fuel, params.pull, params.cullet, params.thickness,
        state.cooling, params.grid, p,
    )  # fmt: skip
    plain, books = jax.jit(P.plant_step, static_argnums=6)(*args)
    assert float(P.courant(books["u"], p.delta_t, params.grid)) < 1.0
    guarded = jax.jit(P.guarded_step, static_argnums=6)(*args)
    for a, b in zip(jax.tree.leaves(guarded), jax.tree.leaves(plain)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_a_step_over_the_limit_is_split_into_pieces_under_it():
    # A current that carries glass 2.6 of the shortest cells in one step: past the
    # limit, so the step is split, and each piece carries it under one cell.
    g = P.Grid()
    dt = 120.0
    u = jnp.full(
        (g.n_depth, P.layout(g).nc - 1), 2.6 * float(jnp.min(P.layout(g).dx)) / dt
    )
    whole = P.courant(u, dt, g)
    assert float(whole) > 1.0
    pieces = int(P.pieces(whole))
    assert pieces >= 2
    assert float(P.courant(u, dt / pieces, g)) < 1.0
    # A step under the limit is one piece.
    assert int(P.pieces(jnp.float32(0.6))) == 1
