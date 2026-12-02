"""cstr's hidden deviation, the external cooler's loop transit (PHYSICS.md D1).

Contract (cstr/PHYSICS.md D1; ``transfer/hidden/cstr.py``): the reactor and its
cooler exchange heat through a recirculation loop, each seeing the other's
temperature as it was ``cooler_delay`` minutes ago. At 0 the plant is the
design model bit for bit; the loop's history and transit are not observed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.pc_gym.cstr.env_jax import CSTR
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.cstr import CoolerLoopCSTR, CoolerLoopParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_transit_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("cstr")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 2), minval=-1, maxval=1)
    hidden = widen(params, CoolerLoopParams)
    same_as_design(design, params, CoolerLoopCSTR(), hidden, actions, traced)


def _reactor_temperatures(params, water, steps):
    """The reactor's true temperature after each of ``steps`` steps, with the
    water command ``water`` held from the reset and the feed where it was."""
    env, key = CoolerLoopCSTR(), jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    action = env.initial_action(state, params).at[0].set(water)
    temps = []
    for i in range(steps):
        _, state, *_ = env.step_env(jax.random.fold_in(key, i), state, action, params)
        temps.append(float(state.T))
    return np.array(temps)


@pytest.mark.parametrize("delay, unmoved", [(0.0, 0), (1.0, 5), (2.0, 9)])
def test_a_cooling_move_reaches_the_reactor_one_transit_later(delay, unmoved):
    # The cooler answers a full-open water valve within the move's own step;
    # the reactor sees that answer ``delay / delta_t`` steps later (0.25 min
    # steps: 1 min is 4 steps, 2 min 8). So the reactor's temperature is the
    # held run's for that many steps plus the move's own, and moves on the next.
    params = widen(tg.make("cstr")[1], CoolerLoopParams, cooler_delay=delay)
    held = _reactor_temperatures(params, water=0.9, steps=unmoved + 1)
    moved = _reactor_temperatures(params, water=1.0, steps=unmoved + 1)
    np.testing.assert_array_equal(moved[:unmoved], held[:unmoved])
    assert moved[unmoved] < held[unmoved]


def test_the_loop_and_its_transit_never_reach_the_observation():
    params = tg.make("cstr")[1]
    key = jax.random.PRNGKey(2)
    env = CoolerLoopCSTR()
    first = [
        env.reset_env(key, widen(params, CoolerLoopParams, cooler_delay=d))[0]
        for d in (0.0, 2.0)
    ]
    np.testing.assert_array_equal(first[0], first[1])
    assert env.observation_space(params).shape == CSTR().observation_space(params).shape
    assert jnp.shape(first[1]) == CSTR().observation_space(params).shape
