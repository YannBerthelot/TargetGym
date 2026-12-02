"""reactor's hidden deviation, the boronmeter's scatter (PHYSICS.md D7).

Contract (reactor/PHYSICS.md D7; Areva US 8,489,338): each step the on-line
boronmeter's reading, observation 7, scatters by ``boron_meter_noise`` of
itself, one standard deviation, a fresh draw a step; a reset reads it exact.
At 0 the plant is the design model bit for bit. Nothing else in the
observation moves, and the plant with no instrument in the way
(``base.true_obs``) is the design model's.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.base import true_obs
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.reactor import (
    BORON,
    BoronMeterParams,
    BoronMeterReactor,
)

STEPS = 2000


@pytest.mark.parametrize("traced", [True, False])
def test_no_scatter_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("reactor")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, 3), minval=-1, maxval=1)
    hidden = widen(params, BoronMeterParams)
    same_as_design(design, params, BoronMeterReactor(), hidden, actions, traced)


@pytest.fixture(scope="module")
def window():
    """``STEPS`` steps of the plant with the patent's 7 %, holding its reset
    move: each step's observation, beside the design model's observation of
    the same state, and the reset's two observations."""
    design, params = tg.make("reactor")
    env = BoronMeterReactor()
    noisy = widen(params, BoronMeterParams, boron_meter_noise=0.07)
    key = jax.random.PRNGKey(4)
    first, start = env.reset_env(key, noisy)
    action = env.initial_action(start, noisy)

    def step(state, _):
        obs, state, *_ = env.step_env(key, state, action, noisy)
        return state, (obs, design.get_obs(state, params))

    _, (hidden, plain) = jax.jit(lambda s: jax.lax.scan(step, s, None, length=STEPS))(
        start
    )
    reset = (first, design.reset_env(key, params)[0])
    return np.asarray(hidden), np.asarray(plain), reset, (env, start, noisy)


def test_the_meter_scatters_by_its_share_of_the_reading(window):
    hidden, plain, _, _ = window
    error = hidden[:, BORON] / plain[:, BORON] - 1.0
    # Sampling error over 2000 draws at sigma 0.07: the mean's 0.0016, the
    # standard deviation's 0.07 / sqrt(4000) = 0.0011; four of each.
    assert abs(error.mean()) < 4 * 0.07 / np.sqrt(STEPS)
    assert abs(error.std() - 0.07) < 4 * 0.07 / np.sqrt(2 * STEPS)


def test_a_reset_reads_the_meter_exact(window):
    _, _, (first, design_first), _ = window
    np.testing.assert_array_equal(first, design_first)


def test_the_scatter_comes_from_the_episode_not_the_step_key(window):
    # The stream and the evaluator pair episodes on the reset key and hand the
    # plant step keys of their own: the meter must not read them.
    _, _, _, (env, start, noisy) = window
    action = env.initial_action(start, noisy)
    one, two = (
        env.step_env(jax.random.PRNGKey(k), start, action, noisy)[0] for k in (5, 6)
    )
    np.testing.assert_array_equal(one[BORON], two[BORON])
    assert one[BORON] != env.get_obs(start, noisy)[BORON]


def test_the_scatter_touches_no_other_reading_and_not_the_plant(window):
    hidden, plain, _, (env, start, noisy) = window
    others = np.arange(hidden.shape[1]) != BORON
    np.testing.assert_array_equal(hidden[:, others], plain[:, others])
    design, params = tg.make("reactor")
    np.testing.assert_array_equal(
        true_obs(env, start, noisy), true_obs(design, start, params)
    )
