"""reactor's hidden deviation, the boronmeter's scatter (PHYSICS.md D7).

Contract (reactor/PHYSICS.md D7; Areva US 8,489,338): the on-line boronmeter's
reading, observation 7, scatters by ``boron_meter_noise`` of itself, one
standard deviation, fresh each control step. At 0 the plant is the design
model bit for bit. Nothing else in the observation moves, and the plant with
no instrument in the way (``base.true_obs``) is the design model's.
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

DRAWS = 4000


@pytest.mark.parametrize("traced", [True, False])
def test_no_scatter_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("reactor")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, 3), minval=-1, maxval=1)
    hidden = widen(params, BoronMeterParams)
    same_as_design(design, params, BoronMeterReactor(), hidden, actions, traced)


@pytest.fixture(scope="module")
def readings():
    """The meter's reading of one reset core at ``DRAWS`` control steps, with
    the patent's 7 %, beside the design model's observation of the same."""
    design, params = tg.make("reactor")
    env = BoronMeterReactor()
    noisy = widen(params, BoronMeterParams, boron_meter_noise=0.07)
    _, state = env.reset_env(jax.random.PRNGKey(4), noisy)

    def both(t):
        at = state.replace(time=t)
        return env.get_obs(at, noisy), design.get_obs(at, params)

    return jax.jit(jax.vmap(both))(np.arange(DRAWS))


def test_the_meter_scatters_by_its_share_of_the_reading(readings):
    hidden, design = (np.asarray(x) for x in readings)
    error = hidden[:, BORON] / design[:, BORON] - 1.0
    # Sampling error over 4000 draws at sigma 0.07: the mean's 0.0011, the
    # standard deviation's 0.07 / sqrt(8000) = 0.0008; four of each.
    assert abs(error.mean()) < 4 * 0.07 / np.sqrt(DRAWS)
    assert abs(error.std() - 0.07) < 4 * 0.07 / np.sqrt(2 * DRAWS)


def test_the_scatter_touches_no_other_reading_and_not_the_plant(readings):
    hidden, design = (np.asarray(x) for x in readings)
    others = np.arange(hidden.shape[1]) != BORON
    np.testing.assert_array_equal(hidden[:, others], design[:, others])
    design_env, params = tg.make("reactor")
    env = BoronMeterReactor()
    noisy = widen(params, BoronMeterParams, boron_meter_noise=0.07)
    _, state = env.reset_env(jax.random.PRNGKey(4), noisy)
    np.testing.assert_array_equal(
        true_obs(env, state, noisy), true_obs(design_env, state, params)
    )
