"""wind_turbine's hidden deviation, the nacelle anemometer's transfer function.

Contract (wind_turbine/PHYSICS.md, Readings; REALITY.md [S6], St. Martin et al.):
the design model's anemometer carries its transfer function's error as white
noise; a real one is a fit whose error is systematic. A plant's anemometer,
observation 6, reads ``1 + nacelle_tf_error`` times the design model's reading.
At 0 the plant is the design model bit for bit. Nothing else in the
observation moves, the wind itself does not, and the error is not observed.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.base import true_obs
from target_gym.energy.wind_turbine.env_jax import WindTurbine
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.wind_turbine import (
    ANEMOMETER,
    NacelleTFParams,
    NacelleTFWindTurbine,
)

# St. Martin et al., a second-order transfer function's residual: up to 0.8 m/s
# above 22 m/s, 0.8 / 22 = 3.6 % of the reading.
LOW_BY = -0.8 / 22.0


@pytest.mark.parametrize("traced", [True, False])
def test_no_error_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("wind_turbine")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, 2), minval=-1, maxval=1)
    hidden = widen(params, NacelleTFParams)
    same_as_design(design, params, NacelleTFWindTurbine(), hidden, actions, traced)


@pytest.fixture(scope="module")
def stepped():
    """One step of the plant reading 3.6 % low, from a reset holding its
    move, beside the design model's observation of the same state."""
    design, params = tg.make("wind_turbine")
    env = NacelleTFWindTurbine()
    plant = widen(params, NacelleTFParams, nacelle_tf_error=LOW_BY)
    key = jax.random.PRNGKey(3)
    _, start = env.reset_env(key, plant)
    obs, state, *_ = env.step_env(key, start, env.initial_action(start, plant), plant)
    return np.asarray(obs), np.asarray(design.get_obs(state, params)), env, state, plant


def test_the_anemometer_reads_its_share_of_the_design_reading(stepped):
    hidden, design, *_ = stepped
    # float32: one rounding on a reading near 20 m/s.
    np.testing.assert_allclose(
        hidden[ANEMOMETER] / design[ANEMOMETER], 1.0 + LOW_BY, rtol=1e-6
    )


def test_the_error_moves_the_anemometer_alone_and_not_the_wind(stepped):
    hidden, design, env, state, plant = stepped
    others = np.arange(hidden.size) != ANEMOMETER
    np.testing.assert_array_equal(hidden[others], design[others])
    _, params = tg.make("wind_turbine")
    np.testing.assert_array_equal(
        true_obs(env, state, plant), true_obs(WindTurbine(), state, params)
    )
    assert env.observation_space(plant).shape == hidden.shape
