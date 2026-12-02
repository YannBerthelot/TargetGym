"""hvac's hidden deviation, heat-pump capacity with its temperatures.

Contract (hvac/PHYSICS.md section 7; Dimplex SI 90TU EN 14511 data sheet,
compressor 1: 45.5 kW at B0/W35, 42.5 at B0/W45, 37.3 at B-5/W45): the heat
source's size is the rating at B0/W35 moved by the brine and by the supply the
plant made the step before. At slopes 0 the plant is the design model bit for
bit; the slopes are not observed.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.hvac.env_jax import BuildingHVAC
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.hvac import CapacityHVAC, CapacityParams

# The data sheet's slopes on its 45.5 kW rating, worked by hand: brine
# (42.5 - 37.3) / 45.5 / 5 K = 0.022857 per K; supply (45.5 - 42.5) / 45.5 /
# 10 K = 0.0065934 per K.
SHEET = dict(capacity_brine_slope=0.022857, capacity_supply_slope=0.0065934)


@pytest.mark.parametrize("traced", [True, False])
def test_fixed_size_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("hvac")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, 1), minval=-1, maxval=1)
    hidden = widen(params, CapacityParams)
    same_as_design(design, params, CapacityHVAC(), hidden, actions, traced)


def _heat_at_full_demand(env, params, made):
    """The slab's heat (W) on one step with the valve wide open, the source
    binding, after the plant made ``made`` C water the step before."""
    key = jax.random.PRNGKey(5)
    _, state = env.reset_env(key, params)
    state = state.replace(T_supply=made)
    _, state, *_ = env.step_env(key, state, np.ones(1, np.float32), params)
    return float(state.Q_slab)


@pytest.mark.parametrize(
    "brine, made, share",
    [(0.0, 35.0, 1.0), (0.0, 45.0, 42.5 / 45.5), (-5.0, 45.0, 37.3 / 45.5)],
)
def test_the_source_gives_its_data_sheet_share(brine, made, share):
    _, params = tg.make("hvac")
    params = params.replace(T_brine=brine)
    rated = _heat_at_full_demand(BuildingHVAC(), params, made)
    hidden = widen(params, CapacityParams, **SHEET)
    moved = _heat_at_full_demand(CapacityHVAC(), hidden, made)
    # float32 heat near 5.7 kW, and the slopes to five figures.
    np.testing.assert_allclose(moved / rated, share, rtol=1e-4)


def test_the_slopes_never_reach_the_observation():
    _, params = tg.make("hvac")
    env, key = CapacityHVAC(), jax.random.PRNGKey(2)
    first = [
        env.reset_env(key, widen(params, CapacityParams, **s))[0] for s in ({}, SHEET)
    ]
    np.testing.assert_array_equal(first[0], first[1])
    shape = BuildingHVAC().observation_space(params).shape
    assert env.observation_space(params).shape == shape == first[1].shape
