"""battery's documented deviation: capacity fade.

Contract (``transfer/hidden/battery.py``): the hidden unit's cells hold
``capacity_fade`` points (%) less of their nameplate 280 Ah, and the unit's energy goes
down with them; it keeps its cells, so each carries the same share of the
power. At 0 it is the design model bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.battery import FadedBattery, FadeParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_fade_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("battery")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (12, 1), minval=-1, maxval=1)
    hidden = widen(params, FadeParams)
    same_as_design(design, params, FadedBattery(), hidden, actions, traced)


def test_a_unit_at_end_of_life_is_the_design_unit_on_65_percent_cells():
    # 35 % faded: 280 Ah x 0.65 = 182 Ah a cell, 3,854 kWh x 0.65 = 2,505.1 kWh.
    design, params = tg.make("battery")
    hidden = widen(params, FadeParams, capacity_fade=35.0)
    faded = params.replace(energy_capacity=2505.1e3 * 3600.0, cell_capacity_Ah=182.0)
    key = jax.random.PRNGKey(4)
    obs_h, s_h = FadedBattery().reset_env(key, hidden)
    obs_d, s_d = design.reset_env(key, faded)
    np.testing.assert_allclose(np.asarray(obs_h), np.asarray(obs_d), rtol=1e-5)
    a = jnp.array([0.3])
    out_h = FadedBattery().step_env(key, s_h, a, hidden)
    out_d = design.step_env(key, s_d, a, faded)
    np.testing.assert_allclose(np.asarray(out_h[0]), np.asarray(out_d[0]), rtol=1e-5)



def test_every_plant_can_hold_its_contracted_response_both_ways():
    # The reset draws a window's reported energy where it meets the block's
    # requirement both ways (PHYSICS.md section 5): the response volume of
    # charge and of room. A unit faded past twice that volume would have to
    # re-declare a smaller contract, another job, so no plant fades that far.
    from target_gym import transfer
    from target_gym.energy.battery.env import response_volume

    _, params = tg.make("battery")
    for split in ("dev", "test"):
        for level in (1, 2, 3):
            for pid in transfer.list_plants("battery", split, level):
                p = transfer.plant(pid).apply(params)
                energy = p.energy_capacity * (1.0 - p.capacity_fade / 100.0)
                assert energy >= 2.0 * response_volume(p), pid
