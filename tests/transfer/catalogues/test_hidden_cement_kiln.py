"""cement_kiln's documented deviation: the hot meal's temperature.

Contract (owner, 2026-12-05; ``transfer/catalogues/cement_kiln.py``): the
design's hot meal enters at 800 C, the sources give 850 to 900 C after the
lowest cyclone. The hidden kiln is the design kiln with its hot meal
``hot_meal_rise`` kelvin hotter, from its reset (the lined-out profile on that
feed) through every step. At 0 it is the design model bit for bit; the rise
is not observed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.cement_kiln import HotMealKiln, HotMealParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_rise_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("cement_kiln")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (12, 2), minval=-1, maxval=1)
    hidden = widen(params, HotMealParams)
    same_as_design(design, params, HotMealKiln(), hidden, actions, traced)


def test_a_rise_is_the_design_kiln_on_a_hotter_feed():
    design, params = tg.make("cement_kiln")
    hidden = widen(params, HotMealParams, hot_meal_rise=75.0)
    hotter = params.replace(T_feed=params.T_feed + 75.0)
    key = jax.random.PRNGKey(4)
    obs_h, s_h = HotMealKiln().reset_env(key, hidden)
    obs_d, s_d = design.reset_env(key, hotter)
    np.testing.assert_array_equal(np.asarray(obs_h), np.asarray(obs_d))
    a = jnp.array([0.1, -0.2])
    out_h = HotMealKiln().step_env(key, s_h, a, hidden)
    out_d = design.step_env(key, s_d, a, hotter)
    np.testing.assert_array_equal(np.asarray(out_h[0]), np.asarray(out_d[0]))
    assert float(out_h[2]) == float(out_d[2])


def test_the_rise_is_not_observed():
    _, params = tg.make("cement_kiln")
    hidden = widen(params, HotMealParams, hot_meal_rise=75.0)
    obs, _ = HotMealKiln().reset_env(jax.random.PRNGKey(0), hidden)
    assert obs.shape == (8,)
