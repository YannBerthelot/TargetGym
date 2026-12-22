"""four_tank's documented deviation D2: the pumps' gains move with the
operating point.

Contract (``transfer/hidden/four_tank.py``; Johansson's rig, P+ gains 3.14 and
3.29, P- gains 3.33 and 3.35 cm^3/(V s)): the hidden rig's gains sit
``pump_gain_shift`` of the way from P+'s to P-'s, from its reset through every
step. At 0 it is the design model bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.four_tank import PumpGainFourTank, PumpGainParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_shift_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("four_tank")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (12, 2), minval=-1, maxval=1)
    hidden = widen(params, PumpGainParams)
    same_as_design(design, params, PumpGainFourTank(), hidden, actions, traced)


@pytest.mark.parametrize(
    "shift, k1, k2", [(1.0, 3.33e-6, 3.35e-6), (0.5, 3.235e-6, 3.32e-6)]
)
def test_a_shift_is_the_design_rig_on_those_pump_gains(shift, k1, k2):
    # Halfway: (3.14 + 3.33) / 2 = 3.235, (3.29 + 3.35) / 2 = 3.32.
    design, params = tg.make("four_tank")
    hidden = widen(params, PumpGainParams, pump_gain_shift=shift)
    moved = params.replace(k1=k1, k2=k2)
    key = jax.random.PRNGKey(4)
    obs_h, s_h = PumpGainFourTank().reset_env(key, hidden)
    obs_d, s_d = design.reset_env(key, moved)
    np.testing.assert_allclose(np.asarray(obs_h), np.asarray(obs_d), rtol=1e-6)
    a = jnp.array([0.1, -0.2])
    out_h = PumpGainFourTank().step_env(key, s_h, a, hidden)
    out_d = design.step_env(key, s_d, a, moved)
    np.testing.assert_allclose(np.asarray(out_h[0]), np.asarray(out_d[0]), rtol=1e-6)
