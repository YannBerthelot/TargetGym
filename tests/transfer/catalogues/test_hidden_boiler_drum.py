"""boiler_drum's documented deviation: the feedwater's temperature.

Contract (``transfer/hidden/boiler_drum.py``; Labbe, POWER 2013; NIST's 8.5 MPa
isobar): the design's feedwater enters at a fixed 240 C. The hidden boiler is
the design boiler on feedwater ``feedwater_drop`` kelvin colder, 4.62 kJ/kg a
kelvin, from its reset through every step. At 0 it is the design model bit for
bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.boiler_drum import ColdFeedBoiler, ColdFeedParams


@pytest.mark.parametrize("traced", [True, False])
def test_no_drop_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("boiler_drum")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (12, 2), minval=-1, maxval=1)
    hidden = widen(params, ColdFeedParams)
    same_as_design(design, params, ColdFeedBoiler(), hidden, actions, traced)


def test_heaters_out_is_the_design_boiler_on_214_C_feedwater():
    # 25.6 K colder (POWER's isolated heaters): 1.037e6 - 4620 * 25.6
    # = 918,728 J/kg, NIST's 919.9 kJ/kg at 214.4 C less the design's own
    # 1.2 kJ/kg under NIST at 240 C.
    design, params = tg.make("boiler_drum")
    hidden = widen(params, ColdFeedParams, feedwater_drop=25.6)
    colder = params.replace(h_feedwater=918_728.0)
    key = jax.random.PRNGKey(4)
    obs_h, s_h = ColdFeedBoiler().reset_env(key, hidden)
    obs_d, s_d = design.reset_env(key, colder)
    np.testing.assert_allclose(np.asarray(obs_h), np.asarray(obs_d), rtol=1e-6)
    a = jnp.array([0.1, -0.2])
    out_h = ColdFeedBoiler().step_env(key, s_h, a, hidden)
    out_d = design.step_env(key, s_d, a, colder)
    np.testing.assert_allclose(np.asarray(out_h[0]), np.asarray(out_d[0]), rtol=1e-6)
