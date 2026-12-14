"""plane3d_circle's hidden plant reads its level band on the indicated height.

Contract (owner, 2026-12-06, "Bands on indicated values", applied to the 3D
family by the pilot's ruling of 2026-12-07): with an altimeter error of ``e``
metres the observation's height reads ``z + e`` and the level band, whose
floor is the barometric altimeter's 1 m resolution with no dead zone, charges
``((z + e - level) / 1 m)^2``; the path band reads the GNSS position. At no
error the plant is the design model bit for bit.

Hand-derived: at its level with a 3 m altimeter error the band charges
(3 / 1)^2 = 9 a second.
"""

import jax
import pytest

import target_gym as tg
from target_gym.plane3d.env import compute_reward_terms_circle
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.plane3d_circle import IndicatedCircle
from target_gym.transfer.hidden.plane3d_racetrack import IndicatedParams

TASK = "plane3d_circle"


@pytest.mark.parametrize("traced", [True, False])
def test_no_error_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make(TASK)
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 3), minval=-1, maxval=1)
    hidden = widen(params, IndicatedParams)
    same_as_design(design, params, IndicatedCircle(), hidden, actions, traced)


def test_the_level_band_reads_the_indicated_height():
    _, params = tg.make(TASK)
    plant = widen(params, IndicatedParams, altimeter_error=3.0)
    env = IndicatedCircle()
    _, state = env.reset_env(jax.random.PRNGKey(2), plant)
    state = state.replace(z=state.target_altitude)
    terms = env.reward_terms(state, plant)
    design = compute_reward_terms_circle(state, plant)
    plain = env.get_obs(state, plant.replace(altimeter_error=0.0))
    assert float(env.get_obs(state, plant)[2] - plain[2]) == pytest.approx(
        3.0, abs=0.31
    )
    assert float(terms["tracking"] - design["tracking"]) == pytest.approx(9.0, rel=1e-4)
    total = -sum(terms.values())
    assert float(env.compute_reward(state, plant)) == pytest.approx(
        float(total), rel=1e-6
    )
