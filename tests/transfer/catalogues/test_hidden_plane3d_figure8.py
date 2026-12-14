"""plane3d_figure8's hidden plant reads its path on the indicated height.

Contract (owner, 2026-12-06, "Bands on indicated values", applied to the 3D
family by the pilot's ruling of 2026-12-07): the figure-8 climbs and descends,
so its path band is a distance in three dimensions, read on the GNSS position
across and the altimeter up. With an altimeter error of ``e`` metres the
observation's height reads ``z + e``, the offset to the curve and the distance
read from that height, and the path band charges the distance the design
model would at ``z + e``. At no error the plant is the design model bit for
bit.

Hand-derived bound: from a point on the curve, one ``e`` metres above it is at
most ``e`` from the curve, so at 3 m the band charges at most (3 / 3 m)^2 = 1.
"""

import jax
import pytest

import target_gym as tg
from target_gym.plane3d.env import (
    compute_reward_terms_figure8,
    nearest_point_on_twisted_lemniscate,
)
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.plane3d_figure8 import IndicatedFigure8
from target_gym.transfer.hidden.plane3d_racetrack import IndicatedParams

TASK = "plane3d_figure8"
DISTANCE = 19


@pytest.mark.parametrize("traced", [True, False])
def test_no_error_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make(TASK)
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 3), minval=-1, maxval=1)
    hidden = widen(params, IndicatedParams)
    same_as_design(design, params, IndicatedFigure8(), hidden, actions, traced)


def test_the_path_band_reads_the_indicated_height():
    _, params = tg.make(TASK)
    plant = widen(params, IndicatedParams, altimeter_error=3.0)
    env = IndicatedFigure8()
    _, state = env.reset_env(jax.random.PRNGKey(2), plant)
    # Put the aircraft on the curve: move it by the offset to its nearest point.
    dx, dy, dz, _, _ = nearest_point_on_twisted_lemniscate(state, plant)
    on = state.replace(x=state.x + dx, y=state.y + dy, z=state.z + dz)
    above = on.replace(z=on.z + 3.0)
    terms = env.reward_terms(on, plant)
    want = compute_reward_terms_figure8(above, plant)["tracking"]
    plain = env.get_obs(on, plant.replace(altimeter_error=0.0))
    obs = env.get_obs(on, plant)
    _, _, _, shown, _ = nearest_point_on_twisted_lemniscate(above, plant)
    assert float(compute_reward_terms_figure8(on, plant)["tracking"]) < 0.01
    assert float(obs[2] - plain[2]) == pytest.approx(3.0, abs=0.31)
    assert float(obs[DISTANCE]) == pytest.approx(float(shown), abs=0.31)
    assert float(terms["tracking"]) == pytest.approx(float(want), rel=1e-5)
    assert 0.0 < float(terms["tracking"]) <= 1.0 + 1e-6
    total = -sum(terms.values())
    assert float(env.compute_reward(on, plant)) == pytest.approx(float(total), rel=1e-6)
