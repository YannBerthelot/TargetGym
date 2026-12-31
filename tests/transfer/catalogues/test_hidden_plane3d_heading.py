"""plane3d_heading's hidden plant reads its limits on indicated values.

Contract (owner, 2026-12-06, "Bands on indicated values", applied to the 3D
family by the pilot's ruling of 2026-12-07): with an altimeter error of ``e``
metres the observation's height reads ``z + e`` and the level band, the ACS
+-100 ft since plane3d_heading-v11, charges
``((|z + e - level| - 100 ft) / 100 ft)^2``; with an airspeed error the
observation's airspeed and the speed band read the indicated airspeed; the
heading band reads the heading, which an airspeed error does not turn; the fuel
burns on the true state. At no error the plant is the design model bit for bit.

Hand-derived: at its level with a 40 m altimeter error the band charges
((40 - 30.48) / 30.48)^2 = 0.097553 a second (on the +-65 ft band before
plane3d_heading-v11, ((40 - 19.812) / 19.812)^2 = 1.03832; owner, 2026-12-29,
"Approve").
"""

import jax
import jax.numpy as jnp
import pytest

import target_gym as tg
from target_gym.plane3d.env import airspeed_3d, compute_reward_terms_heading
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.plane3d_heading import IndicatedHeading
from target_gym.transfer.hidden.plane3d_racetrack import IndicatedParams

TASK = "plane3d_heading"
AIRSPEED = 16


@pytest.mark.parametrize("traced", [True, False])
def test_no_error_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make(TASK, scenario="normal")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 3), minval=-1, maxval=1)
    hidden = widen(params, IndicatedParams)
    same_as_design(design, params, IndicatedHeading(), hidden, actions, traced)


def _at_level(**errors):
    _, params = tg.make(TASK, scenario="calm")
    plant = widen(params, IndicatedParams, **errors)
    env = IndicatedHeading()
    _, state = env.reset_env(jax.random.PRNGKey(2), plant)
    state = state.replace(z=state.target_altitude)
    return env, plant, state


def test_the_level_band_reads_the_indicated_height():
    env, plant, state = _at_level(altimeter_error=40.0)
    terms = env.reward_terms(state, plant)
    design = compute_reward_terms_heading(state, plant)
    plain = env.get_obs(state, plant.replace(altimeter_error=0.0))
    assert float(env.get_obs(state, plant)[2] - plain[2]) == pytest.approx(
        40.0, abs=0.31
    )
    assert float(terms["tracking"] - design["tracking"]) == pytest.approx(
        0.097553, rel=1e-4
    )
    assert float(terms["running"]) == float(design["running"])
    assert float(terms["economy"]) == float(design["economy"])


def test_the_speed_band_reads_the_indicated_airspeed():
    env, plant, state = _at_level(airspeed_error=0.03)
    terms = env.reward_terms(state, plant)
    design = compute_reward_terms_heading(state, plant)
    tas = airspeed_3d(state, plant)
    obs = env.get_obs(state, plant)
    plain = env.get_obs(state, plant.replace(airspeed_error=0.0))
    # The speed band as the design model charges a true airspeed 3 % higher.
    wind = jnp.array(
        [
            plant.wind_x + state.gust_x,
            plant.wind_y + state.gust_y,
            plant.wind_z + state.gust_z,
        ]
    )
    v = jnp.array([state.x_dot, state.y_dot, state.z_dot])
    faster = wind + 1.03 * (v - wind)
    fast = state.replace(x_dot=faster[0], y_dot=faster[1], z_dot=faster[2])
    want = compute_reward_terms_heading(fast, plant)["running"]
    assert float(obs[AIRSPEED] - plain[AIRSPEED]) == pytest.approx(
        float(0.03 * tas), rel=1e-3
    )
    assert float(terms["running"]) == pytest.approx(float(want), rel=1e-5, abs=1e-9)
    assert float(terms["tracking"]) == pytest.approx(
        float(design["tracking"]), abs=1e-6
    )
    assert float(terms["economy"]) == float(design["economy"])


def test_the_reward_is_the_indicated_terms():
    env, plant, state = _at_level(altimeter_error=40.0, airspeed_error=0.03)
    total = -sum(env.reward_terms(state, plant).values())
    assert float(env.compute_reward(state, plant)) == pytest.approx(
        float(total), rel=1e-6
    )
