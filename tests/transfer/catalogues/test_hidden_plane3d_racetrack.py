"""plane3d_racetrack's hidden plant reads the hold's limits on indicated values.

Contract (owner, 2026-12-06: "Bands on indicated values"): on a hidden plant
whose altimeter or airspeed system is off, the crew flies, and ATC judges, the
level and the speed limit on what the instruments indicate, and the fuel burns
on the true state. So with an altimeter error of ``e`` metres the observation
reads ``z + e`` and the level band charges ``(|z + e - level| - 100 ft) / 100
ft`` squared; with an airspeed error ``a`` the observation's airspeed reads
``(1 + a)`` times the true airspeed and the holding cap charges the indicated
CAS's excess in 10 kt widths; the fuel term is the design model's. At no error
the plant is the design model bit for bit.

Hand-derived: an aircraft exactly at its level with a 40 m altimeter error
reads 40 m high, 9.52 m past the 30.48 m band: (9.52 / 30.48)^2 = 0.09755 a
second.
"""

import jax
import jax.numpy as jnp
import pytest

import target_gym as tg
from target_gym.plane.dynamics import calibrated_airspeed
from target_gym.plane3d import hold
from target_gym.plane3d.env import airspeed_3d
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.plane3d_racetrack import IndicatedHold, IndicatedParams

RACETRACK = "plane3d_racetrack"
LOW = 4000.0  # m, a low hold: green dot (231.5 kt) is over the 230 kt cap


@pytest.mark.parametrize("traced", [True, False])
def test_no_error_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make(RACETRACK, scenario="normal")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 3), minval=-1, maxval=1)
    hidden = widen(params, IndicatedParams)
    same_as_design(design, params, IndicatedHold(), hidden, actions, traced)


def _established(**errors):
    _, params = tg.make(RACETRACK, scenario="calm")
    params = params.replace(target_altitude_range=(LOW, LOW))
    plant = widen(params, IndicatedParams, **errors)
    env = IndicatedHold()
    obs, state = env.reset_env(jax.random.PRNGKey(2), plant)
    return env, plant, obs, state


def test_the_level_band_reads_the_indicated_height():
    env, plant, _, state = _established(altimeter_error=40.0)
    # On the true level (the plant starts on the indicated one, owner 2026-12-08).
    state = state.replace(z=state.target_altitude)
    obs = env.get_obs(state, plant)
    terms = env.reward_terms(state, plant)
    design = hold.reward_terms(state, plant)
    assert float(obs[2] - state.z) == pytest.approx(40.0, abs=0.5)  # plus reading
    assert float(design["tracking"]) == pytest.approx(0.0, abs=1e-6)
    assert float(terms["tracking"]) == pytest.approx(0.09755, rel=1e-3)
    assert float(terms["economy"]) == float(design["economy"])


def test_the_holding_cap_reads_the_indicated_speed():
    env, plant, obs, state = _established(airspeed_error=0.03)
    terms = env.reward_terms(state, plant)
    design = hold.reward_terms(state, plant)
    tas = airspeed_3d(state, plant)
    indicated = calibrated_airspeed(state.z, 1.03 * tas)
    cap = hold.holding_cap(state.target_altitude, plant)
    want = ((indicated - cap) / plant.speed_band) ** 2
    assert float(obs[23]) == pytest.approx(float(1.03 * tas), rel=1e-3)
    assert float(design["running"]) == pytest.approx(0.0, abs=1e-6)
    assert float(terms["running"]) == pytest.approx(float(want), rel=1e-4)
    assert float(terms["economy"]) == float(design["economy"])


def test_the_reward_is_the_indicated_terms():
    env, plant, _, state = _established(altimeter_error=40.0, airspeed_error=0.03)
    total = -sum(env.reward_terms(state, plant).values())
    assert float(env.compute_reward(state, plant)) == pytest.approx(
        float(total), rel=1e-6
    )
    assert isinstance(plant, IndicatedParams) and jnp.isfinite(total)


def test_the_cap_reads_the_airspeed_drift_too():
    # The rule agreed with the aircraft session (2026-12-06): the limits read
    # true + bias + drift. A drift of d m/s a second reads d t high after t s:
    # 600 s at 1 kt in 1 200 s is half a knot, 0.2572 m/s of airspeed.
    d = 1852.0 / 3600.0 / 1200.0
    env, plant, _, state = _established(airspeed_drift=d)
    state = state.replace(time=jnp.asarray(600, state.time.dtype))
    tas = airspeed_3d(state, plant)
    obs = env.get_obs(state, plant)
    # The same state read without the drift carries the same reading noise.
    plain = env.get_obs(state, plant.replace(airspeed_drift=0.0))
    indicated = calibrated_airspeed(state.z, tas + 0.2572)
    cap = hold.holding_cap(state.target_altitude, plant)
    want = (jnp.maximum(indicated - cap, 0.0) / plant.speed_band) ** 2
    assert float(obs[23] - plain[23]) == pytest.approx(0.2572, rel=1e-3)
    assert float(env.reward_terms(state, plant)["running"]) == pytest.approx(
        float(want), rel=1e-3, abs=1e-9
    )
