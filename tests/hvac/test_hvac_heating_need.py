"""The building needs its heater, on a day's energy balance.

Contract, from the review's finding and the heating-season irradiance PHYSICS.md
cites: ``solar_peak`` is a seasonal mean, not a clear-sky peak.

- Free gains stay well below the losses. A day of half-sine solar over 12 h at
  175 W/m2 is ``175 * 12 * 2 / pi`` = 1337 Wh/m2, or 18.4 kWh through 25 m2 at g
  0.55. An office's occupancy, 08:00 to 18:00 [6], adds ``(8 * 10 + 2 * 14) *
  150`` = 16.2 kWh: 34.6 kWh. Holding 20 C over a 5 C day loses ``159.4 * 15 *
  24`` = 57.4 kWh, so 22.8 kWh is the heater's, two fifths of the demand.
- Left off, the zone settles where a week's gains balance losses. The office
  is empty at weekends (hvac-v7), 2 W/m2 over 24 h on 150 m2 = 7.2 kWh a
  weekend day, so the week's internal gain is ``(5 * 16.2 + 2 * 7.2) / 7`` =
  13.63 kWh/day, and the zone settles at ``5 + (18.4 + 13.63) * 1000 / 24 /
  159.4`` = 13.37 C, 7.6 K under the band (owner, 2026-12-26).

The envelope is a top storey's, 159.4 W/K with its roof, and the 5R1C mass the
light class beside the slab (owner, 2026-11-25 and 2026-11-26, the review's
finding 5: the roof restored, the light class kept).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.hvac.env import (
    HVACParams,
    internal_gain,
    solar_gain,
    total_heat_loss_coefficient,
)
from target_gym.hvac.env_jax import BuildingHVAC

STEPS_PER_DAY = 96  # 15 min


def _kwh_per_day(gain, params):
    times = jnp.arange(STEPS_PER_DAY)
    return float(jax.vmap(lambda t: gain(t, params))(times).sum()) * 0.25 / 1000.0


def test_a_days_free_gains_leave_two_fifths_of_the_loss_to_the_heater():
    params = HVACParams()
    free = _kwh_per_day(solar_gain, params) + _kwh_per_day(internal_gain, params)
    loss = float(total_heat_loss_coefficient(params)) * (20.0 - 5.0) * 24.0 / 1000.0
    assert free == pytest.approx(34.6, abs=0.2)
    assert loss == pytest.approx(57.4, abs=0.1)


STEPS = 34 * STEPS_PER_DAY


def test_a_building_left_unheated_settles_at_its_free_running_mean():
    """The last of 34 days. The slab adds 9e7 J/K to the 1.65e7 J/K of the
    5R1C mass, so the building's time constant is 1.065e8 / 159.4 = 186 h, and
    34 days is 4.4 of them: 1 % of the 5 K start is left, and the 0.5 % of
    the gain the standard sends back through the glazing takes 0.05 K. The
    weather is off."""
    params, env = (
        HVACParams(T_out_noise_std=0.0, sensor_noise_scale=0.0),
        BuildingHVAC(),
    )
    _, state = env.reset_env(jax.random.PRNGKey(0), params)

    def body(s, _):
        _, s, _, _, _ = env.step_env(jax.random.PRNGKey(1), s, -jnp.ones(1), params)
        return s, s.T_air

    _, air = jax.lax.scan(body, state, None, length=STEPS)
    assert float(np.mean(air[-STEPS_PER_DAY:])) == pytest.approx(13.37, abs=0.3)
