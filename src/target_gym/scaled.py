"""An optional wrapper that scales a task's observations and rewards for
training, the score untouched.

Observations come in the plant's own units (kelvin, kilopascals, percent), and
rewards in its own money or product, orders of magnitude apart between tasks.
``ScaledEnv`` maps each observation's documented range to [-1, 1] and divides
the reward by one documented per-task constant: one step of the task's main
loss at its own price. Both are fixed numbers (``SCALES``), never fitted to
data, so a scaled run means the same on every seed and every machine.

The score never reads it: ``score_policy`` and the charter records run the raw
env, and ``info["raw_reward"]`` carries the raw reward through the wrapper.
``info["measured_reward"]``, the reward a learner trains on, is divided by the
same constant, so ``MeasuredReward`` (``target_gym.wrapper``) may sit inside or
outside it: either way the reward is the measured one scaled, and
``info["raw_reward"]`` the true one unscaled. A policy trained on scaled
observations is scored through ``raw_policy``.

Pure JAX, gymnax's API: ``reset(key, params)`` and ``step(key, state, action,
params)``, so it jits, vmaps and nests in other gymnax wrappers.
Outside every fingerprint (``provenance``): a change here stales no record.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax.numpy as jnp
from gymnax.wrappers.purerl import GymnaxWrapper

__all__ = ["SCALES", "Scale", "ScaledEnv", "raw_policy", "scale_obs", "unscale_obs"]


class Scale(NamedTuple):
    """Each observation's documented range, mapped to [-1, 1], and the reward's
    divisor, in the task's reward units."""

    low: tuple
    high: tuple
    reward: float


#: Ranges from each task's parameters and docs page; the reward constant is one
#: step of its main loss at its own price.
SCALES = {
    # Temperatures: the feed at 23 C (296.15 K) to the interlock's 75 C
    # (T_trip 348.15 K); flows in percent of their ranges. Costs are fractions
    # of the nameplate's production per step: a step that makes nothing is 1.
    # The lab's two samples (cstr-v2), mol/L: none left, to the richer feed's
    # 1.65 (Caf 1.5 with a 10 % feed rise, cstr/scenarios.py).
    "cstr": Scale(
        low=(296.15, 296.15, 0.0, 0.0, 296.15, 0.0, 0.0),
        high=(348.15, 348.15, 100.0, 100.0, 348.15, 1.65, 1.65),
        reward=1.0,
    ),
    # Header and target on the pressure transmitter's 0 to 50 kPa span; flows
    # up to 20 kg/s, above the 18.70 kg/s the machine delivers at 105 %; speed
    # and its setpoint in percent, N_min 70 to N_max 105; valve 0 to 100 %;
    # surges 0 to the trip's count of 3. Reward: a step outside the header zone, zone_price 1000 kJ/s
    # over delta_t 0.1 s.
    "compressor_surge": Scale(
        low=(0.0, 0.0, 0.0, 70.0, 70.0, 0.0, 0.0, 0.0),
        high=(50.0, 20.0, 20.0, 105.0, 105.0, 100.0, 50.0, 3.0),
        reward=100.0,
    ),
    # pH on its pH_min 2 to pH_max 12 range; valves in percent; minutes in an
    # excursion up to the 60 min limit; the influent flow 0 to twice its
    # nominal 16.6 mL/s; the basin 0 to 100 %. Reward: a step outside the
    # permit, excursion_price 1.6667 L/s over delta_t 5 s.
    "ph_neutralization": Scale(
        low=(2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0),
        high=(12.0, 100.0, 12.0, 60.0, 12.0, 100.0, 33.2, 100.0),
        reward=8.3333,
    ),
    # Indoor temperatures (room, slab, water, band centre) on the supply
    # water's T_supply_min 15 to T_supply_max 49 C, which bounds a slab heated
    # by it; outdoor temperatures -20 to 30 C, the -10 C design point less
    # three spreads of 3 K and the mild fortnight's 12 C mean, 5 K swing and
    # three spreads; the clock's sine and cosine; the tariff 0 to its peak,
    # price_punta 0.263 EUR/kWh; hours to its change 0 to 24. Reward: an
    # occupied step at 20 C, 1 K below the band: 0.25 h of EUR 477 of work at
    # the published curve's 0.43893 % lost (hvac/env.py ``work_lost``).
    "hvac": Scale(
        low=(15.0, -20.0, -20.0, 15.0, 15.0, 15.0, -1.0, -1.0, 15.0, -20.0, 0.0, 0.0),
        high=(49.0, 30.0, 30.0, 49.0, 49.0, 49.0, 1.0, 1.0, 49.0, 30.0, 0.263, 24.0),
        reward=0.5234,
    ),
    # Power and the turbine's load, which rides the frequency wobble above the
    # plan, 0 to n_max 1.09; coolant temperatures (hot leg, Tavg and its
    # program, on one scale so their difference keeps its meaning) from
    # T_avg_min 556 K to T_coolant_max 610 K; rods -1 to +1; the dispatch's
    # loads, the power history, the burnt fraction and the plan 0 to 1; delta I within
    # the lower acceptable-operation limit, ao_limit_low 0.31, either side;
    # boron 0 to 2000 ppm, above boron_ref's 1690 at the cycle's start; hours
    # 0 to 24; the ramp rate 0 to 5 % a minute. Reward: the rated 1 GW for one
    # 30 s step at the spot price, $80/MWh, as the trip's failure_cost.
    "reactor": Scale(
        low=(0.0, 556.0, -1.0, 0.0, 556.0, 556.0, -0.31, 0.0)
        + (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        high=(1.09, 610.0, 1.0, 1.09, 610.0, 610.0, 0.31, 2000.0)
        + (24.0, 24.0, 1.0, 5.0, 1.0, 1.0, 1.0, 24.0),
        reward=666.667,
    ),
    # Rotor speed 0 to the overspeed trip, 1.2 x 12.1 rpm; pitch pitch_min 0 to
    # pitch_max 90 deg; torque 0 to 100 % of torque_max; power and the rating 0
    # to 5.5 MW, the 5 MW rating and S1's 10 % torque margin; the
    # fore-aft acceleration within 2 m/s^2 either side, the tower's first mode
    # at 0.324 Hz, (2 pi f)^2 = 4.1 s^-2, on a 0.5 m swing; the anemometer 0 to
    # v_ref 50 m/s; the overspeed supervisor's level 0 to 1, a sigmoid. Reward:
    # a step that makes nothing, 5 MW for 0.25 s at the energy price, 39 $/MWh.
    "wind_turbine": Scale(
        low=(0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0),
        high=(14.52, 90.0, 100.0, 5.5, 5.5, 2.0, 50.0, 1.0),
        reward=0.013542,
    ),
    # The products and both specs as mole fractions, 0 to 1; reflux and boilup
    # as fractions of their ranges, 0 to 1; stage 15's temperature from the
    # light component's boiling point, T_BOIL_LIGHT 341.9 K, to the heavy one's,
    # T_BOIL_HEAVY 355.4 K; the metered feed from 0.8 to 1.2 kmol/min, F's
    # sourced 20 % step either side of 1.0. Reward: one minute of Column A's
    # nominal boilup, 3.206 kmol (L 2.706 plus D 0.5), the score's unit.
    "distillation": Scale(
        low=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 341.9, 0.8),
        high=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 355.4, 1.2),
        reward=3.206,
    ),
    # Temperatures in K: the crown couple over its limits, 1400 to 1620 C
    # (crown_high); the floor couples over the glass's working range, the canal's
    # 1100 C to the top of the fining band, 1500 C [S31]; the canal its 1100 C
    # target 100 K either side (ours). The fining share, its pass mark and the
    # refiner's cooling as shares, 0 to 1; the valve's range, fuel_min 0.25 to
    # fuel_max 0.75 kg/s; the pull and the pull planned 15 % either side of the
    # design 5.79 kg/s (the scenarios' 10 % change and the 2 % wander); the cullet
    # ratio 0 to 1; the batch line over the melter's 21.5 m; defects per plate
    # from ten of their reading's 0.005 scatters under 0, -0.05, to 1, where 63 %
    # of the plates are rejected. The boost over its 0 to boost_max 2.4 MW; the
    # cullet silo from empty to its 125 t start (silo_start) plus a week drawn at
    # cullet_min against the design supply, 0.15 of 5.79 kg/s for 7 days, 525 t:
    # 0 to 650 t (ours); the gas's heating value read, 50 MJ/kg nominal (LHV),
    # 12 % either side: a 6 % step (GAS_STEP) on three of its walk's 2 % sigmas.
    # Reward: a lost step, the step's whole pull, 5.79 kg/s for 120 s, at the
    # lost glass price, 600 EUR/t.
    "glass_furnace": Scale(
        low=(1673.15, 1373.15, 1373.15, 1273.15, 0.0, 0.0, 0.0)
        + (0.25, 4.92, 4.92, 0.0, 0.0, -0.05)
        + (0.0, 0.0, 44.0),
        high=(1893.15, 1773.15, 1773.15, 1473.15, 1.0, 1.0, 1.0)
        + (0.75, 6.66, 6.66, 1.0, 21.5, 1.0)
        + (2.4, 650.0, 56.0),
        reward=416.88,
    ),
    # The trolley on its 0 to 16 m rail, as the target; its speed within the
    # drive's 0.75 m/s; the rope 3 to 10 m (the lengths S08 tested); the rope's
    # angle to the trip, a 0.5 m swing on the 3 m rope, asin(0.5 / 3) = 0.1674
    # rad. Reward: one 50 ms step of crane time at $68,080 over 2 080 h,
    # $4.5459e-4.
    "overhead_crane": Scale(
        low=(0.0, -0.75, 3.0, -0.1674, 0.0),
        high=(16.0, 0.75, 10.0, 0.1674, 16.0),
        reward=4.5459e-4,
    ),
    # The hold's 25 channels (get_obs_racetrack). Ground velocity within 250
    # m/s either way: the 265 kt cap's true airspeed at FL260, about 202 m/s,
    # plus the design wind, 67 kt (34 m/s). Height 500 m either side of the
    # hold's levels, target_altitude_range 3 000 to 8 000 m; climb within 20 m/s
    # (about 4 000 ft/min). Pitch from the A320's -15 to +30 deg protection;
    # pitch rate within 0.1 rad/s; bank within the env's 60 deg trip
    # (bank_limit) and roll rate within 30 deg/s, twice the FCOM's 15 deg/s at
    # full stick; the flight-path angle within 0.2 rad; headings on the circle.
    # Offsets from the pattern's centre within 20 km: its largest turn, about
    # 9 km at the design bank and the high cap's TAS, plus its longest half
    # leg, 90 s at that TAS over 2, about 9 km. The turn radius 4 to 10 km, from
    # green dot at FL100 to the high cap at FL260; the legs' direction on
    # pattern_heading_range. Throttle 0 to 1; the elevator's 15 deg and the
    # ailerons' 25 deg of travel (plane/dynamics.py). Cross-track within two
    # path bands, 1.5 NM; curvature within one over the 4 km tightest turn; the
    # half leg 4 to 9.5 km, 60 s at the low hold's green dot to 90 s at the
    # high cap. The assigned and the flown airspeed 100 to 220 m/s, under green
    # dot at FL100 (about 133 m/s) to past the high cap at FL260, gusts either
    # side. The load factor on load_factor_min to load_factor_max, -1 to 2.5 g.
    # Reward: one second of the hold's fuel, about 0.65 kg at green dot (2.3 t/h,
    # the A320 fuel law), the score's unit.
    "plane3d_racetrack": Scale(
        low=(-250.0, -250.0, 2500.0, -20.0, -0.2618, -0.1, -1.0472, -0.5236)
        + (-0.2, -3.1416, 3000.0, -20000.0, -20000.0, 4000.0, 0.0, 0.0)
        + (-0.2618, -0.4363, -2778.0, -3.1416, -2.5e-4, 4000.0, 100.0, 100.0)
        + (-1.0,),
        high=(250.0, 250.0, 8500.0, 20.0, 0.5236, 0.1, 1.0472, 0.5236)
        + (0.2, 3.1416, 8000.0, 20000.0, 20000.0, 10000.0, 6.2832, 1.0)
        + (0.2618, 0.4363, 2778.0, 3.1416, 2.5e-4, 9500.0, 220.0, 220.0)
        + (2.5,),
        reward=0.65,
    ),
    # plane's 12 channels (Airplane2D.obs_index). Levels FL290 to FL350, 8 839 to
    # 10 668 m (the scored window's target_altitude_range), so the height 500 m
    # either side, 8 300 to 11 200 m, and the assigned level 8 800 to 10 700 m.
    # The cruise's true airspeed at 290 kt and M 0.78 is 225 to 240 m/s there,
    # the speed bands +-10 kt, a wave's tailwind up to 20 m/s on the ground
    # speed: ground, assigned and flown speeds 180 to 280 m/s. Climb within
    # 20 m/s (about 4 000 ft/min); pitch from the A320's -15 to +30 deg
    # protection; pitch rate within 0.1 rad/s; the flight-path angle within 0.2
    # rad. Throttle 0 to 1; the stick's 15 deg of travel (STICK_TRAVEL). The
    # load factor on load_factor_min to load_factor_max, -1 to 2.5 g. Reward:
    # one second of the reference cruise's fuel and time (the economy term's
    # unit, economy_scale), the score's unit.
    "plane": Scale(
        low=(180.0, 8300.0, -20.0, -0.2618, -0.1, -0.2, 8800.0, 0.0)
        + (-0.2618, 180.0, 180.0, -1.0),
        high=(280.0, 11200.0, 20.0, 0.5236, 0.1, 0.2, 10700.0, 1.0)
        + (0.2618, 280.0, 280.0, 2.5),
        reward=1.0,
    ),
    # Free lime and its day's limit in percent, 0 to lime_max 5 (the trip);
    # the burning zone from T_bz_min 1620 K, below which the kiln has gone cold,
    # to T_bz_max 1900 K, the ring limit; the gas at the kiln inlet and the
    # back-end material on the same 300 to 1900 K span as any temperature the
    # kiln holds, from ambient to the ring limit; the raw-meal feed 0.5 to 1.5
    # times raw_meal_nominal 53.82 kg/s (env.py's clip, 26.91 to 80.73); fuel
    # and speed in percent of their ranges. Reward: one 30 s step of coal at the
    # nominal fuel_nominal 1.78 kg/s of fuel_lhv 26 MJ/kg, priced as
    # coal_cost_per_joule: coal 4.156e-9 plus its CO2 6.130e-9 EUR/J, EUR 14.281.
    "cement_kiln": Scale(
        low=(0.0, 1620.0, 300.0, 300.0, 26.91, 0.0, 0.0, 0.0),
        high=(5.0, 1900.0, 1900.0, 1900.0, 80.73, 100.0, 100.0, 5.0),
        reward=14.281,
    ),
    # The zone and its setpoint on one scale, from the cold feed's T_feed 353 K,
    # where a reactor gone cold settles, to the trip's T_trip 573 K; the
    # initiator pump in percent of its range. Reward: a second off the grade's
    # band, the design production 0.958974 kg (unstable_cstr/env.py
    # ``design_production``), the score's unit.
    "unstable_cstr": Scale(
        low=(353.0, 0.0, 353.0),
        high=(573.0, 100.0, 573.0),
        reward=0.958974,
    ),
}


def _affine(name: str):
    s = SCALES[name]
    low, high = jnp.asarray(s.low, jnp.float32), jnp.asarray(s.high, jnp.float32)
    return (high + low) / 2.0, (high - low) / 2.0


def scale_obs(name: str, obs):
    """``obs`` with each entry's documented range mapped to [-1, 1]."""
    mid, half = _affine(name)
    return (obs - mid) / half


def unscale_obs(name: str, z):
    """The plant's observation from a scaled one."""
    mid, half = _affine(name)
    return z * half + mid


def raw_policy(name: str, policy: Callable) -> Callable:
    """A policy on the plant's observation from one trained on scaled ones,
    for ``score_policy`` and any loop that runs the raw env."""
    return lambda obs: policy(scale_obs(name, obs))


class ScaledEnv(GymnaxWrapper):
    """Task ``name``'s env with scaled observations and rewards; the raw
    reward is ``info["raw_reward"]``, and ``info["measured_reward"]`` is scaled
    with the reward. Everything else is the env's."""

    def __init__(self, env, name: str):
        super().__init__(env)
        self.name = name
        self.reward_scale = float(SCALES[name].reward)

    def _out(self, obs, state, reward, *rest):
        *flags, info = rest
        # The true reward, unless a wrapper inside (``MeasuredReward``) has
        # already kept it under this name.
        info = {**info, "raw_reward": info.get("raw_reward", reward)}
        if "measured_reward" in info:
            info["measured_reward"] = info["measured_reward"] / self.reward_scale
        z = scale_obs(self.name, obs)
        return (z, state, reward / self.reward_scale, *flags, info)

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        return scale_obs(self.name, obs), state

    def reset_env(self, key, params):
        obs, state = self._env.reset_env(key, params)
        return scale_obs(self.name, obs), state

    def step(self, key, state, action, params=None):
        return self._out(*self._env.step(key, state, action, params))

    def step_env(self, key, state, action, params):
        return self._out(*self._env.step_env(key, state, action, params))
