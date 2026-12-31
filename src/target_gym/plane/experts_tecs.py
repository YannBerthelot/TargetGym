"""Total energy control (TECS), the longitudinal autopilot PX4 and ArduPilot fly.

Lambregts' observation: throttle changes an aircraft's total energy, height
plus speed, while the elevator only trades one for the other. So throttle
closes the total specific energy error and pitch closes the balance between
potential and kinetic energy, instead of one loop per quantity fighting over
both. Written after ArduPilot's ``AP_TECS``, with its parameter names, as one
pure step over whichever array module is passed (NumPy on the host, jnp
under jit), so the 2D and 3D aircraft share it. :func:`tecs_step`, the
experts', flies 4.0.9's throttle loop and master's pitch loop
(plane/PHYSICS.md); :func:`tecs_step_409` is the 4.0.9 port whole.

The aircraft's own numbers, as ArduPilot's tuning guide has a pilot measure
them in flight: ``climb_max``, the climb full throttle sustains at cruise
speed, and ``sink_min``, the sink at idle. ``thr_trim`` is the throttle that
holds level cruise and ``pitch_trim`` the pitch that does. ``AIRLINER``,
``AIRLINER_CRUISE`` and ``AIRLINER_HOLD`` hold this aircraft's in the three
envelopes the 2D and 3D tasks fly. TECS's pitch demand goes to
the plant, whose fixed inner loop holds it (``plane.dynamics.attitude_axis``).
"""

from __future__ import annotations

import math

from flax import struct


@struct.dataclass
class TECSParams:
    """``TECS_*`` parameters, in SI units and radians."""

    climb_max: float  # m/s, TECS_CLMB_MAX
    sink_min: float  # m/s, TECS_SINK_MIN
    sink_max: float  # m/s, TECS_SINK_MAX
    thr_trim: float  # throttle, TRIM_THROTTLE
    time_const: float = 5.0  # s, TECS_TIME_CONST
    thr_damp: float = 0.5  # TECS_THR_DAMP
    ptch_damp: float = 0.3  # TECS_PTCH_DAMP
    integ_gain: float = 0.1  # TECS_INTEG_GAIN
    spd_weight: float = 1.0  # TECS_SPDWEIGHT: 0 pitch on height only, 2 on speed only
    roll_comp: float = 10.0  # TECS_RLL2THR, m^2/s^3 of induced drag per unit
    thr_min: float = 0.0
    thr_max: float = 1.0
    pitch_trim: float = 0.032  # rad
    pitch_max: float = 0.26  # rad
    accel_max: float = 2.0  # m/s^2, the speed rate demand's limit
    k_vdot: float = 0.3  # smoothing of the speed rate, differenced from speed
    gravity: float = 9.81
    dt: float = 1.0


@struct.dataclass
class TECSState:
    """The two integrators, the slewed demands and the speed-rate estimate."""

    thr_integ: float = 0.0
    pitch_integ: float = 0.0
    h_ref: float = 0.0
    v_ref: float = 0.0
    v_prev: float = 0.0
    v_dot: float = 0.0
    started: float = 0.0
    #: Master's speed-trim integral (``_integKE``), live only with a speed weight.
    ke_integ: float = 0.0


def tecs_step_409(p, state, h, h_dot, v, h_dem, v_dem, phi, xp):
    """One step of the ArduPlane 4.0.9 port: ``(throttle, pitch, new state)``.

    It serves only the patrol family's scripted lead, which is part of the
    plant (``patrol.env``, ``LEAD_AUTOPILOT``): a change of the experts' TECS
    must not move it.
    With ``spd_weight`` 0 its potential-energy weight is 2, which doubles the
    height loop's gain; see :func:`tecs_step`.
    """
    g = p.gravity
    started = state.started > 0.0
    v_dot_now = xp.where(started, (v - state.v_prev) / p.dt, 0.0)
    v_dot = state.v_dot + p.k_vdot * (v_dot_now - state.v_dot)

    # The demands move toward their targets no faster than the aircraft can
    # climb, sink and accelerate, from wherever it starts, and the rate they
    # move at is the rate demanded (AP_TECS's height and speed demand slews).
    h_ref = xp.where(started, state.h_ref, h)
    v_ref = xp.where(started, state.v_ref, v)
    h_step = xp.clip(h_dem - h_ref, -p.sink_max * p.dt, p.climb_max * p.dt)
    v_step = xp.clip(v_dem - v_ref, -p.accel_max * p.dt, p.accel_max * p.dt)
    h_ref, v_ref = h_ref + h_step, v_ref + v_step
    h_dot_dem = h_step / p.dt
    v_dot_dem = v_step / p.dt

    spe_err = g * (h_ref - h)
    ske_err = 0.5 * (v_ref**2 - v**2)
    spe_dot_dem, ske_dot_dem = g * h_dot_dem, v * v_dot_dem
    spe_dot, ske_dot = g * h_dot, v * v_dot

    # Throttle on the total: feedforward of the demanded rate from the
    # throttle-to-energy-rate slope, plus proportional and integral terms.
    ste_err, ste_dot = spe_err + ske_err, spe_dot + ske_dot
    ste_dot_dem = spe_dot_dem + ske_dot_dem
    ste_dot_dem = ste_dot_dem + p.roll_comp * (
        1.0 / xp.maximum(xp.cos(phi) ** 2, 0.1) - 1.0
    )
    k_thr2ste = g * (p.climb_max + p.sink_min) / (p.thr_max - p.thr_min)
    k_ste2thr = 1.0 / (p.time_const * k_thr2ste)
    ff = p.thr_trim + ste_dot_dem / k_thr2ste
    unclipped = (
        (ste_err + (ste_dot_dem - ste_dot) * p.thr_damp) * k_ste2thr
        + ff
        + state.thr_integ
    )
    thr = xp.clip(unclipped, p.thr_min, p.thr_max)
    # Integrate only while the throttle is free to act on it.
    thr_integ = xp.where(
        unclipped == thr,
        state.thr_integ + ste_err * p.integ_gain * p.dt * k_ste2thr,
        state.thr_integ,
    )

    # Pitch on the balance, potential minus kinetic, scaled to an angle.
    w_spe, w_ske = 2.0 - p.spd_weight, p.spd_weight
    seb_err = spe_err * w_spe - ske_err * w_ske
    seb_dot_dem = spe_dot_dem * w_spe - ske_dot_dem * w_ske
    seb_dot = spe_dot * w_spe - ske_dot * w_ske
    gain_inv = xp.maximum(v, 1.0) * p.time_const * g
    unclipped = (
        seb_err
        + seb_dot_dem * p.time_const
        + (seb_dot_dem - seb_dot) * p.ptch_damp
        + state.pitch_integ
    ) / gain_inv + p.pitch_trim
    pitch = xp.clip(unclipped, -p.pitch_max, p.pitch_max)
    pitch_integ = xp.where(
        unclipped == pitch,
        state.pitch_integ + seb_err * p.integ_gain * p.dt,
        state.pitch_integ,
    )

    new_state = TECSState(
        thr_integ=thr_integ,
        pitch_integ=pitch_integ,
        h_ref=h_ref,
        v_ref=v_ref,
        v_prev=v,
        v_dot=v_dot,
        started=xp.ones_like(h),
        ke_integ=state.ke_integ,
    )
    return thr, pitch, new_state


def _demands(p, state, h, v, h_dem, v_dem, xp):
    """The slewed height and speed demands and their rates (4.0.9's slews,
    unchanged): ``(h_ref, v_ref, h_dot_dem, v_dot_dem, v_dot)``."""
    started = state.started > 0.0
    v_dot_now = xp.where(started, (v - state.v_prev) / p.dt, 0.0)
    v_dot = state.v_dot + p.k_vdot * (v_dot_now - state.v_dot)
    h_ref = xp.where(started, state.h_ref, h)
    v_ref = xp.where(started, state.v_ref, v)
    h_step = xp.clip(h_dem - h_ref, -p.sink_max * p.dt, p.climb_max * p.dt)
    v_step = xp.clip(v_dem - v_ref, -p.accel_max * p.dt, p.accel_max * p.dt)
    return h_ref + h_step, v_ref + v_step, h_step / p.dt, v_step / p.dt, v_dot


def tecs_step(p, state, h, h_dot, v, h_dem, v_dem, phi, xp):
    """One TECS step: ``(throttle, pitch demand, new state)``.

    ``h_dot`` is the measured climb rate and ``phi`` the bank, whose induced
    drag the throttle pays for ahead of the error it would cause.

    The throttle loop is the 4.0.9 port's (:func:`tecs_step_409`). The pitch
    loop is ArduPilot master's ``AP_TECS::_update_pitch`` (plane/PHYSICS.md), whose three changes from 4.0.9 the long streams need:

    - neither energy weight goes above 1, "to prevent instability" [SRC
      master]: 4.0.9's weight of 2 at TECS_SPDWEIGHT 0 doubles the height
      loop's gain, and against the autopilot's +-0.2 g band an upset of 20 to
      50 m falls into a lasting cycle;
    - the energy-balance rate a height error asks for, ``SEB_error /
      TIME_CONST`` plus the demand's own rate, is clipped to TECS_CLMB_MAX and
      TECS_SINK_MAX;
    - the integral acts on the rate error, a step at most a tenth of its
      range, faded while the pitch demand saturates, and held 5 deg past the
      pitch limits.

    Left out of master's: the flight stages (takeoff, landing, gliding), and,
    as in the 4.0.9 port, TECS_VERT_ACC's rate limit, the plant's autopilot
    holding its own 0.2 g. ``pitch_trim`` adds to the demand as in the port.
    """
    g = p.gravity
    h_ref, v_ref, h_dot_dem, v_dot_dem, v_dot = _demands(
        p, state, h, v, h_dem, v_dem, xp
    )

    spe_err = g * (h_ref - h)
    ske_err = 0.5 * (v_ref**2 - v**2)
    spe_dot_dem, ske_dot_dem = g * h_dot_dem, v * v_dot_dem
    spe_dot, ske_dot = g * h_dot, v * v_dot

    # Throttle on the total, as the 4.0.9 port.
    ste_err, ste_dot = spe_err + ske_err, spe_dot + ske_dot
    ste_dot_dem = spe_dot_dem + ske_dot_dem
    ste_dot_dem = ste_dot_dem + p.roll_comp * (
        1.0 / xp.maximum(xp.cos(phi) ** 2, 0.1) - 1.0
    )
    k_thr2ste = g * (p.climb_max + p.sink_min) / (p.thr_max - p.thr_min)
    k_ste2thr = 1.0 / (p.time_const * k_thr2ste)
    ff = p.thr_trim + ste_dot_dem / k_thr2ste
    unclipped = (
        (ste_err + (ste_dot_dem - ste_dot) * p.thr_damp) * k_ste2thr
        + ff
        + state.thr_integ
    )
    thr = xp.clip(unclipped, p.thr_min, p.thr_max)
    thr_integ = xp.where(
        unclipped == thr,
        state.thr_integ + ste_err * p.integ_gain * p.dt * k_ste2thr,
        state.thr_integ,
    )

    # Pitch on the balance, master's loop: weights capped at 1.
    w_ske = xp.minimum(xp.clip(p.spd_weight, 0.0, 2.0), 1.0)
    w_spe = xp.minimum(2.0 - xp.clip(p.spd_weight, 0.0, 2.0), 1.0)
    seb_err = spe_err * w_spe - ske_err * w_ske
    # The rate the height demand moves at plus the error over TIME_CONST,
    # inside the climb and sink limits.
    seb_dot_dem = xp.clip(
        spe_dot_dem * w_spe + seb_err / p.time_const,
        -p.sink_max * g,
        p.climb_max * g,
    )
    seb_dot_err = seb_dot_dem - (spe_dot * w_spe - ske_dot * w_ske)
    total = seb_dot_dem + seb_dot_err * p.ptch_damp
    gain_inv = xp.maximum(v, 1.0) * g
    # The integral, held 5 deg past the pitch limits.
    margin = 5.0 * 3.141592653589793 / 180.0
    lo = gain_inv * (-p.pitch_max - p.pitch_trim - margin) - total
    hi = gain_inv * (p.pitch_max - p.pitch_trim + margin) - total
    delta = xp.clip(
        seb_dot_err * p.integ_gain * p.dt, -0.1 * (hi - lo), 0.1 * (hi - lo)
    )
    predicted = (total + state.pitch_integ + delta + state.ke_integ) / gain_inv
    predicted = predicted + p.pitch_trim
    inhibit = ((predicted > p.pitch_max) & (delta > 0.0)) | (
        (predicted < -p.pitch_max) & (delta < 0.0)
    )
    fade = 1.0 - p.dt / (p.dt + p.time_const)
    ske_est = 0.5 * v**2
    ske_dem = 0.5 * v_ref**2
    pitch_integ = xp.where(inhibit, state.pitch_integ * fade, state.pitch_integ + delta)
    ke_integ = xp.where(
        inhibit,
        state.ke_integ * fade,
        state.ke_integ + (ske_est - ske_dem) * w_ske * p.dt / p.time_const,
    )
    pitch_integ = xp.clip(pitch_integ, lo, hi)
    ke_limit = 0.25 * (2.0 * p.pitch_max) * gain_inv
    ke_integ = xp.clip(ke_integ, -ke_limit, ke_limit)
    unclipped = (total + pitch_integ + ke_integ) / gain_inv + p.pitch_trim
    pitch = xp.clip(unclipped, -p.pitch_max, p.pitch_max)

    new_state = TECSState(
        thr_integ=thr_integ,
        pitch_integ=pitch_integ,
        h_ref=h_ref,
        v_ref=v_ref,
        v_prev=v,
        v_dot=v_dot,
        started=xp.ones_like(h),
        ke_integ=ke_integ,
    )
    return thr, pitch, new_state


# The airliner's numbers, from ArduPilot's flight test of the model at each
# task's own levels and speeds, calm air, at the scored 73.5 t and the sorties'
# heaviest 78 t (``scripts/tune_aircraft_guidance.py --levels``; audit
# tasks-aircraft-1, 2026-12-25). As the guide asks, ``climb_max`` is the
# full-throttle climb at the highest level and heaviest mass, as measured, not
# rounded (decision D9, docs/proposals/expert-protocols-aircraft.md), and
# ``sink_max`` the idle sink at the lowest level; ``sink_min`` and ``thr_trim``
# are the idle sink and the level throttle at the middle level and 73.5 t.
# Each figure is cut to two decimals, never above the measurement. Three
# envelopes, three sets: the plant is one airframe, but a 2 000 m band at
# 290 KCAS, a cruise band at M 0.78 and holds at green dot are flown at speeds
# and heights far enough apart that one set breaks the guide's rules somewhere.
# ``pitch_trim`` is the guide's PTCH_TRIM_DEG, the pitch the flight test holds
# at the trim throttle at that same point, cut to two decimals in degrees: an
# autopilot that engages off it noses away from its level (owner, 2026-12-27).
# ``spd_weight`` is set per task.
#
# ``AIRLINER``, the 290 KCAS schedule at 3 000 to 8 000 m (``plane_sine``,
# ``plane_energy``, ``plane3d_heading``, ``_circle``, ``_figure8``): full throttle
# climbs 4.2558 m/s at 8 000 m and 78 t (4.84 at 73.5 t; 11.9 at 3 000 m); idle
# sinks 9.818 m/s at 3 000 m and 78 t and 12.073 at 5 500 m and 73.5 t, where
# level flight trims at -0.0919 of the throttle action (span [-1, 1]; -0.34 to
# 0.35 across the band) with the pitch at 0.03424 rad, 1.96 deg.
AIRLINER = TECSParams(
    climb_max=4.25,
    sink_min=12.07,
    sink_max=9.8,
    thr_trim=-0.09,
    thr_min=-1.0,
    thr_max=1.0,
    pitch_trim=math.radians(1.96),
    # AP_TECS's default and the tuning guide's starting point, inside its
    # documented 3 to 10 s [P409, TECS].
    time_const=5.0,
    ptch_damp=1.0,
    integ_gain=0.1,
    spd_weight=0.0,
)

#: The cruise band, FL290 to FL350 at M 0.78 (``plane``; ``wake_surf``'s two
#: aircraft, plane's airframe on plane's schedule): full throttle climbs 1.1843
#: m/s at FL350 and 73.5 t and 1.319 at FL330 and 78 t, each mass's top level;
#: idle sinks 13.5 to 15.2 m/s, 14.699 at FL330 and 73.5 t, where level flight
#: trims at 0.6842 (0.46 to 0.87 across) with the pitch at 0.03586 rad, 2.05
#: deg. The climb limit leaves a level change
#: of 2 000 ft about nine minutes, which no scored episode asks: they start
#: established at their level.
AIRLINER_CRUISE = AIRLINER.replace(
    climb_max=1.18,
    sink_min=14.69,
    sink_max=10.0,
    thr_trim=0.68,
    pitch_trim=math.radians(2.05),
)

#: The holds, FL100 to FL260 at green dot (``plane3d_racetrack``): full
#: throttle climbs 4.5199 m/s at 8 000 m and 78 t; idle sinks 6.4006 m/s at
#: 3 000 m and 73.5 t and 7.7258 at 5 500 m, where level flight trims at
#: -0.2327 (-0.46 to 0.17 across) with the pitch at 0.08276 rad, 4.74 deg.
AIRLINER_HOLD = AIRLINER.replace(
    climb_max=4.51,
    sink_min=7.72,
    sink_max=6.4,
    thr_trim=-0.23,
    pitch_trim=math.radians(4.74),
)
