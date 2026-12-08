"""The expert for the overhead crane: the practitioner's shaped move.

The recipe ([S08], section 3.3, and the spec's page 5):

1. The move is planned as a trapezoid in speed, behind an artificial saturator
   and rate limiter "equal to, or more conservative than" the drive's, so the
   drive's own limits never bend the shaped command. The ramp is 75 % of the
   drive's, as Siemens sets a sway-controlled trolley's acceleration ("approx.
   75% of the maximum acceleration", SIMOCRANE CeSAR standalone operating
   instructions 12/2014, parameter P6); the speed 90 % of the top speed (ours:
   the margin leaves the position loop room).
2. The plan passes a ZVD shaper at the period the measured rope gives,
   T = 2 pi sqrt(L / g): impulses 1/4, 1/2, 1/4 at 0, T/2 and T. ZVD keeps
   residual sway under 5 % for frequency errors up to 0.28 (Robertson, ACC
   2008), so it survives the rigging's uncertain length, and lasts one period.
3. A P loop on the trolley's position sensor holds the shaped path and the
   final spot. Its gain puts the position loop four times slower than the
   drive's speed loop (ours, the common cascade rule): drive_freq / 4.
4. [S08]'s disturbance rejection: the hook's offset L theta from the camera
   fed back as a speed command that damps the swing. Its gain gives the swing
   a damping ratio of 0.25, which takes a swing to about 5 % in two periods, as
   S08's Fig. 13 shows the Logan crane doing (ours, read off that figure's
   text); the shaper then targets that damped mode.

``scripts/tune_overhead_crane.py`` prints each gain from its rule; none is
searched.

The shipped expert (``make_overhead_crane_expert``) is all four steps, the
architecture S08 published (owner, 2026-12-08, "ZVD + P + swing damping").
``zvd_expert(swing_damping=False)`` is steps 1 to 3 alone, the open-loop
shaper with position feedback the spec first named.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
from flax import struct

from target_gym.experts.pid import Controller


@struct.dataclass
class ShapedMoveParams:
    v_plan: float  # m/s
    a_plan: float  # m/s^2
    Kp: float  # 1/s, position loop
    swing_gain: float  # 1/s per rad/s of natural frequency, 0 for none
    zeta: float  # the mode the shaper targets
    g: float
    dt: float
    v_max: float


@struct.dataclass
class ShapedMoveState:
    k: float  # steps since the pick
    x0: float
    target: float
    L: float
    started: float


def _trapezoid(t, D, v, a, xp):
    """Position and speed along a rest-to-rest move of length D >= 0."""
    v = xp.minimum(v, xp.sqrt(D * a))  # a triangle when D is short
    ta = v / a
    tc = xp.where(v > 0, D / xp.maximum(v, 1e-9) - ta, 0.0)
    end = 2 * ta + tc
    t = xp.clip(t, 0.0, end)
    up, cruise = t < ta, t < ta + tc
    down = end - t
    pos = xp.where(
        up,
        0.5 * a * t**2,
        xp.where(cruise, 0.5 * v * ta + v * (t - ta), D - 0.5 * a * down**2),
    )
    vel = xp.where(up, a * t, xp.where(cruise, v, a * down))
    return pos, xp.where(t >= end, 0.0, vel)


def shaped_move_step(p: ShapedMoveParams, m: ShapedMoveState, obs, xp=jnp):
    first = m.started == 0
    x0 = xp.where(first, obs[0], m.x0)
    target = xp.where(first, obs[4], m.target)
    L = xp.where(first, obs[2], m.L)
    wn = xp.sqrt(p.g / L)
    root = xp.sqrt(1.0 - p.zeta**2)
    wd = wn * root
    K = xp.exp(-p.zeta * math.pi / root)
    amps = (1.0 / (1 + K) ** 2, 2 * K / (1 + K) ** 2, K**2 / (1 + K) ** 2)
    period = 2 * math.pi / wd
    D = target - x0
    sign = xp.where(D < 0, -1.0, 1.0)
    t = (m.k + 1.0) * p.dt  # the reference where this decision's step ends
    pos, vel = 0.0, 0.0
    for A, delay in zip(amps, (0.0, 0.5, 1.0)):
        dp, dv = _trapezoid(t - delay * period, xp.abs(D), p.v_plan, p.a_plan, xp)
        pos, vel = pos + A * dp, vel + A * dv
    x_ref = x0 + sign * pos
    v_cmd = (
        sign * vel + p.Kp * (x_ref - obs[0]) + p.swing_gain * wn * L * xp.sin(obs[3])
    )
    u = xp.clip(v_cmd / p.v_max, -1.0, 1.0)
    return xp.reshape(u, (1,)), ShapedMoveState(
        k=m.k + 1.0, x0=x0, target=target, L=L, started=xp.ones_like(m.started)
    )


#: The swing damping ratio the disturbance-rejection variant gives (item 4).
SWING_ZETA = 0.25


def zvd_expert(params=None, swing_damping: bool = False) -> Controller:
    """The expert on ``params``' crane as a pure Controller."""
    from target_gym.overhead_crane.env import CraneParams

    p = params if params is not None else CraneParams()
    ramp = 2.0 * float(p.actuator_rate) * float(p.v_max)
    zeta = SWING_ZETA if swing_damping else 0.0
    return Controller(
        ShapedMoveParams(
            v_plan=0.9 * float(p.v_max),
            a_plan=0.75 * ramp,
            Kp=float(p.drive_freq) / 4.0,
            swing_gain=2.0 * zeta,
            zeta=zeta,
            g=float(p.g),
            dt=float(p.delta_t),
            v_max=float(p.v_max),
        ),
        ShapedMoveState(k=0.0, x0=0.0, target=0.0, L=1.0, started=0.0),
        shaped_move_step,
    )


def make_overhead_crane_expert(params=None) -> Controller:
    """The shipped expert, the registry's: the shaped move with S08's swing
    damping."""
    return zvd_expert(params, swing_damping=True)
