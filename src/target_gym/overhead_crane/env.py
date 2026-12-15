"""Overhead crane, anti-sway positioning: the plant, the score and the reset.

The job (docs/proposals/new-tasks-specs.md, page 5): move the load across the
bay to the set-down spot and hold it there steady, so the slinger can land it.
One horizontal axis, the trolley's; the rope length is fixed during travel.

Sources, each read on two fetches (PHYSICS.md lists them):

- [S08] Sorensen, Fisch, Dickerson, Singhose and Glauser, "A Multi-Operational-
  Mode Anti-Sway and Positioning Control for an Industrial Bridge Crane", IFAC
  World Congress 2008, pp. 881-888: a 30-ton bridge crane at Logan Aluminum.
  Drives programmed to 0.75 m/s and 0.75 m/s^2; the drives and motors
  identified as a rate limiter of slope 0.63 m/s^2 then a second-order block of
  damping 0.75 at 3.7 rad/s; hook swing damping about 0.01; laser range sensors
  of about 1.2 cm resolution; a camera image every 70 ms; swing tests at cable
  lengths from 3 to 10 m.
- [S05] Sorensen, Singhose and Dickerson, IFAC 2005: remote positioning at
  Hanford needed better than 4 cm.
- [BLS] Occupational Outlook Handbook, crane and tower operators, median pay
  $68,080 a year in May 2025.

Ours, until a source is read: the 50 ms decision, the trolley's 2 cm/s
landing speed,
the 0.5 m swing trip and the 5 minute recovery, the rail and the draws' ranges
of distance and off-centre swing, and every reading's noise but the laser's.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from target_gym import reward as R
from target_gym.base import EnvParams, EnvState, actuator_field
from target_gym.integration import integrate_dynamics
from target_gym.utils import log_scaled_reward

#: RK4 substeps per 50 ms decision: 10 ms, a 350th of the shortest swing period.
SUBSTEPS = 5
HOUR = 3600.0


@struct.dataclass
class CraneParams(EnvParams):
    delta_t: float = 0.05  # s, one decision (ours)
    max_steps_in_episode: int = 1200  # the 60 s window
    g: float = 9.81
    # ---- The travel drive [S08] ----
    v_max: float = 0.75  # m/s, the programmed top speed
    #: The drive's ramp, 0.63 m/s^2 identified, as base.actuate's rate: a share
    #: of the raw action's span of 2 per second, 0.63 / (2 * 0.75).
    actuator_rate: float = 0.42
    drive_freq: float = 3.7  # rad/s, the speed loop's natural frequency
    drive_damping: float = 0.75
    # ---- The load ----
    damping_ratio: float = 0.01  # the hook's swing [S08]
    rope: tuple = (3.0, 10.0)  # m, the cable lengths S08 tested
    # ---- The move (ours) ----
    x_start: float = 1.0  # m along the rail
    distance: tuple = (2.0, 12.0)  # m
    #: The off-centre pick's swing of the hook, m: none on a clean pick.
    swing: tuple = (0.0, 0.0)
    rail: tuple = (0.0, 16.0)  # m, the end stops
    # ---- The score ----
    band: float = 0.04  # m [S05]
    speed_band: float = 0.02  # m/s, the trolley's (ours)
    crane_hour: float = 68080.0 / 2080.0  # $/h [BLS]
    trip_distance: float = 0.5  # m, hook from trolley (ours)
    #: One step of crane time, crane_hour * delta_t / 3600.
    failure_cost: float = 68080.0 / 2080.0 * 0.05 / HOUR
    #: The window plus a 5 minute recovery (ours), in steps.
    restart_steps: int = 1200 + 6000
    reward_version: int = 2


PARAM_UNITS = {
    "g": "m/s^2",
    "v_max": "m/s",
    "drive_freq": "rad/s",
    "drive_damping": "-",
    "damping_ratio": "-",
    "rope": "m",
    "x_start": "m",
    "distance": "m",
    "swing": "m",
    "rail": "m",
    "band": "m",
    "speed_band": "m/s",
    "crane_hour": "$/h",
    "trip_distance": "m",
    "failure_cost": "$",
    "restart_steps": "steps",
    "reward_version": "-",
}


@struct.dataclass
class CraneState(EnvState):
    x: jax.Array  # trolley position, m
    v: jax.Array  # trolley speed, m/s
    a: jax.Array  # trolley acceleration, m/s^2 (the drive's second state)
    theta: jax.Array  # rope angle from the vertical, rad
    omega: jax.Array  # its rate, rad/s
    ref: jax.Array  # the drive's ramped speed reference, m/s
    L: jax.Array  # rope length, m
    target: jax.Array  # the set-down spot, m
    actuator_held: jax.Array = actuator_field(1)


def rhs(y, r, L, p):
    """d/dt of (x, v, a, theta, omega) under the speed reference ``r``: the
    drive's second-order speed loop [S08] and the pendulum on the trolley."""
    x, v, a, th, om = y
    wd = p.drive_freq
    jerk = wd**2 * (r - v) - 2.0 * p.drive_damping * wd * a
    wn2 = p.g / L
    alpha = (
        -wn2 * jnp.sin(th)
        - a / L * jnp.cos(th)
        - 2.0 * p.damping_ratio * jnp.sqrt(wn2) * om
    )
    return jnp.stack([v, a, jerk, om, alpha])


def advance(y, r0, r1, L, p, substeps=SUBSTEPS):
    """One decision of ``substeps`` RK4 substeps, the reference ramping from
    ``r0`` to ``r1`` across it as the drive's ramp generator moves it."""
    h = p.delta_t / substeps
    for k in range(substeps):
        ra, rm, rb = (r0 + (r1 - r0) * (k + f) / substeps for f in (0.0, 0.5, 1.0))
        k1 = rhs(y, ra, L, p)
        k2 = rhs(y + 0.5 * h * k1, rm, L, p)
        k3 = rhs(y + 0.5 * h * k2, rm, L, p)
        k4 = rhs(y + h * k3, rb, L, p)
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _ramped(L, slope, p, z):
    """d/dt of (x, v, a, theta, omega, r): the plant, its reference ``r``
    ramping at ``slope``."""
    return jnp.concatenate([rhs(z[:5], z[5], L, p), jnp.reshape(slope, (1,))]), None


def integrate(y, r0, r1, L, p, method=f"rk4_{SUBSTEPS}"):
    """One decision under the integration setting ``method``. ``rk4_N`` is
    :func:`advance` at N substeps, ``rk4_5`` the plant (PHYSICS.md, Model).
    Any other setting runs through ``integrate_dynamics`` with the ramp carried
    as a state at its slope, the same ODE: the numerical checks' way in."""
    family, _, count = method.rpartition("_")
    if family == "rk4":
        return advance(y, r0, r1, L, p, int(count))
    z, _ = integrate_dynamics(
        positions=jnp.concatenate([y, jnp.reshape(r0, (1,))]),
        delta_t=p.delta_t,
        compute_velocity=jax.tree_util.Partial(_ramped, L, (r1 - r0) / p.delta_t, p),
        method=method,
    )
    return z[:5]


def plant(s):
    return jnp.stack([s.x, s.v, s.a, s.theta, s.omega])


def compute_next_state(
    applied, state: CraneState, p: CraneParams, method=f"rk4_{SUBSTEPS}"
) -> CraneState:
    """The plant after one decision under ``method`` (:func:`integrate`),
    ``applied`` the raw speed reference the actuator (base.actuate: the drive's
    ramp) sends."""
    r1 = p.v_max * applied
    y = integrate(plant(state), state.ref, r1, state.L, p, method)
    return state.replace(
        x=y[0], v=y[1], a=y[2], theta=y[3], omega=y[4], ref=r1, time=state.time + 1
    )


def load_error(s):
    """The load's distance from the set-down spot, m."""
    return s.x + s.L * jnp.sin(s.theta) - s.target


def swing_amplitude(s, p, xp=jnp):
    """The hook's swing amplitude, m: its offset and its rate on the small
    swing's ellipse, L sqrt(sin^2 theta + (cos theta omega / omega_n)^2)."""
    rate = xp.cos(s.theta) * s.omega / xp.sqrt(p.g / s.L)
    return s.L * xp.sqrt(xp.sin(s.theta) ** 2 + rate**2)


def landed(s, p, xp=jnp):
    """The load's whole swing within the band of the spot [S05], and the trolley
    all but still (``speed_band``, ours), so passing over the spot is not a
    landing."""
    edge = xp.abs(s.x - s.target) + swing_amplitude(s, p, xp)
    return (edge <= p.band) & (xp.abs(s.v) <= p.speed_band)


def step_price(p):
    """One decision of crane time, $."""
    return p.crane_hour * p.delta_t / HOUR


def check_is_terminal(s, p, xp=jnp):
    swung = xp.abs(s.L * xp.sin(s.theta)) > p.trip_distance
    stopped = (s.x < p.rail[0]) | (s.x > p.rail[1])
    return swung | stopped


def compute_reward_terms(s, p, xp=jnp, tripped=None):
    """The score's cost terms, $: crane time while the load is not landed, and
    the trip. ``tripped`` overrides the check, for a measured copy."""
    if tripped is None:
        tripped = check_is_terminal(s, p, xp)
    terms = {"crane_time": xp.where(landed(s, p, xp), 0.0, step_price(p))}
    return R.with_trip(terms, tripped, R.trip_cost(p), xp)


def compute_reward_v1(s, p, xp=jnp):
    """Version 1, the suite's legacy tracking reward (ours, kept so the reward
    has its version-1 form like every task's): the load's distance from the
    spot on a log scale, 1 within the band's resolution and 0 at the rail's
    length, and 0 on a tripped step. The task is scored on version 2."""
    error = xp.abs(s.x + s.L * xp.sin(s.theta) - s.target)
    tracking = log_scaled_reward(error, p.band, p.rail[1] - p.rail[0], xp)
    return xp.where(check_is_terminal(s, p, xp), 0.0, tracking)


def compute_reward(s, p, xp=jnp):
    return R.select(
        p.reward_version,
        compute_reward_v1(s, p, xp),
        R.total(compute_reward_terms(s, p, xp), xp),
        xp,
    )


def get_obs(s, p):
    """[trolley position, drive speed, rope length, rope angle, target]."""
    return jnp.stack([s.x, s.v, s.L, s.theta, s.target])


def draw_move(key, p):
    """A pick's draws, in order: the distance, the rope, the off-centre swing's
    size and its phase (the phase inert on a clean pick)."""
    kd, kl, ka, kp = jax.random.split(key, 4)
    u = lambda k, lohi: jax.random.uniform(k, minval=lohi[0], maxval=lohi[1])
    D, L, A = u(kd, p.distance), u(kl, p.rope), u(ka, p.swing)
    phase = jax.random.uniform(kp, maxval=jnp.where(p.swing[1] > 0, 2 * jnp.pi, 0.0))
    # The hook's offset A sin(phase) and its rate, on the small swing's ellipse.
    wn = jnp.sqrt(p.g / L)
    theta = jnp.arcsin(A / L * jnp.sin(phase))
    omega = A / L * wn * jnp.cos(phase)
    return D, L, theta, omega
