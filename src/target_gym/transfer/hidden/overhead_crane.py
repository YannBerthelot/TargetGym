"""overhead_crane's documented deviation D1: the payload on its rigging.

The design model hangs the load at the end of the rope as one pendulum
(overhead_crane/PHYSICS.md, D1). On a real crane the rope ends at the hook
block, and the payload hangs below it on its slings: a double pendulum, with a
second swing mode the shaper does not target (US 8,235,229 B2, "Methods and
systems for double-pendulum crane control", REALITY.md [P229]). Here the rope
of the observed length ``L`` carries the hook, and the payload hangs
``rigging`` metres below it, ``mass_ratio`` times the hook's mass.

What changes, and nothing else:

- the plant: the trolley drives the hook-and-payload pair, each angle damped as
  the design model damps its one (``damping_ratio`` at its own link's
  frequency, ours; the patent finds each mode's damping about zero);
- the camera still reads the rope's angle to the hook (observation 3), as S08's
  camera tracks the hook;
- the score reads the payload: landed is the payload's swing within the band,
  its envelope taken at the pair's long period, sqrt(h^2 + h'^2 (L + l) / g)
  for an offset h from the trolley (ours), which at no rigging is the design
  model's ellipse;
- the trip: the hook or the payload more than ``trip_distance`` from the
  trolley.

At ``rigging = 0`` every output is the design model's to the bit
(``transfer.hidden.pick``), and the reset makes exactly the design's draws: the
sling starts in line with the rope, swinging with it.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

from target_gym import reward as R
from target_gym.base import actuate, finish_step
from target_gym.overhead_crane.env import (
    SUBSTEPS,
    CraneParams,
    CraneState,
    compute_reward_terms,
    step_price,
)
from target_gym.overhead_crane.env_jax import OverheadCrane
from target_gym.transfer.hidden import pick

#: The shortest sling the plant integrates, m: under it the second mode's
#: period nears RK4's 10 ms substep. A drawn sling shorter than this is this.
MIN_RIGGING = 0.01


@struct.dataclass
class RiggedParams(CraneParams):
    #: The payload's slings below the hook, m. 0 is the design model's load
    #: at the rope's end.
    rigging: float = 0.0
    #: The payload's mass over the hook's: the patent's test crane lifted
    #: 4.5 and 13.6 kg on a 50 kg hook, 0.09 and 0.27 [P229].
    mass_ratio: float = 0.27


@struct.dataclass
class RiggedState(CraneState):
    #: The sling's angle from the vertical and its rate. Hidden: ``get_obs``
    #: reads the rope's angle to the hook only.
    theta2: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(()), kw_only=True
    )
    omega2: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(()), kw_only=True
    )


def _rhs(y, r, L, p):
    """d/dt of (x, v, a, theta, omega, theta2, omega2): the drive's speed loop,
    then the hook and the payload as point masses on massless links, the
    trolley's acceleration as the support's."""
    x, v, a, th1, om1, th2, om2 = y
    wd = p.drive_freq
    jerk = wd**2 * (r - v) - 2.0 * p.drive_damping * wd * a
    l2 = jnp.maximum(p.rigging, MIN_RIGGING)
    share = p.mass_ratio / (1.0 + p.mass_ratio)
    c, s = jnp.cos(th1 - th2), jnp.sin(th1 - th2)
    # Lagrange's equations, divided by the hook's mass plus the payload's (the
    # first) and by the payload's (the second): M [th1'', th2''] = f.
    f1 = -share * l2 * om2**2 * s - p.g * jnp.sin(th1) - a * jnp.cos(th1)
    f2 = L * om1**2 * s - p.g * jnp.sin(th2) - a * jnp.cos(th2)
    det = L * l2 * (1.0 - share * c**2)
    al1 = (l2 * f1 - share * l2 * c * f2) / det
    al2 = (L * f2 - L * c * f1) / det
    al1 = al1 - 2.0 * p.damping_ratio * jnp.sqrt(p.g / L) * om1
    al2 = al2 - 2.0 * p.damping_ratio * jnp.sqrt(p.g / l2) * om2
    return jnp.stack([v, a, jerk, om1, al1, om2, al2])


def _advance(y, r0, r1, L, p):
    """The design model's RK4 decision, on the rigged plant."""
    h = p.delta_t / SUBSTEPS
    for k in range(SUBSTEPS):
        ra, rm, rb = (r0 + (r1 - r0) * (k + f) / SUBSTEPS for f in (0.0, 0.5, 1.0))
        k1 = _rhs(y, ra, L, p)
        k2 = _rhs(y + 0.5 * h * k1, rm, L, p)
        k3 = _rhs(y + 0.5 * h * k2, rm, L, p)
        k4 = _rhs(y + h * k3, rb, L, p)
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _payload(s, p):
    """The payload's offset from the trolley and its rate, m and m/s."""
    l2 = jnp.maximum(p.rigging, MIN_RIGGING)
    h = s.L * jnp.sin(s.theta) + l2 * jnp.sin(s.theta2)
    rate = s.L * jnp.cos(s.theta) * s.omega + l2 * jnp.cos(s.theta2) * s.omega2
    return h, rate, s.L + l2


def _rigged_terms(s, p, tripped):
    h, rate, length = _payload(s, p)
    swing = jnp.sqrt(h**2 + rate**2 * length / p.g)
    edge = jnp.abs(s.x - s.target) + swing
    landed = (edge <= p.band) & (jnp.abs(s.v) <= p.speed_band)
    terms = {"crane_time": jnp.where(landed, 0.0, step_price(p))}
    return R.with_trip(terms, tripped, R.trip_cost(p), jnp)


class RiggedCrane(OverheadCrane):
    """``overhead_crane`` whose payload hangs ``rigging`` metres below the hook;
    the same observation and action, the score read on the payload."""

    @property
    def default_params(self) -> RiggedParams:
        return RiggedParams()

    def _on(self, params):
        return params.rigging > 0

    def is_terminated(self, state, params):
        design = super().is_terminated(state, params)
        h, _, _ = _payload(state, params)
        rigged = design | (jnp.abs(h) > params.trip_distance)
        return jnp.where(self._on(params), rigged, design)

    def reward_terms(self, state, params, tripped=None):
        design = compute_reward_terms(state, params, tripped=tripped)
        if tripped is None:
            tripped = self.is_terminated(state, params)
        return pick(self._on(params), _rigged_terms(state, params, tripped), design)

    def compute_reward(self, state, params):
        return R.total(self.reward_terms(state, params), jnp)

    def reset_env(self, key, params=None):
        obs, state = super().reset_env(key, params)
        kept = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return obs, RiggedState(**kept, theta2=state.theta, omega2=state.omega)

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        design = super().step_env(key, state, action, params)
        applied, held = actuate(self, state, jnp.reshape(action, (1,)), params)
        r1 = params.v_max * applied[0]
        y0 = jnp.stack([held.x, held.v, held.a, held.theta, held.omega])
        y0 = jnp.concatenate([y0, jnp.stack([held.theta2, held.omega2])])
        y = _advance(y0, held.ref, r1, held.L, params)
        proposal = held.replace(
            x=y[0], v=y[1], a=y[2], theta=y[3], omega=y[4], theta2=y[5], omega2=y[6],
            ref=r1, time=held.time + 1,
        )  # fmt: skip
        new_state, reward, done, info = finish_step(self, key, held, proposal, params)
        rigged = (self.get_obs(new_state, params), new_state, reward, done, info)
        return pick(self._on(params), rigged, design)
