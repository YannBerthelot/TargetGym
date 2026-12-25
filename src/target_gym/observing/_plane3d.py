"""What the 3D tasks' observation-only MPCs share (``observing/plane3d_*.py``;
a finished task's item 4, pilot, 2026-12-08). The racetrack's is its own
(``plane3d.oracle``, the set-point planner).

Each is the 3D planner on full control (``plane3d.oracle.make_plane3d_mpc``,
the throttle, pitch and bank demands, its settings per task) on the planner's
params, fed the shared estimator's belief (:func:`observing_filter`) in place
of the true state. Neither the planner nor the filter foresees the heading
task's next vector: their model flies the vector in hand.

The filter is the racetrack's (``plane3d.oracle_hold.observing_filter``) on each
task's observation: its belief starts from the first observation, which reads
every flight field, and the task's targets are written from the observation.
Channels that are differences of float32 coordinates (``Task.offsets``, the
figure-8's offsets to its curve) carry those coordinates' rounding as their own
noise, which keeps the compiled update's matrix invertible where fewer noise
sources drive them than there are channels.

The planner engages from the trim the reset leaves (``trim_action``), held over
its horizon and refined by a first solve ``first_iter`` iterations long, ten
steps' worth by default, as a deployed MPC takes over from the autopilot before
sending its first demand (pilot, 2026-12-08: from all-zero demands and a step's
budget, circle's turn entry cost 72 a step against the reference's 19).
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from target_gym.plane.dynamics import STICK_TRAVEL

#: The speed the gust's walk is sized at: the cruise schedule's TAS at 8 000 m
#: (the circle's params). At the 3 000 m levels it is slower and the gust's
#: innovation a few percent less, which errs toward the readings.
CRUISE_TAS = 219.0

#: Where every 3D observation reads the flight (``plane3d.env.get_obs_*``).
FLIGHT = {
    "x_dot": 0, "y_dot": 1, "z": 2, "z_dot": 3, "theta": 4, "theta_dot": 5,
    "phi": 6, "phi_dot": 7, "gamma": 8, "psi": 9,
}  # fmt: skip


class Task(NamedTuple):
    """One task's filter: its environment class, the fields filtered, where the
    observation reads them, ``known(state, obs)`` for what it gives exactly,
    ``start(mean, obs)`` for what the first observation alone fixes, and the
    ``offsets``: channels computed as differences of float32 coordinates."""

    kind: type
    fields: tuple
    reads: dict
    known: Callable
    start: Callable | None = None
    offsets: tuple = ()


def _check(env, task: Task) -> None:
    if type(env) is not task.kind:
        raise LookupError(
            f"{type(env).__name__} has no observation-only MPC here: "
            f"this one is {task.kind.__name__}'s"
        )


def model(plan):
    """``plan`` without the vectors to come, which no controller foresees."""
    return plan.replace(heading_clearance_period=0.0)


def observing_filter(env, params, plan, task: Task):
    """The shared estimator on ``task``, its belief started from the first
    observation (``oracle_hold.observing_filter``, whose reset this repeats on
    each task's channels). The gust walks by the Dryden innovation a step,
    ``sigma sqrt(1 - phi^2)`` with ``phi = exp(-V dt / L)``, at
    :data:`CRUISE_TAS` and the scenario's turbulence."""
    from target_gym.base import FieldReading
    from target_gym.estimation import Belief, Estimator

    _check(env, task)

    class ReadingEstimator(Estimator):
        def reset(self, obs):
            mean = self._known(self.prior.state, obs)
            got = {
                f: obs[i].astype(getattr(mean, f).dtype) for f, i in task.reads.items()
            }
            mean = mean.replace(**got)
            mean = mean.replace(
                alpha=mean.theta - mean.gamma,
                pitch_integ=mean.stick / STICK_TRAVEL,
                roll_integ=jnp.zeros_like(mean.roll_integ),
                gust_x=jnp.zeros_like(mean.gust_x),
                gust_y=jnp.zeros_like(mean.gust_y),
                gust_z=jnp.zeros_like(mean.gust_z),
            )
            if task.start is not None:
                mean = task.start(mean, obs)
            read = {
                r.field: v for r, v in self._readings if isinstance(r, FieldReading)
            }
            prior = jnp.diag(self.prior.cov)
            spread = [
                jnp.asarray(read.get(f, prior[i]), prior.dtype)
                for i, f in enumerate(self.fields)
            ]
            return Belief(mean, jnp.diag(jnp.stack(spread)))

        def _measurement_noise(self, state):
            # Each offset is a difference of coordinates rounded to their float32
            # spacing (about 0.004 m at 37 km): an error of spacing^2 / 6 of its
            # own, which the readings, shared by every offset, leave out. The
            # curve's points are its radius times sines and cosines about its
            # centre, rounded at the radius's spacing wherever they fall, the
            # centre included.
            r = super()._measurement_noise(state)
            if not task.offsets:
                return r
            curve = state.target_radius + jnp.maximum(
                jnp.abs(state.target_x), jnp.abs(state.target_y)
            )
            size = jnp.maximum(
                jnp.maximum(jnp.abs(state.x), jnp.abs(state.y)), curve
            ).astype(jnp.float32)
            spacing = jnp.nextafter(size, jnp.float32(jnp.inf)) - size
            idx = jnp.asarray([self.channels.index(c) for c in task.offsets])
            return r.at[idx, idx].add(spacing**2 / 6.0)

    phi = math.exp(
        -CRUISE_TAS * float(params.delta_t) / float(params.turbulence_scale_length)
    )
    walk = float(params.turbulence_sigma) * math.sqrt(1.0 - phi**2)
    return ReadingEstimator(
        env, params, task.fields, model=model(plan), known=task.known,
        random_walk={f: walk for f in ("gust_x", "gust_y", "gust_z")},
    )  # fmt: skip


class _Engage:
    """The planner's first plan (its ``initial_plan_fn``): the trim at the
    belief, held over the horizon, then ``first_iter`` iterations of its own
    descent. The planner shifts a first plan as it does the last step's, so the
    plan leads with its own first action."""

    def __init__(self, env, mpc, first_iter: int):
        self.env, self.horizon = env, mpc.horizon
        self._solve = jax.jit(lambda p, s: mpc._descend(p, s, first_iter))

    def __call__(self, state, params):
        trim = jnp.asarray(self.env.trim_action(state, params), jnp.float32)
        plan = self._solve(jnp.broadcast_to(trim, (self.horizon, trim.size)), state)
        return jnp.concatenate([plan[:1], plan[:-1]])


def observation_only_mpc(env, params, plan, task: Task, first_iter=None, **kwargs):
    """``make_plane3d_mpc`` on ``plan``, the planner's params, engaged from the
    trim with a first solve ``first_iter`` iterations long (ten steps' by
    default; ``policy.policy.first_iter``), fed :func:`observing_filter`'s
    belief. ``params`` is the run's own configuration, noise included, which
    the filter reads its noise from; ``kwargs`` go to the planner. A host
    policy: ``policy.reset()``, then ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly
    from target_gym.plane3d.oracle import make_plane3d_mpc

    estimator = observing_filter(env, params, plan, task)
    mpc = make_plane3d_mpc(env, model(plan), **kwargs)
    mpc.first_iter = 10 * mpc.n_iter if first_iter is None else int(first_iter)
    mpc.initial_plan_fn = _Engage(env, mpc, mpc.first_iter)
    return ObservationOnly(mpc, estimator)
