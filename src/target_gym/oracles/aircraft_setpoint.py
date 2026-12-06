"""The aircraft family's observation-only MPC: it plans the expert's set points.

A room probe for the v1 bar (aircraft family session, 2026-12-05) on plane,
plane_energy, plane_sine, plane3d_heading, plane3d_circle and plane3d_figure8.
It is the racetrack session's ``SetpointMPC`` (probe/plane3d-racetrack,
``plane3d/hold_mpc.py``) made generic: a direct planner on the 3D plant swung
from idle to full power there, and the shared interior-point solver did not
compile its Hessians, so the plan moves the expert's own set points and
flies them through the expert, which keeps it inside the bands.

- **Levers** (``TASKS``): offsets to the observation channels the expert flies
  on, each in ``[-span, span]``: the assigned level within its band, the
  speed (the assigned speed, or the airspeed reading where the expert keeps
  its own target), the vector's heading, the orbit's radius, the figure-8's
  lateral offset. ``u = 0`` is the expert as shipped.
- **Model** (``plan_for``): the env's own ``step_env`` on the plant's params
  with every noise zeroed (``experts.mpc.plan_params``), no restart, and no ATC
  vector drawn inside a plan, so the plan assumes the one in force persists.
  The published schedules (plane_energy's clearances, plane_sine's profile)
  are the task's definition and stay.
- **Charge**: minus the env's reward each step; where the score pays fuel
  (``economy_weight > 0``), plus the flight energy each step spends at the
  fuel the engines burn for a joule of thrust work, so a finite plan does not
  cash speed and height in as free fuel (the racetrack's ``energy_price``).
- **Solve**: ``stages`` moves held ``block`` steps each, L-BFGS-B in the box,
  warm started one block on, re-planned every block. A plan that charges more
  than the expert's set points held is not kept.
- **Filter** (``observing_filter``): the shared estimator on the plant's
  flight states, inner-loop integrals and gust, started at the first
  observation's readings with no correction (the racetrack's fix for its
  ill-conditioned first correction). Targets the observation states are
  written exactly; a mountain wave, which nothing foretells, is believed
  absent and left to the gust's walk.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_FT, _KT, _DEG = 0.3048, 1852.0 / 3600.0, np.pi / 180.0
#: The Dryden innovation a step in a normal zone, m/s (the racetrack's figure:
#: 0.564 sqrt(1 - phi^2), phi = exp(-V dt / L), V 128 m/s, L 1 750 ft).
GUST_WALK = 0.35


class Lever(NamedTuple):
    """Observation ``channel`` moved by ``span`` times the move; a ``lateral``
    lever moves the point the path is read from, ``channel`` its (dx, dy)
    pair and ``tangent`` the path's heading channel."""

    channel: int | tuple
    span: float
    tangent: int | None = None


class Task(NamedTuple):
    levers: tuple
    filtered: tuple
    read: dict  # state field -> observation channel, for the filter's start
    known: dict  # state field -> observation channel, written exactly
    relative: bool = False  # the pattern's centre at the origin (circle)
    figure8: bool = False  # the start on the lemniscate's lobe (figure-8)


_FLIGHT_2D = ("x_dot", "z", "z_dot", "theta", "theta_dot", "power", "stick",
              "pitch_integ", "gust_x", "gust_z")  # fmt: skip
_FLIGHT_3D = ("x_dot", "y_dot", "z", "z_dot", "theta", "theta_dot", "phi", "phi_dot",
              "power", "stick", "aileron", "pitch_integ", "roll_integ",
              "gust_x", "gust_y", "gust_z")  # fmt: skip
_READ_2D = {"x_dot": 0, "z": 1, "z_dot": 2, "theta": 3, "theta_dot": 4, "gamma": 5,
            "power": 7, "stick": 8}  # fmt: skip
_READ_3D = {"x_dot": 0, "y_dot": 1, "z": 2, "z_dot": 3, "theta": 4, "theta_dot": 5,
            "phi": 6, "phi_dot": 7, "gamma": 8, "psi": 9}  # fmt: skip
#: The bands the levers stay in: +-65 ft [RVSM], +-10 kt [AIM 4-4-12], +-10 deg
#: [ACS]; the orbit and the figure-8 are scored on error alone, so their
#: spans (ours) only bound the plan.
_LEVEL, _SPEED, _HEADING, _PATH = 65.0 * _FT, 10.0 * _KT, 10.0 * _DEG, 500.0
#: The share of a band the record's levers may use (owner, 2026-12-06).
BACK_OFF = 0.5

_2D = Task(
    # Backed off to half the bands (owner, 2026-12-06: "Yes, MPC backs off to
    # half band"): at the full band the plan rides the edge on a model without
    # turbulence, and a gust then pays the band (plane's worst zone, -0.3 %).
    levers=(Lever(6, BACK_OFF * _LEVEL), Lever(9, BACK_OFF * _SPEED)),
    filtered=_FLIGHT_2D,
    read=_READ_2D,
    known={"target_altitude": 6},
)
TASKS = {
    "plane": _2D,
    "plane_energy": _2D,
    "plane_sine": _2D,
    # The 3D expert keeps its own speed target (cruise CAS): the lever is the
    # airspeed reading, read high to fly slower.
    "plane3d_heading": Task(
        levers=(Lever(10, _LEVEL), Lever(16, _SPEED), Lever(11, _HEADING)),
        filtered=_FLIGHT_3D,
        read={**_READ_3D, "power": 12, "stick": 13, "aileron": 14},
        known={"target_altitude": 10, "target_heading": 11},
    ),
    "plane3d_circle": Task(
        levers=(Lever(10, _LEVEL), Lever(13, _PATH)),
        filtered=("x", "y", *_FLIGHT_3D),
        read={**_READ_3D, "x": 11, "y": 12, "power": 14, "stick": 15, "aileron": 16},
        known={"target_altitude": 10, "target_radius": 13},
        relative=True,
    ),
    "plane3d_figure8": Task(
        levers=(Lever(14, _LEVEL), Lever((12, 13), _PATH, tangent=15)),
        filtered=("x", "y", *_FLIGHT_3D),
        read={**_READ_3D, "power": 16, "stick": 17, "aileron": 18},
        known={"target_altitude": 10, "target_radius": 11},
        figure8=True,
    ),
}


def plan_for(task: str, params):
    """The planner's params: the plant's with every noise zeroed, no restart,
    and no vector drawn inside a plan."""
    from target_gym.experts.mpc import plan_params
    from target_gym.registry import get

    plan = plan_params(get(task), params).replace(continuing=False)
    if hasattr(plan, "heading_clearance_period"):
        plan = plan.replace(heading_clearance_period=0.0)
    return plan


def shaped(task: str, obs, u):
    """``obs`` as the expert reads it to fly move ``u``."""
    for lever, v in zip(TASKS[task].levers, u):
        if lever.tangent is None:
            obs = obs.at[lever.channel].add(lever.span * v)
        else:  # the path read ``span * v`` to the left of where it is
            t = obs[lever.tangent]
            dx, dy = lever.channel
            off = lever.span * v
            obs = obs.at[dx].add(-off * jnp.sin(t)).at[dy].add(off * jnp.cos(t))
    return obs


def _energy(state, params):
    """Specific energy ``g z + V^2 / 2``, J/kg, V the true airspeed."""
    from target_gym.plane.env import airspeed
    from target_gym.plane3d.env import airspeed_3d

    v = (
        airspeed_3d(state, params)
        if hasattr(state, "y_dot")
        else airspeed(state, params)
    )
    return params.gravity * state.z + 0.5 * v**2, v


def energy_price(state, params):
    """Economy units for a joule of flight energy: the fuel the engines burn
    for a joule of thrust work at the state's airspeed and height, on the
    score's economy scale; 0 where the score pays no fuel."""
    from target_gym.plane.dynamics import fuel_flow

    _, v = _energy(state, params)
    per_joule = fuel_flow(1.0, v, state.z, params) / v
    return params.economy_weight * per_joule / params.economy_scale


class SetpointMPC:
    """Receding-horizon planning of ``task``'s levers (module docstring).
    ``step(obs, state)`` re-plans every ``block`` steps from ``state`` (the
    filter's belief under ``ObservationOnly``) and the expert's memory, then
    returns the expert's action on ``obs`` shaped by the move in force.
    ``solves`` keeps each solve's (status, iterations, seconds, kept)."""

    def __init__(self, task, env, plan, stages=6, block=16, maxiter=50,
                 energy=True, expert=None):  # fmt: skip
        import target_gym as tg

        self.task, self.env, self.p = task, env, plan
        self.expert = tg.make_expert(task) if expert is None else expert
        self.n_moves = len(TASKS[task].levers)
        self.stages, self.block, self.maxiter = stages, block, maxiter
        end = int(plan.max_steps_in_episode)
        steps = jnp.arange(stages * block)
        key = jax.random.PRNGKey(0)  # the plan's params draw no noise
        priced = energy and float(getattr(plan, "economy_weight", 0.0)) > 0
        # Where the score charges the end energy (``env.stored_value``), the
        # plan spends that very store; else the fuel price of the energy.
        store = getattr(env, "stored_value", None) if energy else None
        expert_step = self.expert.step

        def objective(z, s0, memory):
            price = energy_price(s0, plan) if priced else None

            def charge(carry, k):
                s, m = carry
                obs = shaped(task, env.get_obs(s, plan), z[k // block])
                action, m = expert_step(m, obs)
                _, s1, reward, _, _ = env.step_env(key, s, action, plan)
                s1 = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype), s1, s)
                paid = -reward
                if store is not None:
                    paid = paid + store(s, plan) - store(s1, plan)
                elif priced:
                    spent = s.m * (_energy(s, plan)[0] - _energy(s1, plan)[0])
                    paid = paid + price * spent
                return (s1, m), jnp.where(s0.time + k < end, paid, 0.0)

            return jnp.sum(jax.lax.scan(charge, (s0, memory), steps)[1])

        self.objective = jax.jit(objective)
        self._value_and_grad = jax.jit(jax.value_and_grad(objective))
        self.reset()

    def reset(self):
        self.z, self.move, self.solves, self._last = None, None, [], -1
        self.memory = self.expert.reset()

    def _solve(self, state):
        from scipy.optimize import minimize

        start = time.perf_counter()
        held = np.zeros((self.stages, self.n_moves))
        if self.z is None:
            self.z = held
        shape, dtype = self.z.shape, jnp.asarray(state.z).dtype
        f_held = float(self.objective(jnp.asarray(held, dtype), state, self.memory))
        scale = max(abs(f_held), 1.0)

        def fun(flat):
            v, g = self._value_and_grad(
                jnp.asarray(flat.reshape(shape), dtype), state, self.memory
            )
            return float(v) / scale, np.asarray(g, float).ravel() / scale

        res = minimize(
            fun, self.z.ravel(), jac=True, method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * self.z.size,
            options=dict(maxiter=self.maxiter, ftol=1e-10, gtol=1e-8, maxcor=30),
        )  # fmt: skip
        z = res.x.reshape(shape)
        kept = bool(np.isfinite(res.fun)) and res.fun * scale <= f_held
        z = z if kept else held
        self.move = z[0]
        self.z = np.concatenate([z[1:], z[-1:]])
        self.solves.append(
            (int(res.status), int(res.nit), time.perf_counter() - start, kept)
        )

    def step(self, obs, state):
        t = int(state.time)
        if self.z is None or t % self.block == 0 or t < self._last:
            if t < self._last:
                self.memory = self.expert.reset()
            self._solve(state)
        self._last = t
        move = jnp.asarray(self.move, jnp.asarray(obs).dtype)
        action, self.memory = self.expert.step(
            self.memory, shaped(self.task, obs, move)
        )
        return action


def observing_filter(task, env, params, plan):
    """The shared estimator on ``task``'s flight states, started at the first
    observation's readings (module docstring)."""
    from target_gym.base import FieldReading
    from target_gym.estimation import Belief, Estimator
    from target_gym.plane.dynamics import STICK_TRAVEL

    spec = TASKS[task]
    gusts = [f for f in ("gust_x", "gust_y", "gust_z") if f in spec.filtered]

    def known(state, obs):
        out = {f: obs[i].astype(getattr(state, f).dtype) for f, i in spec.known.items()}
        if hasattr(state, "base_target_altitude"):
            # The 2D level is a published shape about a base the reset draws
            # (``commanded_altitude``): read the base off the level shown, the
            # shape taken about mid-envelope, where no clip bites.
            from target_gym.plane.env import commanded_altitude

            mid = 0.5 * (plan.min_alt + plan.max_alt)
            shape = commanded_altitude(mid, state.time, plan) - mid
            level = obs[spec.known["target_altitude"]] - shape
            out["base_target_altitude"] = level.astype(state.base_target_altitude.dtype)
        if hasattr(state, "wave_draft"):  # no wave is foretold
            out.update(wave_draft=jnp.zeros_like(state.wave_draft),
                       wave_shear=jnp.zeros_like(state.wave_shear))  # fmt: skip
        if spec.relative:
            out.update(target_x=jnp.zeros_like(state.target_x),
                       target_y=jnp.zeros_like(state.target_y))  # fmt: skip
        return state.replace(**out)

    class ReadingsEstimator(Estimator):
        def reset(self, obs):
            mean = known(self.prior.state, obs)
            read = {
                f: obs[i].astype(getattr(mean, f).dtype) for f, i in spec.read.items()
            }
            mean = mean.replace(**read)
            if spec.figure8:  # established on the lobe's tangent at its radius
                o = mean.psi - jnp.pi / 2
                r = mean.target_radius
                mean = mean.replace(target_heading=o.astype(mean.target_heading.dtype),
                                    x=(r * jnp.cos(o)).astype(mean.x.dtype),
                                    y=(r * jnp.sin(o)).astype(mean.y.dtype))  # fmt: skip
            zero = {f: jnp.zeros_like(getattr(mean, f)) for f in gusts}
            if hasattr(mean, "roll_integ"):
                zero["roll_integ"] = jnp.zeros_like(mean.roll_integ)
            mean = mean.replace(
                alpha=mean.theta - mean.gamma,
                pitch_integ=(mean.stick / STICK_TRAVEL).astype(mean.pitch_integ.dtype),
                **zero,
            )
            var = {r.field: v for r, v in self._readings if isinstance(r, FieldReading)}
            prior = jnp.diag(self.prior.cov)
            spread = [jnp.asarray(var.get(f, prior[i]), prior.dtype)
                      for i, f in enumerate(self.fields)]  # fmt: skip
            return Belief(mean, jnp.diag(jnp.stack(spread)))

    return ReadingsEstimator(
        env, params, spec.filtered, model=plan, known=known,
        random_walk={f: GUST_WALK for f in gusts},
    )  # fmt: skip


def observation_only_mpc(task, env, params, **kwargs):
    """``task``'s set-point MPC fed the filter's belief in place of the true
    state (v1 item 5). ``params`` is the run's configuration, noise included.
    A host policy: ``policy.reset()``, then ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly

    plan = plan_for(task, params)
    estimator = observing_filter(task, env, params, plan)
    return ObservationOnly(SetpointMPC(task, env, plan, **kwargs), estimator)
