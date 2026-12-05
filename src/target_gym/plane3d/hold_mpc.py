"""The observation-only MPC of ``plane3d_racetrack``.

A room probe (next five v1 tasks, 2026-12-05). Three planners, in the order
they were tried:

- the shared interior-point solver (``make_hold_mpc``,
  ``oracles.controller.Oracle``) on ``hold_model``: its exact Hessians through
  the 3D plant did not compile in 24 min and 36 GB on smithers;
- ``HoldMPC``, single shooting by L-BFGS-B on the same model, as cstr's
  frozen MPC: it flies, but its plans swing from idle to full power and across
  the altitude band, and below a move suppression of 0.2 kg it left the
  pattern (4 km off, 312 kt) on a 300 s test;
- ``SetpointMPC``, the probe's line: the same charge, planned over two set
  points of the expert's own loops (the speed held, the turns' width), on the
  closed loop. Bounded inside the bands, smooth, and where the room is.

The problem ``hold_model`` states:

- model: the plant's own step (``compute_next_state_3d``) on the planner's
  params, the turbulence zeroed so the gust decays from the believed one;
  the moves are the raw demands, bounded by the solver and never clipped (T1).
  Nothing is smoothed: in a hold no stall, buffet or Mach site is near, and
  the clips the inner loop meets (surface rates, the protected bank) are left
  as they are, so a solve that meets one shows it in its certificate;
- objective: the fuel the hold burns, kg a step, and the bands and the speed
  cap as epigraph terms at the env's prices (T2). And the flight energy each
  step spends, priced at the fuel the engines burn for a joule of thrust work
  (``energy_price``): telescoped over a plan, it values the energy the plan
  ends with, so a finite plan does not cash the aircraft's speed and height
  in as free fuel and keep slowing at every solve. It also applies at the
  window's end, where the score charges no energy (an open question for the
  owner on PR 251): this planner leaves that one-off to the score;
- limits: none. The ground is the one trip, thousands of metres down.

The planner holds each move ``block`` steps (4 s) and plans ``stages`` moves,
and re-plans every block. The estimator (``estimation.Estimator``)
filters the flight state, the inner loop's two integrals and the gust, and
reads the pattern off the observation (``_known``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from target_gym.oracles.controller import Oracle, TaskModel, hinge_costs
from target_gym.oracles.shooting import Hinge
from target_gym.plane.dynamics import (
    BANK_DEMAND_MAX,
    PITCH_DEMAND_MAX,
    STICK_TRAVEL,
    calibrated_airspeed,
    fuel_flow,
    scheduled_airspeed,
)
from target_gym.plane3d import hold
from target_gym.plane3d.env import (
    airspeed_3d,
    compute_next_state_3d,
    distance_to_racetrack,
    racetrack_guidance,
    wrap_angle,
)

NAME = "plane3d_racetrack"
#: The state the planner carries: the flight, the engine and surfaces, the
#: inner loop's integrals, the fuel and the gust.
FIELDS = (
    "x", "y", "z", "x_dot", "y_dot", "z_dot", "theta", "theta_dot", "phi",
    "phi_dot", "power", "stick", "aileron", "pitch_integ", "roll_integ", "fuel",
    "gust_x", "gust_y", "gust_z",
)  # fmt: skip
#: What the filter estimates: every field above but the fuel, which no
#: instrument reads and the model integrates exactly from a known start.
FILTERED = tuple(f for f in FIELDS if f != "fuel")
#: The Dryden innovation a step in a normal zone, m/s: 0.564 sqrt(1 - phi^2)
#: with phi = exp(-V dt / L), V 128 m/s, L 1 750 ft. The filter's own model
#: holds the gust's mean decay; this is what it cannot foresee.
GUST_WALK = 0.35


def specific_energy(state, params):
    """``g z + V^2 / 2``, J/kg, V the true airspeed."""
    v = airspeed_3d(state, params)
    return params.gravity * state.z + 0.5 * v**2


def energy_price(tas, z, params):
    """The fuel the engines burn for a joule of thrust work at true airspeed
    ``tas`` and height ``z``: fuel per newton-second over the airspeed, kg/J."""
    return fuel_flow(1.0, tas, z, params) / tas


def _price(state, params):
    """The energy price at the hold's level and assigned speed."""
    level = state.target_altitude
    tas = hold.assigned_tas(level, state.m, level, params)
    return energy_price(tas, level, params)


def _energy_spent(state, next_state, params):
    """The energy a step spends at its starting mass: the fuel burned lightens
    the aircraft, which is not energy the controller spent."""
    return state.m * (
        specific_energy(state, params) - specific_energy(next_state, params)
    )


def hold_model(env, p) -> TaskModel:
    """The hold's planner problem on params ``p`` (``TaskModel``)."""
    key = jax.random.PRNGKey(0)  # the noise is zeroed: the gust only decays

    def flight(s, x, t):
        mass = p.initial_mass - (p.initial_fuel_quantity - x[FIELDS.index("fuel")])
        fields = {f: x[i].astype(getattr(s, f).dtype) for i, f in enumerate(FIELDS)}
        return s.replace(**fields, m=mass, time=s.time + t)

    def step(d, x, u, t):
        s0, price = d["task"]
        s = flight(s0, x, t)
        s1, _ = compute_next_state_3d(
            0.5 * (u[0] + 1.0), u[1] * PITCH_DEMAND_MAX, u[2] * BANK_DEMAND_MAX,
            s, p, integration_method=env.integration_method, key=key,
        )  # fmt: skip
        cost = hold.fuel_cost(s1, p) + price * _energy_spent(s, s1, p)
        _, tangent, _ = racetrack_guidance(s1)
        distance = distance_to_racetrack(s1)
        cas = calibrated_airspeed(s1.z, airspeed_3d(s1, p))
        y = jnp.stack([
            s1.target_altitude - s1.z, distance, wrap_angle(s1.psi - tangent),
            cas - hold.holding_cap(s1.target_altitude, p),
        ])  # fmt: skip
        x1 = jnp.stack([jnp.asarray(getattr(s1, f), x.dtype) for f in FIELDS])
        return x1, cost, y, jnp.stack([s1.z, distance]), (s1.z - p.min_alt,)

    def band(floor, tol, absolute=True):
        return Hinge(1.0 / float(floor) ** 2, absolute, float(tol), power)

    power = int(p.tracking_exponent)
    hinges = (
        band(p.e_floor_altitude, p.e_tol_altitude),
        band(p.e_floor_path, p.e_tol_path, absolute=False),
        band(p.e_floor_heading, p.e_tol_heading),
        band(p.speed_band, 0.0, absolute=False),
    )

    def held(s):
        """The throttle, pitch and bank where they are."""
        trim = env.trim_action(s, p)
        return trim.at[2].set(s.phi / BANK_DEMAND_MAX)

    return TaskModel(
        nx=len(FIELDS), nu=3, step=step,
        state_x=lambda s: jnp.stack([jnp.asarray(getattr(s, f)) for f in FIELDS]),
        data=lambda s: (s, _price(s, p)),
        hold=held,
        tracked=lambda s: jnp.stack([s.z, distance_to_racetrack(s)]),
        resolution=(0.3048, 1.0),  # the altimeter's foot; a metre of path
        hinges=hinges,
        replay_cost=lambda s, s1, r: -r + _price(s, p) * _energy_spent(s, s1, p),
    )  # fmt: skip


def make_hold_mpc(env, plan, stages: int = 15, block: int = 4) -> Oracle:
    """The shared Oracle on ``hold_model``: moves held ``block`` steps, a plan
    of ``stages`` moves, a re-plan every block. The horizon file's protocol
    horizon (T_c 1 step, P 439) is left as it is; this planner is built with
    its own, as wind's observing MPC is."""
    from target_gym.oracles import controller

    load = controller.records.load_row

    def rows(kind, name):
        if name == NAME and kind == "oracle_horizons":
            return {"T_c_steps": block, "P": stages}
        if name == NAME and kind == "oracle_widths":
            return {"sites": {}}
        return load(kind, name)

    controller.records.load_row = rows
    try:
        return Oracle(env, plan, NAME, hold_model)
    finally:
        controller.records.load_row = load


class HoldMPC:
    """Receding-horizon single shooting on ``hold_model``: ``stages`` moves,
    each held ``block`` steps, chosen by L-BFGS-B in the moves' box to least
    charge (``objective``), warm started on the last plan one block on, cold
    at the held actuators. A step past the window's end costs nothing, so the
    plan shrinks with the window. ``step(obs, state)`` re-plans every block
    from ``state`` and returns the move in force. ``solves`` keeps each
    solve's (status, iterations, seconds).

    The solver minimises ``planned``: the charge plus ``suppress`` kg on each
    planned move's squared change from the one before, the first from the move
    in force (input move suppression, as DMC tunes it). The energy price makes
    speed and height nearly free to trade, so without it the plans swing from
    idle to full power and back (smithers, 2026-12-05)."""

    def __init__(self, env, plan, stages=15, block=4, maxiter=150, suppress=0.05):
        self.model = model = hold_model(env, plan)
        self.stages, self.block, self.maxiter = stages, block, maxiter
        end = int(plan.max_steps_in_episode)
        steps = jnp.arange(stages * block)

        def objective(z, s0):
            d = {"task": model.data(s0)}

            def charge(x, k):
                x1, cost, y, _, _ = model.step(d, x, z[k // block], k)
                paid = cost + hinge_costs(model.hinges, y)
                return x1, jnp.where(s0.time + k < end, paid, 0.0)

            return jnp.sum(jax.lax.scan(charge, model.state_x(s0), steps)[1])

        def planned(z, s0, held):
            changes = jnp.diff(jnp.concatenate([held[None], z]), axis=0)
            return objective(z, s0) + suppress * jnp.sum(changes**2)

        self.objective = jax.jit(objective)
        self.planned = jax.jit(planned)
        self._value_and_grad = jax.jit(jax.value_and_grad(planned))
        self.reset()

    def reset(self):
        self.z, self.move, self.solves, self._last = None, None, [], -1

    def _solve(self, state):
        import time

        import numpy as np
        from scipy.optimize import minimize

        start = time.perf_counter()
        if self.z is None:
            held = np.clip(np.asarray(self.model.hold(state), float), -1.0, 1.0)
            self.z = np.tile(held, (self.stages, 1))
        held = self.z[0] if self.move is None else self.move
        shape = self.z.shape
        dtype = jnp.asarray(state.z).dtype
        held = jnp.asarray(held, dtype)
        first = self.planned(jnp.asarray(self.z, dtype), state, held)
        scale = max(abs(float(first)), 1.0)

        def fun(flat):
            v, g = self._value_and_grad(
                jnp.asarray(flat.reshape(shape), dtype), state, held
            )
            return float(v) / scale, np.asarray(g, float).ravel() / scale

        res = minimize(
            fun, self.z.ravel(), jac=True, method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * self.z.size,
            options=dict(maxiter=self.maxiter, ftol=1e-10, gtol=1e-8, maxcor=30),
        )  # fmt: skip
        z = res.x.reshape(shape)
        self.move = z[0]
        self.z = np.concatenate([z[1:], z[-1:]])  # the next solve's start
        self.solves.append((int(res.status), int(res.nit), time.perf_counter() - start))

    def step(self, obs, state):
        t = int(state.time)
        if self.z is None or t % self.block == 0 or t < self._last:
            self._solve(state)
        self._last = t
        return self.move


#: How far the set-point planner may move the expert's set points: CAS under
#: the assigned speed, and the offset outside the pattern, inside its 0.75 NM
#: (1 389 m) path band.
SPEED_SPAN = 30.0 * 1852.0 / 3600.0
OFFSET_SPAN = 1200.0


def shaped(obs, u, p):
    """``obs`` as the expert reads it to fly the set points of move ``u`` in
    [-1, 1]^2: its assigned speed ``SPEED_SPAN (u0 + 1) / 2`` of CAS lower
    (index 22, a true airspeed), and the pattern ``OFFSET_SPAN (u1 + 1) / 2``
    outside, on concentric turns: the cross-track (18, positive outside) that
    much less and the curvature (20) of the wider turn."""
    under = 0.5 * (u[0] + 1.0) * SPEED_SPAN
    out = 0.5 * (u[1] + 1.0) * OFFSET_SPAN
    cas = calibrated_airspeed(obs[2], obs[22]) - under
    tas = scheduled_airspeed(obs[2], cas, p.target_mach)
    kappa = obs[20] / (1.0 + jnp.abs(obs[20]) * out)
    return obs.at[22].set(tas).at[18].set(obs[18] - out).at[20].set(kappa)


class SetpointMPC:
    """Receding-horizon planning of the expert's two set points
    (:func:`shaped`): ``stages`` moves, each held ``block`` steps, chosen by
    L-BFGS-B in their box to least charge on the closed loop, the expert on
    the shaped observation and the plant on the planner's params, each step
    charged as K8's replay charges it (``hold_model``'s ``replay_cost``:
    minus the reward plus the energy spent at the energy price). A step past
    the window's end costs nothing. Warm started on the last plan one block
    on, cold at no change (15 kt under, 600 m out is the box's middle, so the
    cold start is the box's corner (-1, -1)).

    ``step(obs, state)``: re-plans every block from ``state`` and the
    expert's memory, then returns the expert's action on ``obs`` shaped by the
    move in force. The expert reads the observation; the plan reads
    ``state``, the estimator's belief under ``ObservationOnly``."""

    def __init__(self, env, plan, stages=6, block=16, maxiter=50, expert=None):
        import target_gym as tg

        self.expert = tg.make_expert(NAME) if expert is None else expert
        self.p = p = plan.replace(continuing=False)
        self.model = hold_model(env, p)
        self.stages, self.block, self.maxiter = stages, block, maxiter
        end = int(p.max_steps_in_episode)
        steps = jnp.arange(stages * block)
        key = jax.random.PRNGKey(0)  # the plan's params draw no noise
        expert_step = self.expert.step

        def objective(z, s0, memory):
            # The plant's step without step_env's bookkeeping (readings of the
            # reward, the trip's restart): the physics, then the hold's terms,
            # which are what step_env charges (tested against it).
            def charge(carry, k):
                s, m = carry
                action, m = expert_step(m, shaped(env.get_obs(s, p), z[k // block], p))
                a = jnp.clip(action, -1.0, 1.0)
                s1, _ = compute_next_state_3d(
                    0.5 * (a[0] + 1.0), a[1] * PITCH_DEMAND_MAX, a[2] * BANK_DEMAND_MAX,
                    s, p, integration_method=env.integration_method, key=key,
                )  # fmt: skip
                s1 = jax.tree_util.tree_map(lambda a, b: a.astype(b.dtype), s1, s)
                paid = sum(hold.reward_terms(s1, p).values())
                paid = paid + _price(s, p) * _energy_spent(s, s1, p)
                return (s1, m), jnp.where(s0.time + k < end, paid, 0.0)

            return jnp.sum(jax.lax.scan(charge, (s0, memory), steps)[1])

        self.objective = jax.jit(objective)
        self._value_and_grad = jax.jit(jax.value_and_grad(objective))
        self.reset()

    def reset(self):
        self.z, self.move, self.solves, self._last = None, None, [], -1
        self.memory = self.expert.reset()

    def _solve(self, state):
        import time

        import numpy as np
        from scipy.optimize import minimize

        start = time.perf_counter()
        if self.z is None:
            self.z = -np.ones((self.stages, 2))
        shape, dtype = self.z.shape, jnp.asarray(state.z).dtype
        first = self.objective(jnp.asarray(self.z, dtype), state, self.memory)
        scale = max(abs(float(first)), 1.0)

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
        self.move = z[0]
        self.z = np.concatenate([z[1:], z[-1:]])
        self.solves.append((int(res.status), int(res.nit), time.perf_counter() - start))

    def step(self, obs, state):
        t = int(state.time)
        if self.z is None or t % self.block == 0 or t < self._last:
            if t < self._last:
                self.memory = self.expert.reset()
            self._solve(state)
        self._last = t
        move = jnp.asarray(self.move, jnp.asarray(obs).dtype)
        action, self.memory = self.expert.step(self.memory, shaped(obs, move, self.p))
        return action


def _known(state, obs):
    """What the observation gives exactly: the pattern and its level."""
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_radius=obs[13].astype(state.target_radius.dtype),
        target_heading=obs[14].astype(state.target_heading.dtype),
        target_half_leg=obs[21].astype(state.target_half_leg.dtype),
    )


#: Where the observation reads each flight field (``get_obs_racetrack``); the
#: position is relative to the pattern's centre, which the reset puts at 0.
_READ = {
    "x_dot": 0, "y_dot": 1, "z": 2, "z_dot": 3, "theta": 4, "theta_dot": 5,
    "phi": 6, "phi_dot": 7, "gamma": 8, "psi": 9, "x": 11, "y": 12, "power": 15,
    "stick": 16, "aileron": 17,
}  # fmt: skip


def observing_filter(env, params, plan):
    """The shared estimator on the hold, its belief started from the first
    observation. The reset draws the pattern's heading uniformly, so the
    reset's mean has a near-zero velocity, where the filter's linearisation of
    the track angle breaks (NaN on the first correction, 2026-12-05). The first
    observation reads every flight field; the gust and the roll integral start
    at the reset's 0, the pitch integral at the trim the stick shows, as the
    reset sets it."""
    from target_gym.base import FieldReading
    from target_gym.estimation import Belief, Estimator

    class HoldEstimator(Estimator):
        def reset(self, obs):
            mean = _known(self.prior.state, obs)
            read = {f: obs[i].astype(getattr(mean, f).dtype) for f, i in _READ.items()}
            mean = mean.replace(**read)
            mean = mean.replace(
                alpha=mean.theta - mean.gamma,
                pitch_integ=mean.stick / STICK_TRAVEL,
                roll_integ=jnp.zeros_like(mean.roll_integ),
                gust_x=jnp.zeros_like(mean.gust_x),
                gust_y=jnp.zeros_like(mean.gust_y),
                gust_z=jnp.zeros_like(mean.gust_z),
            )
            # No correction: the mean is the readings already, and correcting
            # it was ill-conditioned (NaN when compiled on JAX 0.11.2, seed 200
            # of the high hold). Each read field starts at its reading's
            # variance, the others at the prior's spread.
            read = {
                r.field: v for r, v in self._readings if isinstance(r, FieldReading)
            }
            prior = jnp.diag(self.prior.cov)
            spread = [
                jnp.asarray(read.get(f, prior[i]), prior.dtype)
                for i, f in enumerate(self.fields)
            ]
            return Belief(mean, jnp.diag(jnp.stack(spread)))

    return HoldEstimator(
        env, params, FILTERED, model=plan, known=_known,
        random_walk={f: GUST_WALK for f in ("gust_x", "gust_y", "gust_z")},
    )  # fmt: skip


def observation_only_mpc(env, params, plan, planner="setpoint", **kwargs):
    """The MPC on the observation (v1 item 5): the probe's line,
    :class:`SetpointMPC` (``planner="setpoint"``), or the direct planner
    :class:`HoldMPC` (``"direct"``), on ``plan``, the planner's params, fed the
    shared estimator's belief (``observing_filter``) in place of the true
    state. ``params`` is the run's own configuration, noise included, which
    the filter reads its noise from. A host policy: ``policy.reset()``, then
    ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly

    estimator = observing_filter(env, params, plan)
    build = SetpointMPC if planner == "setpoint" else HoldMPC
    return ObservationOnly(build(env, plan, **kwargs), estimator)
