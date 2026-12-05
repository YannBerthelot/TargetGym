"""The observation-only MPC of ``plane3d_racetrack``, on the shared solver.

A room probe (next five v1 tasks, 2026-12-05), the smallest planner the
shared solver runs for the 3D airframe, built by ``oracles.controller.Oracle``:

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

The solver holds each move ``block`` steps (4 s) and plans ``stages`` moves;
the Oracle re-plans every block. The estimator (``estimation.Estimator``)
filters the flight state, the inner loop's two integrals and the gust, and
reads the pattern off the observation (``_known``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from target_gym.oracles.controller import Oracle, TaskModel
from target_gym.oracles.shooting import Hinge
from target_gym.plane.dynamics import (
    BANK_DEMAND_MAX,
    PITCH_DEMAND_MAX,
    calibrated_airspeed,
    fuel_flow,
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


def _known(state, obs):
    """What the observation gives exactly: the pattern and its level."""
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_radius=obs[13].astype(state.target_radius.dtype),
        target_heading=obs[14].astype(state.target_heading.dtype),
        target_half_leg=obs[21].astype(state.target_half_leg.dtype),
    )


def observation_only_mpc(env, params, plan, **kwargs):
    """The MPC on the observation (v1 item 5): ``make_hold_mpc`` on ``plan``,
    the planner's params, fed the shared estimator's belief in place of the
    true state. ``params`` is the run's own configuration, noise included,
    which the filter reads its noise from. A host policy: ``policy.reset()``,
    then ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    estimator = Estimator(
        env, params, FILTERED, model=plan, known=_known,
        random_walk={f: GUST_WALK for f in ("gust_x", "gust_y", "gust_z")},
    )  # fmt: skip
    return ObservationOnly(make_hold_mpc(env, plan, **kwargs), estimator)
