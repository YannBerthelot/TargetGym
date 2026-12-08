"""The oracle (the MPC slot) for the compressor, on the shared solver.

Kept apart from the expert (``experts.py``) so that each has a fingerprint of
its own (``provenance.oracle_fingerprint``). The planner problem, by the
smoothing protocol's inventory (docs/proposals/oracle-smoothing-protocol.md,
section 5.4, and decision S10), run by
``target_gym.oracles.controller.Oracle``:

- model: the env's step restated (``compressor_step``) with its own
  functions: the commands' clips removed and the moves bounded (T1); each
  command within the travel its actuator covers over the hold (T1r): past
  it the drive or valve runs at full rate every substep, as at it, so the
  bound loses nothing and keeps the plan off the full-rate plateau, where a
  command changes nothing and IPOPT stalled; the corner left inside the
  reach smoothed by softplus at the K5 widths (T5,
  ``data/oracle_widths/compressor_surge.json``); the valve behind its
  positioner's dead time, as the env passes it (``history``): the state
  carries the commands still in the positioner; the consumers' deviation on
  its noise-free mean path, a^t times its measured value; their schedule at
  the ramp the episode's own schedule carries (``schedule_ramp``: 1, 5 or
  15 s by scenario), as the env reads it, not the params' (owner, 2026-11-23:
  the problem the oracle solves is the episode's);
- objective (version 3, charter Amendment 3): the recycle energy in kJ, and
  the header zone as a smooth hinge, the zone price per second past the band
  (T2);
- limit: the reference's control line, ``CONTROL_MARGIN`` right of the map's
  surge line in flow at speed, on every visited state, elastic at the trip
  cost per unit (T3). Read on the map, as the reference reads it, never on the
  machine's hidden line (owner, 2026-11-28: planned on the true line, the
  MPC tripped 19 of 20 approach episodes). The step's soft minimum of Phi is
  below every substep's by at most ``soft_min_temperature`` ln(substeps), and
  by exactly that on a steady step, so the bound is the line less that: a
  plant resting on the line meets it as the reference's does, and no substep
  falls more than 2.3e-3 in Phi (0.46 % of margin) under it;
- dropped guard: the characteristic's switch to its tangent past
  ``phi_join`` (T4, K9); every plan's substep Phi is checked against it.

The cold start holds the drive setpoint and the valve where they are.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import Partial as partial

from target_gym.compressor_surge.env import (
    KPA,
    N_DEMAND_BLOCKS,
    _substeps,
    characteristic,
    compute_velocity,
    consumer_flow,
    demand_opening,
    live_target,
    recycle_flow,
    schedule_ramp,
    scheduled_setpoint,
    suction_density,
)
from target_gym.integration import integrate_dynamics
from target_gym.oracles.controller import (
    Oracle,
    TaskModel,
    raw_of,
    softplus_clip,
    widths_row,
)
from target_gym.oracles.shooting import Limit
from target_gym.reward import trip_cost

#: The reference's anti-surge control line, in flow at speed over the map's
#: surge flow: about 10 % [C6], the low end of C1's 10 to 15 %, as
#: ``CONTROL_MARGIN`` of the reference's row, which this must equal
#: (tests/oracles/test_process_oracles.py).
CONTROL_MARGIN = 0.10

#: The zone hinge's softplus width, Pa (ours, the owner's pick of 2026-11-11):
#: a tenth of a kPa against the 1.2 kPa band, so the plan charges about 1e-4
#: of a zone step at the setpoint, where the env charges nothing; at 1 kPa it
#: charged half a step there and pulled the header onto the setpoint.
ZONE_WIDTH = 0.1 * KPA


def commands(p, u):
    """The drive setpoint and valve opening the raw move ``u`` commands,
    unclipped (T1: the move is bounded instead)."""
    return p.N_min + 0.5 * (u[0] + 1.0) * (p.N_max - p.N_min), 0.5 * (u[1] + 1.0)


def reach(p, x, u, steps):
    """T1r, rows >= 0: each command within the travel its actuator covers
    over ``steps`` held steps from where it stands (env.py:511, :514)."""
    N_cmd, x_cmd = commands(p, u)
    hold = steps * p.delta_t
    dN, dx = N_cmd - x[3], x_cmd - x[4]
    return jnp.stack([
        hold * p.drive_rate - dN, hold * p.drive_rate + dN,
        hold * p.valve_open_rate - dx, hold * p.valve_close_rate + dx,
    ])  # fmt: skip


def reach_scale(p, steps):
    """Half the span of each raw move's reach over ``steps`` held steps."""
    hold = steps * p.delta_t
    return (
        float(2.0 * hold * p.drive_rate / (p.N_max - p.N_min)),
        float(hold * (p.valve_open_rate + p.valve_close_rate)),
    )


def history(p) -> int:
    """How many past valve commands the positioner can still pass: those
    issued within ``valve_lag`` of a step ago. The env keeps more
    (``VALVE_HISTORY``), but the newest command issued at least ``valve_lag``
    before a substep's end is among these (env.py, ``delayed``)."""
    return math.ceil(float(p.valve_lag) / float(p.delta_t)) + 1


def compressor_step(env, p, x, u, t, task, widths, deltas=None):
    """One env step from ``x`` = (m_c, dp, N, N_ramp, x, the last ``history``
    valve commands, newest first) under the raw move ``u``: ``(x_next,
    phi_min, the substep Phis, the rate limits' arguments)``. ``widths`` are
    the drive's and the valve's (0.0 is the exact clip), and ``deltas[i, j]``
    is added to site i's output at substep j (K5's probe)."""
    _, demand, clock, drift, ramp, shift = task
    n, K = _substeps(env.integration_method), history(p)
    h, rho = p.delta_t / n, suction_density(p)
    N_cmd, x_cmd = commands(p, u)
    dev = drift * jnp.exp(-p.demand_theta * p.delta_t) ** t
    deltas = jnp.zeros((2, n)) if deltas is None else deltas
    # The positioner's queue, as the env's: the command at position i was
    # issued i steps before this one, and passes over a substep that starts
    # ``valve_lag`` or more after it, counted in whole substeps.
    cmds = jnp.concatenate([jnp.reshape(x_cmd, (1,)), x[5 : 5 + K]])
    age = jnp.arange(K + 1) * n
    lag = p.valve_lag / h - 0.5

    def delayed(j):
        ready = age + j >= lag
        return cmds[jnp.where(jnp.any(ready), jnp.argmax(ready), K)]

    def substep(carry, j):
        m_c, dp, N, N_ramp, xv = carry
        args = jnp.stack([N_cmd - N_ramp, delayed(j) - xv])
        r_N, lo_x, hi_x = (
            p.drive_rate * h,
            p.valve_close_rate * h,
            p.valve_open_rate * h,
        )
        N_ramp = N_ramp + softplus_clip(args[0], -r_N, r_N, widths[0]) + deltas[0, j]
        xv = xv + softplus_clip(args[1], -lo_x, hi_x, widths[1]) + deltas[1, j]
        velocity = partial(
            compute_velocity, action=None, N_ramp=N_ramp, x=xv, dev=dev,
            demand_levels=demand, params=p, ramp=ramp, shift=shift,
        )  # fmt: skip
        new, _ = integrate_dynamics(
            positions=jnp.stack([m_c, dp, N, (clock + t) * p.delta_t + j * h]),
            delta_t=h, method="rk4_1", compute_velocity=velocity,
        )  # fmt: skip
        phi = new[0] / (rho * p.A_c * p.U_r * new[2])
        return (new[0], new[1], new[2], N_ramp, xv), (phi, args)

    out, (phis, args) = jax.lax.scan(substep, tuple(x[:5]), jnp.arange(n))
    phi_min = -p.soft_min_temperature * jax.nn.logsumexp(-phis / p.soft_min_temperature)
    return jnp.concatenate([jnp.stack(out), cmds[:K]]), phi_min, phis, args


def control_line(env, p):
    """The limit's bound on the step's soft minimum of Phi: the map's control
    line, 2W (1 + ``CONTROL_MARGIN``), less the soft minimum's allowance on a
    steady step, ``soft_min_temperature`` ln(substeps)."""
    n = _substeps(env.integration_method)
    return 2.0 * p.W * (1.0 + CONTROL_MARGIN) - p.soft_min_temperature * math.log(n)


def compressor_model(env, p, zone_backoff: float = 0.0) -> TaskModel:
    """The planner problem; the zone's edge is planned ``zone_backoff`` Pa
    inside the band (K11 on the header, ``zone`` in the widths file)."""
    band = p.header_band - zone_backoff

    def step(d, x, u, t):
        w = d["widths"]  # in name order: drive_rate, valve_rate
        x1, phi_min, phis, _ = compressor_step(env, p, x, u, t, d["task"], (w[0], w[1]))
        setpoints, _, clock, _, _, _ = d["task"]
        target = scheduled_setpoint(setpoints, 0.0, (clock + t + 1) * p.delta_t, p)
        dp = x1[1]
        power = recycle_flow(dp, x1[4], p) * dp / suction_density(p)
        cost = p.energy_price * power * p.delta_t / 1000.0
        # Each side's hinge on its own (K2's abs, p_w(x) + p_w(-x)): softplus of
        # abs keeps abs's corner at the setpoint, where the plan holds, and
        # the solver stalled on it. Each side's slope is the zone price per
        # kPa past the band.
        e, w = target - dp, ZONE_WIDTH
        past = jax.nn.softplus((e - band) / w) + jax.nn.softplus((-e - band) / w)
        cost = cost + p.zone_price * p.delta_t * (w / KPA) * past
        # The map's control line, which reads no shift (``control_line``).
        y = jnp.stack([phi_min])
        return x1, cost, y, (dp / KPA)[None], p.phi_join - phis

    K = history(p)
    return TaskModel(
        nx=5 + K, nu=2, step=step,
        state_x=lambda s: jnp.concatenate(
            [jnp.stack([s.m_c, s.dp, s.N, s.N_ramp, s.x]), s.valve_cmds[:K]]
        ),
        data=lambda s: (
            s.setpoint_levels, s.demand_levels, s.block_clock, s.demand_dev,
            schedule_ramp(s, p), s.line_shift,
        ),
        hold=lambda s: jnp.stack([raw_of(s.N_ramp, p.N_min, p.N_max), raw_of(s.x, 0.0, 1.0)]),
        tracked=lambda s: (s.dp / KPA)[None],
        resolution=(float(p.precision_floor),),
        limits=(Limit(lo=control_line(env, p), price=float(trip_cost(p))),),
        move_rows=lambda x, u, steps: reach(p, x, u, steps),
        move_scale=lambda steps: reach_scale(p, steps),
    )  # fmt: skip


def make_compressor_surge_mpc(env, params) -> Oracle:
    """Registry factory: the shared solver's oracle on ``compressor_model``,
    its zone backed off by the widths file's measure."""
    zone = widths_row("compressor_surge")["zone"]
    build = functools.partial(compressor_model, zone_backoff=zone["backoff_kpa"] * KPA)
    return Oracle(env, params, "compressor_surge", build)


#: A step beyond any episode: in the controller's model no schedule switches.
_NEVER = 10**6
#: What the observation-only MPC's estimator tracks: the machine's states, the
#: consumers' deviation and their live level, the positioner's queue and the
#: lagging transmitters' readings.
OBSERVED_FIELDS = (
    "m_c", "dp", "N", "N_ramp", "x", "demand_dev", "demand_levels[0]",
    "valve_cmds", "sensor_history",
)  # fmt: skip
#: Header pressure, suction and consumers' flows, speed, its setpoint and the
#: valve (``get_obs``). The header setpoint is constant [C3], so the filter's
#: model holds it from the reset; the surge counter is a count.
OBSERVED_CHANNELS = (0, 1, 2, 3, 4, 5)


def as_seen(params):
    """``params`` as the controller models the plant: neither schedule's
    blocks ever switch, so its plan and its filter hold the consumers' opening
    and the header setpoint in force now. When and to what they switch is what
    no controller knows."""
    return params.replace(demand_block_steps=_NEVER, setpoint_block_steps=_NEVER)


def demand_walk(params) -> float:
    """The live demand level's random walk a step: the schedule's
    ``N_DEMAND_BLOCKS - 1`` switches, each the difference of two levels uniform
    over ``demand_range`` (variance w^2 / 6), spread over the episode's steps."""
    lo, hi = params.demand_range
    switches = N_DEMAND_BLOCKS - 1
    return math.sqrt(
        switches * (hi - lo) ** 2 / 6.0 / float(params.max_steps_in_episode)
    )


def compressor_estimator(env, params, plan):
    """The shared filter on the plant as the controller models it
    (``as_seen``): ``params`` is the scenario's, noise included, whose noise it
    reads; ``plan`` the planner's (``experts.mpc.plan_params``)."""
    from target_gym.estimation import Estimator

    return Estimator(
        env, params, OBSERVED_FIELDS, channels=OBSERVED_CHANNELS,
        model=as_seen(plan), random_walk={"demand_levels[0]": demand_walk(params)},
    )  # fmt: skip


def observation_only_mpc(env, params, plan):
    """The MPC on the true model that reads the observation only (v1 item 5),
    the line ``scripts/record_v1.py`` records: the registry's planner on the
    plant as the controller models it (``as_seen``), fed the shared estimator's
    belief (``estimation.ObservationOnly``). A host policy: ``policy.reset()``,
    then ``policy(obs)``."""
    from target_gym.estimation import ObservationOnly

    return ObservationOnly(
        make_compressor_surge_mpc(env, as_seen(plan)),
        compressor_estimator(env, params, plan),
    )


#: The reward terms the ceiling's solver keeps (``pc_gym.foresight``):
#: the recycle energy; ``zone``, ``surge`` and the trip are the margins.
CEILING_TERMS = ("energy",)

#: The rows of ``ceiling_margins``, in order.
CEILING_ROWS = ("zone_low", "zone_high", "surge", "drive_reach", "valve_reach")
#: The rows the stop rule holds on every seed's kept plan (owner, picker
#: 2026-11-25): the zone and the machine's line. The reach rows are a solver
#: aid (a command past the reach has no gradient), not a limit of the plant.
CEILING_HELD_ROWS = ("zone_low", "zone_high", "surge")
#: The ceiling's margins' units: 0.1 kPa of header pressure, 0.01 of Phi, and
#: one step's travel of an actuator (a reach).
ZONE_UNIT, PHI_UNIT = 0.1 * KPA, 0.01
#: What a reach row allows past the reach, in reaches: float32 rounding in
#: where an actuator stops is about 1e-4 of one.
REACH_SLACK = 0.01


def ceiling_margins(state, p):
    """The ceiling's margins (``pc_gym.foresight``), rows ``CEILING_ROWS``, and
    their price, a step outside the zone.

    - The header inside its zone, where ``zone`` charges nothing
      (``|target - dp| <= header_band``), in tenths of a kPa, backed off a
      tenth of one.
    - The plant on or right of its true surge line, Phi = 2W (1 +
      ``line_shift``), which the ceiling knows, as the step's soft
      minimum of Phi, which is below every substep's, in hundredths. A surge
      is a flow reversal, far left of the line; but left of the line the model
      has no rotating stall (PHYSICS.md, D1), so a plan there costs less than
      a machine would. The MPC's limit is the reference's control line on
      the map instead (``control_line``).
    - Each command inside its actuator's reach (the oracle's T1r, as a
      margin), in reaches. Past the reach the drive or the valve runs at full
      rate through the step, as at it, so the plan's cost does not see the
      command and its gradient is zero: the solver stalled there. The drive's
      command is read against where the drive stands after the step; the
      valve's, behind its dead time, against the command before it.
    """
    e = live_target(state, p) - state.dp
    zone = jnp.stack([p.header_band - e, p.header_band + e]) / ZONE_UNIT - 0.1
    surge = (state.phi_min - 2.0 * p.W * (1.0 + state.line_shift)) / PHI_UNIT
    N_cmd, _ = commands(p, state.actuator_held)
    drive = REACH_SLACK - jnp.abs(N_cmd - state.N_ramp) / (p.drive_rate * p.delta_t)
    move = state.valve_cmds[0] - state.valve_cmds[1]
    valve = (
        REACH_SLACK
        - jnp.maximum(move / (p.valve_open_rate * p.delta_t) - 1.0, 0.0)
        - jnp.maximum(-move / (p.valve_close_rate * p.delta_t) - 1.0, 0.0)
    )
    return (
        jnp.concatenate([zone, jnp.stack([surge, drive, valve])]),
        p.zone_price * p.delta_t,
    )


#: The ceiling's starts (owner, picker 2026-11-24, ruling A): the reference's
#: moves and the hold of its first move, each solved once. The ceiling is
#: converged when the two agree and sit near ``balance_floor``
#: (``pc_gym.foresight.ceiling_converged``).
CEILING_STARTS = ("hold", "reference")


def balance_floor(opening, p, shift=0.0) -> float:
    """The quasi-steady recycle energy, in the cost's kJ per step, for the
    demand trace ``opening`` on the machine ``shift``: the compressor on that
    machine's own surge line, Phi = 2W (1 + shift), at the speed whose head
    there is the header pressure, the consumers at that pressure, the recycle
    the rest; the cheapest pressure in the zone, step by step. No plan beats it
    by more than the plenum's storage across the zone (0.31 kg, about 0.06 kJ a
    step over a window)."""
    opening = np.asarray(opening, float)
    rho, area, tip = float(suction_density(p)), float(p.A_c), float(p.U_r)
    phi = 2.0 * float(p.W) * (1.0 + shift)
    psi = float(characteristic(phi, p, np, shift=shift))
    sp, band = float(p.header_setpoint), float(p.header_band)

    def power(dp):
        speed = np.sqrt(dp / (rho * tip**2 * psi))
        taken = np.asarray(consumer_flow(dp, opening, p, np))
        return np.maximum(rho * area * tip * speed * phi - taken, 0.0) * dp / rho / 1e3

    grid = np.linspace(sp - band, sp + band, 25)
    return float(np.min([power(d) for d in grid], axis=0).mean() * p.delta_t)


def floor_opening(state, p, tripped=None):
    """The consumers' opening the demand schedule sets after a step: what
    ``balance_floor`` reads, the same whatever the plan."""
    return demand_opening(
        state.demand_levels, state.block_clock * p.delta_t, state.demand_dev, p,
        ramp=schedule_ramp(state, p),
    )  # fmt: skip


def seed_floor(opening, p, state) -> float:
    """``balance_floor`` on the seed's machine, read off its reset ``state``."""
    return balance_floor(opening, p, shift=float(state.line_shift))


def ceiling_start(env, p, state, moves):
    """``moves`` ``(T, 2)``, raw, each clipped into the reach of the one
    before it, the first into the reach of where the actuators stand in
    ``state``: a start for the ceiling's solve. The plant runs it as it runs
    ``moves``, and every one of its commands has a gradient."""
    hold = float(p.delta_t)
    drive = 2.0 * float(p.drive_rate) * hold / float(p.N_max - p.N_min)
    up = np.array([drive, 2.0 * float(p.valve_open_rate) * hold])
    down = np.array([drive, 2.0 * float(p.valve_close_rate) * hold])
    last = np.asarray(env.initial_action(state, p), float)
    out = np.empty(np.shape(moves), float)
    for t, move in enumerate(np.clip(np.asarray(moves, float), -1.0, 1.0)):
        last = np.clip(move, last - down, last + up)
        out[t] = last
    return out
