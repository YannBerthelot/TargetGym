"""The oracle (the MPC slot) for the cement kiln task, on the shared solver.

Kept apart from the expert (``experts.py``) so that each has a fingerprint of
its own (``provenance.oracle_fingerprint``). The planner problem, by the
smoothing protocol's inventory (docs/proposals/oracle-smoothing-protocol.md,
section 5.4), run by ``target_gym.oracles.controller.Oracle``:

- model: the env's own step, ``advance``, with the raw moves' clips removed
  and the moves bounded instead (T1), run in float64, which keeps the
  Arrhenius terms' derivatives finite; the raw-meal feed on its noise-free
  mean path, updated before the step as the env does;
- objective: the free-lime tracking term as (e / e_floor)^2, exact since
  e_tol = 0 and p = 2, and the running cost, linear in the fuel (T2);
- limits, elastic at the trip cost per unit (T3) and backed off by the
  noise's reach (K11, in the widths file): each cell below T_bz_max; the
  burning zone above T_bz_min, its max over the cells a conservative soft max
  (K2, K3; K5's width, in the widths file); and the discharge's free lime
  below lime_max;
- dropped guards (T4): the speed, gas-march and temperature guards, and the
  clip of the two fractions after the step: ``calcination_step`` keeps alpha a
  fraction by construction, and lime stays inside [0, 1] below the trip.

The trip's reset, which ``step_env`` evaluates on every step (the kiln's
4000-step profile march), drops out of a feasible plan with the trip. The
cold start holds the fuel and the speed where they are.
"""

import math

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from target_gym.cement_kiln.env import (
    FEED_OU_THETA,
    advance,
    clinker_rate,
    coal_cost_per_joule,
)
from target_gym.oracles.controller import Oracle, TaskModel, raw_of
from target_gym.oracles.shooting import Limit
from target_gym.reward import trip_cost
from target_gym.utils import ou_decay


def soft_max(values, width):
    """K2's max over a set, shifted by K3 so that it never overstates: the
    exact max at ``width`` = 0, with the width guarded (JAX FAQ)."""
    w = jnp.where(width > 0.0, width, 1.0)
    smooth = w * (logsumexp(values / w) - jnp.log(values.size))
    return jnp.where(width > 0.0, smooth, jnp.max(values))


def kiln_model(env, p) -> TaskModel:
    """The planner's problem on the money score (v1, owner 2026-12-05): each
    step's coal and its CO2 in EUR, which is what the score charges a step that
    stays under the day's free-lime limit; the limit itself (free lime less
    ``target_lime``, read from the solve's start) as a limit elastic at the
    off-spec clinker's value per assay resolution, so a plan that crosses it by
    one resolution pays what the score charges; the burning zone's two trips at
    the trip's cost per kelvin. The off-spec clinker itself, which the score
    charges on each step over the limit, is in each step's cost as the score
    has it: the limit guides the plan under it, and a window that starts over
    it pays what the score charges until it is under. The free-lime limit takes the place of the 5 %
    trip, far above any limit a window draws, and keeps its back-off (K11): both
    bound the same discharge free lime."""
    n = int(p.n_zones)
    # The deviation's mean per step, a plain float whatever the run's precision.
    decay = ou_decay(FEED_OU_THETA, float(p.delta_t), xp=math)
    fuel_eur, carbon_eur = coal_cost_per_joule(p)
    eur_per_kg = (fuel_eur + carbon_eur) * p.fuel_lhv
    clinker_t = clinker_rate(p.raw_meal_nominal, p) * p.delta_t / 1000.0
    off_spec_price = float(clinker_t * p.off_spec_value / p.precision_floor)

    def step(d, x, u, t):
        limit, deviation = d["task"]
        fuel = p.fuel_min + 0.5 * (u[0] + 1.0) * (p.fuel_max - p.fuel_min)  # T1
        rpm = p.rpm_min + 0.5 * (u[1] + 1.0) * (p.rpm_max - p.rpm_min)
        meal = p.raw_meal_nominal + deviation * decay ** (t + 1)
        x1 = advance(x, (fuel, rpm), meal, p, env.integration_method)
        lime, T_solid = x1[-1], x1[:n]
        # The score's off-spec clinker (``compute_reward_terms``): the clinker
        # made on a step that ends over the day's limit, at off_spec_value a
        # tonne, and off_spec_per_percent for each percent over. Charged as the
        # env charges it, so a plan from a window that starts over the limit
        # replays (K8). It has no gradient: the limit below steers the plan.
        over = lime - limit
        clinker = clinker_rate(meal, p) * p.delta_t / 1000.0
        per_t = jnp.where(over > 0.0, p.off_spec_value, 0.0) + (
            p.off_spec_per_percent * 100.0 * jnp.maximum(over, 0.0)
        )
        cost = fuel * p.delta_t * eur_per_kg + clinker * per_t
        y = jnp.concatenate([
            T_solid, jnp.stack([soft_max(T_solid, d["widths"][0]), lime - limit]),
        ])  # fmt: skip
        return x1, cost, y, lime[None], ()

    price = float(trip_cost(p))
    return TaskModel(
        nx=4 * n, nu=2, step=step,
        state_x=lambda s: jnp.concatenate([s.T_solid, s.T_wall, s.alpha, s.lime]),
        data=lambda s: (s.target_lime, s.raw_meal - p.raw_meal_nominal),
        hold=lambda s: jnp.stack([
            raw_of(s.fuel, p.fuel_min, p.fuel_max),
            raw_of(s.rpm, p.rpm_min, p.rpm_max),
        ]),
        tracked=lambda s: s.lime[-1:],
        resolution=(float(p.precision_floor),),
        limits=(Limit(hi=p.T_bz_max, price=price),) * n
        + (Limit(lo=p.T_bz_min, price=price), Limit(hi=0.0, price=off_spec_price)),
    )  # fmt: skip


def make_cement_kiln_mpc(env, params) -> Oracle:
    """Registry factory: the shared solver's oracle on ``kiln_model``."""
    return Oracle(env, params, "cement_kiln", kiln_model)


class Replanned:
    """``oracle`` solved every ``every`` steps, its plan's moves applied one a
    step in between (the record's coarsest re-plan, v1 owner 2026-12-05): the
    kiln's solid takes about 25 min to cross the kiln and the assay comes
    hourly, so a 5 min re-plan (10 steps) stays well inside both. ``solves``
    counts the solves. ``step(obs, state)`` as the oracle's. The record
    re-plans every step (``observation_only_mpc``)."""

    def __init__(self, oracle: Oracle, every: int):
        self.oracle, self.every = oracle, int(every)
        self.reset()

    def reset(self):
        self.oracle.reset()
        self.since, self.moves, self.solves = None, None, 0

    def step(self, obs, state):
        import numpy as np

        t = int(state.time)
        if self.since is None or t < self.since or t - self.since >= self.every:
            first = self.oracle.step(obs, state)
            # The oracle's plan, block by block (T_c steps each), for the steps
            # until the next solve.
            self.moves = np.asarray(self.oracle.shooting.moves(self.oracle._plan))
            self.since, self.solves = t, self.solves + 1
            return first
        i = min((t - self.since) // self.oracle.tc, len(self.moves) - 1)
        return np.clip(self.moves[i], -1.0, 1.0)


def _filter_env(env):
    """``env`` with its free-lime reading at the discharge zone by its index
    from the inlet (``n_zones - 1``), not ``-1``: the shared estimator reads a
    reading's ``field[index]`` with a non-negative index only."""
    import dataclasses

    n = int(env.default_params.n_zones)
    readings = tuple(
        dataclasses.replace(r, index=n + r.index)
        if getattr(r, "index", None) is not None and r.index < 0
        else r
        for r in env.readings
    )
    view = type(env)(env.integration_method)
    view.readings = readings
    return view


def observation_only_mpc(env, params, plan, every: int = 1):
    """The MPC on the observation (v1 item 5, the owner's reading of
    2026-11-28), the line ``scripts/record_v1.py`` records: the registry's
    planner (``kiln_model``) on ``plan``, re-planning every ``every`` steps
    (``Replanned``; every step as recorded, owner 2026-12-05: every 10 steps
    lost about 3 points of room on seeds 200 to 203), fed the shared estimator's belief in place of the true
    state (``estimation.ObservationOnly``). The filter estimates the 16-zone
    solid, lining, calcination and free-lime profiles, the exhaust and the
    feed from the hourly assay, both pyrometers, the exhaust couple and the
    weighfeeder (channels 0 to 4), and reads the day's limit exactly. The feed's
    innovation is its process noise. The plan does not stop at the window's
    end, so it never spends the kiln's heat for a step it cannot see: the
    window's edge charge prices that heat. A host policy: ``policy.reset()``,
    then ``policy(obs)``."""
    from target_gym.estimation import Estimator, ObservationOnly

    def known(state, obs):
        return state.replace(target_lime=obs[7] / 100.0)

    fields = ("T_solid", "T_wall", "alpha", "lime", "T_exhaust", "raw_meal")
    estimator = Estimator(
        _filter_env(env), params, fields, model=plan, channels=(0, 1, 2, 3, 4),
        known=known,
    )  # fmt: skip
    beyond = plan.replace(max_steps_in_episode=10**6)
    oracle = Oracle(env, beyond, "cement_kiln", kiln_model)
    return ObservationOnly(Replanned(oracle, every), estimator)
