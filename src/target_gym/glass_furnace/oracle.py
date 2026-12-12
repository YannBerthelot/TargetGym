"""The glass furnace's oracle (the MPC slot): the valve a planner with foresight fires.

The oracle is the problem definition solved (charter J3): the true plant, its true state
and the episode's future, here every walk innovation and event the episode's keys draw,
planned on the task's own reward through the env's own ``step_env`` and
``compute_reward_terms``, so no cost is written twice.

The reward is the fuel bill, plus the plates the cold end rejects for their defects,
plus the step's whole charged pull at the lost glass price when the canal is under its
target or the fining share under its pass mark. That last term is a step: losing a step
costs 416.88 EUR, nine times the step's whole fuel bill. The planner therefore states
it as what it is at any plan worth having, a limit on every step, fining >= pass and
canal >= target, and minimises the fuel and the rejected plates under them. It also
asks no more than the crown override's cap: a valve asked over the cap gets the cap,
and asking that cap's path itself gets the same valve, the same override integral and
so the same episode, so on the env's step this loses nothing, and it keeps the
override's min out of the problem's derivatives. A plan that
meets them pays exactly the reward's cost, and it is a local minimiser of the reward
itself: a small move either keeps every step and costs more by the KKT conditions, or
loses a step and pays its 416.88 EUR jump for a saving that vanishes with the move. The
limits are planned ``FINING_BACKOFF`` and ``CANAL_BACKOFF`` inside the marks, so a plan
still passes them when the runner replays it step by step.

The furnace runs on after the episode: the tasks are continuing, ended by a time limit
that no agent sees (docs/rl-protocol.md). So the plan does not end at the cut. Its last
knot is held for ``TAIL_HOURS`` more on the walks' mean path, under the same limits, and
the tail's fuel is charged in the plan's objective, though not in the cost the plan
reports, which is the episode's. Without a tail the plan closes the valve on its last
knot, whose fuel first moves the canal's fining 5.4 h later, and spends the fining the
furnace needs after the cut. With a tail whose fuel is free, the plan drops the knot
before the last and buys its fining back with that fuel (about 0.6 point of the room,
measured 2026-11-09). Charged for it, the plan pays for the fining it leaves: over the
episode's last day it spends 0.26 point of the room more than the cascade, which leaves
its furnace as it is (measured 2026-11-10).

The planner runs in the env's float32: under x64, ``jax.random.normal`` draws other walk
innovations from the same keys, so a float64 plan would be planned on another episode.

The move is the valve, held over knots of ``knot_hours`` (a control parametrisation;
the env's step is 120 s, so the plan is the best one held over its knots). The solver
is sequential quadratic programming (scipy's SLSQP) on exact Jacobians by forward
differentiation through the episode. Convergence is shown by a certificate the
solver does not grade itself: the KKT stationarity of the plan, from non-negative
multipliers on its active limits and bounds (``kkt``), and its worst violation.

On the registered plant it does not converge by that certificate (measured 2026-11-15 on
the plant with its defects, the five scenarios on seeds 100 to 104,
``data/oracle_ceilings/glass_furnace.json``): none of 51 solves did, a start from the
design valve and a restart from its plan on each seed, and a third start on one. On 24
of the 25 kept plans it reads 1 for want of an active limit: ``ACTIVE`` is under one
float32 step of the canal and headroom rows. Read with a band of 1e-4, the normal plans'
stationarity is 0.003 to 0.04 (``scripts/glass_room/plan_certificate.py``), still over
``KKT_TOL``. The plant is not smooth in the valve: the fining band has two ends
(``physical.fining_done``), the refiner's cooling loop clamps at zero and the blocks
release on a rise only, so the Jacobians jump. SLSQP stops on its own tolerance (46
solves, after 1 to 233 iterations) or at its cap of 300 (5). Past its best plan its
iterates wander, up to 8 EUR per step dearer and outside the limits, and what it returns
is, on every solve, no dearer than the cheapest iterate its log shows inside the limits.
A last iterate that loses glass is repaired: the knots cheapest to first order raised,
or every knot alike, whichever costs less, and the cheaper stands against the best
iterate that lost none. Four last iterates lost glass and were raised alike, by under
1e-6 kg/s. Of 25 restarts, 23 moved the replayed cost by 0.003 EUR per step or less and
two found 0.5 and 1.9. The plan is replayed and its replayed cost reported, an upper
bound on the ceiling, so the room from it is a lower bound. On every scenario and seed
it costs less than the reference ladder's kept rung, by 3.8 to 7.1 %, and it holds the
valve between 0.40 and 0.54 kg/s. On the plant without defects (measured 2026-11-10) the
iterates dropped the valve for a knot every 12 to 20 h, since a temperature move cost
nothing, and the last one mostly lost glass.

With an episode's ``seed`` (``benchmark.run_policy``'s keys for it), ``step`` plays the
plan made with full foresight.

Without one the oracle is shown no future draw. It plans on the walks' mean path from
the true state (the innovations unseen, the events known, since the state holds their
times), a new plan each knot, started from the rest of the plan in force. On that
forecast a limit on the fining is met in the plan and lost on the plant: with a plan a
day resting ``FINING_BACKOFF`` over the mark, the fining came out up to 0.023 under its
forecast and a tenth of the steps were lost (measured 2026-11-16,
docs/proposals/glass-furnace-room.md). So this planner prices the mark as the reward
does, in expectation: each planned step is charged, over its fuel and plates, the bill
of a lost step times the chance that the fining comes out under the mark, the
forecast's error taken as normal (ours) with the spread the model's own walks give at
that lead (``forecast_spread``: sampled paths from the state of the episode's first
plan, the valve held, on keys of the planner's own). The margin is then where one more
step toward the mark saves as much fuel as the glass it risks. The spread is read over
the fining's dead time and a knot and held past them (ours): what comes out later, a
later plan can still answer. The canal and the override's cap stay limits. Each new
plan is weighed against the rest of the plan in force, scored on the same state by the
same bill and the same rows: the new plan stands unless the plan in force loses no glass
and costs no more, and when the new plan loses glass, the plan in force goes on (the
owner's ruling of 2026-12-08: on pull_up seed 202 a rule that kept the plan in force
whenever a new plan missed any row, by about 1e-3, played one plan for the last 52 h
while its replay showed the fining under the mark).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import physical as P

#: The suite was solved on 4 h knots: 2 h knots cost twice and ran no better.
KNOT_HOURS = 4.0
#: Inside the pass mark (fining share) and the canal target (K): the planner's scan and
#: the runner's step-by-step replay round apart in float32, by up to 7e-5 of share and
#: 0.028 K of canal over an episode (measured 2026-11-10 on four kept plans, where a
#: 1e-3 K backoff let the runner lose 1 to 4 steps), so about three and two times that
#: (ours).
FINING_BACKOFF, CANAL_BACKOFF = 2e-4, 0.05
#: Limit rows' scale for the solver: fining shares to tenths, the canal in K, the
#: valve's headroom under the override in hundredths of a kg/s.
FINING_SCALE, CANAL_SCALE, HEADROOM_SCALE = 10.0, 0.1, 100.0
#: The objective's scale for the solver: SLSQP's first quasi-Newton step is the scaled
#: gradient itself, so the objective is scaled at each solve's start to move no knot by
#: more than this, kg/s (ours). On the fuel alone the gradient is 2.4 EUR per step per
#: kg/s on its largest knot and the scale comes to the hundredth the first ceilings ran
#: with. With the rejected plates it is 88 on a knot whose blocks are rising (normal,
#: seed 100, measured 2026-11-15, scripts/glass_room/oracle_scale.py): at a hundredth
#: the first steps threw the knots between the valve's minimum and 0.54 kg/s, and the
#: solve took three times the iterations to come back to the same plan.
FIRST_STEP = 0.025
#: A limit or bound within this of its edge counts as active in the certificate.
ACTIVE = 1e-6
#: SLSQP's cap, and its stop on the change in the objective, EUR per step, about
#: float32's resolution of a mean near 46 EUR; convergence is judged by the KKT
#: certificate, not by this.
MAX_ITER, FTOL = 400, 1e-6
#: Stationarity a converged float32 plan reaches (ours, float32 Jacobians).
KKT_TOL = 1e-3
#: The first-order repair of a last iterate that loses glass: at most this many rounds,
#: each aiming a lost row this far (scaled) past its limit, past the linearisation's
#: error (ours: one round sufficed on gas_lean 104, measured 2026-11-10).
REPAIR_ROUNDS, REPAIR_INSIDE = 5, 1e-3
#: Each lever's knot, in valve knots, in ``Plan.levers``'s order: the boost on the
#: valve's, the tilt and the cullet share on two (ours: they act on the batch and the
#: firing's shape, and cost the solve fewer variables). Levers are solved in shares of
#: their range, where 1 spans it, as the valve's kg/s spans half.
LEVER_KNOTS = (1, 2, 2)
#: Hours the last knot is held past the episode, under the limits, its fuel charged: the
#: fining's dead time (11.8 h, src/target_gym/reference/rows/glass_furnace.py) plus a knot, with a
#: margin (ours). Without a tail, the plans' end effect spans the last 24 h (measured
#: 2026-11-09). Industrial MPC predicts past its last move until the moves' effects have
#: settled (Qin and Badgwell 2003, p. 747); decision D4 lines out at the horizon's end.
TAIL_HOURS = 24.0
#: The fining's dead time, h (src/target_gym/reference/rows/glass_furnace.py, its step test).
DEAD_HOURS = 11.8
#: Sampled paths of the walks the forecast's spread is read from (ours): its estimate
#: is then within 6 % at one sigma, a quarter of a point of the fining's margin.
SPREAD_PATHS = 128


class Plan(NamedTuple):
    valve: np.ndarray  # kg/s asked, one per step
    knots: np.ndarray  # kg/s, one per knot
    cost: float  # EUR per step, the reward's mean cost on the planned rollout
    running: float  # EUR per step, its fuel and rejected plates
    tail_running: float  # EUR per tail step, the tail's fuel and plates as planned
    lost_steps: int  # steps the planned rollout loses
    status: int  # SLSQP's exit mode, 0 converged
    message: str
    iterations: int
    capped: bool  # the iteration cap was hit
    kkt: float  # stationarity, relative to the gradient
    violation: float  # worst limit violation, in the scaled rows
    active: int  # active limit rows
    how: str  # "final": SLSQP's last iterate; else how the plan played was had


#: A plan on the four levers: ``Plan``'s fields and ``levers``, (steps, 3), the boost
#: (W), tilt and cullet share asked per step (``LEVER_KNOTS``).
LeverPlan = NamedTuple(
    "LeverPlan", [*Plan.__annotations__.items(), ("levers", np.ndarray)]
)


def rollout(env, params, state, keys, valve, levers=None):
    """The env's episode from ``state`` under ``valve`` (kg/s per step) and ``levers``
    (per step the boost W, tilt and cullet share; None holds them at design), on the
    episode's step ``keys``: per step ``(cost, running, fining, canal, headroom)``, EUR
    (``running`` the step's running bill and the rejected plates, what a step that keeps
    both marks costs), the reward's own readings, and kg/s between the override's cap
    and the valve."""
    return _scan(env, params, state, keys, valve, levers)[1][:5]


def design_levers(params, n):
    """``n`` steps of the levers at design: the boost off, the tilt and cullet share at
    their design values."""
    one = jnp.stack(
        [jnp.zeros(()), jnp.asarray(params.tilt), jnp.asarray(params.cullet)]
    )
    return jnp.tile(one.astype(jnp.float32), (n, 1))


def _scan(env, params, state, keys, valve, levers=None):
    """``rollout``'s readings, what losing each step would add to its bill (EUR), and
    the state the rollout ends in."""
    if levers is None:
        levers = design_levers(params, valve.shape[0])

    def f(s, x):
        k, u, (b, t, c) = x
        hot = P.sensors(s.plant, params.grid, params.plant)["hot"]
        cap = s.limit + params.override_gain * (
            params.crown_high - params.override_margin - hot
        )  # the override's cap on this step (env_jax.override)
        a = E.to_action(u, params, boost=b, tilt=t, cullet=c)
        _, s1, r, _, _ = env.step_env(k, s, a, params)
        read = P.sensors(s1.plant, params.grid, params.plant)
        # The bill of a step that keeps both marks: its fuel, and the plates its
        # defects reject, by the env's own ``costs`` at the marks.
        plates = E.costs(
            0.0,
            params.canal_target,
            params.fining_pass,
            s1.pull,
            params,
            read["defects"],
        )["tracking"]
        run = E.compute_reward_terms(s1, params)["running"] + plates
        # The same step lost: its whole charged pull (a fining share of 0 is under
        # the mark), by the same ``costs``.
        whole = E.costs(0.0, params.canal_target, 0.0, s1.pull, params)["tracking"]
        headroom = jnp.maximum(cap, params.fuel_min) - u
        return s1, (-r, run, read["fining"], read["canal"], headroom, whole - plates)

    return jax.lax.scan(f, state, (keys, valve, levers))


def episode_keys(seed: int, n_steps: int):
    """``(reset key, step keys (n_steps, 2))`` that ``benchmark.run_policy`` runs
    seed ``seed`` on: ``benchmark.episode_keys`` for one episode, restated here
    so the oracle's fingerprint covers it (a test holds the two equal)."""
    k_reset, k_steps = jax.random.split(jax.random.PRNGKey(seed))
    return jax.random.split(k_reset, 1)[0], jax.random.split(k_steps, n_steps)


def chance_under(fining, mark, spread):
    """The chance that a fining share forecast at ``fining`` comes out under ``mark``,
    the forecast's error taken as normal with ``spread``."""
    return norm.cdf((mark - fining) / spread)


def forecast_spread(env, params, state, n_steps: int, paths: int = SPREAD_PATHS):
    """How far the fining share comes out from its forecast, at each of the next
    ``n_steps`` steps. The forecast is the walks' mean path from ``state`` with the
    valve held; the spread is the root mean square, over ``paths`` sampled paths of
    the walks, of what came out against it. The paths run on keys of the planner's
    own, which no episode is run on."""
    mean_p = params.replace(walk_sd=(0.0,) * len(E.WALKS))
    told_keys = jax.random.split(jax.random.PRNGKey(0), n_steps)
    own = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(0), 1), paths)
    path_keys = jax.vmap(lambda k: jax.random.split(k, n_steps))(own)

    def spread(s):
        valve, levers = jnp.full(n_steps, s.fuel), held_levers(s, n_steps)
        told = _scan(env, mean_p, s, told_keys, valve, levers)[1][2]
        came = jax.vmap(lambda ks: _scan(env, params, s, ks, valve, levers)[1][2])(
            path_keys
        )
        return jnp.sqrt(jnp.mean((came - told) ** 2, axis=0))

    return jax.jit(spread)(state)


def held_levers(state, n):
    """``n`` steps of the levers as ``state`` last applied them."""
    one = jnp.stack([state.boost, state.tilt, state.cullet]).astype(jnp.float32)
    return jnp.tile(one, (n, 1))


def lever_range(params):
    """(low, high), each (3,): the boost (W), tilt and cullet share's ranges."""
    p = params
    lo = np.array([0.0, -float(p.tilt_max), float(p.cullet_min)], np.float32)
    hi = np.array(
        [float(p.boost_max), float(p.tilt_max), float(p.cullet_max)], np.float32
    )
    return lo, hi


def kkt(grad, rows, jac, lo_gap, hi_gap):
    """Relative stationarity ``|grad - J_a' lam - mu_lo + mu_hi|_inf / |grad|_inf``
    with ``lam, mu >= 0`` on the active rows and bounds, by non-negative least
    squares, and the number of active rows."""
    from scipy.optimize import nnls

    a = rows <= ACTIVE
    n = grad.size
    cols = [jac[a].T, np.eye(n)[:, lo_gap <= ACTIVE], -np.eye(n)[:, hi_gap <= ACTIVE]]
    M = np.concatenate(cols, axis=1)
    if M.shape[1] == 0:
        res = grad
    else:
        x, _ = nnls(M, grad, maxiter=50 * M.shape[1])
        res = grad - M @ x
    scale = max(float(np.max(np.abs(grad))), 1e-12)
    return float(np.max(np.abs(res)) / scale), int(a.sum())


def solve(
    env, params, state, keys, knot_steps: int, start=None, max_iter=MAX_ITER, log=None,
    tail_hours=TAIL_HOURS, charge_tail=True, fining_spread=None, levers=False,
    rival=None,
):  # fmt: skip
    """The plan from ``state`` over the steps ``keys`` cover, one valve per
    ``knot_steps`` and, with ``levers``, the boost, tilt and cullet share on their own
    knots (``LEVER_KNOTS``; else held where the state has them), its last knots held
    ``tail_hours`` past them on the walks' mean path, under the limits, the tail's bill
    charged in the objective unless ``charge_tail`` is False; ``start`` the valve's
    knots to start from, or ``(valve per step, levers per step)`` to sample them from
    (the state's own if None);
    ``log(iteration, knots, objective, worst row)`` called after each iteration if
    given. The objective is the fuel bill over the episode and the tail, per episode
    step; the plan's ``cost`` is the episode's alone.

    ``rival``, ``(valve per step, levers per step or None)``, is the rest of the plan in
    force, scored as the plan is. It is returned instead, ``how`` "the plan in force
    kept", when the plan loses glass or when it loses none and costs no more.

    With ``fining_spread`` (share, one per step of lead, its last value held past its
    end and through the tail, ``FINING_BACKOFF`` at least) the fining mark is priced and
    not limited: each step is charged, over its fuel and plates, what losing it would
    add times its ``chance_under`` the mark. The plan's ``cost`` and ``running`` stay
    the env's, without that charge.
    """
    from scipy.optimize import linprog, minimize

    n = int(keys.shape[0])
    k = -(-n // knot_steps)
    p, st = params, state
    spans = [knot_steps * m for m in LEVER_KNOTS] if levers else []
    sizes = [k] + [-(-n // w) for w in spans]
    cut = np.cumsum(sizes)[:-1]
    lv_lo, lv_hi = lever_range(p)
    lo = np.concatenate(
        [np.full(k, float(p.fuel_min))] + [np.zeros(m) for m in sizes[1:]]
    )
    hi = np.concatenate(
        [np.full(k, float(p.fuel_max))] + [np.ones(m) for m in sizes[1:]]
    )
    held = held_levers(st, n)
    n_tail = int(round(tail_hours * 3600.0 / float(p.delta_t)))
    tail_p = p.replace(walk_sd=(0.0,) * len(E.WALKS))
    tail_keys = jax.random.split(jax.random.PRNGKey(0), n_tail)
    priced = fining_spread is not None
    if priced:
        lead = np.minimum(np.arange(n + n_tail), len(fining_spread) - 1)
        sd = np.maximum(np.asarray(fining_spread, np.float32)[lead], FINING_BACKOFF)
    m = (1 if priced else 2) * (n + n_tail)  # the rows a step losing glass breaks

    def valve(z):
        return jnp.repeat(z[:k], knot_steps)[:n]

    def lever_path(z):
        if not levers:
            return held
        parts = jnp.split(z, cut)[1:]
        shares = [jnp.repeat(q, w)[:n] for q, w in zip(parts, spans)]
        return jnp.asarray(lv_lo) + jnp.stack(shares, 1) * jnp.asarray(lv_hi - lv_lo)

    def judged(u, path):  # a plan's valve and levers per step
        end, (cost, run, fining, canal, headroom, at_risk) = _scan(
            env, p, st, keys, u, path
        )
        run_t = jnp.zeros(1)
        if n_tail:
            _, (_, run_t, f_t, c_t, h_t, r_t) = _scan(
                env, tail_p, end, tail_keys, jnp.full(n_tail, u[-1]),
                jnp.tile(path[-1], (n_tail, 1)),
            )  # fmt: skip
            fining, canal, headroom, at_risk = (jnp.concatenate(v) for v in (
                (fining, f_t), (canal, c_t), (headroom, h_t), (at_risk, r_t)))  # fmt: skip
        rows = [
            CANAL_SCALE * (canal - p.canal_target - CANAL_BACKOFF),
            HEADROOM_SCALE * headroom,
        ]
        spent, spent_t = jnp.sum(run), jnp.sum(run_t)
        if priced:
            risk = at_risk * chance_under(fining, p.fining_pass, sd)
            spent, spent_t = spent + jnp.sum(risk[:n]), spent_t + jnp.sum(risk[n:])
        else:
            rows.insert(0, FINING_SCALE * (fining - p.fining_pass - FINING_BACKOFF))
        lost = (fining[:n] < p.fining_pass) | (canal[:n] < p.canal_target)
        return (
            (spent + (spent_t if charge_tail else 0.0)) / n,
            jnp.concatenate(rows),
            jnp.mean(cost),
            jnp.sum(lost),
            jnp.mean(run),
            jnp.mean(run_t),
        )

    def outs(z):
        return judged(valve(z), lever_path(z))

    value = jax.jit(outs)
    jac = jax.jit(jax.jacfwd(lambda z: outs(z)[:2]))
    cache: dict = {}

    def at(z, deriv):
        key = (z.tobytes(), deriv)
        if key not in cache:
            zz = jnp.asarray(z)
            cache[key] = [np.asarray(v, float) for v in
                          (jac(zz) if deriv else value(zz)[:2])]  # fmt: skip
        return cache[key]

    if isinstance(start, tuple):  # per-step paths: sample each knot's first step
        u_path, l_path = (np.asarray(v) for v in start)
        # Each knot's first step (a name of its own: ``at`` scores the knots).
        firsts = lambda w, m: np.minimum(np.arange(m) * w, len(u_path) - 1)  # noqa: E731
        z0 = [u_path[firsts(knot_steps, k)]]
        shares = (l_path - lv_lo) / (lv_hi - lv_lo)
        z0 += [
            shares[firsts(w, m), i] for i, (w, m) in enumerate(zip(spans, sizes[1:]))
        ]
        z0 = np.concatenate(z0)
    else:
        u0 = np.full(k, float(state.fuel)) if start is None else np.asarray(start)
        now = (np.asarray(held[0]) - lv_lo) / (lv_hi - lv_lo)
        z0 = np.concatenate(
            [u0] + [np.full(m, now[i]) for i, m in enumerate(sizes[1:])]
        )
    z0 = np.clip(z0, lo, hi)
    scale = FIRST_STEP / max(float(np.max(np.abs(at(z0, True)[0]))), 1e-12)
    count = [0]

    best = {}

    def keeps(rows):  # no step of the episode or the tail loses glass
        return bool(np.all(rows[:m] >= 0.0))

    def progress(z):
        count[0] += 1
        f, rows = at(z, False)
        if keeps(rows) and f < best.get("f", np.inf):
            best.update(f=f, z=np.clip(z, lo, hi))
        if log is not None:
            log(count[0], z, float(f), float(rows.min()))

    res = minimize(
        lambda z: scale * at(z, False)[0], z0,
        method="SLSQP", jac=lambda z: scale * at(z, True)[0],
        bounds=list(zip(lo, hi)),
        constraints=[{"type": "ineq", "fun": lambda z: at(z, False)[1],
                      "jac": lambda z: at(z, True)[1]}],
        options={"maxiter": max_iter, "ftol": FTOL * scale}, callback=progress,
    )  # fmt: skip
    z, how = np.clip(res.x, lo, hi), "final"
    if not keeps(at(z, False)[1]):
        # The last iterate loses glass. Two repairs, and the cheaper kept: the raise of the
        # knots cheapest to first order that lifts every limit row a little past its
        # limit, from the Jacobians, repeated from there; and the least raise of every
        # knot alike, by bisection. The cheaper stands against the best iterate that
        # lost none.
        lifted = z
        for _ in range(REPAIR_ROUNDS):
            rows = at(lifted, False)[1][:m]
            if np.all(rows >= 0.0):
                break
            g, J = at(lifted, True)
            moved = np.abs(J[:m]).max(axis=1) > 0.0  # rows no knot reaches stay as are
            need = np.where(rows < 0.0, REPAIR_INSIDE - rows, -rows)[moved]
            # The valve's knots are raised; the levers stay where the iterate has them.
            room = [(0.0, h - v) if i < k else (0.0, 0.0)
                    for i, (v, h) in enumerate(zip(lifted, hi))]  # fmt: skip
            lp = linprog(g, A_ub=-J[:m][moved], b_ub=-need, method="highs",
                         bounds=room)  # fmt: skip
            if lp.status != 0:
                break
            lifted = np.clip(lifted + lp.x, lo, hi)
        repairs = [(lifted, "raised at least cost to first order")]

        def raised(d):
            return np.clip(z + d * (np.arange(z.size) < k), lo, hi)

        a, b = 0.0, float(p.fuel_max - p.fuel_min)
        if keeps(at(raised(b), False)[1]):
            for _ in range(30):
                mid = 0.5 * (a + b)
                a, b = (a, mid) if keeps(at(raised(mid), False)[1]) else (mid, b)
            repairs.append((raised(b), f"raised alike by {b:.2e} kg/s"))
        for fixed, step in repairs:
            f, rows = at(fixed, False)
            if keeps(rows) and f < best.get("f", np.inf):
                best.update(f=f, z=fixed)
                how = f"final iterate {step}"
        if how == "final" and "z" in best:
            how = "best iterate that lost no glass"
        z = best.get("z", z)
    f_z, rows, cost, lost, run, run_t = (
        np.asarray(v, float) for v in value(jnp.asarray(z))
    )
    g, J = at(z, True)
    stat, active = kkt(g, rows, J, z - lo, hi - z)
    u, path = valve(jnp.asarray(z)), lever_path(jnp.asarray(z))
    if rival is not None:
        # The plan in force, on the same bill and the same rows (``keeps``, so the two
        # checks agree): it goes on if the plan loses glass, or if it loses none and
        # costs no more.
        u_r = jnp.asarray(rival[0])[:n]
        path_r = held if rival[1] is None else jnp.asarray(rival[1])[:n]
        f_r, rows_r, *rest_r = (
            np.asarray(v, float) for v in jax.jit(judged)(u_r, path_r)
        )
        if not keeps(rows) or (keeps(rows_r) and float(f_r) <= float(f_z)):
            u, path, rows, how = u_r, path_r, rows_r, "the plan in force kept"
            cost, lost, run, run_t = rest_r
            z = np.asarray(u_r)[::knot_steps]
    made = dict(levers=np.asarray(path)) if levers else {}
    return (LeverPlan if levers else Plan)(
        valve=np.asarray(u), knots=np.asarray(z)[:k], cost=float(cost),
        running=float(run), tail_running=float(run_t), lost_steps=int(lost), status=int(res.status),
        message=str(res.message), iterations=int(res.nit),
        capped=int(res.nit) >= max_iter, kkt=stat,
        violation=float(max(0.0, -rows.min())), active=active, how=how, **made,
    )  # fmt: skip


class GlassOracle:
    """The registry's oracle: ``step(obs, state)`` reads the true state.

    With an episode's ``seed`` it plays the plan made with full foresight of it.
    Without one it is shown no future draw: it plans on the walks' mean path, a new
    plan each knot, the fining mark priced (the module's docstring). ``spread`` hands
    it the fining forecast's spread per step of lead; left out, it is read from the
    model at each episode's first plan, on ``paths`` sampled paths. ``kept`` counts
    the re-plans in which the plan in force went on.
    """

    oracle = True

    def __init__(
        self, env, params, seed=None, knot_hours=KNOT_HOURS, spread=None,
        paths=SPREAD_PATHS, levers=False,
    ):  # fmt: skip
        self.env, self.params, self.seed, self.levers = env, params, seed, levers
        hour = 3600.0 / float(params.delta_t)
        self.knot = max(1, int(round(knot_hours * hour)))
        #: Steps of lead the spread is read over: the fining's dead time and a knot.
        self.lead = int(round(DEAD_HOURS * hour)) + self.knot
        self.spread, self.paths = spread, paths
        self.plans: list[Plan] = []
        self.kept = 0
        self.reset()

    def reset(self):
        self._valve, self._t0, self._spread = None, 0, self.spread

    def _plan(self, state, t: int):
        n = int(self.params.max_steps_in_episode)
        if self.seed is not None:
            keys = episode_keys(self.seed, n)[1][t:]
            plan = solve(
                self.env, self.params, state, keys, self.knot, levers=self.levers
            )
        else:
            plan = self._without_foresight(state, t, n - t)
        self.plans.append(plan)
        self._valve, self._t0 = plan.valve, t

    def _without_foresight(self, state, t: int, n: int):
        """The plan from ``state`` over the ``n`` steps left, on the walks' mean path:
        no innovation, the events where the state has them."""
        if self._spread is None:
            self._spread = np.asarray(
                forecast_spread(self.env, self.params, state, self.lead, self.paths)
            )
        p = self.params.replace(walk_sd=(0.0,) * len(E.WALKS))
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        again = self._valve is not None and t - self._t0 == self.knot
        # The plan in force, less the knot just played: where the solve starts.
        last = self.plans[-1] if again else None
        if not again:
            rest = None
        elif self.levers:
            rest = (last.valve[self.knot :], last.levers[self.knot :])
        else:
            rest = last.knots[1:]
        rival = None
        if again:  # the plan in force, weighed against the new plan
            pad = lambda a: np.concatenate([a, np.repeat(a[-1:], n, 0)])[:n]  # noqa: E731
            path = pad(last.levers[self.knot :]) if self.levers else None
            rival = (pad(last.valve[self.knot :]), path)
        plan = solve(
            self.env, p, state, keys, self.knot, start=rest, fining_spread=self._spread,
            levers=self.levers, rival=rival,
        )  # fmt: skip
        self.kept += plan.how == "the plan in force kept"
        return plan

    def step(self, _obs, state):
        t = int(state.time)
        stale = self._valve is None or t < self._t0 or t - self._t0 >= len(self._valve)
        if stale or (self.seed is None and t - self._t0 >= self.knot):
            self._plan(state, t)
        i = t - self._t0
        levers = getattr(self.plans[-1], "levers", None)
        if levers is None:  # the valve alone, the levers at design
            a = E.to_action(self._valve[i], self.params)
        else:
            b, tilt, c = levers[i]
            a = E.to_action(self._valve[i], self.params, boost=b, tilt=tilt, cullet=c)
        return np.clip(np.asarray(a), -1.0, 1.0)


def make_glass_furnace_mpc(env, params, seed=None, **kwargs):
    """The oracle for one episode: with ``seed``, full foresight of it."""
    return GlassOracle(env, params, seed=seed, **kwargs)


# The observation-only MPC (v1 item 5): the line ``scripts/record_v1.py`` records as
# ``mpc``. It is the planner above without foresight, handed a particle filter's
# estimate in place of the true state, and run on the host.
#
# - The filter is 512 copies of the plant on paths of the walks of their own, started
#   from the task's reset law on a key no episode runs on, weighed on the crown, floor
#   and canal couples (1 K), the fining share and the defects, the batch line (0.5 m)
#   and the chromatograph's heating value (at its own scatter), and resampled under
#   half the effective count. It is told what the
#   controller knows exactly: the pull and cullet charged (observations 8 and 10), and a
#   planned pull change once the pull planned ahead (observation 9) announces it, its
#   start read off the ramp (``PullAnnouncement``). Before that no copy expects one. A
#   gas swing is never announced: each copy keeps the onset its reset drew, and the
#   readings weigh them, the chromatograph's most of all.
# - The planner gets the filter's weighted mean, a new plan each knot, the fining mark
#   priced at the spread of the filter's own copies on sampled paths of the walks (64
#   of them). It plans a gas swing only once most of the weight says it has started, at
#   their weighted onset (``planned_gas_onset``).
#
# Ours, all of it tuning: the particle counts, the couples' weights, the 0.5 rule on the
# gas onset. Measured 2026-12-05 to 12-07 on seeds 200 to 209 (4 h knots, 512
# particles): 1.18 % under the frozen cascade, 95 % interval 0.76 to 1.60 %, 4.3 to 7.3
# h an episode on one smithers lane.

#: An event that is not expected: its start, h, beyond any episode.
NEVER = 1.0e9
#: The filter's own key: no episode runs on it.
OWN = jax.random.fold_in(jax.random.PRNGKey(0), 2)
#: The chromatograph's heating value is weighed at the gas walk's spread over one of
#: its cycles, MJ/kg (ours, 2026-12-11): the copies' gas moves about that much between
#: two results, and weighed at its own 0.025 % the weights fell on one copy.
_GAS = E.GlassFurnaceParams()
_GAS_SD = _GAS.walk_sd[E.WALKS.index("gas")]  # of the heating value, per unit
_GAS_PHI2 = -math.expm1(-2.0 * E.GAS_CYCLE / (3600.0 * _GAS.walk_hours[0]))
GAS_WEIGHED = float(_GAS.plant.LHV) / 1.0e6 * _GAS_SD * math.sqrt(_GAS_PHI2)
#: Readings weighed, and the scatter each is weighed at (ours: 1 K a couple, the
#: fining scatter, 0.5 m on the batch line, ``GAS_WEIGHED`` on the chromatograph).
CHANNELS = np.array([0, 1, 2, 3, 4, 11, 12, 15])
SCATTER = np.array(
    [1.0, 1.0, 1.0, 1.0, E.FINING_SCATTER, 0.5, E.FINING_SCATTER, GAS_WEIGHED]
)
PULL, CULLET = E.WALKS.index("pull"), E.WALKS.index("cullet")
PARTICLES, PRICED = 512, 64
#: Roughening after a resample (Gordon, Salmond and Smith, IEE Proc. F 140, 1993,
#: section 4.2): each copy's gas onset jittered by a normal of sd ``ROUGHEN_K`` * (its
#: range over the copies) * N^(-1/``ROUGHEN_DIMS``), their K and d the five walks and the
#: onset; since 2026-12-12 each walk by one step of its own wander instead
#: (``roughened``). Without it the copies collapsed onto one history:
#: on pull_up seed 202 the fining estimate sat up to 0.0043 off with a spread of 1e-4;
#: replayed on the same readings, roughened, its daily rms error was 0.0004 to 0.0012
#: (the pilot's ruling, 2026-12-08; notes glass-seed202-trace-2026-12-08.md).
ROUGHEN_K, ROUGHEN_DIMS = 0.2, 6


class PullAnnouncement:
    """When a planned pull change starts, h, from the reading of the pull planned
    ``pull_notice_h`` ahead: ``planned_pull(hours + notice)``, which leaves the base
    pull only once the change is announced. Its share of the ramp then gives the
    start. ``update`` returns None until then."""

    def __init__(self, params):
        self.p, self.start = params, None

    def update(self, hours: float, planned_ahead: float):
        p = self.p
        size = float(p.pull_change)
        if self.start is None and size != 0.0:
            share = (float(planned_ahead) / float(p.pull) - 1.0) / size
            if share > 1e-5:  # float32's resolution of the reading, about 1e-6
                ahead = hours + float(p.pull_notice_h)
                self.start = ahead - min(share, 1.0) * float(p.pull_ramp_h)
        return self.start


def planned_gas_onset(onsets, logw, hours):
    """The gas swing's onset the planner plans on: the weighted mean onset of the
    copies whose swing has started by ``hours``, once they hold most of the weight;
    otherwise none (``NEVER``)."""
    w = jax.nn.softmax(logw)
    started = onsets <= hours
    share = jnp.sum(jnp.where(started, w, 0.0))
    mean = jnp.sum(jnp.where(started, w * onsets, 0.0)) / jnp.maximum(share, 1e-12)
    return jnp.where(share >= 0.5, mean, NEVER)


def roughened(states, key, n, window, before, wander):
    """``states``, ``n`` copies, after a resample: each walk jittered by ``wander``, one
    step of its own wander (none for a walk the readings tell exactly), and each gas
    onset by ``ROUGHEN_K`` times its range over the copies ``before`` the resample, kept
    in the reset law's ``window`` (h), where all the prior's mass is.

    Ours, on three traces. Sized on the copies' range, a walk the readings barely tell
    widened at each resample once the chromatograph made them come nearly every step:
    on gas_rich seed 200 the blanket's walk reached 40 of its spreads and one copy's
    plant went NaN, and every weight with it (2026-12-12). Sized on the range after the
    resample, a resample onto one heavy copy left no range, and its duplicates stayed
    alike (2026-12-11). No reading tells a future onset, so an onset's jitter sized on
    the copies' range alone widened that range at each resample until the window held
    it (the gas-swing trace, 2026-12-10)."""
    k_walk, k_onset = jax.random.split(key)
    shrink = ROUGHEN_K * n ** (-1.0 / ROUGHEN_DIMS)
    walk = states.walk
    walk = walk + wander * jax.random.normal(k_walk, walk.shape, walk.dtype)
    onset, span = states.events[:, 1], jnp.ptp(before.events[:, 1])
    onset = onset + shrink * span * jax.random.normal(k_onset, onset.shape, onset.dtype)
    onset = jnp.clip(onset, *window).astype(states.events.dtype)
    hold = states.event_until[:, 1] - states.events[:, 1]
    return states.replace(
        walk=walk.astype(states.walk.dtype),
        events=states.events.at[:, 1].set(onset),
        event_until=states.event_until.at[:, 1].set(onset + hold),
    )


class ReadingsFilter:
    """A particle filter on the plant itself under the scenario's ``params``. A carry
    is ``(particles, log weights, key)``; ``pull_start`` is what the readings have
    announced of a pull change (``NEVER`` before). After a resample the copies are
    roughened (``ROUGHEN_K``)."""

    def __init__(self, env, params, n=PARTICLES):
        self.env, self.p, self.n = env, params, n
        p, quiet = params, params.replace(sensor_noise_scale=0.0)
        # One step of each walk's own wander, none for those the readings tell exactly.
        told = jnp.zeros(len(E.WALKS), bool).at[PULL].set(True).at[CULLET].set(True)
        wander = jnp.where(told, 0.0, E._decay(p)[1])

        def told(states, y, pull_start, supply):  # what the controller knows exactly
            events = states.events.at[:, 0].set(pull_start)
            until = states.event_until.at[:, 0].set(pull_start + p.event_hold_h)
            states = states.replace(events=events, event_until=until)
            planned = jax.vmap(
                lambda s: E.planned_pull(E.event_hours(s.time, s, p), s, p)
            )(states)
            walk = states.walk.at[:, PULL].set(y[8] / planned - 1.0)
            # The silo's supply, read off its level and the draw (``ReadingsMPC``).
            walk = walk.at[:, CULLET].set(supply / y[8] - p.cullet)
            full = lambda v: jnp.full(n, v, jnp.float32)  # noqa: E731
            return states.replace(
                walk=walk, pull=full(y[8]), cullet=full(y[10]), silo=full(1000.0 * y[14]),
                supplied=full(supply), drawn=full(y[10] * y[8]),
            )  # fmt: skip

        def weigh(states, logw, key, y):
            read = jax.vmap(lambda s: env.get_obs(s, quiet))(states)
            miss = (y[CHANNELS] - read[:, CHANNELS]) / SCATTER
            logw = logw - 0.5 * jnp.sum(miss**2, axis=1)
            w = jax.nn.softmax(logw)
            count = 1.0 / jnp.sum(w**2)
            key, k_pick = jax.random.split(key)
            at = (jax.random.uniform(k_pick) + jnp.arange(n)) / n
            pick = jnp.clip(jnp.searchsorted(jnp.cumsum(w), at), 0, n - 1)
            again = count < n / 2
            key, k_rough = jax.random.split(key)
            picked = jax.tree.map(lambda a: a[pick], states)
            window = p.pull_change_window_h
            picked = roughened(picked, k_rough, n, window, states, wander)
            states = jax.tree.map(lambda a, b: jnp.where(again, a, b), picked, states)
            return (states, jnp.where(again, jnp.zeros(n), logw), key), count

        def start(key, y, pull_start, supply):
            k_reset, key = jax.random.split(key)
            reset = lambda k: env.reset_env(k, p)[1]  # noqa: E731
            states = jax.vmap(reset)(jax.random.split(k_reset, n))
            states = told(states, y, pull_start, supply)
            return weigh(states, jnp.zeros(n), key, y)[0]

        def step(carry, action, y, pull_start, supply):
            states, logw, key = carry
            key, k_step = jax.random.split(key)
            one = lambda k, s: env.step_env(k, s, action, p)[1]  # noqa: E731
            states = jax.vmap(one)(jax.random.split(k_step, n), states)
            return weigh(told(states, y, pull_start, supply), logw, key, y)

        def averaged(carry, hours):  # one state: the weighted mean, gas onset planned
            states, logw, _ = carry
            w = jax.nn.softmax(logw)
            mean = lambda a: jnp.tensordot(w, a, 1).astype(a.dtype)  # noqa: E731
            whole = lambda a: jnp.issubdtype(a.dtype, jnp.floating)  # noqa: E731
            out = jax.tree.map(lambda a: mean(a) if whole(a) else a[0], states)
            onset = planned_gas_onset(states.events[:, 1], logw, hours)
            return out.replace(
                events=out.events.at[1].set(onset),
                event_until=out.event_until.at[1].set(onset + p.event_hold_h),
            )

        def shown(carry, key, k):  # k copies drawn by weight
            states, logw, _ = carry
            at = (jax.random.uniform(key) + jnp.arange(k)) / k
            pick = jnp.searchsorted(jnp.cumsum(jax.nn.softmax(logw)), at)
            return jax.tree.map(lambda a: a[jnp.clip(pick, 0, n - 1)], states)

        self._start, self._step = jax.jit(start), jax.jit(step)
        self.averaged = jax.jit(averaged)
        self.shown = jax.jit(shown, static_argnums=2)

    def _supply(self, y, supply):
        """The silo's supply, kg/s: as read, or the design share's of the pull."""
        return jnp.float32(self.p.cullet) * y[8] if supply is None else supply

    def start(self, key, y, pull_start, supply=None):
        """The copies from the task's reset law, told what the controller knows."""
        return self._start(key, y, pull_start, self._supply(y, supply))

    def step(self, carry, asked, y, pull_start, supply=None):
        """One step of the copies under ``asked``, the valve (kg/s, the levers at
        design) or a whole raw action, then weighed on ``y``."""
        if jnp.ndim(asked) == 0:
            asked = E.to_action(asked, self.p)
        return self._step(carry, asked, y, pull_start, self._supply(y, supply))


class ReadingsPlanner(GlassOracle):
    """The library's planner on the filter's mean, pricing the spread of ``priced``
    of the filter's copies on sampled paths. ``carry`` is the filter's, set by the
    policy before each step."""

    def __init__(self, env, plan, filt, priced=PRICED, **kwargs):
        super().__init__(env, plan, **kwargs)
        self.filt, self.carry, lead = filt, None, self.lead
        mean_p = plan.replace(walk_sd=(0.0,) * len(E.WALKS))
        told_keys = jax.random.split(jax.random.PRNGKey(0), lead)

        def spread(some, state, key):
            valve, levers = jnp.full(lead, state.fuel), held_levers(state, lead)
            told = _scan(env, mean_p, state, told_keys, valve, levers)[1][2]
            keys = jax.vmap(lambda k: jax.random.split(k, lead))(
                jax.random.split(key, priced)
            )
            path = lambda s, ks: _scan(env, plan, s, ks, valve, levers)[1][2]  # noqa: E731
            return jnp.sqrt(jnp.mean((jax.vmap(path)(some, keys) - told) ** 2, 0))

        self.priced, self.price = priced, jax.jit(spread)

    def _without_foresight(self, state, t, n):
        key = jax.random.fold_in(self.carry[2], n)
        some = self.filt.shown(self.carry, key, self.priced)
        self._spread = np.asarray(self.price(some, state, jax.random.fold_in(key, 1)))
        return super()._without_foresight(state, t, n)


class ReadingsMPC:
    """The observation-only MPC as a host policy: the filter updated on each
    reading and the action last asked, the planner stepped on its mean. The silo's
    supply is read off its level's change and the draw (observations 14, 10 and 8)."""

    def __init__(self, env, params, plan, particles=PARTICLES, priced=PRICED, **kw):
        self.p, self.hour = params, float(params.delta_t) / 3600.0
        self.filt = ReadingsFilter(env, params, particles)
        kw.setdefault("levers", True)  # it plans all four
        self.planner = ReadingsPlanner(env, plan, self.filt, priced, **kw)
        self.reset()

    def reset(self):
        self.planner.reset()
        self.planner.plans, self.planner.kept = [], 0
        self.carry, self.asked, self.t, self.fewest = None, None, 0, np.inf
        self.pull = PullAnnouncement(self.p)
        self.silo = None

    def __call__(self, obs):
        y = jnp.asarray(obs, jnp.float32)
        hours = self.t * self.hour
        start = self.pull.update(hours, float(y[9]))
        known = jnp.float32(NEVER if start is None else start)
        drawn = float(y[10]) * float(y[8])
        if self.silo is None:  # no change read yet: the design share's supply
            supply = float(self.p.cullet) * float(y[8])
        else:
            supply = 1000.0 * (float(y[14]) - self.silo) / float(self.p.delta_t) + drawn
        self.silo, supply = float(y[14]), jnp.float32(max(supply, 0.0))
        if self.carry is None:
            self.carry = self.filt.start(OWN, y, known, supply)
        else:
            self.carry, count = self.filt.step(self.carry, self.asked, y, known, supply)
            self.fewest = min(self.fewest, float(count))
        self.planner.carry = self.carry
        n = len(self.planner.plans)
        a = self.planner.step(None, self.filt.averaged(self.carry, hours))
        if len(self.planner.plans) > n and len(self.planner.plans) % 6 == 0:
            jax.clear_caches()  # each plan compiles its own horizon
        self.asked = jnp.asarray(a, jnp.float32)
        self.t += 1
        return np.asarray(a, np.float32)


def observation_only_mpc(env, params, plan, **kwargs):
    """The line ``record_v1.py`` records as ``mpc``: ``params`` the scenario's
    configuration, noise included, which the filter runs; ``plan`` the planner's
    (``experts.mpc.plan_params``)."""
    return ReadingsMPC(env, params, plan, **kwargs)
