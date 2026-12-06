"""Tune the process experts by their recipes, from single-run bump tests.

Run with ``uv run python scripts/tune_process_experts.py [--envs ...]
[--level 2] [--write] [--check]``. Without ``--write`` it prints each test and
the settings; ``--write`` stores them in ``src/target_gym/data/pid_gains.json``,
or that level's file (``--level``, the sensor noise it tunes on); ``--check``
scores the stored expert on the held-out seeds, which only report.

The recipes are docs/proposals/expert-protocols-process.md as amended by
expert-protocols-noise.md and industrial-fixes.md, written down in section 9 of
the first. In short, for each loop:

1. A test starts from a plant no expert holds: in manual at the rest its seed's
   target needs, or, where nobody can leave it in manual, under a fixed loop that
   no stored gain enters. So a run does not depend on what it replaces.
2. One run per training seed (100-109): hold for an episode, record a baseline,
   step, and read the step response through ``identification`` (N1 to N4), the
   loads off where the task has any. Tests read the instruments the expert has.
3. The model is the fit C5 picks, with the half sample of C4.
4. SIMC with tau_c = theta (C6, C7), then the filter and the gain (N5 to N7) on
   valves, whose dead band is 1 % of span. Pumps and drives have no sourced
   figure, so they keep SIMC's values. N7 stops at Kc,min = u_d / NB, ours: the
   noise a loop passes need not fall below the move its largest load takes.

Seeds 0-9 are scored and are never run here.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from target_gym import eval as E  # noqa: E402
from target_gym.experts.pid import Controller  # noqa: E402
from target_gym.identification import (  # noqa: E402
    DEAD_BAND,
    Instrument,
    Loop,
    Plant,
    noise_tune,
    pick_fit,
    rga,
    simc,
    single_run,
)
from target_gym.provenance import GAIN_LEVELS, gains_path  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402
from target_gym.scoring import ceiling  # noqa: E402

TRAIN = range(100, 110)
HELD_OUT = range(200, 210)
SOURCE = (
    "docs/proposals/expert-protocols-process.md, section 9: SIMC (Skogestad and "
    "Grimholt 2012) on single-run bump tests, seeds 100-109"
)
#: The sensor noise a run tunes on and the level it writes, set by ``--level``.
LEVEL = 1.0
#: Valve dead band on a raw action, which spans 2.
RAW_BAND = DEAD_BAND * 2.0
#: The steps of a test's hold before its baseline, and the length ``Plant`` keys
#: its noise on (section 9, R7). A bump test belongs to the recipe, so these do not
#: follow the task's episode. They are the lengths the recipes first ran on.
TEST_STEPS = {
    "first_order": 150,
    "cstr": 150,
    "ph_neutralization": 300,
    "four_tank": 1200,
    "distillation": 200,
    "unstable_cstr": 1200,
    "compressor_surge": 1200,
}
FREE = (-np.inf, np.inf)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _params(name, **changes):
    return REGISTRY[name].make_test_params(
        sensor_noise_scale=LEVEL, max_steps_in_episode=TEST_STEPS[name], **changes
    )


def manual(hold):
    """A loop in manual: ``hold(obs, xp)`` is the raw action, no memory."""
    return Controller(None, 0.0, lambda _p, s, obs, xp=jnp: (hold(obs, xp), s))


def read_loop(
    plant,
    name,
    mv,
    cv,
    du,
    window,
    inst,
    *,
    room,
    model="fopdt",
    seeds=None,
    loops=(),
    at=None,
    delay=None,
):
    """N1 to N4 and C4, C5 on one loop: a dict with the model and how it read.
    ``seeds`` are the plant's seed indices to test, by default all, ``loops``
    hold through the test where nobody holds the output (N1), ``at`` places the
    step in a plant's own cycle (``Plant.bump``) and ``delay`` is a datasheet's,
    held in place of the band's read."""
    seeds = range(plant.n_seeds) if seeds is None else seeds
    read = single_run(
        lambda d: [plant.bump(s, mv, cv, d, window, inst, loops, at) for s in seeds],
        du,
        room,
        inst,
        model,
        delay,
    )
    best, spread, explained = pick_fit(read.fits)
    out = {
        "k": best["k"],
        "tau1": best["tau" if model == "fopdt" else "tau2"],
        "theta": best["theta"] + inst.half_sample,
        "delay": best["theta"],
        "band": read.nb,
        "step": read.step,
        "bands": read.ratio,
        "spread": spread,
        "fit": float(np.median([f["fit"] for f in read.fits])),
        "tests": len(read.fits),
        "integrating": model != "fopdt",
    }
    print(
        f"  {name}: k {out['k']:.4g}, lag {out['tau1']:.4g}, theta {out['theta']:.4g};"
        f" band {out['band']:.3g}, step {out['step']:.3g} moves {out['bands']:.1f}"
        f" bands; spread {spread:.3g} (noise {explained:.3g}), fit"
        f" {out['fit']:.0f} %, {out['tests']} of {len(seeds)} tests"
    )
    return out


def rescaled(loop, per_unit):
    """``loop`` with its gain per MV unit, ``per_unit`` raw to the unit."""
    return {**loop, "k": loop["k"] * per_unit}


def tuned(loop, h, db=None, u_d=0.0, rule=None):
    """N5 to N7 on C6 and C7. ``db`` is the valve's dead band in the output's
    units, None on a pump or a drive. ``u_d`` is the move the largest load takes
    in those units, so Kc,min is ``u_d`` over the band. ``tau1`` None is an
    integrating loop. ``rule`` replaces C7 (``noise_tune``)."""
    out = noise_tune(
        loop["k"],
        None if loop["integrating"] else loop["tau1"],
        loop["theta"],
        loop["band"],
        h,
        db,
        u_d / loop["band"] if loop["band"] else 0.0,
        rule,
    )
    print(
        f"    Kc {out['Kc']:.4g}, Ti {out['Ti']:.4g}, Tf {out['Tf']:.3g},"
        f" tau_c {out['tau_c']:.4g}"
    )
    return out


def record(loop, out):
    """C10: what a store entry keeps of one loop's test."""
    kept = ("k", "tau1", "theta", "band", "step", "bands", "spread", "tests")
    return {
        **{k: round(float(loop[k]), 6) for k in kept},
        "tau_c": round(float(out.get("tau_c", loop["theta"])), 6),
    }


# ---------------------------------------------------------------------------
# The plants
# ---------------------------------------------------------------------------


def tune_first_order() -> dict:
    """The whole noise protocol on a lone valve, no load."""
    name = "first_order"
    spec, p = REGISTRY[name], _params(name)
    env = spec.make_env()
    # In manual at the target, from the plant's unit gain per raw of 2.
    rest = manual(lambda o, xp: xp.reshape(o[1] / 2.0, (1,)))
    plant = Plant(spec, p, [lambda o, s, q: o[0]], [(None, None)], controller=rest)
    inst = Instrument.of(env, p, "x")
    loop = read_loop(plant, "x on u", 0, 0, 0.1, 60, inst, room=plant.room(0))
    out = tuned(loop, inst.h, RAW_BAND)
    return {
        "Kp": out["Kc"],
        "Ki": out["Kc"] / out["Ti"],
        "Kd": 0.0,
        "Tf": out["Tf"],
        "noise_band": loop["band"],
        "model": {"x": record(loop, out)},
    }


def _cstr_hold(o, xp):
    """The raw action holding both of cstr's valves where the observation shows
    them (obs 2 and 3, read exactly): the reset puts the reactor at rest there."""
    return xp.stack([o[2] / 50.0 - 1.0, o[3] / 50.0 - 1.0])


#: cstr's placement grid, fixed before any run: the water valve's set point from
#: [S13]'s 95 % toward its top and down to 90 %, and the temperature's in tenths
#: of a kelvin (the thermometry's resolution) under the band's top, down to its
#: centre.
CSTR_VALVES = (0.99, 0.98, 0.95, 0.9)
#: The valve position loop's closed-loop time, as multiples of the 30 dead times
#: its source asks for at least [S13]. Its dead time is read off the noise band,
#: so a quieter plant reads a shorter one and gets a faster loop, which at half
#: the noise swings with the temperature loop (measured 2026-11-24). The recipe
#: slows it rung by rung until a set point keeps the band, as a loop that swings
#: with the one it watches is slowed; the last rung ships with the seeds it lost if
#: none does (C9). The project's own rule, a fixed step at every level (owner,
#: 2026-11-24).
CSTR_SLOWER = (1.0, 2.0, 4.0)


def _cstr_place(gains: dict) -> tuple:
    """``(under_top, valve, left_out, holds)`` by the owner's rule (2026-11-23):
    on the fixed grid, the cheapest setting at which no deciding training seed
    of the normal day leaves the band or trips. A seed that does so at every
    setting does not decide, and is returned by number. Where no setting holds,
    the one the fewest seeds leave, then the cheapest, with those seeds. The
    project's own function until the ladder's shared placement is merged."""
    from reference_ladder import Reference

    from target_gym.benchmark import episodes_of, run_policy, task_info
    from target_gym.pc_gym.cstr.experts import cstr_valve_position

    spec = REGISTRY["cstr"]
    env, p = spec.make_env(), spec.make_test_params(sensor_noise_scale=LEVEL)
    task = task_info("cstr", env, p, len(TRAIN))
    off = {"off": lambda s, q, t: jnp.abs(s.T - s.target_T) > q.T_band}
    tenths = range(1, round(float(p.T_band) / 0.1) + 1)
    cost, exits = {}, {}
    for valve in CSTR_VALVES:
        for under in (round(0.1 * k, 1) for k in tenths):
            law = cstr_valve_position(**gains, under_top=under, valve=valve, params=p)
            ro = run_policy(
                Reference("expert", law), env, p, task, seeds=tuple(TRAIN), record=off
            )
            eps = episodes_of(ro)
            cost[under, valve] = float(np.mean([e.cost.mean() for e in eps]))
            exits[under, valve] = np.asarray(ro["records"]["off"]).any(axis=1) | (
                np.array([bool(np.any(e.failed)) for e in eps])
            )
    left_out = np.all(list(exits.values()), axis=0)
    stays = [k for k in cost if not exits[k][~left_out].any()]
    holds = bool(stays) and not left_out.all()
    if holds:
        under, valve = min(stays, key=cost.get)
    else:
        under, valve = min(cost, key=lambda k: (exits[k].sum(), cost[k]))
        left_out = exits[under, valve]
    print(
        f"  {'placed' if holds else 'no set point keeps the band; least bad'}"
        f" {under} K under the band's top, valve at {valve};"
        f" cost {cost[under, valve]:.4f}; left out {left_out.sum()} seeds"
    )
    return under, valve, [int(TRAIN[i]) for i in np.flatnonzero(left_out)], holds


def tune_cstr() -> dict:
    """Valve position control [S13] (PHYSICS.md, sections 9, 10), in three steps.

    The temperature loop on the cooling water: in manual with both valves held
    where each seed's reset left them, the water at 80 % of its span so that a
    bump has room, the feed's temperature held at the middle of its day, then a
    water bump read for S1's 110 min of settling. The valve position loop on
    the feed: the same plant with that loop closed, a feed bump read on the
    water valve over three hours, and SIMC at the 30 dead times its source asks
    for. Then the two set points, placed on the scored plant; where none keeps
    the band the valve position loop is slowed (``CSTR_SLOWER``) and they are
    placed again."""
    from reference_ladder import VALVE_TAU_C, closed_loops

    from target_gym.experts.ladder import Pi
    from target_gym.identification import simc
    from target_gym.pc_gym.cstr.env import feed_at_rest, steady_state

    name = "cstr"
    nominal = _params(name)
    T_mid = float(sum(nominal.feed_T_range) / 2)
    # The feed's daily cycle is the plant's only load, so it stands still (R2).
    spec = REGISTRY[name]
    p = _params(name, feed_T_range=(T_mid, T_mid), valve_rest=0.8)
    env, dt = spec.make_env(), float(p.delta_t)
    cvs = [lambda o, s, q: o[0], lambda o, s, q: o[2] / 50.0 - 1.0]
    limits = [(None, float(p.T_trip)), (None, None)]
    plant = Plant(spec, p, cvs, limits, controller=manual(_cstr_hold))
    inst = Instrument.of(env, p, "T")
    # S1, Fig. 2: a 2 C setpoint step settled in 110 min.
    window = round(110.0 / dt)
    loop = read_loop(plant, "T on water", 0, 0, 0.1, window, inst, room=plant.room(0))
    # The largest load is the feed's day, as the water it moves at the setpoint
    # with the feed the test rests at.
    T_sp, span = float(p.T_setpoint), float(p.Fw_max - p.Fw_min)
    q = feed_at_rest(T_sp, T_mid, p.Fw_min + p.valve_rest * span, p)
    ends = [float(steady_state(T_sp, T_f, p, q)[2]) for T_f in nominal.feed_T_range]
    out = tuned(loop, inst.h, RAW_BAND, 2.0 * abs(ends[1] - ends[0]) / span)
    alpha = -float(np.expm1(-dt / out["Tf"])) if out["Tf"] else 1.0
    closed = Plant(
        spec,
        p,
        cvs,
        limits,
        controller=manual(_cstr_hold),
        actuate=closed_loops([Pi(0, out["Kc"], out["Ti"], alpha)], [0], dt),
        paired=True,
    )
    # The valve answers the feed through the closed temperature loop over about
    # an hour, so its test runs three (src/target_gym/reference/rows/cstr.py).
    valve = read_loop(
        closed,
        "valve on feed",
        1,
        1,
        0.1,
        round(180.0 / dt),
        Instrument(dt),
        room=closed.room(1),
    )
    for slower in CSTR_SLOWER:
        tau_c = slower * VALVE_TAU_C * valve["theta"]
        kv, tiv = simc(valve["k"], valve["tau1"], valve["theta"], tau_c)
        print(f"    Kv {kv:.4g}, Tiv {tiv:.4g}, tau_c {tau_c:.4g}")
        # The expert's error is T less its target, and the water cools: Kp is -Kc.
        gains = {
            "Kp": -out["Kc"],
            "Ti": out["Ti"],
            "Tf": out["Tf"],
            "Kv": kv,
            "Tiv": tiv,
        }
        under, valve_at, left_out, holds = _cstr_place(gains)
        if holds:
            break
    return {
        **gains,
        "under_top": under,
        "valve": valve_at,
        "model": {
            "T": record(loop, out),
            "valve": record(valve, {"tau_c": tau_c}),
            "placement": {"left_out": left_out, "holds": holds},
        },
    }


def tune_ph_neutralization() -> dict:
    """C5 asks for the steepest point of the curve, and the amendment places it:
    the buffer stream off, q2 = 0, the plant's lower limit."""
    from target_gym.pc_gym.ph_neutralization.experts import (
        TitrationCurve,
        reagent_demand,
    )

    name = "ph_neutralization"
    spec = REGISTRY[name]
    env, nominal = spec.make_env(), _params(name)
    p = _params(name, q2_nominal=float(nominal.q2_min), q2_noise_std=0.0)
    curve, lab = TitrationCurve.of(nominal), TitrationCurve.of(p)
    span = float(p.q3_max - p.q3_min)

    def rest(o, xp):
        # Stage 1 at the lab's demand for the operator's set point (the
        # observation shows the permit's centre, not it), at the metered
        # influent, the stage-2 trim shut.
        sp = xp.asarray(float(p.setpoint_pH))
        base = 2 * (reagent_demand(sp, lab, xp, o[6]) - p.q3_min) / span - 1
        return xp.stack([base, -xp.ones_like(base)])

    def demand(o, s, q):
        # The stage-1 probe, which the expert's base valve reads.
        return reagent_demand(o[4], curve, jnp, o[6])

    plant = Plant(spec, p, [demand], [(None, None)], controller=manual(rest))
    inst = Instrument.of(env, p, "pH_s1")
    raw_per_flow = 2 / span
    loop = read_loop(
        plant, "demand on q3", 0, 0, 0.1 * raw_per_flow, 120, inst, room=plant.room(0)
    )
    loop = rescaled(loop, raw_per_flow)
    target = float(p.setpoint_pH)
    # The largest load is the buffer's whole span of the demand at the target.
    u_d = abs(
        float(reagent_demand(target, curve, np))
        - float(reagent_demand(target, lab, np))
    )
    out = tuned(loop, inst.h, DEAD_BAND * span, u_d)
    return {
        "Kp": out["Kc"],
        "Ti": out["Ti"],
        "Tf": out["Tf"],
        "model": {"demand": record(loop, out)},
    }


def tune_four_tank() -> dict:
    """Steady gains and the RGA, then SIMC on each decoupled loop. Pumps, so no
    filter or gain from the noise band."""
    from target_gym.pc_gym.four_tank.experts import (
        four_tank_decoupled_pi,
        steady_voltages,
    )

    name = "four_tank"
    # The rig left alone (v5): no setpoint moves, extra outlet or cup.
    spec, p = (
        REGISTRY[name],
        _params(name, setpoint_step=0.0, leak_fraction=0.0, cup_volume=0.0),
    )
    env = spec.make_env()
    prm = four_tank_decoupled_pi(1.0, 1.0, 1.0, 1.0, np.eye(2), p).params
    raw_per_volt = 2 / float(p.v_max - p.v_min)

    def rest(o, xp):
        return (
            raw_per_volt * (xp.stack(steady_voltages(o[4], o[5], prm, xp)) - p.v_min)
            - 1
        )

    cvs = [lambda o, s, q: o[0], lambda o, s, q: o[1]]
    limits = [(None, None)] * 2
    plant = Plant(spec, p, cvs, limits, controller=manual(rest))
    inst = Instrument.of(env, p, "h1")

    # The steady-state gains: each pump stepped 0.3 V, the last 200 s of 2000.
    gains = []
    for s in range(plant.n_seeds):
        G = np.zeros((2, 2))
        for j in range(2):
            for i in range(2):
                b = plant.bump(s, j, i, 0.3 * raw_per_volt, 2000, inst)
                G[i, j] = b.dy[-200:].mean() / (b.step / raw_per_volt)
        gains.append(G)
    G = np.median(np.asarray(gains), axis=0)
    pairing = rga(G)
    D = np.linalg.solve(G, np.diag([G[0, 1], G[1, 0]]))
    print(f"  G(0) {np.round(G, 5).tolist()} m/V; RGA {np.round(pairing, 3).tolist()}")
    print(f"  decoupler {np.round(D, 4).tolist()}")

    # Each decoupled loop stepped in its own w: the MVs are v in D's coordinates.
    Dr, Di = D, np.linalg.inv(D)
    decoupled = Plant(
        spec,
        p,
        cvs,
        limits,
        controller=manual(rest),
        start=lambda a, _: a[:, -20:].mean(axis=1) @ Di.T,
        actuate=lambda u, y, m: (Dr @ u, m),
        mv_range=FREE,
    )
    # What the pumps allow: the nearer limit, through the decoupler's larger row.
    room = float(1 - np.abs(plant.u0).max()) / float(np.abs(D).sum(axis=1).max())
    out, loops = {}, {}
    for j, key in enumerate("12"):
        loop = read_loop(
            decoupled,
            f"h{key} on w{key}",
            j,
            j,
            0.3 * raw_per_volt,
            1500,
            inst,
            room=room,
        )
        loop = rescaled(loop, raw_per_volt)
        res = tuned(loop, inst.h)
        out[f"Kp_{key}"], out[f"Ti_{key}"] = res["Kc"], res["Ti"]
        loops[f"h{key}"] = record(loop, res)
    return {
        **out,
        "D11": D[0, 0],
        "D12": D[0, 1],
        "D21": D[1, 0],
        "D22": D[1, 1],
        "model": {**loops, "rga": round(float(pairing[0, 0]), 4)},
    }


#: The column's P loop on the tray while it is tested (ours, a commissioning
#: gain): nobody leaves a column in manual, and a fit reads the input it recorded,
#: so its value enters only as the input's shape. kmol/min per K.
COLUMN_HOLD = 0.16
#: Reflux and boilup at the published operating point (colamod.m).
COLUMN_REST = (2.70629, 3.20629)


def _column_gains(p, n=3000):
    """(yD, xB, T) on (L, V) at the nominal point, per kmol/min: the steady
    response with the feed and the sensors quiet, in float64, since float32 stalls
    a 194 min mode about 2e-4 short of rest."""
    from target_gym.pc_gym.distillation.env import tray_temperature

    try:  # JAX 0.10 removed the experimental one; JAX 0.6 has only that.
        from jax import enable_x64
    except ImportError:
        from jax.experimental import enable_x64

    spec = REGISTRY["distillation"]
    env = spec.make_env()
    quiet = spec.make_test_params(sensor_noise_scale=0.0, feed_step=0.0, zF_step=0.0)
    L0, V0 = COLUMN_REST

    def settle(L, V):
        _, state = env.reset_env(jax.random.PRNGKey(0), quiet)
        state = jax.tree_util.tree_map(
            lambda x: x.astype(float) if jnp.issubdtype(x.dtype, jnp.floating) else x,
            state.replace(zF=jnp.float32(quiet.zF_nominal)),
        )
        a = (
            2
            * (jnp.array([L, V]) - jnp.array([p.L_min, p.V_min]))
            / (jnp.array([p.L_max - p.L_min, p.V_max - p.V_min]))
            - 1
        )

        def body(s, _):
            return env.step_env(jax.random.PRNGKey(0), s, a, quiet)[1], None

        state, _ = jax.lax.scan(body, state, None, length=n)
        return jnp.array([state.x[-1], state.x[0], tray_temperature(state)])

    # Small enough to read the slope: at 0.002 the high-gain direction already
    # bends, and dyD/dL reads 0.74 for 0.88.
    d = 1e-4
    with enable_x64():
        run = jax.jit(settle)
        return np.stack(
            [
                (np.asarray(run(L0 + d, V0)) - np.asarray(run(L0 - d, V0))) / (2 * d),
                (np.asarray(run(L0, V0 + d)) - np.asarray(run(L0, V0 - d))) / (2 * d),
            ],
            axis=1,
        )


def tune_distillation() -> dict:
    """A tight temperature loop, then two analyser loops above it with it closed.
    The pairing is read first: yD on L, the tray on V, xB on the tray's setpoint."""
    name = "distillation"
    # The feed blended steady for the tests: the loads off, as on every task.
    spec, p = REGISTRY[name], _params(name, feed_step=0.0, zF_step=0.0)
    env = spec.make_env()
    dt = float(p.delta_t)
    L_span, V_span = float(p.L_max - p.L_min), float(p.V_max - p.V_min)
    per_L, per_V = 2 / L_span, 2 / V_span
    raw_L = lambda L: per_L * (L - p.L_min) - 1  # noqa: E731
    raw_V = lambda V: per_V * (V - p.V_min) - 1  # noqa: E731

    G = _column_gains(p)
    GT = G[[0, 2]]  # yD and the tray on L and V
    # With the tray closed, V follows L and the setpoint: dV = (dT - G_TL dL) / G_TV.
    closed_G = np.array(
        [[G[i, 0] - G[i, 1] * G[2, 0] / G[2, 1], G[i, 1] / G[2, 1]] for i in (0, 1)]
    )
    pairing = {
        "yD, xB on L, V": float(rga(G[:2])[0, 0]),
        "yD, T on L, V": float(rga(GT)[0, 0]),
        "yD, xB on L, T_sp": float(rga(closed_G)[0, 0]),
    }
    print(f"  steady gains {np.round(G, 4).tolist()}; RGA(1,1) {pairing}")

    def hold_step(_p, m, obs, xp=jnp):
        first = m[0] > 0
        T0 = xp.where(first, m[1], obs[6])
        L0 = xp.where(first, m[2], p.L_min + obs[2] * L_span)
        V0 = xp.where(first, m[3], p.V_min + obs[3] * V_span)
        V = V0 + COLUMN_HOLD * (T0 - obs[6])
        action = xp.stack([raw_L(L0), raw_V(xp.clip(V, p.V_min, p.V_max))])
        return action, (xp.ones_like(T0), T0, L0, V0)

    hold = Controller(None, (0.0, 0.0, 0.0, 0.0), hold_step)
    cvs = [lambda o, s, q: o[6], lambda o, s, q: o[0], lambda o, s, q: o[1]]
    limits = [(None, None)] * 3
    settled = Plant(spec, p, cvs, limits, controller=hold)
    inst_T = Instrument(dt)
    held = (Loop(0, 1, COLUMN_HOLD * per_V, 0),)
    T_loop = read_loop(
        settled,
        "T on V",
        1,
        0,
        0.005 * per_V,
        20,
        inst_T,
        room=settled.room(1),
        model="integrating_lag",
        loops=held,
    )
    T_loop = rescaled(T_loop, per_V)
    # The feed's sourced composition step (distillation v5, which replaced the
    # 3 sd of the retired drift) moves distillate, and so boilup at fixed
    # reflux, F dz (mass balance over the column at fixed purities).
    u_d = float(_params(name).zF_step) * float(p.F)
    T_out = tuned(T_loop, inst_T.h, DEAD_BAND * V_span, u_d)
    Kp_T, Ti_T, Tf_T = T_out["Kc"], T_out["Ti"], T_out["Tf"]
    a = -np.expm1(-dt / Tf_T) if Tf_T else 1.0

    def closed(u, y, m):
        """MVs reflux, tray setpoint and the boilup at rest, the loop as run."""
        T_f, integral = (y[0], 0.0) if m is None else m
        T_f = T_f + a * (y[0] - T_f)
        e = u[1] - T_f
        V = u[2] + Kp_T * (e + (integral + e * dt) / Ti_T)
        if p.V_min <= V <= p.V_max:
            integral += e * dt
        return np.array([raw_L(u[0]), raw_V(np.clip(V, p.V_min, p.V_max))]), (
            T_f,
            integral,
        )

    def at_rest(acts, _):
        raw = acts[:, -20:].mean(axis=1)
        return np.stack(
            [
                p.L_min + (raw[:, 0] + 1) / per_L,
                settled._y[:, 0],
                p.V_min + (raw[:, 1] + 1) / per_V,
            ],
            axis=1,
        )

    outer = Plant(
        spec,
        p,
        cvs,
        limits,
        controller=hold,
        start=at_rest,
        actuate=closed,
        applied=lambda u, a: u[:2],
        mv_range=FREE,
        direction=lambda u, size: size,
    )
    inst = Instrument.of(env, p, "x")
    # C2's 5 % of the flow's span, and no further than keeps a product in its
    # target box: 0.005 from the nominal 0.99 and 0.01, through the steady gains.
    room_L = 0.005 / abs(closed_G[0, 0])
    room_T = 0.005 / abs(closed_G[1, 1])
    du_L, du_T = 0.05 * L_span, -0.05 * room_T / 0.25
    top = read_loop(outer, "yD on L", 0, 1, du_L, 600, inst, room=room_L)
    bottom = read_loop(outer, "xB on T_sp", 1, 2, du_T, 600, inst, room=room_T)
    # The gate takes the noise out, so these keep SIMC's values (N8).
    top_out, bottom_out = tuned(top, inst.h), tuned(bottom, inst.h)
    wait = inst.gate(top["band"], max(top["delay"], bottom["delay"]))["wait"]
    # The steepest ramp the tray loop follows without using up boilup's room: a
    # ramp lags by rate x (tau_c + theta) (expert-protocols-process.md, item 6).
    V_room = float(min(COLUMN_REST[1] - p.V_min, p.V_max - COLUMN_REST[1]))
    sp_rate = V_room / abs(Kp_T) / (T_out["tau_c"] + T_loop["theta"])
    print(f"  wait {wait} updates, setpoint ramp {sp_rate:.3g} K/min")
    return {
        "Kp_T": Kp_T,
        "Ti_T": Ti_T,
        "Tf_T": Tf_T,
        "Kp_D": top_out["Kc"],
        "Ti_D": top_out["Ti"],
        "Kp_B": bottom_out["Kc"],
        "Ti_B": bottom_out["Ti"],
        "band_D": top["band"],
        "band_B": bottom["band"],
        "every": inst.every,
        "wait": wait,
        "sp_rate": sp_rate,
        "model": {
            "T": record(T_loop, T_out),
            "yD": record(top, top_out),
            "xB": record(bottom, bottom_out),
            "rga": pairing,
        },
    }


#: The commissioning ladder of expert-protocols-process.md, D3, the first rung
#: Mirsky's 10 %. The schedule check climbs it.
SURGE_LADDER = (0.10, 0.125, 0.15)


def _full_delay(loop, reading: str) -> float:
    """The detune rule (owner, picker 2026-11-25), fixed before the run: a
    loop's SIMC tau_c is at least its full delay, the dead time it was read
    with plus the first-order lag of the transmitter it reads (``reading``'s
    ``lag``), counted whole as delay. For the anti-surge loop that is the
    valve's 0.15 s dead time and half a sample, plus the flow transmitter's
    0.15 s; for the pressure loop 0.05 s plus the pressure transmitter's 0.3 s."""
    from target_gym.compressor_surge.env_jax import CompressorSurge

    lag = {r.field: r.lag for r in CompressorSurge.readings}[reading]
    return float(loop["theta"]) + float(lag)


def _compressor_pair(line: float) -> dict:
    """The pair at control line ``line``, from bumps at each seed's rest there."""
    from target_gym.compressor_surge import experts as X

    name = "compressor_surge"
    spec, p = REGISTRY[name], _params(name)
    env = spec.make_env()
    start = [env.reset_env(jax.random.PRNGKey(s), p)[1] for s in TRAIN]
    # The schedule holds its last levels after an episode, which is where a test
    # stands, and the drive and the valve hold the pair's rest there.
    rests = [
        X.settled_point(
            float(st.setpoint_levels[-1]),
            float(st.demand_levels[-1]),
            {"surge_line": line},
            p,
        )
        for st in start
    ]
    held = np.stack([X.raw_from_commands(r[2], r[4], p) for r in rests])
    reset = np.asarray(X.raw_from_commands(p.N_reset, p.x_reset, p))
    plant = Plant(
        spec,
        p,
        [lambda o, s, q: o[0], lambda o, s, q: X.surge_margin_from_obs(o, p)],
        [(None, None)] * 2,
        controller=manual(lambda o, xp: xp.asarray(reset)),
        start=lambda a, m: held,
    )
    inst, span = Instrument(float(p.delta_t)), float(p.N_max - p.N_min)
    per_speed = 2 / span
    speed = read_loop(
        plant, "dp on N", 0, 0, 0.05 * span * per_speed, 100, inst, room=plant.room(0)
    )
    speed = rescaled(speed, per_speed)
    # The pressure on speed reads as integrating: its fitted lag runs to tens of
    # thousands of seconds against a 0.05 s delay, past SIMC's 8 theta, so it is
    # tuned on the slope k / tau1 (owner, picker 2026-11-25). tau_c is the time
    # the drive takes, at its rate, to make the move the test itself made: the
    # loop asks no faster than the drive delivers a normal step.
    step_N = 0.05 * span
    tau_c_N = max(step_N / float(p.drive_rate), _full_delay(speed, "dp"))
    kc_N, ti_N = simc(speed["k"] / speed["tau1"], None, speed["theta"], tau_c_N)
    speed_out = {"Kc": kc_N, "Ti": ti_N, "Tf": 0.0, "tau_c": tau_c_N}
    print(f"    Kc {kc_N:.4g}, Ti {ti_N:.4g}, tau_c {tau_c_N:.4g} (drive rate)")
    active = [i for i, r in enumerate(rests) if r[4] > 0.02]
    # Re-identified on the plant with the positioner's dead time [C7], held as
    # the datasheet's delay (owner, picker 2026-11-25).
    valve = read_loop(
        plant, "margin on x", 1, 1, 0.1, 100, inst, room=plant.room(1), seeds=active,
        delay=float(p.valve_lag),
    )  # fmt: skip
    valve = rescaled(valve, 2.0)  # raw 2 is one full opening
    # The largest load in hold, the demand's 3 sd, as a recycle opening.
    u_d = (
        float(X.consumer_flow(25e3, 0.6 + 3 * p.demand_sigma, p, np))
        - float(X.consumer_flow(25e3, 0.6, p, np))
    ) / float(X.recycle_flow(25e3, 1.0, p, np))
    valve_out = tuned(valve, inst.h, DEAD_BAND, u_d)
    floor = _full_delay(valve, "m_c")
    if valve_out["tau_c"] < floor:  # the detune rule
        kc_x, ti_x = simc(valve["k"], valve["tau1"], valve_out["theta"], floor)
        valve_out = {**valve_out, "Kc": kc_x, "Ti": ti_x, "tau_c": floor}
        print(f"    detuned: Kc {kc_x:.4g}, Ti {ti_x:.4g}, tau_c {floor:.4g}")
    kp_surge = min(abs(valve_out["Kc"]), 1.0)  # Mirsky's "less than 1"
    Tt = np.sqrt(valve_out["Ti"] * (valve_out["tau_c"] + valve["theta"]))  # C8
    return {
        "kp_speed": speed_out["Kc"],
        "ki_speed": speed_out["Kc"] / speed_out["Ti"],
        "kp_surge": kp_surge,
        "ki_surge": kp_surge / valve_out["Ti"],
        "Tf_surge": valve_out["Tf"],
        "surge_line": line,
        "override_line": line / 2,
        "override_hold": 1.0 / float(p.valve_open_rate),
        "reset_band": kp_surge * max(1 - Tt / valve_out["Ti"], 0.0) * line,
        # Rate action [C3, p. 2; C7]: the line leads by the loop's own delay, so
        # the valve opens as early as the loop answers late (ours).
        "rate_lead": float(valve_out["theta"]),
        "model": {"speed": record(speed, speed_out), "valve": record(valve, valve_out)},
    }


def _compressor_rga(line: float) -> float:
    """lambda(dp, N), the median over the rests with the valve open: both loops
    stepped small, the demand and the sensors quiet."""
    from target_gym.compressor_surge import experts as X

    name = "compressor_surge"
    spec = REGISTRY[name]
    env = spec.make_env()
    p = spec.make_test_params(
        sensor_noise_scale=0.0,
        demand_sigma=0.0,
        max_steps_in_episode=TEST_STEPS[name],
    )
    rests = []
    for seed in TRAIN:
        st = env.reset_env(jax.random.PRNGKey(seed), p)[1]
        rests.append((float(st.setpoint_levels[-1]), float(st.demand_levels[-1])))
    points = [X.settled_point(*r, {"surge_line": line}, p) for r in rests]
    held = np.stack([X.raw_from_commands(r[2], r[4], p) for r in points])
    plant = Plant(
        spec,
        p,
        [lambda o, s, q: o[0], lambda o, s, q: X.surge_margin_from_obs(o, p)],
        [(None, None)] * 2,
        controller=manual(
            lambda o, xp: xp.asarray(X.raw_from_commands(p.N_reset, p.x_reset, p))
        ),
        start=lambda a, m: held,
    )
    inst, lambdas = Instrument(float(p.delta_t)), []
    for s in (i for i, r in enumerate(points) if r[4] > 0.02):
        G = np.zeros((2, 2))
        for j in range(2):
            for i in range(2):
                b = plant.bump(s, j, i, 0.02, 400, inst)
                G[i, j] = b.dy[-50:].mean() / b.step
        lambdas.append(rga(G)[0, 0])
    return float(np.median(lambdas))


def _schedule_check(gains) -> tuple:
    """The worst margin over the map's line on the training schedules, and the
    trips: what a commissioning run of the task's own moves shows."""
    from target_gym.compressor_surge import experts as X

    name = "compressor_surge"
    spec, p = REGISTRY[name], _params(name)
    env = spec.make_env()
    pair = X.CompressorSurgePair(
        {k: float(gains[k]) for k in X.DEFAULT_GAINS}, spec.make_test_params()
    )
    worst, trips = np.inf, 0
    step = jax.jit(env.step_env)
    for seed in TRAIN:
        key = jax.random.PRNGKey(seed)
        obs, state = env.reset_env(key, p)
        pair.reset()
        for t in range(int(p.max_steps_in_episode)):
            action = jnp.asarray(pair(np.asarray(obs)), jnp.float32)
            obs, state, _, _, info = step(jax.random.fold_in(key, t), state, action, p)
            worst = min(worst, float(state.phi_min) / (2 * p.W) - 1)
            trips += int(info["tripped"])
    return worst, trips


def tune_compressor_surge() -> dict:
    """The recipe at each rung of the ladder, up to the first that passes the
    schedule check: no trip, and the margin never under the override line. A
    ladder that runs out ships its last rung (C9)."""
    from target_gym.compressor_surge import experts as X

    for line in SURGE_LADDER:
        print(f"  control line {line}")
        gains = _compressor_pair(line)
        worst, trips = _schedule_check(gains)
        passed = trips == 0 and worst >= gains["override_line"]
        print(f"  schedule: worst margin {worst:.4f}, {trips} trips, passed {passed}")
        if passed:
            break
    gains["model"]["rga"] = _compressor_rga(gains["surge_line"])
    print(f"  RGA(dp on N) {gains['model']['rga']:.3f}")
    numeric = {k: float(gains[k]) for k in X.DEFAULT_GAINS}
    margins, tripped, travel = X.battery_report(numeric)
    print(f"  battery: least margin {margins.min():.4f}, {int(tripped.sum())} trips,")
    print(
        f"  worst end travel {travel.max():.4f}; decay {X.closed_loop_decay(numeric)}"
    )
    gains["model"]["schedule"] = {"least margin": worst, "trips": trips}
    return gains


def tune_unstable_cstr() -> dict:
    """The zone temperature on the initiator (PHYSICS.md, sections 9, 10): in
    manual at the initiator each seed's setpoint needs, the feed's wander off,
    then a short bump. The unstable mode's 175 s is slow against the test, so
    the read is integrating (SIMC, Skogestad 2003), its lag counted as delay."""
    from target_gym.pc_gym.unstable_cstr.env import steady_state

    name = "unstable_cstr"
    spec, p = REGISTRY[name], _params(name, feed_T_wander=0.0)
    env = spec.make_env()
    span = float(p.I_f_max - p.I_f_min)

    def rest(o, xp):
        I_f = steady_state(o[2], p)[2]
        return xp.reshape(2 * (I_f - p.I_f_min) / span - 1, (1,))

    plant = Plant(
        spec,
        p,
        [lambda o, s, q: o[0]],
        [(None, float(p.T_trip))],
        controller=manual(rest),
    )
    inst = Instrument.of(env, p, "T")
    # 40 s, the test PHYSICS.md section 10 asks of an unstable plant.
    window = round(40.0 / float(p.delta_t))
    loop = read_loop(
        plant,
        "T on initiator",
        0,
        0,
        0.02,
        window,
        inst,
        room=plant.room(0),
        model="integrating_lag",
    )
    loop = {**loop, "theta": loop["theta"] + loop["tau1"]}
    # A dosing pump has no sourced dead band, so SIMC's values stand (N5, N7).
    out = tuned(loop, inst.h)
    # The expert's error is T less its setpoint, and initiator heats: Kp is -Kc.
    return {
        "Kp": -out["Kc"],
        "Ti": out["Ti"],
        "Td": 0.0,
        "Tf": out["Tf"],
        "model": {"T": record(loop, out)},
    }


TUNERS = {
    "first_order": tune_first_order,
    "cstr": tune_cstr,
    "ph_neutralization": tune_ph_neutralization,
    "four_tank": tune_four_tank,
    "distillation": tune_distillation,
    "unstable_cstr": tune_unstable_cstr,
    "compressor_surge": tune_compressor_surge,
}


# ---------------------------------------------------------------------------
# Writing and checking
# ---------------------------------------------------------------------------


def write(name: str, settings: dict) -> None:
    """Replace ``name``'s entry in this level's gains file with ``settings``,
    the record of its tests (C10) included."""
    path = gains_path(LEVEL)
    gains = json.loads(path.read_text()) if path.exists() else {}
    entry = {
        k: v if isinstance(v, dict) else round(float(v), 6) for k, v in settings.items()
    }
    entry["tuning_rule"] = SOURCE
    gains[name] = entry
    path.write_text(json.dumps(gains, indent=2) + "\n")
    print(f"  wrote {name} to {path.name}: {entry}")


def check(name: str) -> None:
    spec = REGISTRY[name]
    p = spec.make_test_params(sensor_noise_scale=LEVEL)
    eps = [
        E.run_episode(spec, p, spec.make_pid_controller(LEVEL).host(), seed=s)
        for s in HELD_OUT
    ]
    burn_in, settle = E.scored_burn_in(name, p), E.fixed_settle(name)
    hold = [E.hold([ep], burn_in, "tracking", settle)[0] for ep in eps]
    failed = sum(bool(np.any(ep.failed)) for ep in eps)
    print(
        f"  held-out 200-209: hold {np.mean(hold):.3g} (worst {np.max(hold):.3g})"
        f" against a ceiling of {ceiling(name, p):.3g}; settle {settle}, "
        f"{failed} failed"
    )


def main() -> None:
    global LEVEL
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--envs", nargs="+", default=list(TUNERS), choices=TUNERS)
    parser.add_argument("--level", type=float, default=LEVEL, choices=GAIN_LEVELS)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    LEVEL = args.level
    for name in args.envs:
        print(name)
        if not args.check or args.write:
            settings = TUNERS[name]()
            shown = {k: v for k, v in settings.items() if not isinstance(v, dict)}
            print("  settings", {k: round(float(v), 5) for k, v in shown.items()})
            if args.write:
                write(name, settings)
        if args.check:
            check(name)


if __name__ == "__main__":
    main()
