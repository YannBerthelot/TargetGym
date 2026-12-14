"""Tune the industrial experts by their recipes, from single-run bump tests.

Run with ``uv run python scripts/tune_industrial_experts.py [--envs ...]
[--level 2] [--write] [--check]``. Without ``--write`` it prints each test and the
settings; ``--write`` stores them in ``src/target_gym/data/pid_gains.json``, or
that level's file (``--level``, the sensor noise it tunes on); ``--check`` scores
the stored expert on the held-out seeds, which only report.

The recipes for ``battery``, ``boiler_drum`` and ``hvac`` are
section 10 of docs/proposals/expert-protocols-process.md, on the machinery of
``tune_process_experts`` (a test starts from no stored gain, one run per training
seed, the fit C5 picks, SIMC with tau_c = theta, then N5 to N7 on valves). The rod
program on ``reactor`` is published, so it has no recipe, and ``wind_turbine`` has
its own script, ``wind_turbine_gains.py``, and ``glass_furnace``'s fining PI
its recipe in ``glass_slow_props.py``. ``cement_kiln`` is set aside and still
runs on the shipped expert, with the 3 x 4 grid of its old protocol.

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
from scipy.optimize import least_squares  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import target_gym.experts.pid as pid_mod  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))

from tune_process_experts import manual, read_loop, record, tuned  # noqa: E402

from target_gym import eval as E  # noqa: E402
from target_gym.identification import (  # noqa: E402
    BASELINE,
    DEAD_BAND,
    Instrument,
    Loop,
    Plant,
    TrippedDuringTest,
    rga,
)
from target_gym.provenance import GAIN_LEVELS, gains_path  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402
from target_gym.scoring import ceiling  # noqa: E402

TRAIN = range(100, 110)
HELD_OUT = range(200, 210)
#: The sensor noise a run tunes on and the level it writes, set by ``--level``.
LEVEL = 1.0
#: Valve dead band on a raw action, which spans 2.
RAW_BAND = DEAD_BAND * 2.0
#: A test's hold, and the length ``Plant`` keys its noise on (section 10, R8).
TEST_STEPS = {"battery": 120, "boiler_drum": 400, "hvac": 720}
SOURCE = (
    "docs/proposals/expert-protocols-process.md, section 10: single-run bump tests, "
    "seeds 100-109"
)


# ---------------------------------------------------------------------------
# Step tests, fits and rules
# ---------------------------------------------------------------------------


def step_response(name, seed, act, n_settle, n_test, delta):
    """One run (N1): the shipped expert settles, ``act(expert, obs, t, delta) ->
    raw`` holds through the baseline and then steps. The response is observation
    channel ``act.channel`` less the baseline's mean. A run that trips raises
    ``TrippedDuringTest``: what follows a trip is the restart, not the response."""
    spec = REGISTRY[name]
    env = spec.make_env()
    n = n_settle + BASELINE + n_test
    p = spec.make_test_params(sensor_noise_scale=LEVEL, max_steps_in_episode=n + 5)
    step = jax.jit(env.step_env)
    expert = spec.make_pid_controller().host()
    expert.reset()
    act.reset()
    key = jax.random.PRNGKey(seed)
    obs, state = env.reset_env(key, p)
    ys = []
    for t in range(n):
        d = delta if t >= n_settle + BASELINE else 0.0
        a = act(expert, np.asarray(obs), t - n_settle, d)
        obs, state, _, _, info = step(
            jax.random.fold_in(key, t), state, jnp.asarray(a), p
        )
        if bool(info["tripped"]):
            raise TrippedDuringTest(f"{name}: seed {seed} tripped at step {t}")
        if t >= n_settle:
            ys.append(float(np.asarray(obs)[act.channel]))
    ys = np.array(ys)
    t = np.arange(1, n_test + 1) * float(p.delta_t)
    return t, ys[BASELINE:] - ys[:BASELINE].mean(), float(p.delta_t)


def fit_fopdt(t, dy, du):
    """Least-squares ``k e^(-theta s) / (tau s + 1)`` fit to a step of ``du``."""

    def residual(q):
        k, tau, theta = q
        return k * du * (1 - np.exp(-np.maximum(t - theta, 0.0) / tau)) - dy

    guess = [dy[-1] / du, t[len(t) // 4], 0.0]
    return least_squares(residual, guess, bounds=([-np.inf, 1e-6, 0], np.inf)).x


def simc_pi(k, tau, theta, tau_c):
    """SIMC PI (Skogestad 2003): ``(Kc, Ti)``."""
    return tau / (k * (tau_c + theta)), min(tau, 4.0 * (tau_c + theta))


def train_cost(name, settings):
    """Mean cost per step over the training seeds with ``settings`` stored."""
    spec = REGISTRY[name]
    p = spec.make_test_params(sensor_noise_scale=LEVEL)
    stored = dict(pid_mod.load_gains())
    pid_mod._gains_cache = {**stored, name: {**stored.get(name, {}), **settings}}
    try:
        episodes = [
            E.run_episode(spec, p, spec.make_pid_controller().host(), seed=s)
            for s in TRAIN
        ]
        return float(np.mean([ep.cost.mean() for ep in episodes]))
    finally:
        pid_mod._gains_cache = stored


# ---------------------------------------------------------------------------
# The plants
# ---------------------------------------------------------------------------


class _OpenLoop:
    """The expert in auto, but for one output, which is put in manual at the
    average of its last ``window`` commands (and observations) and stepped:
    ``hold_fn(actions, observations) -> (obs, delta) -> raw``."""

    def __init__(self, channel, index, hold_fn, window=20):
        self.channel, self.index = channel, index
        self.hold_fn, self.window = hold_fn, window

    def reset(self):
        self.held, self.history = None, []

    def __call__(self, expert, obs, t, d):
        a = np.array(expert(obs), float)
        if t < 0:
            self.history = (self.history + [(a, obs)])[-self.window :]
            return a
        if self.held is None:
            acts, obss = (np.array(x) for x in zip(*self.history))
            self.held = self.hold_fn(acts.mean(0), obss.mean(0))
        a[self.index] = self.held(obs, d)
        return a


class _Closed:
    """The expert stays in auto and ``d`` lands on output ``index``, whose
    moves it records: nobody holds a drum level open loop (N1)."""

    def __init__(self, channel, index):
        self.channel, self.index = channel, index

    def reset(self):
        self.sent = []

    def __call__(self, expert, obs, t, d):
        a = np.array(expert(obs), float)
        a[self.index] = np.clip(a[self.index] + d, -1.0, 1.0)
        if t >= 0:
            self.sent.append(a[self.index])
        return a


def _params(name, **changes):
    return REGISTRY[name].make_test_params(
        sensor_noise_scale=LEVEL, max_steps_in_episode=TEST_STEPS[name], **changes
    )


def tune_battery() -> dict:
    """A power bump in manual, the signal off (R2), then SIMC and R9's derate."""
    name = "battery"
    spec, p = REGISTRY[name], _params(name, dispatch_noise_std=0.0)
    env = spec.make_env()
    # In manual at the block's level: a raw action is MW on this pack.
    rest = manual(lambda o, xp: xp.reshape(o[4], (1,)))
    plant = Plant(spec, p, [lambda o, s, q: o[3]], [(None, None)], controller=rest)
    inst = Instrument.of(env, p, "power")
    loop = read_loop(plant, "P on inverter", 0, 0, 0.1, 20, inst, room=plant.room(0))
    out = tuned(loop, inst.h)
    return {
        "Kp": out["Kc"],
        "Ki": out["Kc"] / out["Ti"],
        "guard_margin": float(p.power_max * p.regulation_tau / p.energy_nominal),
        "model": {"power": record(loop, out)},
    }


def _lambda_rule(loop):
    """D7's rule on a loop's model, ``(theta, lam) -> (Kc, Ti)``. On a first-order
    loop it is C7's, with its cap on a long lag."""
    k, tau1 = loop["k"], loop["tau1"]
    if loop["integrating"]:
        return lambda th, lam: ((2 * lam + th) / (k * (lam + th) ** 2), 2 * lam + th)
    return lambda th, lam: (tau1 / (k * (lam + th)), min(tau1, 4 * (lam + th)))


def _boiler_pairing(plant, inst_p, inst_l) -> np.ndarray:
    """The RGA of (pressure, level) on (firing, feed), read with no loop closed
    from the moves over a test, since level has no steady gain."""
    G = np.zeros((2, 2))
    for j in range(2):
        for cv, inst in enumerate((inst_p, inst_l)):
            moves = [
                plant.bump(s, j, cv, 0.02, 120, inst) for s in range(plant.n_seeds)
            ]
            G[cv, j] = np.median([b.dy[-20:].mean() / b.step for b in moves])
    return rga(G)


def tune_boiler_drum() -> dict:
    """Pressure, then level, under R12's P loop on level. Lambda (D7) on each."""
    name = "boiler_drum"
    # Quiet steam demand (R2): the load plan held at nominal, so no ramp.
    spec, p = REGISTRY[name], _params(name, load_range=(1.0, 1.0))
    env = spec.make_env()
    q_max, Q_max = float(p.q_feed_max), float(p.Q_max)
    per_kg = 2.0 / q_max  # raw per kg/s
    # R12: the full feed span over the full level span, trip to trip.
    level_gain = q_max / float(p.level_trip_high - p.level_trip_low)
    h_steam = 2.75e6  # J/kg, the expert's feedforward

    def rest(o, xp):
        feed = xp.clip(o[2] + level_gain * (o[5] - o[0]), 0.0, q_max)
        heat = o[2] * (h_steam - float(p.h_feedwater))
        return xp.stack([2 * heat / Q_max - 1, per_kg * feed - 1])

    cvs = [lambda o, s, q: o[1], lambda o, s, q: o[0]]
    plant = Plant(spec, p, cvs, [(None, None)] * 2, controller=manual(rest))
    closed = (Loop(1, 1, level_gain * per_kg, 0),)
    inst_p, inst_l = Instrument.of(env, p, "pressure"), Instrument.of(env, p, "level")

    # Steam follows pressure, so pressure stays first order at every level.
    pressure = read_loop(
        plant, "pressure on firing", 0, 0, 0.02, 120, inst_p, room=1.0, loops=closed
    )
    level = read_loop(
        plant,
        "level on feed",
        1,
        1,
        2.0 * per_kg,
        120,
        inst_l,
        room=plant.room(1),
        model="integrating_lag",
        loops=closed,
    )
    # The feed's gain per kg/s, the lag counted as delay (section 10).
    level = {
        **level,
        "k": level["k"] * per_kg,
        "theta": level["theta"] + level["tau1"],
    }
    # N7's floor was the steam demand's 3 sd. The rebuilt plant's demand has no
    # random part: its plan is measured and fed forward, so no load is left for
    # either PI to take, and N7 runs to its end.
    swing = 0.0
    firing = 2 * swing * (h_steam - float(p.h_feedwater)) / Q_max
    p_out = tuned(pressure, inst_p.h, RAW_BAND, firing, _lambda_rule(pressure))
    l_out = tuned(level, inst_l.h, DEAD_BAND * q_max, swing, _lambda_rule(level))
    print("  RGA, pressure and level on firing and feed:")
    print(np.round(_boiler_pairing(plant, inst_p, inst_l), 3))

    def kept(loop, out):
        exact = {"k": loop["k"], "tau1": loop["tau1"], "theta": out["theta"]}
        return {**record(loop, out), **exact, "lam": out["tau_c"]}

    # The firing PI adds Q_max (Kp e + Ki int e) to the heat, and the action is
    # 2 Q / Q_max - 1, so its gain on the action is 2 Kp.
    return {
        "Kp_pressure": 0.5 * p_out["Kc"],
        "Ki_pressure": 0.5 * p_out["Kc"] / p_out["Ti"],
        "Kd_pressure": 0.0,
        "Tf_pressure": p_out["Tf"],
        "Kp_level": l_out["Kc"],
        "Ki_level": l_out["Kc"] / l_out["Ti"],
        "Tf_level": l_out["Tf"],
        "model_pressure": kept(pressure, p_out),
        "model_level": kept(level, l_out),
    }


def tune_hvac() -> dict:
    """No recipe since hvac v5: the expert is a heating curve with no room
    feedback (``hvac/experts.py``), drawn from the building's design
    calculation, so nothing is tuned. The record keeps the curve's points."""
    from target_gym.hvac.experts import make_hvac_curve

    c = make_hvac_curve()
    return {
        "model": {
            "curve": {
                "T_set": c.T_set,
                "T_out_design": c.T_out_design,
                "T_supply_design": c.T_supply_design,
            }
        }
    }


def tune_cement_kiln() -> dict:
    """The burning-zone loop by SIMC from a fuel step (the supervisor's
    setpoint frozen), tight as the inner loop of a cascade; then the rule
    base's two scaling factors on the training seeds."""
    from target_gym.cement_kiln.env import CementKilnParams

    kp = CementKilnParams()
    span = float(kp.fuel_max - kp.fuel_min)

    def hold(a, obs):  # fuel in manual at its average command
        u0 = float(a[0])
        return lambda o, d: float(np.clip(u0 + d, -1.0, 1.0))

    models = []
    for s in TRAIN:
        t, dy, dt = step_response("cement_kiln", s, _OpenLoop(1, 0, hold), 180, 60, 0.1)
        models.append(fit_fopdt(t, dy, 0.1 * span / 2.0))  # per kg/s of fuel
    k, tau, theta = np.median(models, axis=0)
    theta = float(theta) + dt / 2
    print(f"burning zone: k {k:.4g} K per kg/s, tau {tau:.4g} s, theta {theta:.3g} s")
    Kc, Ti = simc_pi(k, tau, theta, theta)
    out = {"Kp_inner": Kc, "Ki_inner": Kc / Ti}
    out["model_inner"] = {
        "k": float(k),
        "tau": float(tau),
        "theta": theta,
        "tau_c": theta,
    }

    out.update(kiln_scaling(out))
    out["T_bz_base"] = 1765.0
    return out


#: The sourced ideal free-lime band, 1.0 to 1.5 % (Pretoria Portland Cement US
#: 6,790,034; Lafarge US 5,650,005): its half is the rule base's OK half-width
#: (owner, 2026-12-05, "half of it"; docs/proposals/v1-cement-kiln.md).
KILN_IDEAL_BAND = (0.010, 0.015)
#: The supervisory step test (docs/proposals/v1-cement-kiln.md): settle, then
#: the burning-zone setpoint up 5 % of the trim's 2 x 120 K range.
KILN_SETTLE, KILN_TEST, KILN_SP_STEP = 400, 240, 0.05 * 2 * 120.0


def kiln_scaling_rule(k, tau, theta, dt):
    """``(lime_halfwidth, step)`` by rule: half the ideal band, and the step that
    makes the rule base's linear part (Jantzen 1998) the integral controller SIMC
    gives (tau_c = theta) on a step test fitted as ``(k, tau, theta)``, ``k`` in
    free-lime fraction per K of setpoint: the trim moves ``2 step e / halfwidth``
    a sample, so ``step = K_I halfwidth dt / 2`` with ``K_I = |Kc| / tau_I``."""
    halfwidth = 0.5 * (KILN_IDEAL_BAND[1] - KILN_IDEAL_BAND[0])
    kc, ti = simc_pi(k, tau, theta, theta)
    return halfwidth, abs(kc) / ti * halfwidth * dt / 2.0


def kiln_step_test(seed, inner):
    """Discharge free lime (fraction) after the setpoint step, less an unstepped
    run on the same keys: the fuel PI closed (``inner``'s gains), the trim
    frozen, read every step."""
    import dataclasses

    from target_gym.cement_kiln.env import discharge_lime
    from target_gym.cement_kiln.experts import (
        CementKilnFuzzyState,
        cement_kiln_fuzzy_step,
        make_cement_kiln_pid_controller,
    )

    spec = REGISTRY["cement_kiln"]
    env = spec.make_env()
    n = KILN_SETTLE + KILN_TEST
    p = spec.make_test_params(sensor_noise_scale=LEVEL, max_steps_in_episode=n + 5)
    base = make_cement_kiln_pid_controller().params
    base = dataclasses.replace(base, step=0.0, **inner)
    step = jax.jit(env.step_env)
    runs = []
    for d in (0.0, KILN_SP_STEP):
        key = jax.random.PRNGKey(seed)
        obs, state = env.reset_env(key, p)
        mem = CementKilnFuzzyState(speeds=np.zeros(base.trend_steps, np.float32))
        lime = []
        for t in range(n):
            sp = base.T_bz_base + (d if t >= KILN_SETTLE else 0.0)
            prm = dataclasses.replace(base, T_bz_base=sp)
            a, mem = cement_kiln_fuzzy_step(prm, mem, np.asarray(obs), np)
            obs, state, _, _, info = step(
                jax.random.fold_in(key, t), state, jnp.asarray(a), p
            )
            if bool(info["tripped"]):
                raise TrippedDuringTest(f"cement_kiln: seed {seed} tripped at step {t}")
            if t >= KILN_SETTLE:
                lime.append(float(discharge_lime(state)))
        runs.append(np.array(lime))
    t = np.arange(1, KILN_TEST + 1) * float(p.delta_t)
    return t, runs[1] - runs[0], float(p.delta_t)


def kiln_scaling(inner) -> dict:
    """The two scaling factors by rule (``kiln_scaling_rule``) from the step test
    on the training seeds, the median fit, run once."""
    gains = {k: inner[k] for k in ("Kp_inner", "Ki_inner")}
    fits = []
    for s in TRAIN:
        t, dy, dt = kiln_step_test(s, gains)
        fits.append(fit_fopdt(t, dy, KILN_SP_STEP))
    k, tau, theta = (float(x) for x in np.median(fits, axis=0))
    theta = theta + dt / 2
    halfwidth, step = kiln_scaling_rule(k, tau, theta, dt)
    print(
        f"free lime per K of setpoint: k {k:.4g}, tau {tau:.4g} s, theta {theta:.3g} s"
    )
    print(f"lime_halfwidth {halfwidth:.4g}, step {step:.4g} K a sample")
    return {
        "lime_halfwidth": halfwidth,
        "step": step,
        "model_outer": {"k": k, "tau": tau, "theta": theta, "tau_c": theta},
        "tuning_rule": "simc_inner_jantzen_outer",
        "note": (
            "Swain and Subudhi (1996) rule base on free lime and the kiln-speed "
            "trend, moving the burning-zone setpoint, over a fuel PI on the "
            "burning zone (SIMC from a fuel step, tight); kiln speed follows feed. "
            "Scaling by rule (owner, 2026-12-05; docs/proposals/v1-cement-kiln.md): "
            "the OK half-width is half the 1.0 to 1.5 % ideal free-lime band, and "
            "the step makes the rule base's linear part (Jantzen 1998) SIMC's "
            "integral controller on a 12 K setpoint step test, seeds 100-109."
        ),
    }


TUNERS = {
    "battery": tune_battery,
    "boiler_drum": tune_boiler_drum,
    "hvac": tune_hvac,
    "cement_kiln": tune_cement_kiln,
}


def write(name: str, settings: dict) -> None:
    path = gains_path(LEVEL)
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[name] = {"tuning_rule": SOURCE, **settings}
    path.write_text(json.dumps(stored, indent=2) + "\n")
    pid_mod._gains_cache = None
    print(f"wrote {name} to {path.relative_to(ROOT)}")


def check(name: str) -> None:
    """The stored expert's hold on the held-out seeds, against the ceiling."""
    spec = REGISTRY[name]
    p = spec.make_test_params(sensor_noise_scale=LEVEL)
    eps = [
        E.run_episode(spec, p, spec.make_pid_controller(LEVEL).host(), seed=s)
        for s in HELD_OUT
    ]
    holds = np.array(
        [
            E.hold([ep], E.scored_burn_in(name, p), settle=E.fixed_settle(name))[0]
            for ep in eps
        ]
    )
    c = ceiling(name, p)
    b = float(holds.mean())
    print(
        f"{name}: held-out hold {b:.4g} (median {np.median(holds):.4g}, max "
        f"{holds.max():.4g}), ceiling {c:.4g}, room {np.log10(max(b, c) / c):.2f} "
        f"decades, trips {int(sum(ep.failed.sum() for ep in eps))}"
    )


def main() -> None:
    global LEVEL
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--envs", nargs="+", default=list(TUNERS))
    parser.add_argument("--level", type=float, default=LEVEL, choices=GAIN_LEVELS)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--kiln-scaling",
        action="store_true",
        help="only the kiln's two scaling factors, on the stored fuel PI",
    )
    args = parser.parse_args()
    LEVEL = args.level
    if args.kiln_scaling:
        stored = dict(pid_mod.load_gains()["cement_kiln"])
        stored.update(kiln_scaling(stored))
        if args.write:
            stored.pop("tuning_rule", None)
            write("cement_kiln", {"tuning_rule": "simc_inner_jantzen_outer", **stored})
        return
    for name in args.envs:
        if name in TUNERS and not (args.check and not args.write):
            settings = TUNERS[name]()
            print(json.dumps(settings, indent=2))
            if args.write:
                write(name, settings)
        if args.check:
            check(name)


if __name__ == "__main__":
    main()
