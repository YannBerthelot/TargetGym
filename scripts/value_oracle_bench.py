"""Time and precision of ``target_gym.certified``'s value oracles, task by task:
the measurements behind docs/value-oracle-costs.md, whose analysis plan this
script follows.

    python scripts/value_oracle_bench.py run cstr --out DIR
    python scripts/value_oracle_bench.py part cstr value:reference --out DIR
    python scripts/value_oracle_bench.py assemble DIR --data FILE
    python scripts/value_oracle_bench.py tables --data FILE --page PAGE --check

``run`` measures one task part by part, each part in a fresh process
(``part``) so that every first call compiles from cold, and saves each part to
``DIR/<task>/<part>.json`` as it ends. Parts already saved are skipped, so a
restarted job resumes where it stopped. It writes ``$LAB_PROGRESS``.
``assemble`` gathers the parts and works out the statistics into the data
file; ``tables`` writes the page's tables from it, and with ``--check`` fails
where the page differs instead. ``--quick`` shrinks every size, for a smoke run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "target_gym" / "data" / "value_oracles.json"
PAGE = ROOT / "docs" / "value-oracle-costs.md"
POLICIES = ("reference", "null")
SIZES = {
    # value's episode counts; replicates and their size; the truth's calls and
    # size; reset states and their episodes; mid-window states, their episodes
    # and the runs on from each.
    "full": dict(episodes=(64, 256, 1024), reps=16, rep_n=256, truth=8,
                 truth_n=1024, states0=64, states0_n=16, states=32, states_n=64,
                 runs_on=64),
    "quick": dict(episodes=(16, 32), reps=3, rep_n=16, truth=2, truth_n=32,
                  states0=4, states0_n=2, states=3, states_n=4, runs_on=4),
}  # fmt: skip
SIZE = SIZES["full"]
REP_SEED, TRUTH_SEED, SCALE_SEED, GAP_SEED = 1000, 2000, 3000, 4000


# --- statistics (tests/test_value_oracle_bench.py) -------------------------------


def pool(means, ses):
    """Independent estimates of one quantity, equally weighted: (mean, se)."""
    m, s = np.asarray(means, float), np.asarray(ses, float)
    return float(m.mean()), float(np.sqrt(np.sum(s**2)) / m.size)


def honesty(means, ses, dof):
    """The replicates' observed spread over their reported error, and the band
    of 95 % that ratio has under an honest error: sqrt(F(R - 1, R dof))."""
    from scipy import stats

    m, s = np.asarray(means, float), np.asarray(ses, float)
    r = m.size
    rms = float(np.sqrt(np.mean(s**2)))
    ratio = float(m.std(ddof=1) / rms) if rms > 0 else None
    lo, hi = np.sqrt(stats.f.ppf([0.025, 0.975], r - 1, r * dof))
    return {"ratio": ratio, "lo": float(lo), "hi": float(hi), "replicates": r}


def coverage(means, ses, truth, mult):
    """The share of intervals mean +- mult se that hold ``truth``."""
    m, s = np.asarray(means, float), np.asarray(ses, float)
    return float(np.mean(np.abs(m - truth) <= mult * s))


def t_mult(dof):
    """Student's two-sided 95 % multiplier at ``dof`` degrees of freedom."""
    from scipy import stats

    return float(stats.t.ppf(0.975, dof))


def slope(episodes, ses):
    """The least-squares slope of log error against log episodes."""
    x, y = np.log(np.asarray(episodes, float)), np.log(np.asarray(ses, float))
    return float(np.polyfit(x, y, 1)[0])


def cpu_to(cpu, se, mean, share=0.01):
    """CPU seconds for an error of ``share`` of the value, from a call that
    took ``cpu`` for ``se``: the error falls as one over the root of the work."""
    if mean == 0 or se is None:
        return None
    return float(cpu * (se / (share * abs(mean))) ** 2)


def to_go(cost, t, a, b, start, end, credit):
    """A state's value as the docs define it, from one run on: ``cost``, the
    run's cost in the window ``[a, b)`` from step ``t``, plus the store lost
    from the window's start (``start``) to the end (``end``), a gain counted
    only where ``credit``; over the window's length. None means no store."""
    if t >= b:
        return 0.0
    charge = 0.0
    if start is not None:
        lost = start - end
        charge = lost if credit else max(lost, 0.0)
    return (cost + charge) / (b - a)


def agreement(v, se_v, g, se_g):
    """State values ``v`` against runs on ``g``: per state a z-score where
    either side has an error (NaN where neither has), and the relative
    difference."""
    v, se_v, g, se_g = (np.asarray(x, float) for x in (v, se_v, g, se_g))
    se = np.hypot(se_v, se_g)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (v - g) / se, np.nan)
    rel = np.abs(v - g) / np.maximum(np.maximum(np.abs(v), np.abs(g)), 1e-12)
    noisy = z[~np.isnan(z)]
    return {
        "z": z.tolist(),
        "rel": rel.tolist(),
        "z_mean": float(noisy.mean()) if noisy.size else None,
        "z_sd": float(noisy.std(ddof=1)) if noisy.size > 1 else None,
        "max_abs_z": float(np.abs(noisy).max()) if noisy.size else None,
        "max_rel": float(rel.max()),
    }


# --- timing ----------------------------------------------------------------------

COMPILED = [0.0]


def _listen():
    """Add up JAX's tracing, lowering and backend compile seconds."""
    from jax import monitoring

    def on(name, secs, **_):
        if name.startswith("/jax/core/compile/"):
            COMPILED[0] += secs

    monitoring.register_event_duration_secs_listener(on)


@contextlib.contextmanager
def clock(row):
    """Fills ``row`` with the block's wall, CPU and compile seconds."""
    w, c, k = time.perf_counter(), time.process_time(), COMPILED[0]
    yield row
    row.update(
        wall=time.perf_counter() - w,
        cpu=time.process_time() - c,
        compile=COMPILED[0] - k,
    )


def val(v):
    return {
        "mean": v.mean, "se": v.se, "episodes": v.episodes, "method": v.method,
        "trip_rate": v.trip_rate, "sample_se": v.sample_se,
    }  # fmt: skip


# --- what a task runs ------------------------------------------------------------


def cap(task, n):
    """One call of more than a few hundred plane3d episodes stalls XLA."""
    return min(n, 256) if task.startswith("plane3d") else n


def scenario(task):
    """The scenario with the largest share of operating time."""
    from target_gym import certified

    w = certified.weights(task)
    return max(w, key=w.get)


def auto(task):
    """The task's ``auto`` method on its main scenario."""
    from target_gym.certified import AUTO

    pick = AUTO[task]
    return pick.get(scenario(task), pick["*"]) if isinstance(pick, dict) else pick


def compiled_method(task):
    """What the compiled evaluator runs for ``auto`` (it has no seed set)."""
    return "mc" if auto(task) == "seed_set" else auto(task)


def methods(task):
    from target_gym.certified import SLOW_NOISE

    return ["mc", "rqmc", "rqmc+anti"] + (["rqmc+kl"] if task in SLOW_NOISE else [])


def policy(task, name):
    import target_gym as tg
    from target_gym import null_policies

    if name == "reference":
        return tg.make_reference(task)
    return null_policies.compiled(task)["table"]


def parts(task):
    out = [f"value:{p}" for p in POLICIES] + ["evaluator", "gap"]
    out += [f"state:{p}" for p in POLICIES]
    out += [f"precision:{p}:{m}" for p in POLICIES for m in methods(task)]
    out += [f"truth:{p}" for p in POLICIES]
    return out + [f"scaling:{m}" for m in methods(task)] + ["suite"]


# --- the parts -------------------------------------------------------------------


def part_value(task, name):
    """``value`` at each episode count, a second call at the largest, and MC."""
    from target_gym import certified

    pol, s = policy(task, name), scenario(task)
    ns = sorted({cap(task, n) for n in SIZE["episodes"]})
    plan = [(n, "auto") for n in ns] + [(ns[-1], "auto"), (ns[-1], "mc")]
    rows = []
    for i, (n, m) in enumerate(plan):
        row = {"asked": n, "asked_method": m}
        with clock(row):
            v = certified.value(task, pol, s, method=m, episodes=n, seed=10 + i)
        rows.append(row | val(v))
    return {"calls": rows}


def part_evaluator(task):
    """``Evaluator`` over the suite: the build, then two calls."""
    from target_gym import certified
    from target_gym.certified import AUTO

    ref, rows = policy(task, "reference"), []
    m = "mc" if AUTO[task] == "seed_set" else "auto"
    for n in sorted({cap(task, n) for n in (64, SIZE["rep_n"])}):
        row = {"episodes": n, "method": m, "calls": []}
        with clock(row):
            ev = certified.Evaluator(task, ref, None, method=m, episodes=n)
        for seed in (0, 1):
            with clock({}) as c:
                out = ev(None, seed=seed)
            row["calls"].append(c | val(out["design"]))
        rows.append(row)
    return {"builds": rows}


def part_gap(task):
    """``gap`` at its defaults, then an ``Evaluator`` with the plant, replicated."""
    from target_gym import certified, transfer

    ref, s, m = policy(task, "reference"), scenario(task), compiled_method(task)
    pid = transfer.list_plants(task, "dev", 1)[0]
    plant = transfer.plant(pid)
    out = {"plant": f"{pid.split} {pid.index} level {pid.level}"}
    with clock({}) as row:
        g = certified.gap(task, ref, plant, s)
    out["gap_call"] = row | val(g)
    n = cap(task, SIZE["rep_n"])
    with clock({"episodes": n, "method": m}) as out["build"]:
        ev = certified.Evaluator(
            task, ref, None, scenarios=[s], plants=[plant], method=m, episodes=n
        )
    out["calls"] = []
    for k in range(SIZE["reps"]):
        with clock({}) as c:
            o = ev(None, seed=GAP_SEED + k)
        pl = o["plants"][0]
        out["calls"].append(
            c | {"design": val(o["scenarios"][s]), "plant": val(pl["value"]),
                 "gap": val(pl["gap"])}
        )  # fmt: skip
    return out


def advance(env, params, pol, keys, t, a, stock, keyed):
    """Each key's run of ``pol`` up to step ``t``: the state, its observation,
    the policy's memory, the store at the window's start (None without a store)
    and whether the run had ended. A plant stays where its run ended, as
    ``tg.score`` runs an episode."""
    import jax
    import jax.numpy as jnp

    def one(key):
        k_reset, k_steps = jax.random.split(key)
        obs, state = env.reset_env(k_reset, params)
        mem = pol.reset()
        if callable(getattr(pol, "start", None)):
            mem = pol.start(mem, state)
        store = jnp.float32(0.0) if stock is None else stock(state, params)

        def body(c, k):
            obs, state, mem, store, done = c
            action, mem = pol.step(mem, obs)
            key = jax.random.fold_in(k_steps, k) if keyed else None
            o, s, _, term, _ = env.step_env(key, state, action, params)
            o = jnp.where(done, obs, o)
            s = jax.tree.map(lambda new, old: jnp.where(done, old, new), s, state)
            if stock is not None:
                store = jnp.where(k == a - 1, stock(s, params), store)
            return (o, s, mem, store, done | term), None

        init = (obs, state, mem, store, jnp.bool_(False))
        out, _ = jax.lax.scan(body, init, jnp.arange(t))
        return out

    obs, state, mem, store, done = jax.jit(jax.vmap(one))(keys)
    return state, obs, mem, (None if stock is None else store), np.asarray(done)


def runs_on(env, params, pol, states, obs, mem, start, t, span, store, n):
    """The check on ``value_at``, apart from ``certified``: from each state,
    ``n`` runs to the episode's end on keys of their own, each run's cost in
    the window from step ``t`` and its store at the end turned into a value by
    ``to_go``. Returns each state's mean, its standard error, and the share of
    runs that ended early."""
    import jax
    import jax.numpy as jnp

    a, b, T, keyed = span
    stock, credit = store
    m = int(jax.tree.leaves(states)[0].shape[0])
    keys = jax.random.split(jax.random.PRNGKey(99), m * n).reshape(m, n, 2)

    def one(state, ob, mem, key):
        def body(c, k):
            ob, state, mem, cost, ahead, done = c
            action, mem = pol.step(mem, ob)
            kk = jax.random.fold_in(key, k) if keyed else None
            o, s, r, term, _ = env.step_env(kk, state, action, params)
            cost = cost + jnp.where(~done & (k >= a) & (k < b), -r, 0.0)
            o = jnp.where(done, ob, o)
            s = jax.tree.map(lambda new, old: jnp.where(done, old, new), s, state)
            if stock is not None:
                ahead = jnp.where(k == a - 1, stock(s, params), ahead)
            return (o, s, mem, cost, ahead, done | term), None

        zero = jnp.float32(0.0)
        init = (ob, state, mem, zero, zero, jnp.bool_(False))
        (_, last, _, cost, ahead, done), _ = jax.lax.scan(body, init, jnp.arange(t, T))
        end = zero if stock is None else stock(last, params)
        return cost, ahead, end, done

    inner = jax.vmap(one, in_axes=(None, None, None, 0))
    cost, ahead, end, done = (
        np.asarray(x, float) for x in jax.jit(jax.vmap(inner))(states, obs, mem, keys)
    )
    vals = np.empty((m, n))
    for i in range(m):
        for j in range(n):
            s0 = None
            if stock is not None:
                s0 = ahead[i, j] if t <= a - 1 else float(start[i])
            e = None if stock is None else end[i, j]
            vals[i, j] = to_go(cost[i, j], t, a, b, s0, e, credit)
    se = vals.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(m)
    return vals.mean(axis=1), se, float(done.mean())


def part_state(task, name):
    """``values_at`` on reset states; a ``StateEvaluator`` mid-window with true
    and reset memory, against runs on; one ``value_at`` call."""
    import jax

    from target_gym import certified

    pol, s = policy(task, name), scenario(task)
    # The task's scored window and edge charge, as value_at reads them.
    env, params, a, b, T, stock, credit, keyed = certified._to_go(task, s, None)
    out = {"window": [int(a), int(b)], "steps": int(T), "store": stock is not None,
           "credit": bool(credit), "keyed": bool(keyed)}  # fmt: skip
    keys = jax.random.split(jax.random.PRNGKey(5), SIZE["states0"])
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    n0 = SIZE["states0_n"]
    with clock({"states": len(keys), "episodes": n0}) as row:
        vs = certified.values_at(task, pol, states, obs, 0, s, episodes=n0, seed=7)
    means = np.array([v.mean for v in vs])
    out["start"] = row | {
        "mean": float(means.mean()),
        "se": float(means.std(ddof=1) / np.sqrt(means.size)),
        "trip_rate": float(np.mean([v.trip_rate for v in vs])),
    }
    t, n = (a + b) // 2, SIZE["states_n"]
    keys = jax.random.split(jax.random.PRNGKey(11), SIZE["states"])
    st, ob, mem, start, ended = advance(env, params, pol, keys, t, a, stock, keyed)
    with clock({"states": len(keys), "episodes": n, "t": int(t)}) as build:
        sev = certified.StateEvaluator(
            task, pol, None, s, st, ob, t_min=t, memory=mem, episodes=n
        )
    with clock({}) as call:
        v, v_se, trip = sev(None, st, ob, t, memory=mem, seed=8, start_value=start)
    r, r_se, _ = sev(None, st, ob, t, memory=None, seed=8, start_value=start)
    span, store = (a, b, T, keyed), (stock, credit)
    g, g_se, g_ended = runs_on(
        env, params, pol, st, ob, mem, start, t, span, store,
        SIZE["runs_on"] if keyed else 2,
    )  # fmt: skip
    first = jax.tree.map(lambda x: x[0], (st, ob, mem))
    with clock({}) as single:
        certified.value_at(
            task, pol, *first[:2], t, s, memory=first[2], episodes=n, seed=9,
            start_value=None if start is None else start[0],
        )  # fmt: skip
    mem_rel = np.abs(r - v) / np.maximum(np.abs(v), 1e-12)
    out["middle"] = {
        "build": build, "call": call, "value_at_call": single,
        "value": v.tolist(), "se": v_se.tolist(), "trip_rate": float(np.mean(trip)),
        "reset_memory": r.tolist(), "reset_memory_se": r_se.tolist(),
        "runs_on": g.tolist(), "runs_on_se": g_se.tolist(),
        "ended_before_t": float(ended.mean()), "runs_on_ended": g_ended,
        "agreement": agreement(v, v_se, g, g_se),
        "memory_median_rel": float(np.median(mem_rel)),
        "memory_max_rel": float(np.max(mem_rel)),
    }  # fmt: skip
    return out


def part_precision(task, name, method):
    """Replicates of one estimator through a compiled ``Evaluator``."""
    from target_gym import certified

    pol, s, n = policy(task, name), scenario(task), cap(task, SIZE["rep_n"])
    out = {"episodes": n, "method": method, "calls": []}
    with clock({}) as out["build"]:
        ev = certified.Evaluator(
            task, pol, None, scenarios=[s], method=method, episodes=n
        )
    for k in range(SIZE["reps"]):
        with clock({}) as c:
            o = ev(None, seed=REP_SEED + k)
        out["calls"].append(c | val(o["scenarios"][s]))
    return out


def part_truth(task, name):
    """Plain Monte Carlo on ``tg.score``'s path, ``value(method="mc")``."""
    from target_gym import certified

    pol, s, n = policy(task, name), scenario(task), cap(task, SIZE["truth_n"])
    calls = []
    for k in range(SIZE["truth"] * SIZE["truth_n"] // n):
        with clock({}) as c:
            v = certified.value(task, pol, s, method="mc", episodes=n, seed=TRUTH_SEED + k)
        calls.append(c | val(v))
    return {"episodes": n, "calls": calls}


def part_scaling(task, method):
    """One call at the other episode counts, for the error against episodes."""
    from target_gym import certified

    ref, s, rows = policy(task, "reference"), scenario(task), []
    other = {cap(task, SIZE["episodes"][0]), cap(task, SIZE["episodes"][-1])}
    for n in sorted(other - {cap(task, SIZE["rep_n"])}):
        with clock({"episodes": n}) as row:
            ev = certified.Evaluator(
                task, ref, None, scenarios=[s], method=method, episodes=n
            )
        with clock({}) as c:
            o = ev(None, seed=SCALE_SEED)
        rows.append(row | {"call": c | val(o["scenarios"][s])})
    return {"rows": rows}


def part_suite(task):
    """``value(task, reference)`` over the suite at its defaults."""
    from target_gym import certified

    with clock({}) as row:
        v = certified.value(task, policy(task, "reference"))
    return row | val(v) | {"scenarios": {k: val(x) for k, x in v.scenarios.items()}}


FUNCS = {
    "value": part_value, "evaluator": part_evaluator, "gap": part_gap,
    "state": part_state, "precision": part_precision, "truth": part_truth,
    "scaling": part_scaling, "suite": part_suite,
}  # fmt: skip


# --- running ---------------------------------------------------------------------


def machine():
    import platform
    import resource

    import jax

    cpu = platform.processor()
    with contextlib.suppress(OSError):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    getaff = getattr(os, "sched_getaffinity", None)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "cpu": cpu, "threads": len(getaff(0)) if getaff else os.cpu_count(),
        "lab_cpus": os.environ.get("LAB_CPUS"), "load": list(os.getloadavg()),
        "python": platform.python_version(), "jax": jax.__version__,
        "host": platform.node(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        # ru_maxrss is in KiB on Linux, bytes on macOS.
        "peak_rss_gb": rss / (2**30 if sys.platform == "darwin" else 2**20),
    }  # fmt: skip


def clean(x):
    """JSON-safe: NumPy scalars to Python, NaN and inf to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.generic, float)):
        x = x.item() if isinstance(x, np.generic) else x
        return None if isinstance(x, float) and not math.isfinite(x) else x
    return x


def path_of(out, task, name):
    return pathlib.Path(out) / task / (name.replace(":", "_") + ".json")


def run_part(task, name, out):
    path = path_of(out, task, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    _listen()
    kind, *args = name.split(":")
    t0 = time.perf_counter()
    try:
        result = FUNCS[kind](task, *args)
    except Exception:
        path.with_suffix(".error.txt").write_text(traceback.format_exc())
        raise
    row = {"task": task, "part": name, "scenario": scenario(task), "size": SIZE,
           "seconds": time.perf_counter() - t0, "machine": machine(),
           "result": result}  # fmt: skip
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(row), indent=1))
    tmp.replace(path)


def progress(done, total):
    target = os.environ.get("LAB_PROGRESS")
    if target:
        tmp = pathlib.Path(target + ".tmp")
        tmp.write_text(json.dumps({"done": done, "total": total}))
        tmp.replace(target)


def run(task, out, quick, retry):
    names = parts(task)
    for i, name in enumerate(names):
        progress(i, len(names))
        path = path_of(out, task, name)
        failed = path.with_suffix(".error.txt")
        if path.exists() or (failed.exists() and not retry):
            continue
        failed.unlink(missing_ok=True)
        cmd = [sys.executable, __file__, "part", task, name, "--out", str(out)]
        print(f"=== {task} {name}", flush=True)
        subprocess.run(cmd + (["--quick"] if quick else []), check=False)
    progress(len(names), len(names))


# --- the command line ------------------------------------------------------------


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--out", required=True)
    r.add_argument("--quick", action="store_true")
    r.add_argument("--retry", action="store_true", help="run failed parts again")
    p = sub.add_parser("part")
    p.add_argument("task")
    p.add_argument("name")
    p.add_argument("--out", required=True)
    p.add_argument("--quick", action="store_true")
    args = a.parse_args()
    global SIZE
    if getattr(args, "quick", False):
        SIZE = SIZES["quick"]
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if args.cmd == "run":
        run(args.task, args.out, args.quick, args.retry)
    elif args.cmd == "part":
        run_part(args.task, args.name, args.out)


if __name__ == "__main__":
    main()
