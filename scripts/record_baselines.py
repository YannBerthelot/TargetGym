"""Record how well the shipped controllers actually control, for CI to check.

Measuring costs about forty minutes of CPU, nearly all of it in a few MPC
environments, too slow for a test. The answer only changes when the physics,
the controllers or their gains change, so it is measured here, by hand, and
committed to ``src/target_gym/data/baseline_returns/<task>.json``. CI checks
the contract against the recorded numbers.

Each record's two parts, the PID's returns and the MPC's, carry a fingerprint
each, of the environment's modules, that part's controller code and gains, and
the parameter values, so a stale record is refused rather than believed. See
``target_gym.provenance``.

Usage
-----
    uv run python scripts/record_baselines.py              # everything
    uv run python scripts/record_baselines.py --envs plane cstr
    uv run python scripts/record_baselines.py --pid-only   # check, write nothing
    uv run python scripts/record_baselines.py --part expert   # the PIDs' part only
    uv run python scripts/record_baselines.py --part oracle   # the MPCs' part only

``--part`` keeps the other part's returns and fingerprint as recorded.

Run it whenever the test suite tells you a record is stale, and commit the
result alongside the change that invalidated it. Or let CI do it: the
``re-record`` label on a pull request runs this and ``evaluate_baselines.py``
for every stale part of every environment, one job per environment, and
commits the rows to the branch (``.github/workflows/record-baselines.yml``).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import multiprocessing as mp
import os
import signal
import statistics
import sys
import threading
import time

import jax
import numpy as np

from target_gym import records
from target_gym.charter import charter_recorded
from target_gym.provenance import expert_fingerprint, oracle_fingerprint
from target_gym.registry import REGISTRY
from target_gym.runners.runners import (
    mpc_policy,
    pid_policy,
    rollout,
    rollout_mpc_batch,
)

# Ten seeds, because two mislead and five is a tripwire rather than a
# measurement: an MPC once scored 277 on seed 0 and 65 on seed 1 where the
# ten-seed mean was -61. This file is the only place these numbers are
# measured, and the table in docs/baselines.md is generated from it.
#
# Episodes come from each environment's scored configuration, which satisfies
# N >= max(10 * tau_actuator, 1 * T_period), so holding the target, not
# reaching it, is what is scored.
SEEDS = 10


@contextlib.contextmanager
def _running(live, key):
    """Announce this job while it runs, so the monitor can see it in flight.

    A pool hides the difference between queued and slow. Without this the only
    signal a job exists is its result.
    """
    if live is not None:
        live[key] = time.time()
    try:
        yield
    finally:
        if live is not None:
            live.pop(key, None)


#: How often the monitor prints, and the multiple of an environment's own
#: median seed time past which a seed in flight is called out by name.
PROGRESS_SECONDS = 30
STRAGGLER_FACTOR = 4.0


def _hms(seconds: float) -> str:
    m, sec = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def _by_cost(names: list[str]) -> list[str]:
    """Most expensive first, from what the previous record says each one cost.

    Longest-processing-time-first, so the seeds that set the wall-clock start
    in the first wave. An environment with no recorded time sorts first,
    because an unknown cost is more likely a new expensive one.
    """
    try:
        previous = records.load("baseline_returns")
    except json.JSONDecodeError:
        previous = {}
    return sorted(
        names,
        key=lambda n: -float(previous.get(n, {}).get("seconds", float("inf"))),
    )


def _monitor(inflight, durations, rows, total, stop) -> None:
    """Print what is running, every ``PROGRESS_SECONDS``, until told to stop.

    A pool reports results and nothing else, so a healthy run and a wedged one
    look the same between results. The summary line is unconditional, and any
    seed running past ``STRAGGLER_FACTOR`` times the median already measured
    for its own environment gets named on its own line. Its own environment,
    because seed times differ across the suite by four orders of magnitude.
    """
    t0 = time.time()
    while not stop.wait(PROGRESS_SECONDS):
        now = time.time()
        try:
            running = sorted(((now - t, k) for k, t in inflight.items()), reverse=True)
        except Exception:  # the manager is gone; the run is finishing
            return
        done = sum(len(v) for v in durations.values())
        print(
            f"  [{_hms(now - t0):>7s}] {len(rows):2d}/{total} envs, "
            f"{done:3d} seeds done, {len(running):2d} running"
            + (
                f", longest {running[0][1]} at {_hms(running[0][0])}" if running else ""
            ),
            flush=True,
        )
        for elapsed, key in running:
            seen = durations.get(key.rsplit(" seed ", 1)[0], [])
            if len(seen) < 3:
                continue
            median = statistics.median(seen)
            if elapsed > STRAGGLER_FACTOR * median:
                print(
                    f"      !! {key} has run {_hms(elapsed)}, "
                    f"{elapsed / median:.0f}x the {_hms(median)} median for it",
                    flush=True,
                )


def _pid_one_seed(args):
    """One PID episode, for the pool."""
    name, seed, live = args
    t0 = time.time()
    with _running(live, f"{name} PID seed {seed}"):
        spec = REGISTRY[name]
        params = spec.make_test_params()
        value = float(np.sum(rollout(spec, params, pid_policy(spec), seed)[2]))
    return value, time.time() - t0


def _mpc_one_seed(args):
    """One MPC episode, for the pool. Rebuilds everything per worker."""
    name, seed, live = args
    t0 = time.time()
    with _running(live, f"{name} MPC seed {seed}"):
        spec = REGISTRY[name]
        params = spec.make_test_params()
        env = spec.make_env()
        policy = mpc_policy(spec, env, params)
        _, _, r, trips = rollout(spec, params, policy, seed, return_trips=True)
        out = float(np.sum(r)), int(trips), policy.controller.solver_report()
    return (*out, time.time() - t0)


def _mpc_batch_one_env(args):
    """All ten seeds of a ``GradientMPC`` environment, vmapped, for the pool.

    A whole environment rather than a seed, because ``rollout_mpc_batch``
    already batches the seeds into one call. It still belongs in the pool: a
    vmapped rollout on CPU uses about one and a half cores, so running these
    one after another in the parent left the rest idle.
    """
    name, live = args
    t0 = time.time()
    with _running(live, f"{name} MPC batch"):
        spec = REGISTRY[name]
        _, _, r, trips = rollout_mpc_batch(spec, spec.make_test_params(), SEEDS)
        out = [float(v) for v in r.sum(axis=1)], int(trips.sum())
    return (*out, time.time() - t0)


def _merge_reports(reports: list[dict]) -> dict:
    """Pool per-seed solver health into one summary for the environment."""
    calls = sum(r.get("solver_calls", 0) for r in reports)
    if not calls:
        return {}
    weighted = sum(
        r.get("solver_mean_iters", 0.0) * r.get("solver_calls", 0) for r in reports
    )
    out = {
        "solver_calls": calls,
        "solver_failures": sum(r.get("solver_failures", 0) for r in reports),
        "solver_capped": sum(r.get("solver_capped", 0) for r in reports),
        "solver_mean_iters": round(weighted / calls, 1),
    }
    # An oracle on the shared solver certifies every solve
    # (``oracles.controller``): the worst of each measure, and the counts.
    for key in sorted({k for r in reports for k in r} - set(out)):
        values = [r[key] for r in reports if key in r]
        out[key] = max(values) if key.startswith("solver_max_") else sum(values)
    return out


def _batch_seeds() -> bool:
    """Whether a gradient planner's ten seeds should be vmapped into one call.

    Always yes. ``vmap`` is the more efficient per unit of work (on patrol,
    0.0043 s per iteration per seed batched against 0.0159 s serial) but is
    not multicore on CPU: 126-147 % of a possible 1400 %. One process per seed
    might still be faster on CPU, but that route has never been measured to
    completion, while the batched one has (the whole suite in 46 min). On a GPU
    batching wins outright, since one seed leaves most of the device idle.
    """
    return True


def _split_by_planner(names: list[str]) -> tuple[list[str], list[str]]:
    """Separate the environments that vmap from the ones that need a process each.

    ``GradientMPC`` is JAX throughout and its ``_optimize`` is a pure function
    of ``(actions_init, state)``, so its ten seeds can batch into one call when
    :func:`_batch_seeds` says so. The Newton and sampling planners keep host
    state between solves (the plan, the episode clock), so they get one
    process per seed.

    The two routes agree to about 0.2 % rather than exactly: vmapped and
    scalar XLA kernels reduce in different orders and a closed loop amplifies
    that over hundreds of steps. Both are valid rollouts of the same
    controller, well inside the contract's tolerance.
    """
    from target_gym.experts.mpc import GradientMPC

    accel = _batch_seeds()
    print(
        f"  seeds parallelised by {'vmap' if accel else 'one process each'} "
        f"({jax.default_backend()})",
        flush=True,
    )
    batched, per_seed = [], []
    for name in names:
        spec = REGISTRY[name]
        if not spec.has_pid or spec.make_mpc is None:
            print(f"  {name:20s} no MPC baseline, skipped", flush=True)
            continue
        probe = spec.make_mpc(spec.make_env(), spec.make_test_params())
        # The batched path vmaps the planner's optimiser over seeds and so
        # bypasses ``GradientMPC.step``: a planner that warm-starts from or is
        # guided by a PID rollout is only itself on the per-seed path.
        stepwise = any(
            getattr(probe, attr, None) is not None
            for attr in ("initial_plan_fn", "guide_plan_fn")
        )
        (
            batched
            if isinstance(probe, GradientMPC) and accel and not stepwise
            else per_seed
        ).append(name)
    return batched, per_seed


def _row(name, pid, mpc=None, trips=0, reports=(), seconds=0.0) -> dict:
    """``name``'s row with the parts recorded here: the PID's returns
    ``pid``, the MPC's ``mpc``, or both. A part passed as ``None`` keeps its
    recorded rows (``records.with_part``)."""
    spec = REGISTRY[name]
    row = {"steps": int(spec.make_test_params().max_steps_in_episode), "seeds": SEEDS}
    if pid is not None:
        row["expert_fingerprint"] = expert_fingerprint(spec)
        row["pid_returns"] = [round(v, 6) for v in pid]
    if mpc is not None:
        row["oracle_fingerprint"] = oracle_fingerprint(spec)
        row["mpc_returns"] = [round(v, 6) for v in mpc]
        row["mpc_trips"] = int(trips)
        row["seconds"] = round(seconds, 1)
        row.update(_merge_reports(list(reports)))
    row = records.stamped(row)
    if pid is None or mpc is None:
        part = "expert" if mpc is None else "oracle"
        return records.with_part(records.load_row("baseline_returns", name), row, part)
    return row


def _report(name: str, row: dict) -> None:
    p = np.mean(row.get("pid_returns", [np.nan]))
    m = np.mean(row.get("mpc_returns", [np.nan]))
    verdict = "MPC leads" if m >= p else f"PID leads by {p - m:.1f}"
    health = ""
    if row.get("solver_calls"):
        bad = row["solver_failures"]
        health = f"  solver {100 * (1 - bad / row['solver_calls']):5.1f}% ok"
        if row["solver_capped"]:
            health += f" ({row['solver_capped']} capped)"
    print(
        f"  {name:20s} PID {p:9.2f}  MPC {m:9.2f}  {verdict:22s} "
        f"trips {row.get('mpc_trips')}  {row.get('seconds', 0):6.0f}s{health}",
        flush=True,
    )


#: How many times a pool may die and be rebuilt before the run gives up.
MAX_POOL_RESTARTS = 3

_WORKERS = {"batch": _mpc_batch_one_env, "pid": _pid_one_seed, "mpc": _mpc_one_seed}

#: Every child process is spawned, never forked. JAX has threads running in
#: this process before any pool starts, and a process forked with threads
#: running can deadlock. Linux forks by default, macOS spawns.
_spawn = mp.get_context("spawn")


def _pool(workers: int) -> cf.ProcessPoolExecutor:
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=_spawn)


#: Resident memory one worker reaches, in GB, for the tasks far above the
#: default. A per-seed worker compiles its own planner, and these compiles
#: peak at several GB (measured on macOS: the formation oracle 7.4, the
#: patrol's 4.0), so four at once take down a 16 GB CI runner.
WORKER_GB = {
    "formation": 8.0,
    "patrol": 4.5,
    "patrol_range_bearing": 4.5,
    # The shared solver's exact Hessians, measured on Linux.
    "plane": 8.5,
    "plane_sine": 8.5,
    "plane_energy": 8.5,
    # The shared-solver column: 14.5 to 16.1 GB per episode, measured on
    # Linux (2026-11-17).
    "distillation": 16.5,
}
DEFAULT_WORKER_GB = 2.0


def _pools(jobs, available: float, cores: int):
    """Split ``jobs`` into ``(jobs, workers)`` pools, one per memory class,
    heaviest first, each as wide as memory and cores allow and never empty."""
    by_need: dict[float, list] = {}
    for job in jobs:
        by_need.setdefault(WORKER_GB.get(job[1], DEFAULT_WORKER_GB), []).append(job)
    return [
        (group, max(1, min(cores, int(available / (need * 1024**3)))))
        for need, group in sorted(by_need.items(), reverse=True)
    ]


def _run_jobs(jobs, workers, inflight, durations, pid_out, mpc_out, batch_out, emit):
    """Run *jobs* to completion, surviving a pool that dies under us.

    ``BrokenProcessPool`` is not recoverable in place: once a worker dies
    abruptly the executor refuses further work. So the outstanding work is
    tracked and a fresh pool is built for whatever is left, with the worker
    count halved each time. Anything already finished is kept: these results
    are independent per seed.
    """
    pending = list(jobs)
    for attempt in range(MAX_POOL_RESTARTS + 1):
        if not pending:
            return
        if attempt:
            workers = max(2, workers // 2)
            print(
                f"  pool died with {len(pending)} job(s) outstanding; "
                f"retrying on {workers} workers",
                flush=True,
            )
        done: set[tuple[str, str, int]] = set()
        try:
            with _pool(workers) as pool:
                futures = {
                    pool.submit(
                        _WORKERS[kind],
                        (name, inflight) if kind == "batch" else (name, seed, inflight),
                    ): (kind, name, seed)
                    for kind, name, seed in pending
                }
                for fut in cf.as_completed(futures):
                    job = futures[fut]
                    kind, name, seed = job
                    result = fut.result()
                    if kind == "pid":
                        pid_out[name][seed], seconds = result
                    elif kind == "batch":
                        *core, seconds = result
                        batch_out[name] = tuple(core)
                    else:
                        *core, seconds = result
                        mpc_out[name][seed] = tuple(core)
                    durations.setdefault(f"{name} {kind.upper()}", []).append(seconds)
                    done.add(job)
                    emit(name)
        except cf.process.BrokenProcessPool:
            pending = [j for j in pending if j not in done]
            continue
        return
    raise RuntimeError(
        f"pool died {MAX_POOL_RESTARTS} times; {len(pending)} job(s) never ran"
    )


def _run_pids(names: list[str], write: bool) -> int:
    """Re-run only the PIDs and report any return that moved; with ``write``,
    record their part (``--part expert``), and otherwise write nothing
    (``--pid-only``).

    Minutes against the full re-record's hour, because nearly all of that is
    MPC, and the MPC's part keeps its own fingerprint. Rows recorded on CI's
    Linux runners can differ from a Mac's in the last bits, so a return counts
    as moved beyond ``records.same``'s tolerance, and any difference at all is
    printed. A refactor that must be bit-identical is better compared against
    a run of its base commit on the same machine.
    """
    rows = records.load("baseline_returns")
    # The recorder keeps no baseline row for a plant without an MPC.
    names = [n for n in names if REGISTRY[n].make_mpc is not None]
    jobs = [(name, seed, None) for name in names for seed in range(SEEDS)]
    with _pool(min(os.cpu_count() or 2, 8)) as pool:
        got = dict(zip(jobs, (value for value, _ in pool.map(_pid_one_seed, jobs))))
    moved = 0
    for name in names:
        new = [round(got[(name, seed, None)], 6) for seed in range(SEEDS)]  # as _row
        if write:
            records.write("baseline_returns", name, _row(name, new))
        old = rows.get(name, {}).get("pid_returns")
        same = old is not None and records.same(old, new)
        moved += not same
        gap = (
            ""
            if old is None or old == new
            else f" (max |d| {np.max(np.abs(np.subtract(old, new))):.3g})"
        )
        print(f"  {name:20s} PID {'unchanged' if same else 'MOVED'}{gap}", flush=True)
    # A recording expects returns to move; only the check fails on them.
    return 1 if moved and not write else 0


def default_envs() -> list[str]:
    """What a run without ``--envs`` records: the scored suite's tasks with
    both controllers whose rows are held current, those not frozen as v1
    (``charter.charter_recorded``). Any other task is recorded only when named."""
    held = charter_recorded()
    return [n for n in held if REGISTRY[n].has_pid and REGISTRY[n].has_mpc]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--envs", nargs="*", default=None, help="default: the scored suite")
    only = ap.add_mutually_exclusive_group()
    only.add_argument(
        "--pid-only",
        action="store_true",
        help="re-run the PIDs only and report returns that moved; writes nothing",
    )
    only.add_argument(
        "--part",
        choices=("expert", "oracle"),
        help="record this part only, keeping the other's as recorded",
    )
    args = ap.parse_args(argv)

    names = args.envs or default_envs()
    if args.pid_only or args.part == "expert":
        return _run_pids(names, write=args.part == "expert")
    with_pid = args.part is None
    batched, per_seed = _split_by_planner(names)
    live = batched + per_seed

    # Only this run's rows are collected here. The file is re-read at write
    # time and these are merged onto whatever it holds *then*, so a second run
    # going at the same time cannot revert rows recorded in the meantime.
    rows: dict[str, dict] = {}
    started = {n: time.time() for n in live}
    # Without the PIDs, nothing to wait for and their part is kept as recorded.
    pid_out: dict[str, list] = {n: [None] * SEEDS * with_pid for n in live}
    mpc_out: dict[str, list] = {n: [None] * SEEDS for n in per_seed}
    batch_out: dict[str, tuple] = {}

    def emit(name: str) -> None:
        """Write the row for *name* once every one of its seeds is in.

        Checkpointing after each environment rather than at the end makes an
        interrupted run resumable with ``--envs`` for whatever is left.
        """
        if name in rows or any(v is None for v in pid_out[name]):
            return
        if name in per_seed:
            if any(v is None for v in mpc_out[name]):
                return
            mpc = [v for v, _, _ in mpc_out[name]]
            ended = sum(n for _, n, _ in mpc_out[name])
            reports = [r for _, _, r in mpc_out[name]]
        else:
            if name not in batch_out:
                return
            mpc, ended = batch_out[name]
            reports = []
        pid = pid_out[name] if with_pid else None
        rows[name] = _row(name, pid, mpc, ended, reports, time.time() - started[name])
        _write(rows)
        _report(name, rows[name])

    # Sized by memory, not by cores. Each worker holds a reverse-mode rollout
    # of 300 MB to 1.45 GB resident, and one per core exhausted RAM and sent
    # the machine swapping. So budget a worker against available RAM and stay
    # under the core count: 2 GB a worker by default, more for the tasks in
    # ``WORKER_GB``, which run first in pools of their own (:func:`_pools`).
    import psutil  # noqa: PLC0415  -- optional, fall back if absent

    try:
        # *Available*, not total: what is already resident is not ours.
        available = psutil.virtual_memory().available
    except Exception:
        available = 12 * 1024**3
    cores = os.cpu_count() or 2

    # Reap our own pool if we are killed. ProcessPoolExecutor cleans up when
    # the ``with`` block exits normally, and not at all when the parent is
    # signalled: the workers are orphaned and keep running, invisible to
    # ``pkill -f record_baselines`` because their command line says
    # ``spawn_main``.
    def _reap(signum, _frame):
        for child in mp.active_children():
            child.terminate()
        sys.exit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _reap)

    manager = _spawn.Manager()
    inflight = manager.dict()
    durations: dict[str, list[float]] = {}
    stop = threading.Event()

    # Every job, as (kind, name, seed), in the order they should start.
    jobs: list[tuple[str, str, int]] = []
    # Expensive environments first (:func:`_by_cost`), and each one's MPC and
    # PID submitted together, because an environment is only checkpointed
    # once both are in. Batched environments start first of all: each is one
    # long job that holds a worker for its whole duration. Their PID seeds
    # follow, so they can be checkpointed as soon as the batch lands.
    for name in _by_cost(batched):
        jobs.append(("batch", name, -1))
    for name in batched:
        jobs += [("pid", name, seed) for seed in range(SEEDS * with_pid)]
    for name in _by_cost(per_seed):
        jobs += [("mpc", name, seed) for seed in range(SEEDS)]
        jobs += [("pid", name, seed) for seed in range(SEEDS * with_pid)]

    watcher = threading.Thread(
        target=_monitor,
        args=(inflight, durations, rows, len(live), stop),
        daemon=True,
    )
    watcher.start()

    for group, workers in _pools(jobs, available, cores):
        names = ", ".join(dict.fromkeys(name for _, name, _ in group))
        print(
            f"  {workers} workers for {names} "
            f"(cores {cores}, {available / 1024**3:.0f} GB available)",
            flush=True,
        )
        _run_jobs(
            group, workers, inflight, durations, pid_out, mpc_out, batch_out, emit
        )
    stop.set()

    _write(rows)
    print(
        f"\n  wrote {' '.join(rows)} to {records.path('baseline_returns', '_').parent}"
    )
    return 0


def _write(rows: dict[str, dict]) -> None:
    """Write each of *rows* to its own task's file, leaving the others as
    they are, which is what makes a partial re-record safe."""
    for name, row in rows.items():
        records.write("baseline_returns", name, row)

    # Drop rows for environments the registry no longer has, or a removed
    # environment leaves a row describing a task that cannot be constructed.
    for name in records.load("baseline_returns"):
        if name not in REGISTRY:
            records.path("baseline_returns", name).unlink()
            print(f"  dropped {name}: no longer in the registry", flush=True)


if __name__ == "__main__":
    sys.exit(main())
