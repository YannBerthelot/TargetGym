"""Record how well the shipped controllers actually control, for CI to check.

Why this is a script and not a test
-----------------------------------
Measuring it costs about forty minutes of CPU, nearly all of it in four
environments: a single 2D-aircraft MPC step optimises a 90-step rollout fifty
times over, so one parametrisation took 836 s of a 19:47 slow job. Because
pytest-xdist parallelises across tests and not within one, that single test set
about 70% of the job's wall-clock floor, and on GitHub's slower four-core
runners it approached the job's 30-minute timeout on its own.

The answer only changes when the physics, the controllers or their gains change,
which most merges do not touch. So the measurement is taken here, by hand, and
committed to ``src/target_gym/data/baseline_returns/<task>.json``; CI reads the recorded numbers and
checks the contract against them.

That is only safe if a stale record cannot pass silently. Each record's two
parts, the PID's returns and the MPC's, carry a fingerprint each, of the
environment's modules, that part's controller code and gains, and the
parameter values, so a record that no longer describes the tree is refused
rather than believed. See ``target_gym.provenance``.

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
# measurement. During the work these baselines came from, an MPC scored 277 on
# seed 0 and 65 on seed 1 -- an average of the two looks healthy where the
# ten-seed truth was -61.
#
# Ten rather than five because this file is now the *only* place these numbers
# are measured. docs/baselines.md used to publish a separate ten-seed table
# alongside a five-seed contract, which is two measurements of one quantity and
# a guarantee they eventually disagree. The published table is generated from
# this artifact instead, so the contract and the claim cannot drift apart.
#
# Episodes come from each environment's scored configuration, which since the
# episode-length audit satisfy N >= max(10 * tau_actuator, 1 * T_period) -- long
# enough that holding the target, not reaching it, is what is being scored.
SEEDS = 10


@contextlib.contextmanager
def _running(live, key):
    """Announce this job while it runs, so the monitor can see it in flight.

    A pool hides the difference between queued and slow. Without this the only
    signal a job exists is its result, which is exactly how a glass-furnace
    seed ran for seventy minutes against a three-minute median with nothing on
    screen to say so.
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

    Longest-processing-time-first is the standard greedy schedule and it is
    worth the two lines: the seeds that set the wall-clock have to start in the
    first wave, not the last. An environment with no recorded time sorts first,
    because an unknown cost is more likely to be a new expensive one than a new
    cheap one, and being wrong about that costs nothing.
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

    A pool reports results and nothing else, so between one environment
    finishing and the next there is silence, and silence looks the same whether
    the run is healthy or wedged. It was not a cosmetic problem: a furnace seed
    ran seventy minutes against a three-and-a-half-minute median and the only
    way to find out was to go looking.

    So the summary line is unconditional, and any seed running past
    ``STRAGGLER_FACTOR`` times the median already measured for its own
    environment gets named on its own line. Its own environment, because the
    seeds differ across the suite by four orders of magnitude and a global
    median would flag every furnace seed and no reactor one.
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
    vmapped rollout on CPU is not multicore -- measured at 126-147% of a
    fourteen-core machine -- so running these seven one after another in the
    parent left twelve cores idle for forty minutes while the pool sat empty.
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

    Currently always yes, and the CPU case is the interesting one.

    ``vmap`` is the more efficient of the two per unit of work -- measured on
    patrol, 0.0043 s per iteration per seed batched against 0.0159 s serial --
    but it is **not multicore on CPU**: measured at 126-147% of a possible
    1400% here, because its speedup comes from SIMD and amortised dispatch
    rather than from using more cores. That argues for one process per seed on
    CPU, and it is what this did for a while.

    It stays batched anyway, and the honest reason is that the per-seed route
    has **never been measured to completion here**. Two attempts: one killed at
    26 min while still on its first environment, one killed at 37 min with five
    of patrol's ten seeds done. The "26 min" that briefly justified switching
    was a progress line, not a result -- the run had not finished. Against that,
    the batched route is measured: patrol in 2755 s, the whole suite in 46 min.

    There is a plausible mechanism for why it struggled, which is that the
    worker count here is set by memory rather than cores -- each planner holds
    0.3-1.45 GB of reverse-mode rollout, so 24 GB affords five to eight workers,
    not fourteen -- and one worker per core exhausted RAM and drove the machine
    into swap at load 158. But that is a hypothesis about an unfinished run, not
    a comparison, and it should not be written down as though it were one.

    On a GPU batching wins outright anyway: the device needs thousands of
    independent lanes to be busy, so one seed leaves most of it idle, while ten
    processes would be ten contexts contending for one device.

    Worth revisiting properly: run both routes to completion on the same
    machine, same worker count, and compare finished numbers. Until someone
    does, batching is the only option with a measurement behind it.
    """
    return True


def _split_by_planner(names: list[str]) -> tuple[list[str], list[str]]:
    """Separate the environments that vmap from the ones that need a process each.

    Two things decide this. ``GradientMPC`` is JAX throughout and its
    ``_optimize`` is a pure function of ``(actions_init, state)``, so its ten
    seeds *can* batch into one call; the Newton and sampling planners keep
    host state between solves (the plan, the episode clock), so they always
    get one process per seed, which parallelises cleanly.

    Whether the ones that can batch actually do is a property of the machine,
    not of the environment -- see :func:`_batch_seeds`. On a GPU they batch; on
    CPU they get a process each, because a vmapped rollout there uses about one
    and a half cores no matter how many are free.

    The two routes agree to about 0.2% rather than exactly: vmapped and scalar
    XLA kernels reduce in different orders and a closed loop amplifies that
    over hundreds of steps. Both are valid rollouts of the same controller, so
    a record taken on a GPU and one taken on CPU differ at that level, well
    inside the contract's tolerance.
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
        # guided by a PID rollout is only itself on the per-seed path (the 2D
        # aircraft and patrol, and the wind turbine's planner before the oracle
        # audit). Recording it batched measured a different controller from
        # the one every other script runs.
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
#: running can deadlock: Linux forks by default, and on GitHub's runners every
#: recording job hung with no seed done until its timeout. macOS spawns by
#: default, which is why local runs never showed it.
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
    abruptly the executor refuses further work, so a single dead child takes
    down an hour-long run. It happened twice in one evening here, once under
    genuine memory exhaustion at fourteen workers and once at eight with 17 GB
    free, which means the cause is not fully understood -- all the more reason
    not to let it be fatal.

    So the outstanding work is tracked explicitly and a fresh pool is built for
    whatever is left, with the worker count halved each time on the assumption
    that a pool which just died was asking too much of the machine. Anything
    already finished is kept: these results are independent per seed.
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

    Minutes against the full re-record's hour or more, because nearly all of
    that is MPC, and the MPC's part keeps its own fingerprint, so the written
    form refreshes a row an expert change left stale. The check is the quick
    local one for a change meant to leave the PIDs alone. Rows recorded on
    CI's Linux runners can differ from a Mac's in the last bits, so a return
    counts as moved beyond ``records.same``'s tolerance, and any difference at
    all is printed: a refactor that must be bit-identical is better compared
    against a run of its base commit on the same machine.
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

    # Only this run's rows are collected here; the file is re-read at write
    # time and these are merged onto whatever it holds *then*. A run takes
    # tens of minutes, and reading the file at startup meant a second run --
    # a forgotten `--envs` job left going in another terminal -- would write
    # its hour-old snapshot over every row recorded in the meantime, silently
    # reverting them. That happened here: a stale two-environment job from an
    # earlier session was still running, 1h49m in, and would have reverted a
    # full twenty-environment re-record on finishing.
    rows: dict[str, dict] = {}
    started = {n: time.time() for n in live}
    # Without the PIDs, nothing to wait for and their part is kept as recorded.
    pid_out: dict[str, list] = {n: [None] * SEEDS * with_pid for n in live}
    mpc_out: dict[str, list] = {n: [None] * SEEDS for n in per_seed}
    batch_out: dict[str, tuple] = {}

    def emit(name: str) -> None:
        """Write the row for *name* once every one of its seeds is in.

        Checkpointing after each environment rather than at the end. A run that
        died or was interrupted used to lose everything, because the file was
        written once after the loop. That cost a full re-record twice: once
        when a serial run was killed to parallelise it, and once when a single
        pathological glass-furnace seed ran twenty times its siblings and there
        was no way to stop waiting without discarding twelve finished
        environments. Writing as we go makes an interrupted run resumable with
        ``--envs`` for whatever is left.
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

    # Sized by memory, not by cores.
    #
    # Each worker holds a reverse-mode rollout and measures 300 MB to 1.45 GB
    # resident, averaging about 700 MB. One per core put fourteen of them on
    # this machine, which is ~10 GB, exhausted RAM and sent it swapping: pages
    # free fell to 4874, the compressor held 3.4 M pages, and the load average
    # reached 158 on fourteen cores while every worker sat at a well-behaved
    # 95% CPU. Nothing finished in ten minutes. The load was threads blocked on
    # memory, not contention for cores, which is why capping threads earlier
    # changed nothing.
    #
    # So budget a worker against available RAM and stay under the core count:
    # 2 GB a worker by default, more for the tasks in ``WORKER_GB``, which run
    # first in pools of their own (:func:`_pools`).
    import psutil  # noqa: PLC0415  -- optional, fall back if absent

    try:
        # *Available*, not total. This machine has 24 GB, so budgeting against
        # the total allowed sixteen workers -- more than its fourteen cores,
        # i.e. no cap at all -- while the run that thrashed used only ~10 GB.
        # The difference is everything already resident: the compressor alone
        # held 3.4 M pages before the run started.
        available = psutil.virtual_memory().available
    except Exception:
        available = 12 * 1024**3
    cores = os.cpu_count() or 2

    # Reap our own pool if we are killed.
    #
    # ProcessPoolExecutor cleans up when the ``with`` block exits normally, and
    # not at all when the parent is signalled: the workers are orphaned and
    # keep running. Killing two interrupted runs left fifty of them alive for
    # two and a half hours, one holding 48 minutes of CPU, and they are
    # invisible to ``pkill -f record_baselines`` because a spawned child's
    # command line says ``spawn_main``. The next run then looked wedged for six
    # minutes with nothing in flight, because its workers could not get a core.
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
    # Expensive environments first, and each one's MPC and PID submitted
    # together.
    #
    # Together, because an environment is only checkpointed once both are
    # in. Queueing every MPC ahead of every PID put the long pole first but
    # meant nothing could be written until the *last* MPC seed finished,
    # which is the reporting blackout this whole run is meant to end.
    #
    # Expensive first, ordered by what the previous record says each one
    # cost, so the seeds that set the wall-clock start in the first wave
    # instead of the last. Self-tuning: the file it reads is the one this
    # script writes.
    # Batched environments first: they are the longest single jobs in the
    # suite and each occupies one worker for its whole duration, so they
    # have to start in the first wave or they set the wall-clock alone.
    # Their PID seeds follow immediately, so those environments can be
    # checkpointed as soon as the batch lands.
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
    # environment leaves a fossil for ever. ``plane_steps`` sat in the
    # records after being absorbed into ``plane_energy``, describing a task
    # that cannot be constructed.
    for name in records.load("baseline_returns"):
        if name not in REGISTRY:
            records.path("baseline_returns", name).unlink()
            print(f"  dropped {name}: no longer in the registry", flush=True)


if __name__ == "__main__":
    sys.exit(main())
