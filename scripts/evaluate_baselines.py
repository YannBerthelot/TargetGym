"""Score the shipped controllers with the reach-and-hold protocol.

Run with ``uv run python scripts/evaluate_baselines.py [--envs ...] [--seeds N]``.
For every plant with a PID (and an MPC where one exists) it runs
``target_gym.eval.evaluate_controller`` on the test episode and writes
``src/target_gym/data/protocol_results/<task>.json``: the long-run cost after burn-in
split into tracking and running cost, the reach cost per target change, the
failure rate, with each plant's fixed settle and its ceiling
(``target_gym.scoring``). ``--table`` prints the room map from the file without
re-running anything.

Unlike the recorded baselines (``record_baselines.py``, one return per
episode), this is the number the benchmark is about: what a controller pays
per step once it is holding, and what a target change costs it.

Each row's two parts carry the same fingerprints as a recorded baseline's
(``provenance.expert_fingerprint`` for ``pid``, ``oracle_fingerprint`` for
``mpc``: the environment's modules, that part's controller code and gains, the
parameter values, the fixed settle and the burn-in the protocol scores from,
the hold row's capped at half the episode), so a test can read the MPC's
recorded cost instead of re-running the MPC, and refuse the row once the code
it describes has moved. ``tests/test_reward_contract.py`` does that for the
floor check. ``--part expert`` and ``--part oracle`` score one part and keep
the other's as recorded.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from target_gym import records  # noqa: E402
from target_gym.charter import charter_recorded  # noqa: E402
from target_gym.eval import evaluate_controller, fixed_settle  # noqa: E402
from target_gym.provenance import fingerprints  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402
from target_gym.scoring import ceiling, headroom, score  # noqa: E402


def _fmt(x):
    if x is None or x != x:
        return "—"
    return f"{x:.3g}"


def table(rows: dict) -> str:
    lines = [
        "| plant | ceiling | PID gain (track / run) | MPC gain (track / run) | room | MPC score | PID hold | MPC hold | PID reach B (transient) | MPC reach B (transient) | fail |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    unsettled = []
    for name, r in rows.items():
        pid, mpc = r.get("pid"), r.get("mpc")
        c = r.get("ceiling", float("nan"))

        def cell(m):
            if not m:
                return "—"
            return f"{_fmt(m['gain'])} ({_fmt(m.get('tracking'))} / {_fmt(m.get('running'))})"

        def reach(m, who):
            if not m:
                return "—"
            b = m["reach_cost"]
            mark = ""
            if b is not None and b < 0:
                mark = "†"
                unsettled.append(f"{who} on `{name}`")
            t = m.get("transient_cost")
            return (
                f"{_fmt(b)}{mark} ({_fmt(t)})" if t is not None else f"{_fmt(b)}{mark}"
            )

        # A job-scored row has its reward's own terms and no tracking split,
        # and its ceiling is unknown: no room or score is read on it.
        nan = float("nan")
        b = pid.get("hold_tracking", nan) if pid else nan
        room = headroom(b, c) if pid else nan
        s = score(mpc.get("hold_tracking", nan), b, c) if (pid and mpc) else nan
        fail = max((m["failure_rate"] for m in (pid, mpc) if m), default=float("nan"))
        lines.append(
            f"| `{name}` | {_fmt(c)} | {cell(pid)} | {cell(mpc)} | {_fmt(room)} | {_fmt(s)} | "
            f"{_fmt(pid['hold']) if pid else '—'} | {_fmt(mpc['hold']) if mpc else '—'} | "
            f"{reach(pid, 'PID')} | {reach(mpc, 'MPC')} | {_fmt(fail)} |"
        )
    lines.append("")
    lines.append(
        "Reach B is each controller's transient cost above its *own* hold level "
        "(Theorem 4's bias), so it is not comparable between two controllers "
        "whose holds differ: a controller holding far off shows a small B "
        "because its level swallows its transient. The number in parentheses "
        "is the transient's summed cost, not relative to anything, and is the "
        "one to compare across controllers."
    )
    if unsettled:
        lines.append(
            "† cost still rising at the end of the window (no hold reached, "
            'so the transient is cheaper than the "hold" level and B is '
            "negative): " + ", ".join(unsettled) + "."
        )
    return "\n".join(lines)


def default_envs() -> list[str]:
    """What a run without ``--envs`` scores: the scored suite's tasks with a
    PID whose rows are held current, those not frozen as v1
    (``charter.charter_recorded``). Any other task is scored only when named."""
    return [n for n in charter_recorded() if REGISTRY[n].has_pid]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--envs", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=3, help="the oracle's seeds")
    ap.add_argument("--expert-seeds", type=int, default=10)
    ap.add_argument(
        "--table", action="store_true", help="print the room map from the file"
    )
    ap.add_argument(
        "--part",
        choices=("expert", "oracle"),
        help="score this part only, keeping the other's as recorded",
    )
    args = ap.parse_args()
    rows = records.load("protocol_results")
    if args.table:
        print(table(rows))
        return 0
    kinds = {"expert": ("pid",), "oracle": ("mpc",), None: ("pid", "mpc")}[args.part]
    names = args.envs or default_envs()
    for name in names:
        spec = REGISTRY[name]
        p = spec.make_test_params()
        fp = fingerprints(spec)
        row = {
            "rho_floor": float(getattr(p, "rho_floor", float("nan"))),
            "rho_floor_tracking": float(getattr(p, "rho_floor_tracking", float("nan"))),
            "ceiling": ceiling(name, p),
            "settle": fixed_settle(name),
            "seeds": args.seeds,
            "pid_seeds": args.expert_seeds,
        }
        for kind, part in (("pid", "expert"), ("mpc", "oracle")):
            if kind not in kinds or part not in fp:
                continue
            row[f"{part}_fingerprint"] = fp[part]
            t0 = time.time()
            seeds = args.expert_seeds if kind == "pid" else args.seeds
            m = evaluate_controller(name, kind, seeds=seeds)
            m = {k: (float(v) if v == v else None) for k, v in m.items()}
            m["seconds"] = round(time.time() - t0, 1)
            row[kind] = m
            print(
                f"  {name:20s} {kind:3s} gain={m['gain']:.4g} hold={m['hold']:.4g} "
                f"track={m.get('tracking', float('nan')):.4g} "
                f"run={m.get('running', float('nan')) or 0:.4g} reach={m['reach_cost']:.4g} "
                f"fail={m['failure_rate']:.2f} [{m['seconds']}s]",
                flush=True,
            )
        fresh = records.stamped(row)
        if args.part:
            fresh = records.with_part(rows.get(name, {}), fresh, args.part)
        rows[name] = fresh
        records.write("protocol_results", name, fresh)
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
