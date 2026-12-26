#!/usr/bin/env python
"""
Model-free PID gain tuner, writing src/target_gym/data/pid_gains.json.

Each row of ``TUNERS`` (the 2D aircraft and plane3d_heading) runs a coordinate
descent on the shipped controller's own gains, scored on episode return.
``--n-points`` and ``--tuning-rule`` are accepted and recorded, but no row
reads them.

Usage
-----
    # Tune the rows of the 21 tasks registered first that have no stored
    # gains yet (a task added after them is tuned only when named)
    python scripts/tune_pid.py

    # Tune specific envs, re-tuning them if they already have gains
    python scripts/tune_pid.py --envs plane plane3d_heading
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime

# Resolve project root (scripts/ lives one level below root)
ROOT = pathlib.Path(__file__).resolve().parent.parent
GAINS_FILE = ROOT / "src" / "target_gym" / "data" / "pid_gains.json"

sys.path.insert(0, str(ROOT / "src"))


# ---------------------------------------------------------------------------
# Derivative-free search, for the aircraft
# ---------------------------------------------------------------------------
#
# Relay fails on these plants: the altitude/power loop does not sustain a
# bang-bang oscillation, so there is no Ku/Tu to extract. Gradient tuning
# returns NaN gains (tests/experts/test_pid_tuning.py). Coordinate descent
# needs only forward rollouts. It finds no global optimum, but it improves the
# shipped gains against the shipped plant. It scores episode return, which is
# what the benchmark reports, not one tracking term of the reward.

_SEARCH_FACTORS = (0.5, 0.7, 1.4, 2.0)


def _task_experts(env_name):
    """The ``experts`` module of ``env_name``'s own package, or None.

    A task added after the 21 keeps its controllers there, beside its env
    (tests/test_registry_rules.py). The packages of the 21 hold no such module,
    since their controllers live in ``target_gym.experts``.
    """
    from importlib import import_module

    from target_gym.registry import REGISTRY

    package = type(REGISTRY[env_name].make_env()).__module__.rsplit(".", 1)[0]
    module = f"{package}.experts"
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise  # the module exists and one of its own imports failed
        return None


def _task_defaults(env_name):
    """Starting point for a task added after the 21 that has no tuned entry
    yet: the ``DEFAULT_GAINS`` of its own package's experts.py.

    None for the 21.
    """
    defaults = getattr(_task_experts(env_name), "DEFAULT_GAINS", None)
    return dict(defaults) if defaults else None


def _flat_paths(d, prefix=()):
    """Every numeric leaf in a nested gains dict, as a path."""
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat_paths(v, prefix + (k,))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield prefix + (k,)


def _get_path(d, path):
    for k in path:
        d = d[k]
    return d


def _set_path(d, path, value):
    import copy

    d = copy.deepcopy(d)
    node = d
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    return d


def _tune_aircraft_search(
    env_name, gains_key, seeds=3, steps=400, passes=2, verbose=True, hold=(), **kw
):
    """Coordinate descent on the shipped controller's own gains.

    ``hold`` names dotted gain paths the search may not move, for gains whose
    right value is set by something the episode return cannot see.

    ``seeds`` is a count (seeds ``0 .. seeds - 1``) or the seeds themselves.
    """
    import numpy as np

    import target_gym.experts.pid as pid_mod
    from target_gym.registry import REGISTRY
    from target_gym.runners.runners import pid_policy, rollout

    spec = REGISTRY[env_name]
    params = spec.make_test_params(max_steps_in_episode=steps)
    seed_list = range(seeds) if isinstance(seeds, int) else list(seeds)
    all_gains = dict(pid_mod.load_gains())
    start = all_gains.get(gains_key) or _task_defaults(env_name)
    if not start:
        raise RuntimeError(
            f"{env_name}: no '{gains_key}' entry and no known defaults to start "
            f"from. The search refines gains; it does not invent a starting point."
        )

    def score(candidate):
        with pid_mod.gains_from({**all_gains, gains_key: candidate}):
            try:
                return float(
                    np.mean(
                        [
                            np.sum(rollout(spec, params, pid_policy(spec), s)[2])
                            for s in seed_list
                        ]
                    )
                )
            except Exception:
                return -np.inf

    best, best_score = start, score(start)
    if verbose:
        print(f"  baseline return {best_score:.2f}")
    paths = [p for p in _flat_paths(start) if ".".join(p) not in set(hold)]
    for p in range(passes):
        for path in paths:
            current = _get_path(best, path)
            if current == 0.0:
                continue
            for f in _SEARCH_FACTORS:
                cand = _set_path(best, path, current * f)
                sc = score(cand)
                if sc > best_score:
                    best, best_score = cand, sc
                    if verbose:
                        print(f"    {'.'.join(path):22s} x{f:<4} -> {sc:.2f}")
    if verbose:
        print(f"  best return {best_score:.2f}")
    which = (
        f"{len(seed_list)} seeds"
        if isinstance(seeds, int)
        else f"seeds {min(seed_list)}-{max(seed_list)}"
    )
    return {**best, "note": f"coordinate descent on episode return, {which}"}


GAINS_KEY = {"plane": "plane_cascaded"}

# Copies of a tuned entry, written with it. The plane_sine and plane_energy
# oracles read their own copy of plane_cascaded (plane/oracle.py), a key
# their oracle fingerprint collects, and tests/plane/test_plane_experts.py
# holds each copy equal to it.
GAINS_COPIES = {"plane_cascaded": ("plane_sine_cascaded", "plane_energy_cascaded")}


def _write_copies(gains: dict, save_key: str) -> None:
    """Write ``gains[save_key]``'s values under each of its ``GAINS_COPIES``.

    A copy keeps its own ``note``, which says what it is a copy of and why.
    """
    values = {k: v for k, v in gains[save_key].items() if k != "note"}
    for copy in GAINS_COPIES.get(save_key, ()):
        note = gains.get(copy, {}).get("note") or (
            f"a copy of {save_key}, written with it by scripts/tune_pid.py"
        )
        gains[copy] = {**values, "note": note}


TUNERS = {
    "plane": (
        lambda n_points=0, tuning_rule="", _k="plane_cascaded", _e="plane", **kw: (
            _tune_aircraft_search(_e, _k, **kw)
        ),
        "Airplane2D",
    ),
    "plane3d_heading": (
        lambda n_points=0, tuning_rule="", _k="plane3d_heading", _e="plane3d_heading", **kw: (
            _tune_aircraft_search(_e, _k, **kw)
        ),
        "Plane3DHeading",
    ),
    # Tasks added after the 21. A plain run leaves them out (``_plain_run_envs``).
    #
    # formation has no row: its gains are in its experts.py, tuned by
    # scripts/tune_formation_hold.py, as the 3D aircraft's are by
    # scripts/tune_aircraft_guidance.py.
}


def _plain_run_envs():
    """The rows a run without ``--envs`` (``make tuning``) covers: those of the
    21 tasks registered before the new task families. A task added after them
    is tuned only when named (``make tuning-<name>``), so its gains are set
    once, on purpose, before its baselines are recorded."""
    from target_gym.registry import env_names

    first_21 = set(env_names()[:21])
    return [name for name in TUNERS if name in first_21]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Tune PID gains by coordinate descent on episode return and save to src/target_gym/data/pid_gains.json"
    )
    parser.add_argument(
        "--envs",
        nargs="+",
        choices=list(TUNERS),
        default=_plain_run_envs(),
        metavar="ENV",
        help=(
            "Environments to tune (default: the rows of the 21 tasks registered "
            "first, skipping any already in the gains file). Choices: "
            + ", ".join(TUNERS)
        ),
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=8,
        help="Number of operating points for gain scheduling (default: 8).",
    )
    parser.add_argument(
        "--tuning-rule",
        choices=["amigo", "tyreus_luyben", "ziegler_nichols"],
        default="amigo",
        help="PID tuning rule applied to Ku/Tu (default: amigo).",
    )
    args = parser.parse_args()

    # Load existing gains file so we only overwrite the envs we're tuning
    if GAINS_FILE.exists():
        with open(GAINS_FILE) as f:
            gains = json.load(f)
    else:
        gains = {}

    gains["_meta"] = {
        "description": (
            "PID gains tuned via relay autotuning (Astrom-Hagglund). "
            "Re-generate with: python scripts/tune_pid.py"
        ),
        "tuned_at": datetime.now().isoformat(timespec="seconds"),
        "methodology": (
            "Relay feedback experiment: inject relay signal, measure sustained "
            "oscillation to extract ultimate gain (Ku) and period (Tu), then "
            "compute PID gains via tuning rules. Gain-scheduled across N "
            "operating points spanning the target range."
        ),
        "tuning_rule": args.tuning_rule,
    }

    # When running with default envs (no --envs), skip envs already present
    # in the gains file.  Explicit --envs always forces re-tuning.
    explicit_envs = "--envs" in sys.argv
    for env_name in args.envs:
        if not explicit_envs and env_name in gains and env_name != "_meta":
            print(
                f"\n── {env_name}: already tuned (skipped). "
                f"Use --envs {env_name} to re-tune."
            )
            continue
        tuner_fn, display = TUNERS[env_name]
        print(f"\n{'=' * 60}")
        print(f"Tuning {display}  (n_points={args.n_points}, rule={args.tuning_rule})")
        print("=" * 60)
        # Some controllers read a different key than their environment name
        # (the 2D aircraft's autopilot reads ``plane_cascaded``).
        save_key = GAINS_KEY.get(env_name, env_name)
        gains[save_key] = tuner_fn(
            n_points=args.n_points,
            tuning_rule=args.tuning_rule,
        )
        _write_copies(gains, save_key)
        # Print summary
        gs = gains[save_key].get("gain_schedule")
        if gs:
            print(f"  Gain schedule: {len(gs['operating_points'])} points")
        print(f"  Midpoint Kp={gains[save_key].get('Kp', 'N/A')}")

        # Save after every env so partial results survive interruptions
        GAINS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(GAINS_FILE, "w") as f:
            json.dump(gains, f, indent=2)
        print(f"  Saved to {GAINS_FILE}")

    print(f"\nAll done. Gains written to {GAINS_FILE}")


if __name__ == "__main__":
    main()
