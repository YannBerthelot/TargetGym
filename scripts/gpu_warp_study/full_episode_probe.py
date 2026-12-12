"""Whole wind record episodes on GPU, to compare with the CPU record's (study
code for docs/proposals/gpu-warp-study.md).

PR 347's ``record_v1.run_batched`` for one scenario: the record's own line
(``oracle.observation_only_mpc`` on ``scenario_params``), the seeds stepped in
lockstep (``lockstep.Batch``), each episode through ``scorecard.host_episode``,
whose result the CPU record saves under ``.v1_episodes/``. ``--fix`` applies
``record_path_probe.fix_restoration``. ``--hold FILE`` keeps the hold back-off
(half an hour's solve) in FILE, read when it exists, for a second process on
the same scenario. Prints one JSON line per episode. Needs PR 347's
``target_gym/lockstep.py`` on the path.

    python full_episode_probe.py --scenario normal --seeds 203 206 207 [--fix] [--hold F]
"""

import argparse
import json
import pathlib
import sys
import time

import jax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="normal")
    ap.add_argument("--seeds", type=int, nargs="+", default=[203, 206, 207])
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--hold", type=pathlib.Path)
    args = ap.parse_args()
    if args.fix:
        from record_path_probe import fix_restoration

        fix_restoration()
    sys.path.insert(0, "scripts")
    import record_v1 as R

    from target_gym import lockstep, registry
    from target_gym.energy.wind_turbine import oracle as O
    from target_gym.experts.mpc import plan_params

    # Measurement only: the same value for every lane, built once (PR 347).
    real, memo = O.hold_backoff, {}

    def hold(env, p):
        if args.hold and args.hold.exists():
            return json.loads(args.hold.read_text())["hold"]
        value = memo.setdefault((id(env), id(p)), real(env, p))
        if args.hold:
            args.hold.write_text(json.dumps({"hold": value}))
        return value

    O.hold_backoff = hold
    task = "wind_turbine"
    spec = registry.get(task)
    env = spec.make_env()
    params = R.scenario_params(task, args.scenario)
    plan = plan_params(spec, params)
    t0 = time.perf_counter()
    group = lockstep.Batch(
        [O.observation_only_mpc(env, params, plan) for _ in args.seeds]
    )
    built = time.perf_counter() - t0
    episodes = group.episodes(spec, params, args.seeds)
    wall = time.perf_counter() - t0 - built
    for seed, e in zip(args.seeds, episodes):
        print(json.dumps({
            "scenario": args.scenario, "seed": seed, "fix": args.fix,
            "lanes": len(args.seeds), "device": jax.devices()[0].device_kind,
            "build_s": built, "wall_s": wall, "episode": e,
        }, default=float), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
