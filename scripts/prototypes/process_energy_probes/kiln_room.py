"""The kiln's room on the money score (v1 build, 2026-12-05): the observation-only
MPC at a re-plan interval against the frozen reference, on the probe's seeds.

    python kiln_room.py mpc SEED EVERY OUT      # one MPC episode, tg.score's path
    python kiln_room.py compare OUT             # reference on the same seeds, headline

Run from a checkout with PYTHONPATH=src:scripts.
"""

from __future__ import annotations

import functools
import json
import pathlib
import platform
import sys
import time

import numpy as np

TASK = "cement_kiln"


def mpc(seed: int, every: int, out: pathlib.Path) -> None:
    import record_v1

    from target_gym.cement_kiln import oracle

    oracle.observation_only_mpc = functools.partial(
        oracle.observation_only_mpc, every=every
    )
    root = out / f"every{every}"
    t0 = time.perf_counter()
    record_v1.run_episodes(TASK, "mpc", [("normal", seed)], root=root)
    rec = root / TASK / "mpc" / f"normal_{seed}_{platform.node()}.json"
    r = json.loads(rec.read_text())
    r["wall_seconds"] = time.perf_counter() - t0
    rec.write_text(json.dumps(r))
    print(
        seed, every, r["episode"]["cost"], r["episode"].get("trip"), r["wall_seconds"]
    )


def compare(out: pathlib.Path) -> None:
    import target_gym as tg
    from target_gym import scorecard, scoring
    from target_gym.registry import get

    spec, ref = get(TASK), tg.make_reference(TASK)
    rows = {}
    for folder in sorted(out.glob("every*")):
        eps = [
            json.loads(p.read_text()) for p in (folder / TASK / "mpc").glob("*.json")
        ]
        eps.sort(key=lambda e: e["seed"])
        seeds = [e["seed"] for e in eps]
        r = scorecard.rollouts(spec, ref.params("normal"), ref, seeds, terms=True)
        expert = scorecard.episode_costs(spec, r)
        policy = np.array([e["episode"]["cost"] for e in eps])
        h = scoring.headline({"normal": {"policy": policy, "reference": expert}},
                             {"normal": 1.0})  # fmt: skip
        rows[folder.name] = dict(
            seeds=seeds, mpc=policy.tolist(), expert=expert.tolist(),
            saving=h["saving"], saving_ci=h["saving_ci"],
            trips=[e["episode"].get("trip") for e in eps],
            seconds=[round(e.get("wall_seconds", 0.0)) for e in eps],
            off_spec_expert=np.asarray(r["term:off_spec"]).sum(axis=1).tolist(),
        )  # fmt: skip
        print(folder.name, json.dumps(rows[folder.name], default=float))
    (out / "room.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "mpc":
        mpc(int(rest[0]), int(rest[1]), pathlib.Path(rest[2]))
    else:
        compare(pathlib.Path(rest[0]))
