"""The kiln's room on the money score (v1 build, 2026-12-05): the observation-only
MPC at a re-plan interval against the frozen reference, on the probe's seeds.

    python kiln_room.py mpc SEED EVERY OUT [low]   # one MPC episode, tg.score's path
    python kiln_room.py compare OUT [low]          # reference on the same seeds, headline

``low`` scores at the off-spec bracket's low end (EUR 1.176/t per % of free lime
over the limit, nothing more; ``LOW``) while the MPC keeps planning at the whole
value, so its saving there is a lower bound on what an MPC priced at the low end
would save.

Run from a checkout with PYTHONPATH=src:scripts.
"""

from __future__ import annotations

import json
import pathlib
import platform
import sys
import time

import numpy as np

TASK = "cement_kiln"
#: The bracket's low end: -2 % strength per +1 % free lime (P7) at the
#: clinker's EUR 58.8/t (P5), and no whole-value charge.
LOW = {"off_spec_value": 0.0, "off_spec_per_percent": 0.02 * 58.8}
WHOLE = {"off_spec_value": 58.8, "off_spec_per_percent": 0.0}


def mpc(seed: int, every: int, out: pathlib.Path, low: bool = False) -> None:
    import record_v1

    from target_gym.cement_kiln import oracle

    build = oracle.observation_only_mpc

    def whole_planned(env, params, plan):
        return build(env, params, plan.replace(**WHOLE), every=every)

    oracle.observation_only_mpc = whole_planned
    if low:
        scored = record_v1.scenario_params
        record_v1.scenario_params = lambda t, s: scored(t, s).replace(**LOW)
    root = out / f"every{every}{'-low' if low else ''}"
    t0 = time.perf_counter()
    record_v1.run_episodes(TASK, "mpc", [("normal", seed)], root=root)
    rec = root / TASK / "mpc" / f"normal_{seed}_{platform.node()}.json"
    r = json.loads(rec.read_text())
    r["wall_seconds"] = time.perf_counter() - t0
    rec.write_text(json.dumps(r))
    print(
        seed, every, r["episode"]["cost"], r["episode"].get("trip"), r["wall_seconds"]
    )


def compare(out: pathlib.Path, low: bool = False) -> None:
    import target_gym as tg
    from target_gym import scorecard, scoring
    from target_gym.registry import get

    spec, ref = get(TASK), tg.make_reference(TASK)
    rows = {}
    for folder in sorted(out.glob("every*")):
        if folder.name.endswith("-low") != low:
            continue
        eps = [
            json.loads(p.read_text()) for p in (folder / TASK / "mpc").glob("*.json")
        ]
        eps.sort(key=lambda e: e["seed"])
        seeds = [e["seed"] for e in eps]
        params = ref.params("normal").replace(**(LOW if low else WHOLE))
        r = scorecard.rollouts(spec, params, ref, seeds, terms=True)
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
    name = "room-low.json" if low else "room.json"
    (out / name).write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "mpc":
        mpc(int(rest[0]), int(rest[1]), pathlib.Path(rest[2]), rest[3:] == ["low"])
    else:
        compare(pathlib.Path(rest[0]), rest[1:] == ["low"])
