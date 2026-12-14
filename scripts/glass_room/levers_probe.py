"""The four levers' room probe (docs/proposals/glass-furnace-levers.md, section 3): one
episode of a line on a scenario and seed, through the scored path
(``scorecard.host_episode``), with what it did with each lever and how long it took.

    python levers_probe.py LINE SCENARIO SEED OUT.json [STEPS]

LINE is ``truth`` (the planner without foresight on the true state: the registry's
oracle without a seed, on the planner's params, all four levers), ``mpc`` (the
observation-only MPC, ``record_v1.mpc``) or ``reference`` (the frozen reference).
STEPS shortens the episode, for timing. The actions played are saved beside OUT
(``OUT.actions.npy``), so the episode can be replayed for its bill by term. Run from
the repository's root.
"""

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, "scripts")
import record_v1  # noqa: E402

from target_gym import registry, scorecard  # noqa: E402
from target_gym.api import FullState  # noqa: E402
from target_gym.experts.mpc import plan_params  # noqa: E402
from target_gym.glass_furnace import env_jax as E  # noqa: E402
from target_gym.glass_furnace import oracle as O  # noqa: E402

TASK = "glass_furnace"


class Watched:
    """A policy, its actions kept as the env reads them."""

    def __init__(self, policy, full=False):
        self.policy, self.full, self.actions = policy, full, []

    def reset(self):
        self.actions = []
        if callable(getattr(self.policy, "reset", None)):
            self.policy.reset()

    def __call__(self, obs, state=None):
        a = self.policy(obs, state) if self.full else self.policy(obs)
        self.actions.append(np.asarray(a, np.float64).reshape(-1))
        return a


def main(line, scenario, seed, out, steps=None):
    spec, env = registry.get(TASK), registry.get(TASK).make_env()
    params = record_v1.scenario_params(TASK, scenario)
    if steps:
        params = params.replace(max_steps_in_episode=int(steps))
    plan = plan_params(spec, params)
    if line == "truth":
        oracle = O.GlassOracle(env, plan, levers=True)
        watched = Watched(lambda obs, state: oracle.step(obs, state), full=True)
        policy, planner = FullState(watched), oracle
    elif line == "mpc":
        mpc = O.observation_only_mpc(env, params, plan)
        watched = Watched(mpc)
        policy, planner = watched, mpc.planner
    elif line == "reference":
        from target_gym import api as tg

        ref = tg.make_reference(TASK)
        params = ref.params(scenario)
        watched = Watched(tg.as_policy(ref))
        policy, planner = watched, None
    else:
        raise SystemExit(f"unknown line {line}")
    t0 = time.time()
    rec = scorecard.host_episode(spec, params, policy, seed)
    acts = np.stack(watched.actions)
    boost = np.asarray(E.to_boost(acts[:, 1], params)) / 1e6
    tilt = np.asarray(E.to_tilt(acts[:, 2], params))
    cullet = np.asarray(E.to_cullet(acts[:, 3], params))
    rec.update(
        line=line, scenario=scenario, seed=int(seed), steps=int(len(acts)),
        wall_s=round(time.time() - t0, 1),
        levers={
            "boost_mw": [float(boost.mean()), float(boost.max())],
            "tilt": [float(tilt.mean()), float(tilt.std())],
            "cullet": [float(cullet.mean()), float(cullet.std())],
        },
    )  # fmt: skip
    if planner is not None:
        plans = planner.plans
        rec["plans"] = dict(
            n=len(plans), kept=int(planner.kept),
            capped=int(sum(q.capped for q in plans)),
            not_converged=int(sum(q.status != 0 for q in plans)),
            violated=int(sum(q.violation > 0 for q in plans)),
        )  # fmt: skip
    pathlib.Path(out).write_text(json.dumps(record_v1._plain(rec), indent=1) + "\n")
    np.save(pathlib.Path(out).with_suffix(".actions.npy"), acts)  # for a replay's split
    print(
        json.dumps({k: rec[k] for k in ("line", "scenario", "seed", "cost", "wall_s")})
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], a[4] if len(a) > 4 else None)
