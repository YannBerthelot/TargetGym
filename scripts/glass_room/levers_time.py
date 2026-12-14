"""Time the first plan of a full episode, the probe's longest solve, for a line of
``levers_probe.py`` (``truth`` or ``mpc``): wall seconds, and the plan's solve record.

    python levers_time.py LINE SCENARIO SEED

An episode re-plans every 4 h knot on a horizon that shrinks to the episode's end, so its
cost is about half the knots times this first plan's.
"""

import json
import sys
import time

import jax

sys.path.insert(0, "scripts")
import record_v1  # noqa: E402

from target_gym import registry  # noqa: E402
from target_gym.experts.mpc import plan_params  # noqa: E402
from target_gym.glass_furnace import oracle as O  # noqa: E402

line, scenario, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = registry.get("glass_furnace")
env = spec.make_env()
try:
    params = record_v1.scenario_params("glass_furnace", scenario)
except Exception:  # the reference not yet frozen on this plant: the scored params
    from target_gym import api as tg

    params = tg.make("glass_furnace", scenario=scenario)[1]
reset, _ = O.episode_keys(seed, int(params.max_steps_in_episode))
obs, state = env.reset_env(reset, params)
t0 = time.time()
if line == "truth":
    oracle = O.GlassOracle(env, plan_params(spec, params), levers=True)
    oracle.step(obs, state)
    plan = oracle.plans[0]
else:
    mpc = O.observation_only_mpc(env, params, plan_params(spec, params))
    mpc(obs)
    plan = mpc.planner.plans[0]
wall = round(time.time() - t0, 1)
keep = (
    "cost",
    "lost_steps",
    "status",
    "iterations",
    "capped",
    "kkt",
    "violation",
    "how",
)
print(json.dumps({"line": line, "wall_s": wall, **{k: getattr(plan, k) for k in keep},
                  "devices": str(jax.devices())}))  # fmt: skip
