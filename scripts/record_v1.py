"""Record a task's v1 baselines (task protocol, item 4): the command a task
session runs when it freezes its task.

    uv run --group learning python scripts/record_v1.py ph_neutralization
    uv run python scripts/record_v1.py hvac --lines nothing,expert,mpc

Each line is scored by ``tg.score`` against the frozen reference, on the
scoring seeds 200 to 209 of every scenario, and read with its statistic
(``scoring.headline``): the saving with its 95 % interval, per scenario too.

- ``nothing``: the actuators held where the reset left them;
- ``expert``: the frozen reference, ``tg.make_reference``;
- ``mpc``: the task's observation-only MPC, ``observation_only_mpc(env,
  params, plan)`` in its package's ``oracle`` module, built on each scenario's
  configuration ``params`` and the planner's ``plan``, its noise zeroed
  (``experts.mpc.plan_params``), as ``make_mpc`` is handed them
  (``target_gym.estimation.ObservationOnly`` makes one);
- ``ppo``, ``sac``: 30 runs each at 204,800 steps (``target_gym.learned``),
  which need the ``learning`` group; their training wall-clock is recorded with
  the machine.

The record is ``src/target_gym/data/v1_records/<task>.json``, written after each
line, so a stopped run resumes with the lines it lacks; ``--again`` records
the named lines again.

A line run on the host (``nothing``, ``mpc``) keeps each episode apart as it
runs (``Episodes``, in ``.v1_episodes/``), so an MPC whose episode takes hours
is recorded in parallel: ``--episodes normal:200,normal:201`` runs only those
episodes of the line named by ``--lines`` and writes no record, one process per
batch, on as many machines as there is room; copy each machine's
``.v1_episodes/`` into the one that records, and its record runs only what is
missing. It is stamped with the task's parts
(``target_gym.v1.manifest``); a record of other parts is started afresh. At the
end it says what keeps the task from freezing (``target_gym.v1.ready``) and
writes the task's card (``scripts/generate_cards.py``). Run it on bob or
flanders: the MPC and the learned lines take hours.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import target_gym as tg  # noqa: E402
from target_gym import (  # noqa: E402
    charter,
    provenance,
    reference,
    registry,
    scorecard,
    scoring_runs,
    v1,
)
from target_gym.api import FullState  # noqa: E402

#: Where a line run on the host keeps its episodes (``Episodes``).
EPISODES = ROOT / ".v1_episodes"

#: What a line's summary keeps of ``tg.score``'s result.
KEPT = ("saving", "saving_ci", "probability_of_improvement", "ties", "worst")
KEPT += ("run_savings", "beats_reference", "scenarios", "read_state", "days")


def scenario_params(task: str, scenario: str):
    """The configuration ``tg.score`` runs ``scenario`` of ``task`` on: the
    run's on a task scored on runs, the reference's otherwise."""
    if task in scoring_runs.PROTOCOLS:
        return scoring_runs.run_params(task, scenario)
    return tg.make_reference(task).params(scenario)


class Hold:
    """Doing nothing: the actuators held where the reset left them. It reads
    the state once, at an episode's first step, for where they are, as an
    operator reads the valve positions; a run's stream wraps the plant."""

    def __init__(self, env, params):
        self.env, self.params = env, params
        self.reset()

    def reset(self):
        self.held = None

    def __call__(self, obs, state):
        if self.held is None:
            plant = getattr(state, "env", state)
            self.held = np.asarray(self.env.initial_action(plant, self.params))
        return self.held


def nothing(task: str):
    env = registry.get(task).make_env()
    return {
        s: FullState(Hold(env, scenario_params(task, s)))
        for s in v1.scenario_names(task)
    }


def mpc(task: str):
    """The task's observation-only MPC, one per scenario's configuration, with
    the planner's params beside it, so the oracle module imports no expert code
    for them."""
    from target_gym.experts.mpc import plan_params

    spec = registry.get(task)
    module = type(spec.make_env()).__module__.rsplit(".", 1)[0]
    oracle = importlib.import_module(f"{module}.oracle")
    build = getattr(oracle, "observation_only_mpc", None)
    if build is None:
        raise LookupError(
            f"{task} has no observation-only MPC yet: add "
            f"observation_only_mpc(env, params, plan) to {module}.oracle"
        )
    env, out = spec.make_env(), {}
    for s in v1.scenario_names(task):
        params = scenario_params(task, s)
        out[s] = build(env, params, plan_params(spec, params))
    return out


class Episodes:
    """A host line's episodes, kept one per file at
    ``<root>/<task>/<line>/<scenario>_<seed>.json``: ``{"stamp", "episode",
    "commit"}``, the episode as ``scorecard.host_episode`` returns it, its cost
    at ``["episode"]["cost"]``. The stamp is what made it: the task's plant and
    scoring parts, the reference's own params, on which each scenario runs
    (``scenario_params``), and the line's own code (the MPC's oracle
    fingerprint). Not the reference's law, which only the reference's side of
    the comparison reads, run when the line is assembled. An episode of another
    stamp is refused, never read."""

    def __init__(self, task: str, line: str, root=EPISODES):
        self.folder = pathlib.Path(root) / task / line
        parts = v1.manifest(task)["parts"]
        code = (
            provenance.oracle_fingerprint(registry.get(task)) if line == "mpc" else None
        )
        self.stamp = {
            "plant": parts["plant"],
            "scoring": parts["scoring"],
            "params": (reference.load(task) or {}).get("params", {}),
            "code": code,
        }

    def _path(self, scenario: str, seed: int) -> pathlib.Path:
        return self.folder / f"{scenario}_{int(seed)}.json"

    def get(self, scenario: str, seed: int) -> dict | None:
        path = self._path(scenario, seed)
        if not path.is_file():
            return None
        kept = json.loads(path.read_text())
        if kept["stamp"] != self.stamp:
            raise ValueError(
                f"{path} was run on other parts or code ({kept['stamp']}, the tree "
                f"has {self.stamp}): remove it to run it again"
            )
        return kept["episode"]

    def put(self, scenario: str, seed: int, episode: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        kept = {
            "stamp": self.stamp,
            "episode": episode,
            "commit": _git("rev-parse", "HEAD"),
        }
        self._path(scenario, seed).write_text(json.dumps(kept, default=_plain) + "\n")


HOST_LINES = {"nothing": nothing, "mpc": mpc}


def run_episodes(task: str, line: str, jobs, root=EPISODES) -> Episodes:
    """Run the episodes ``jobs``, ``(scenario, seed)`` pairs, of host ``line`` of
    ``task`` that are not kept yet, and keep each (``Episodes``)."""
    if line not in HOST_LINES:
        raise ValueError(f"{line} is not run on the host: {sorted(HOST_LINES)} are")
    kept, spec = Episodes(task, line, root), registry.get(task)
    policies = HOST_LINES[line](task)
    for scenario, seed in jobs:
        if kept.get(scenario, seed) is None:
            params = scenario_params(task, scenario)
            episode = scorecard.host_episode(spec, params, policies[scenario], seed)
            kept.put(scenario, seed, episode)
            print(f"{line} {scenario}:{seed}: cost {episode['cost']:.6g}", flush=True)
    return kept


def summary(result: dict, seconds: float) -> dict:
    """What a line keeps of ``tg.score``'s result, with both ``J``: the cost a
    step, each scenario's mean weighted by its share of operating time."""
    out = {k: result[k] for k in KEPT if k in result}
    out["saving_ci"] = list(out["saving_ci"])
    rows = result["scenarios"]
    out["J"] = sum(r["weight"] * r["J_policy"] for r in rows)
    out["J_reference"] = sum(r["weight"] * r["J_reference"] for r in rows)
    out["scoring_seconds"] = round(seconds, 1)
    return out


def _plain(value):
    """A NumPy scalar as the Python value JSON writes."""
    return value.item() if hasattr(value, "item") else str(value)


def record_line(
    task: str, line: str, seeds=None, runs=None, steps=None, episodes=None
) -> dict:
    """One line of ``task``'s record: its policy built, scored and summed up. A
    host line keeps its episodes in ``episodes`` (a root folder), when given."""
    training = None
    if line in ("ppo", "sac"):
        from target_gym import learned

        policy, training = learned.train(
            task, line.upper(), runs or learned.RUNS, steps or learned.BUDGET
        )
    else:
        policy = HOST_LINES.get(line, tg.make_reference)(task)
    kept = None
    if episodes is not None and line in HOST_LINES:
        kept = Episodes(task, line, episodes)
    start = time.perf_counter()
    result = scorecard.score(task, policy, seeds=seeds, episodes=kept)
    out = summary(result, time.perf_counter() - start)
    if training is not None:
        out["training"] = training
    return out


def _git(*args: str) -> str:
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return run.stdout.strip()


def record(
    task: str,
    lines,
    again=False,
    seeds=None,
    runs=None,
    steps=None,
    root=v1.RECORDS,
    episodes=None,
):
    """Record ``lines`` of ``task`` into ``root``; returns the record. Host
    lines keep their episodes in ``episodes``, when given (``Episodes``)."""
    entry = v1.manifest(task)
    rec = v1.record(task, root)
    if rec is None or rec["parts"] != entry["parts"]:
        rec = {
            "task": task,
            "parts": entry["parts"],
            "stamp": entry["stamp"],
            "lines": {},
        }
    rec["seeds"] = list(charter.ANCHOR_SEEDS if seeds is None else seeds)
    rec["weights"] = v1.scenario_names(task)
    path = pathlib.Path(root) / f"{task}.json"
    for line in lines:
        if line in rec["lines"] and not again:
            print(f"{line}: recorded, kept")
            continue
        try:
            rec["lines"][line] = record_line(task, line, seeds, runs, steps, episodes)
        except LookupError as missing:  # an MPC the task does not ship yet
            print(f"{line}: {missing}")
            continue
        # Each line's own commit: one resumed later may run other controller code.
        rec["commit"] = rec["lines"][line]["commit"] = _git("rev-parse", "HEAD") or None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(rec, indent=1, sort_keys=True, default=_plain) + "\n"
        )
        got = rec["lines"][line]
        lo, hi = got["saving_ci"]
        print(
            f"{line}: J {got['J']:.6g}, saving {got['saving']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        )
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=sorted(charter.FLAGSHIP))
    parser.add_argument("--lines", default=",".join(v1.LINES))
    parser.add_argument("--again", action="store_true", help="record the lines again")
    parser.add_argument(
        "--episodes",
        help="scenario:seed,...: run only these episodes of the one host line "
        "--lines names, keep them in .v1_episodes/ and write no record",
    )
    args = parser.parse_args(argv)
    lines = [x for x in args.lines.split(",") if x]
    unknown = sorted(set(lines) - set(v1.LINES))
    if unknown:
        parser.error(f"no such lines {unknown}; the lines are {list(v1.LINES)}")
    if args.episodes:
        if len(lines) != 1 or lines[0] not in HOST_LINES:
            parser.error(
                f"--episodes runs one host line: --lines {'|'.join(HOST_LINES)}"
            )
        jobs = [
            (s, int(seed))
            for s, seed in (j.split(":") for j in args.episodes.split(","))
        ]
        run_episodes(args.task, lines[0], jobs)
        return 0
    rec = record(args.task, lines, args.again, episodes=EPISODES)
    missing = v1.ready(rec, v1.manifest(args.task)["parts"])
    print("ready to freeze" if not missing else "not ready: " + "; ".join(missing))
    import generate_cards

    card = generate_cards.write(args.task)
    print(f"card: {card}" if card else f"no card inputs: docs/cards/{args.task}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
