"""Record a task's v1 baselines (task protocol, item 4): the command a task
session runs when it freezes its task.

    uv run --group learning python scripts/record_v1.py ph_neutralization
    uv run python scripts/record_v1.py hvac --lines nothing,expert,mpc

Each line is scored by ``tg.score`` against the frozen reference, on the
scoring seeds 200 to 209 of every scenario, and read with its statistic
(``scoring.headline``): the saving with its 95 % interval, per scenario too.
The MPC runs on the first four of them (``LINE_SEEDS``), against the reference
on the same windows, and its line names them.

- ``nothing``: the actuators held where the reset left them;
- ``expert``: the frozen reference, ``tg.make_reference``;
- ``mpc``: the task's observation-only MPC, ``observation_only_mpc(env,
  params, plan)`` in ``target_gym/observing/<task>.py``, which no part hashes (a
  module added to the package would move a stamp), else in its package's
  ``oracle`` module, which may serve several tasks, built on each scenario's
  configuration ``params`` and the planner's ``plan``, its noise zeroed
  (``experts.mpc.plan_params``), as ``make_mpc`` is handed them
  (``target_gym.estimation.ObservationOnly`` makes one);
- ``ppo``, ``sac``: 30 runs each at 204,800 steps (``target_gym.learned``),
  which need the ``learning`` group; their training wall-clock is recorded with
  the machine.

The record is ``src/target_gym/data/v1_records/<task>.json``, written after each
line, so a stopped run resumes with the lines it lacks; ``--again`` records
the named lines again.

A task outside the scored set (``charter.FLAGSHIP``) that has a frozen
reference is recorded in unscored mode: only the lines ``--lines`` names, on
the same seeds, protocol and assembly, into
``src/target_gym/data/unscored_lines/<task>.json``, with no readiness check and
no card, since no freeze reads it.

A line run on the host (``nothing``, ``mpc``) can be recorded in parallel, for
an MPC whose episode takes hours. ``--episodes normal:200,normal:201 --lines
mpc`` runs only those episodes, each through the path ``tg.score`` takes, saves
each in ``.v1_episodes/`` (``Saving``) and writes no record: one process per
batch, on as many machines as there is room. Copy each machine's
``.v1_episodes/`` into the checkout that records, then ``--lines mpc
--assemble`` records the line from them alone (``Saved``): it refuses an
episode missing or saved twice and a result of other parts or code, and the
line lists the hosts, since results are bit-identical only on one CPU. A plain
run saves and reads nothing. It is stamped with the task's parts
(``target_gym.v1.manifest``); a record of other parts is started afresh. At the
end it says what keeps the task from freezing (``target_gym.v1.ready``) and
writes the task's card (``scripts/generate_cards.py``). Run it on bob or
flanders: the MPC and the learned lines take hours.

A killed run resumes when run again with the same command (labd's ``checkpoint =
true``). Each host episode in flight saves itself in ``.v1_checkpoints/`` about
every 20 minutes (``target_gym.checkpoint``) and resumes from there, bit for
bit; ``--episodes`` keeps the episodes this host already saved on the tree's
parts and code, and a plain run keeps its finished episodes there until its
line is recorded; a learned line saves its training state after each eighth of
its budget (``learned.TrainingCheckpoint``). ``--no-checkpoints`` keeps nothing.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import target_gym as tg  # noqa: E402
from target_gym import (  # noqa: E402
    charter,
    provenance,
    registry,
    scorecard,
    scoring_runs,
    v1,
)
from target_gym.api import FullState  # noqa: E402

#: Where ``--episodes`` saves a host line's episodes and ``--assemble`` reads them.
EPISODES = ROOT / ".v1_episodes"
#: Where a run keeps what lets it resume: each host episode in flight, a plain
#: run's finished episodes and a learned line's training state.
CHECKPOINTS = ROOT / ".v1_checkpoints"

#: What a line's summary keeps of ``tg.score``'s result.
KEPT = ("saving", "saving_ci", "probability_of_improvement", "ties", "worst")
KEPT += ("run_savings", "beats_reference", "scenarios", "read_state", "days")
#: Every episode read, the actuators' ratios and the trip split (audit of
#: 2026-12-25, rl-api-8 and rl-api-15), from the records after 0.9.0 on.
KEPT += (
    "episodes",
    "travel_ratio",
    "reversal_ratio",
    "ratio_runs_dropped",
    "trip_split",
)


#: How many of the record's seeds a line runs on, the first of each scenario's,
#: where not all: the MPC, which takes hours a window, runs on 4 (owner,
#: 2026-12-05, "4 MPC seeds per scenario"). Room needs only an interval above
#: zero, which 4 seeds give.
LINE_SEEDS = {"mpc": 4}
#: A task's own sizes where the owner picked more seeds for a line, as
#: ``{"task": {"mpc": 10}}`` with the pick beside it: each build adds its own
#: entry (``charter.FLAGSHIP``'s checklist).
TASK_LINE_SEEDS: dict[str, dict[str, int]] = {
    # glass_furnace's room is read on all ten (owner, picker 2026-12-06, "Run seeds
    # 204 to 209"): on 200 to 203 alone its interval touched zero.
    "glass_furnace": {"mpc": 10},
    # owner, 2026-12-06, "10 seeds, every step" (docs/proposals/v1-cement-kiln.md)
    "cement_kiln": {"mpc": 10},
}


def line_seeds(task: str, line: str, seeds: int) -> int:
    """How many of the record's ``seeds`` seeds ``line`` of ``task`` runs on."""
    own = TASK_LINE_SEEDS.get(task, {})
    return min(seeds, own.get(line, LINE_SEEDS.get(line, seeds)))


def scenario_params(task: str, scenario: str):
    """The configuration ``tg.score`` runs ``scenario`` of ``task`` on: the
    run's on a task scored on runs, the reference's otherwise."""
    if task in scoring_runs.PROTOCOLS:
        return scoring_runs.run_params(task, scenario)
    return tg.make_reference(task).params(scenario)


class Hold:
    """Doing nothing: the actuators held where the reset left them. It reads
    the state once, at an episode's first step, for where they are, as an
    operator reads the valve positions; a run's stream wraps the plant. On the
    host it is ``policy(obs, state)``; in the experts' form with ``start``
    ``scorecard.score`` runs it compiled, one episode at a time, so an episode
    saved by ``--episodes`` is the one a whole run gives."""

    def __init__(self, env, params):
        self.env, self.params = env, params
        self.reset()

    def reset(self, n_envs=None):
        self.held = None
        n_act = self.env.action_space(self.params).shape[0]
        return jnp.zeros((n_act,) if n_envs is None else (n_envs, n_act))

    def start(self, memory, state):
        plant = getattr(state, "env", state)
        held = self.env.initial_action(plant, self.params)
        return jnp.reshape(jnp.asarray(held, memory.dtype), memory.shape)

    def step(self, memory, obs):
        return memory, memory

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
    build = _builder(task)
    env, out = spec.make_env(), {}
    for s in v1.scenario_names(task):
        params = scenario_params(task, s)
        out[s] = build(env, params, plan_params(spec, params))
    return out


def _builder(task: str):
    """``observation_only_mpc(env, params, plan)`` from the task's own
    ``target_gym.observing.<task>``, which no part hashes
    (``provenance.OBSERVING``), else from its package's ``oracle`` module, which
    may serve several tasks (plane3d's): a task's own builder wins."""
    package = type(registry.get(task).make_env()).__module__.rsplit(".", 1)[0]
    places = (f"target_gym.observing.{task}", f"{package}.oracle")
    for name in places:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as missing:
            if missing.name not in (name, name.rsplit(".", 1)[0]):
                raise
            continue
        build = getattr(module, "observation_only_mpc", None)
        if build is not None:
            return build
    raise LookupError(
        f"{task} has no observation-only MPC yet: add "
        f"observation_only_mpc(env, params, plan) to {places[0]}"
    )


def host() -> dict:
    """The machine a result ran on: results are bit-identical only on one CPU."""
    import platform
    import socket

    cpu = platform.processor() or platform.machine()
    info = pathlib.Path("/proc/cpuinfo")
    if info.is_file():
        for row in info.read_text().splitlines():
            if row.startswith("model name"):
                cpu = row.split(":", 1)[1].strip()
                break
    return {"name": socket.gethostname(), "cpu": cpu}


def stack() -> dict:
    """The Python and the JAX this process runs on, which a line's numbers depend
    on (owner, 2026-11-30)."""
    import platform

    import jax

    return {"python": platform.python_version(), "jax": jax.__version__}


def _stamp(task: str, line: str) -> dict:
    """What a host line's episode depends on in the tree: the task's parts and
    the line's own code (the MPC's oracle fingerprint, which the parts leave out)."""
    spec = registry.get(task)
    code = provenance.mpc_line_fingerprint(spec) if line == "mpc" else None
    return {"parts": v1.manifest(task)["parts"], "code": code}


class Saving:
    """``scorecard.score``'s ``episodes`` for a run that saves each episode it
    runs, one file per episode at ``<root>/<task>/<line>/<scenario>_<seed>_<host>
    .json``: its task, line, scenario, seed, the tree's parts and the line's
    code, the commit, the host, and the episode as ``scorecard.host_episode``
    gives it, its cost at ``["episode"]["cost"]``. It reads back the episodes
    this host saved on the tree's parts and code, so a run killed and run again
    runs them no more. With ``checkpoints``, each episode in flight is kept there
    (``target_gym.checkpoint``) until it is saved."""

    def __init__(self, task: str, line: str, root=EPISODES, checkpoints=None):
        self.task, self.line = task, line
        self.folder = pathlib.Path(root) / task / line
        self.stamp, self.host = _stamp(task, line), host()
        self.checkpoints = checkpoints and pathlib.Path(checkpoints) / task / line

    def _name(self, scenario: str, seed: int) -> str:
        return f"{scenario}_{int(seed)}_{self.host['name']}"

    def get(self, scenario: str, seed: int) -> dict | None:
        path = self.folder / f"{self._name(scenario, seed)}.json"
        try:
            result = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if (result["parts"], result["code"]) != (
            self.stamp["parts"],
            self.stamp["code"],
        ):
            return None
        return result["episode"]

    def checkpoint(self, scenario: str, seed: int):
        """Where episode ``seed`` of ``scenario`` keeps itself in flight, None
        without ``checkpoints``: a save of other parts, code or stack is not
        resumed."""
        from target_gym.checkpoint import EpisodeCheckpoint

        if not self.checkpoints:
            return None
        path = self.checkpoints / f"{self._name(scenario, seed)}.ckpt"
        return EpisodeCheckpoint(path, stamp={**self.stamp, **stack()})

    def put(self, scenario: str, seed: int, episode: dict) -> None:
        from target_gym.checkpoint import write_atomically

        result = {
            "task": self.task,
            "line": self.line,
            "scenario": scenario,
            "seed": int(seed),
            **self.stamp,
            "commit": _git("rev-parse", "HEAD") or None,
            "host": self.host,
            "episode": episode,
        }
        path = self.folder / f"{self._name(scenario, seed)}.json"
        write_atomically(path, (json.dumps(result, default=_plain) + "\n").encode())
        ckpt = self.checkpoint(scenario, seed)
        if ckpt is not None:
            ckpt.clear()


class Saved:
    """``scorecard.score``'s ``episodes`` for a line assembled from saved
    results (``Saving``'s files under ``<root>/<task>/<line>``), which runs no
    episode. Every result must be of the tree's parts and the line's code, and
    each episode saved once; an episode asked for and not saved is refused."""

    def __init__(self, task: str, line: str, root=EPISODES):
        folder = pathlib.Path(root) / task / line
        stamp, self.results, self.hosts = _stamp(task, line), {}, {}
        for path in sorted(folder.rglob("*.json")):
            result = json.loads(path.read_text())
            if (result["task"], result["line"]) != (task, line):
                continue
            if result["parts"]["scoring"] != stamp["parts"]["scoring"]:
                raise ValueError(f"{path} was scored on another scoring")
            if (result["parts"], result["code"]) != (stamp["parts"], stamp["code"]):
                raise ValueError(
                    f"{path} ran on other parts or code ({result['parts']}, "
                    f"{result['code']}); the tree has {stamp}"
                )
            key = (result["scenario"], int(result["seed"]))
            if key in self.results:
                raise ValueError(f"{key[0]}:{key[1]} is saved twice, again in {path}")
            self.results[key] = result

    def get(self, scenario: str, seed: int) -> dict:
        result = self.results.get((scenario, int(seed)))
        if result is None:
            raise ValueError(f"{scenario}:{seed} is missing from the saved episodes")
        name = f"{result['host']['name']} ({result['host']['cpu']})"
        self.hosts[name] = self.hosts.get(name, 0) + 1
        return result["episode"]

    def put(self, scenario: str, seed: int, episode: dict) -> None:
        raise RuntimeError("an assembled line runs no episode")


HOST_LINES = {"nothing": nothing, "mpc": mpc}


def run_episodes(task: str, line: str, jobs, root=EPISODES, checkpoints=None):
    """Run the episodes ``jobs``, ``(scenario, seed)`` pairs, of host ``line`` of
    ``task``, each through the path ``tg.score`` takes
    (``scorecard._scenario_run``), and save each (``Saving``), keeping each in
    flight in ``checkpoints`` where given."""
    if line not in HOST_LINES:
        raise ValueError(f"{line} is not run on the host: {sorted(HOST_LINES)} are")
    if task in scoring_runs.PROTOCOLS:
        raise ValueError(f"{task} is scored on runs: its episodes are not saved apart")
    saving, spec = Saving(task, line, root, checkpoints), registry.get(task)
    policies = HOST_LINES[line](task)
    for scenario, seed in jobs:
        form, policy = scorecard._form(policies[scenario], True)
        params = scenario_params(task, scenario)
        out = scorecard._scenario_run(
            task, spec, scenario, params, form, policy, [int(seed)], False, saving
        )
        print(f"{line} {scenario}:{seed}: cost {out['costs'][0]:.6g}", flush=True)
    return saving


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
    task: str,
    line: str,
    seeds=None,
    runs=None,
    steps=None,
    assemble=None,
    checkpoints=None,
) -> dict:
    """One line of ``task``'s record: its policy built, scored and summed up, with
    the stack that scored it (:func:`stack`). A host line is assembled from the
    episodes saved under ``assemble``, when given (``Saved``), and lists the hosts
    they ran on; its stack is then the assembling process's, which the record
    command runs on the episodes' environment. With ``checkpoints``, a run keeps
    there what lets it resume (:data:`CHECKPOINTS`)."""
    training = None
    if line in ("ppo", "sac"):
        from target_gym import learned

        ckpt = checkpoints and learned.TrainingCheckpoint(
            pathlib.Path(checkpoints) / task / line / "training"
        )
        policy, training = learned.train(
            task, line.upper(), runs or learned.RUNS, steps or learned.BUDGET, ckpt
        )
    else:
        policy = HOST_LINES.get(line, tg.make_reference)(task)
    saved = None
    if assemble is not None:
        if line not in HOST_LINES:
            raise ValueError(f"{line} is not run on the host, so not assembled")
        saved = Saved(task, line, assemble)
    elif checkpoints and line in HOST_LINES:  # its finished episodes kept
        saved = Saving(task, line, pathlib.Path(checkpoints) / "episodes", checkpoints)
    start = time.perf_counter()
    unscored = mode(task) == "unscored"  # measured for its record, not published
    result = scorecard.score(
        task, policy, seeds=seeds, episodes=saved, unscored=unscored
    )
    out = summary(result, time.perf_counter() - start)
    out["stack"] = stack()
    if isinstance(saved, Saved):
        out["episodes"] = {"hosts": saved.hosts, "one_host": len(saved.hosts) == 1}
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
    assemble=None,
    checkpoints=None,
):
    """Record ``lines`` of ``task`` into ``root``; returns the record. With
    ``assemble``, host lines are assembled from the episodes saved there. With
    ``checkpoints``, each line keeps there what lets a killed run resume, until
    the line is recorded."""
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
        own = rec["seeds"][: line_seeds(task, line, len(rec["seeds"]))]
        try:
            got = record_line(task, line, own, runs, steps, assemble, checkpoints)
        except LookupError as missing:  # an MPC the task does not ship yet
            print(f"{line}: {missing}")
            continue
        if own != rec["seeds"]:
            got["seeds"] = own
        rec["lines"][line] = got
        # Each line's own commit: one resumed later may run other controller code.
        rec["commit"] = rec["lines"][line]["commit"] = _git("rev-parse", "HEAD") or None
        # And the stamp of the code it ran (owner, 2026-12-27): it reads stale
        # once that code moves (v1.stale_lines).
        if line in v1.LINE_CODE:
            got["fingerprint"] = v1.line_fingerprints(task)[line]
        # Every line's copy of the room reads the record as it now stands, so
        # one record never mixes two rooms (pilot, 2026-12-29).
        v1.with_room(rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(rec, indent=1, sort_keys=True, default=_plain) + "\n"
        )
        if checkpoints:  # recorded: what let it resume is spent
            for kept in (
                pathlib.Path(checkpoints) / task / line,
                pathlib.Path(checkpoints) / "episodes" / task / line,
            ):
                shutil.rmtree(kept, ignore_errors=True)
        got = rec["lines"][line]
        lo, hi = got["saving_ci"]
        print(
            f"{line}: J {got['J']:.6g}, saving {got['saving']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        )
    return rec


def mode(task: str) -> str:
    """``"scored"`` for a task of ``charter.FLAGSHIP``, ``"unscored"`` for any
    other with a frozen reference (``data/reference/<task>.json``), whose lines
    are recorded apart (``v1.UNSCORED``); a task with neither is refused."""
    from target_gym import reference

    if task in charter.FLAGSHIP:
        return "scored"
    if reference.path(task).is_file():
        return "unscored"
    raise ValueError(
        f"{task} is not scored and has no frozen reference "
        f"({reference.path(task)}): freeze one first"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "task",
        help="a scored task, or any other with a frozen reference, whose lines "
        "--lines names are recorded apart",
    )
    parser.add_argument("--lines", help=f"default: all of {','.join(v1.LINES)}")
    parser.add_argument("--again", action="store_true", help="record the lines again")
    parser.add_argument(
        "--episodes",
        help="scenario:seed,...: run only these episodes of the one host line "
        "--lines names, save them in .v1_episodes/ and write no record",
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="record the host lines --lines names from .v1_episodes/ alone",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="keep nothing in .v1_checkpoints/: a killed run starts afresh",
    )
    args = parser.parse_args(argv)
    checkpoints = None if args.no_checkpoints else CHECKPOINTS
    try:
        kind = mode(args.task)
    except ValueError as refused:
        parser.error(str(refused))
    if kind == "unscored" and not args.lines:
        parser.error(f"{args.task} is unscored: name the lines it records, --lines")
    lines = [x for x in (args.lines or ",".join(v1.LINES)).split(",") if x]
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
        run_episodes(args.task, lines[0], jobs, checkpoints=checkpoints)
        return 0
    if args.assemble and not set(lines) <= set(HOST_LINES):
        parser.error(f"--assemble records host lines only: {'|'.join(HOST_LINES)}")
    root = v1.RECORDS if kind == "scored" else v1.UNSCORED
    assemble = EPISODES if args.assemble else None
    rec = record(
        args.task,
        lines,
        args.again,
        root=root,
        assemble=assemble,
        checkpoints=checkpoints,
    )
    if kind == "unscored":  # no freeze reads it: no readiness, no card
        print(f"unscored lines {sorted(rec['lines'])}: {root / f'{args.task}.json'}")
        return 0
    missing = v1.ready(rec, v1.manifest(args.task)["parts"])
    print("ready to freeze" if not missing else "not ready: " + "; ".join(missing))
    card = write_card(args.task, rec, root=root)
    print(f"card: {card}" if card else f"no card inputs: docs/cards/{args.task}.json")
    return 0


def write_card(task: str, rec: dict, root=v1.RECORDS):
    """``task``'s card from its record ``rec`` as it stands: a line the record
    has yet to make, which a later job records, is pending, so a breakdown may
    name it (the MPC's, assembled last)."""
    import generate_cards

    pending = set(generate_cards.NAMES) - set(rec["lines"])
    return generate_cards.write(task, records=root, pending=pending)


if __name__ == "__main__":
    sys.exit(main())
