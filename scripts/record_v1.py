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

A line run on the host (``nothing``, ``mpc``) can be recorded in parallel, for
an MPC whose episode takes hours. ``--episodes normal:200,normal:201 --lines
mpc`` runs only those episodes, each through the path ``tg.score`` takes, saves
each in ``.v1_episodes/`` (``Saving``) and writes no record: one process per
batch, on as many machines as there is room. Copy each machine's
``.v1_episodes/`` into the checkout that records, then ``--lines mpc
--assemble`` records the line from them alone (``Saved``): it refuses an
episode missing or saved twice and a result of other parts or code, and the
line lists the hosts, since results are bit-identical only on one CPU. Each
saved result names the stack it ran on (``stack``: Python, JAX and, on a GPU,
the GPU), and ``--assemble`` refuses episodes run on different stacks, so CPU
and GPU episodes never mix in one line; the line names its episodes' stack.
``--batch B`` with ``--episodes`` steps up to B episodes of a scenario at once,
their solves batched (``target_gym.lockstep``), and saves them the same way,
each naming its batch size, which the assembled line lists with the host. A
plain run saves and reads nothing. It is stamped with the task's parts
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


def nothing(task: str, scenarios=None):
    env = registry.get(task).make_env()
    return {
        s: FullState(Hold(env, scenario_params(task, s)))
        for s in scenarios or v1.scenario_names(task)
    }


def mpc(task: str, scenarios=None):
    """The task's observation-only MPC, one per scenario's configuration (of
    ``scenarios``, every one by default), with the planner's params beside it,
    so the oracle module imports no expert code for them."""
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
    for s in scenarios or v1.scenario_names(task):
        params = scenario_params(task, s)
        out[s] = build(env, params, plan_params(spec, params))
    return out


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


#: XLA's flag that makes GPU kernels repeat bit for bit (2 % slower on wind's MPC,
#: ``docs/proposals/gpu-warp-study.md``); GPU records run with it on.
DETERMINISTIC = "--xla_gpu_deterministic_ops"


def stack() -> dict:
    """The Python and the JAX this process runs on, which a line's numbers depend
    on (owner, 2026-11-30), and on a GPU the GPU (:func:`gpu`, owner,
    2026-12-01). A CPU process names no GPU, as the lines recorded on CPU do."""
    import os
    import platform

    import jax

    out = {"python": platform.python_version(), "jax": jax.__version__}
    device = jax.devices()[0]
    if device.platform == "gpu":
        out["gpu"] = gpu(
            device.device_kind,
            device.client.platform_version,
            _driver(),
            os.environ.get("XLA_FLAGS", ""),
        )
    return out


def gpu(model: str, platform_version: str, driver, xla_flags: str) -> dict:
    """The GPU a record names: its ``model`` (the device's kind), the CUDA
    version JAX runs on, read from the backend's ``platform_version``, the
    ``driver`` version and whether ``xla_flags`` turn XLA's deterministic GPU
    ops on (:data:`DETERMINISTIC`; the last mention wins, a bare flag is on)."""
    deterministic = False
    for flag in xla_flags.split():
        name, _, value = flag.partition("=")
        if name == DETERMINISTIC:
            deterministic = value.lower() in ("", "true", "1")
    return {
        "model": model,
        "cuda": _cuda(platform_version),
        "driver": driver,
        "deterministic": deterministic,
    }


def _cuda(platform_version: str) -> str:
    """CUDA's version from a GPU backend's ``platform_version``, which reads
    ``cuda <major * 1000 + minor * 10>`` (12.9 as ``cuda 12090``); kept as given
    when it reads otherwise."""
    name, _, number = platform_version.partition(" ")
    if name != "cuda" or not number.isdigit():
        return platform_version
    return f"{int(number) // 1000}.{int(number) % 1000 // 10}"


def _driver():
    """The NVIDIA driver's version, from ``nvidia-smi``; None without it."""
    try:
        run = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = run.stdout.split()
    return rows[0] if run.returncode == 0 and rows else None


def _stamp(task: str, line: str) -> dict:
    """What a host line's episode depends on in the tree: the task's parts and
    the line's own code (the MPC's oracle fingerprint, which the parts leave out)."""
    spec = registry.get(task)
    code = provenance.oracle_fingerprint(spec) if line == "mpc" else None
    return {"parts": v1.manifest(task)["parts"], "code": code}


class Saving:
    """``scorecard.score``'s ``episodes`` for a run that saves each episode it
    runs, one file per episode at ``<root>/<task>/<line>/<scenario>_<seed>_<host>
    .json``: its task, line, scenario, seed, the tree's parts and the line's
    code, the commit, the host, and the episode as ``scorecard.host_episode``
    gives it, its cost at ``["episode"]["cost"]``. It reads none back."""

    def __init__(self, task: str, line: str, root=EPISODES, batch=None):
        self.task, self.line, self.batch = task, line, batch
        self.folder = pathlib.Path(root) / task / line
        self.stamp, self.host, self.stack = _stamp(task, line), host(), stack()

    def get(self, scenario: str, seed: int) -> None:
        return None

    def put(self, scenario: str, seed: int, episode: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        result = {
            "task": self.task,
            "line": self.line,
            "scenario": scenario,
            "seed": int(seed),
            **self.stamp,
            "commit": _git("rev-parse", "HEAD") or None,
            "host": self.host,
            "stack": self.stack,
            **({} if self.batch is None else {"batch": self.batch}),
            "episode": episode,
        }
        name = f"{scenario}_{int(seed)}_{self.host['name']}.json"
        (self.folder / name).write_text(json.dumps(result, default=_plain) + "\n")


class Saved:
    """``scorecard.score``'s ``episodes`` for a line assembled from saved
    results (``Saving``'s files under ``<root>/<task>/<line>``), which runs no
    episode. Every result must be of the tree's parts and the line's code, and
    each episode saved once; an episode asked for and not saved is refused. The
    results must all name one stack (``stack``), which is the line's: never CPU
    and GPU episodes in one line (owner, 2026-12-01)."""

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
        stacks = {
            json.dumps(r.get("stack"), sort_keys=True) for r in self.results.values()
        }
        if len(stacks) > 1:
            raise ValueError(
                f"the saved episodes ran on different stacks, {sorted(stacks)}: "
                "a line's episodes run on one"
            )
        first = next(iter(self.results.values()), {})
        self.stack = first.get("stack")

    def get(self, scenario: str, seed: int) -> dict:
        result = self.results.get((scenario, int(seed)))
        if result is None:
            raise ValueError(f"{scenario}:{seed} is missing from the saved episodes")
        name = f"{result['host']['name']} ({result['host']['cpu']})"
        if "batch" in result:  # matches a serial result to the solver's tolerance
            name += f", batch {result['batch']}"
        self.hosts[name] = self.hosts.get(name, 0) + 1
        return result["episode"]

    def put(self, scenario: str, seed: int, episode: dict) -> None:
        raise RuntimeError("an assembled line runs no episode")


HOST_LINES = {"nothing": nothing, "mpc": mpc}


def run_episodes(task: str, line: str, jobs, root=EPISODES, batch=1) -> Saving:
    """Run the episodes ``jobs``, ``(scenario, seed)`` pairs, of host ``line`` of
    ``task``, each through the path ``tg.score`` takes
    (``scorecard._scenario_run``), and save each (``Saving``). ``batch`` above 1
    runs up to that many seeds of a scenario at once (``run_batched``)."""
    if line not in HOST_LINES:
        raise ValueError(f"{line} is not run on the host: {sorted(HOST_LINES)} are")
    if task in scoring_runs.PROTOCOLS:
        raise ValueError(f"{task} is scored on runs: its episodes are not saved apart")
    if batch > 1:
        return run_batched(task, line, jobs, root, batch)
    saving, spec = Saving(task, line, root), registry.get(task)
    policies = HOST_LINES[line](task)
    for scenario, seed in jobs:
        form, policy = scorecard._form(policies[scenario], True)
        params = scenario_params(task, scenario)
        out = scorecard._scenario_run(
            task, spec, scenario, params, form, policy, [int(seed)], False, saving
        )
        print(f"{line} {scenario}:{seed}: cost {out['costs'][0]:.6g}", flush=True)
    return saving


def run_batched(task: str, line: str, jobs, root, batch: int) -> Saving:
    """``run_episodes`` with ``batch`` seeds of a scenario stepped at once, each
    on its own policy, their solves batched (``lockstep.Batch``), each episode
    through ``scorecard.host_episode`` as ``_scenario_run`` runs a host policy.
    One batch of policies serves a scenario's seeds, ``batch`` at a time."""
    from target_gym import lockstep

    saving, spec = Saving(task, line, root, batch), registry.get(task)
    seeds: dict = {}
    for scenario, seed in jobs:
        seeds.setdefault(scenario, []).append(int(seed))
    for scenario, own in seeds.items():
        lanes = min(batch, len(own))
        build = HOST_LINES[line]
        group = lockstep.Batch(
            [build(task, [scenario])[scenario] for _ in range(lanes)]
        )
        params = scenario_params(task, scenario)
        for k in range(0, len(own), lanes):
            chunk = own[k : k + lanes]
            for seed, kept in zip(chunk, group.episodes(spec, params, chunk)):
                saving.put(scenario, seed, kept)
                print(f"{line} {scenario}:{seed}: cost {kept['cost']:.6g}", flush=True)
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
    task: str, line: str, seeds=None, runs=None, steps=None, assemble=None
) -> dict:
    """One line of ``task``'s record: its policy built, scored and summed up, with
    the stack that scored it (:func:`stack`). A host line is assembled from the
    episodes saved under ``assemble``, when given (``Saved``), and lists the hosts
    they ran on; its stack is then the one its episodes name, or the assembling
    process's for episodes saved before they named one."""
    training = None
    if line in ("ppo", "sac"):
        from target_gym import learned

        policy, training = learned.train(
            task, line.upper(), runs or learned.RUNS, steps or learned.BUDGET
        )
    else:
        policy = HOST_LINES.get(line, tg.make_reference)(task)
    saved = None
    if assemble is not None:
        if line not in HOST_LINES:
            raise ValueError(f"{line} is not run on the host, so not assembled")
        saved = Saved(task, line, assemble)
    start = time.perf_counter()
    result = scorecard.score(task, policy, seeds=seeds, episodes=saved)
    out = summary(result, time.perf_counter() - start)
    out["stack"] = (saved and saved.stack) or stack()
    if saved is not None:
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
):
    """Record ``lines`` of ``task`` into ``root``; returns the record. With
    ``assemble``, host lines are assembled from the episodes saved there."""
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
            rec["lines"][line] = record_line(task, line, seeds, runs, steps, assemble)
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
        "--lines names, save them in .v1_episodes/ and write no record",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="with --episodes: step up to this many seeds of a scenario at once, "
        "their solves batched (target_gym.lockstep); 1, the default, runs them "
        "one at a time",
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="record the host lines --lines names from .v1_episodes/ alone",
    )
    args = parser.parse_args(argv)
    lines = [x for x in args.lines.split(",") if x]
    unknown = sorted(set(lines) - set(v1.LINES))
    if unknown:
        parser.error(f"no such lines {unknown}; the lines are {list(v1.LINES)}")
    if args.batch != 1 and not args.episodes:
        parser.error("--batch runs the episodes --episodes names: give them")
    if args.episodes:
        if len(lines) != 1 or lines[0] not in HOST_LINES:
            parser.error(
                f"--episodes runs one host line: --lines {'|'.join(HOST_LINES)}"
            )
        jobs = [
            (s, int(seed))
            for s, seed in (j.split(":") for j in args.episodes.split(","))
        ]
        run_episodes(args.task, lines[0], jobs, batch=args.batch)
        return 0
    if args.assemble and not set(lines) <= set(HOST_LINES):
        parser.error(f"--assemble records host lines only: {'|'.join(HOST_LINES)}")
    rec = record(
        args.task, lines, args.again, assemble=EPISODES if args.assemble else None
    )
    missing = v1.ready(rec, v1.manifest(args.task)["parts"])
    print("ready to freeze" if not missing else "not ready: " + "; ".join(missing))
    import generate_cards

    card = generate_cards.write(args.task)
    print(f"card: {card}" if card else f"no card inputs: docs/cards/{args.task}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
