"""PPO and SAC at one cheap budget: the learned baselines.

A run follows docs/rl-protocol.md wherever the protocol fixes a setting, with
no flag to remember:

- the environment is ``target_gym.wrapper.make_training``: every episode
  draws its scenario by the score's weights, the reward is the measured one,
  and an episode's return is the scored objective (section 2);
- gamma comes from section 6's rule, ``1 - 1 / (10 T)`` (:func:`gamma`), and
  the run records it with its basis;
- both algorithms normalise observations and scale rewards by a running
  estimate of the return's spread (sections 6 and 7); SAC keeps its replay in
  host memory;
- 30 runs train at once, on agent seeds 10 to 39 (section 9).

PPO keeps the learning check's settings (``tests/rl/test_learning.py``) and SAC
Ajax's own, apart from the above. No setting is searched (section 7 is not run)
and no checkpoint is chosen: each run's last policy is scored as it ended,
after 204,800 steps, with no learning curve (section 8). The numbers are not a
pass mark.

    policies, run = train("cstr", "PPO")
    result = tg.score("cstr", policies)   # the interval covers runs

The lines recorded in 0.9.0 and before predate this recipe (audit of
2026-12-25, rl-api-1 and rl-api-3): they trained on ``tg.make(task)``'s single
default configuration, over whole episodes with no scored window or edge
charge, both at Ajax's default gamma of 0.99 on agent seeds 0 to 29, and SAC
without normalisation. A record says which recipe it used:
``training["environment"]`` is :data:`ENVIRONMENT` from this recipe on, and
absent before it.

Ajax is the opt-in ``learning`` group (Python 3.14), imported only when a run
starts, so installing TargetGym never brings in an RL library.

Given a :class:`TrainingCheckpoint`, a run trains in chunks of whole iterations
and saves its training state after each, through Ajax's own checkpoint; run
again on it, it resumes from the last save, and its policies are those of the
same run never interrupted, bit for bit. A run in chunks is not the run in one
call bit for bit: with Ajax 0.5.0 each seam moves the weights at float32
rounding (1.5e-8 at most after two PPO iterations on cstr, 2026-12-09).
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np

# Public in ``target_gym.wrapper``; kept importable here, where it first lived.
from target_gym.wrapper import MeasuredReward

__all__ = [
    "BUDGET",
    "ENVIRONMENT",
    "HORIZONS",
    "RUNS",
    "SETTINGS",
    "MeasuredReward",
    "Run",
    "TrainingCheckpoint",
    "agent_seeds",
    "cpus",
    "diverged_runs",
    "gamma",
    "settings",
    "train",
]

BUDGET = 204_800
RUNS = 30
#: The first agent seed a reported run trains on: section 9 tunes on 0 to 2 and
#: reports on 10 to 39.
FIRST_AGENT_SEED = 10

#: Each algorithm's settings apart from gamma (:func:`settings`): the learning
#: check's for PPO, Ajax's own defaults for SAC with the protocol's
#: normalisation (section 7) and its replay in host memory (the lab's rule for
#: a replay agent on bob).
SETTINGS = {
    "PPO": {
        "n_envs": 16,
        "n_steps": 64,
        "batch_size": 256,
        "n_epochs": 4,
        "normalize_observations": True,
        "normalize_rewards": True,
    },
    "SAC": {
        "normalize_observations": True,
        "normalize_rewards": True,
        "replay_on_host": True,
    },
}

#: What a run trains on, as its record states it: ``make_training``.
ENVIRONMENT = {
    "scenarios": "the score's weights, one draw per episode",
    "reward": "measured",
    "window": "scored, with its edge charge",
}

#: Section 6's ``T`` per scored task, in control steps, and where it comes
#: from: ``"rule"`` where the slow mode is measured, ``T = max(t_s, the longest
#: preview)``, with ``t_s`` from ``data/slow_modes.json`` (rule R1, measured
#: 2026-12-25) rounded to a step; ``"preview"`` where the slow mode gives no
#: ``t_s`` but the observation previews ahead, a lower bound on ``T``. A
#: scored task absent here has neither, and :func:`gamma` falls back.
HORIZONS = {
    "hvac": (96, "rule"),  # t_s 65; the next-24 h outdoor mean previews 96
    "reactor": (1250, "rule"),  # t_s 576; the dispatch's notice to a hold's end
    "wind_turbine": (22, "rule"),  # t_s 22
    "overhead_crane": (53, "rule"),  # t_s 53
    "cement_kiln": (6, "rule"),  # t_s 6
    "glass_furnace": (240, "preview"),  # the pull change announced 8 h ahead
}

#: gamma where section 6's table has no ``T``: Ajax's default, the one the
#: 0.9.0 lines used, stated in the record with basis ``"fallback"``.
FALLBACK_GAMMA = 0.99


def gamma(task: str) -> tuple[float, str]:
    """``(gamma, basis)`` for ``task`` by docs/rl-protocol.md section 6:
    ``1 - 1 / (10 T)`` with :data:`HORIZONS`'s ``T`` and its basis, else
    :data:`FALLBACK_GAMMA` with basis ``"fallback"``."""
    if task not in HORIZONS:
        return FALLBACK_GAMMA, "fallback"
    horizon, basis = HORIZONS[task]
    return 1.0 - 1.0 / (10 * horizon), basis


def settings(task: str, algorithm: str) -> dict:
    """The settings ``algorithm`` trains ``task`` with: :data:`SETTINGS` and
    :func:`gamma`'s value."""
    return {**SETTINGS[algorithm], "gamma": gamma(task)[0]}


def agent_seeds(runs: int) -> list[int]:
    """The agent seeds of ``runs`` reported runs: 10 onwards (section 9)."""
    return list(range(FIRST_AGENT_SEED, FIRST_AGENT_SEED + runs))


class Run:
    """One trained run as a policy in the experts' form, which ``tg.score``
    compiles: ``memory = run.reset(n)``, ``action, memory = run.step(memory,
    obs)`` for one episode, vmapped over episodes."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self, n_envs: int | None = None):
        carry = self.policy.reset(1)
        if n_envs is None:
            return carry
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (n_envs, *x.shape)), carry)

    def step(self, memory, obs):
        action, memory = self.policy.act(jnp.asarray(obs)[None], memory)
        return action[0], memory


def cpus(environ=os.environ) -> dict:
    """The CPUs a run had: ``cores``, those the process may run on, and
    ``allotted``, those labd allotted its job, else None. labd hands a job its
    CPUs as ``OMP_NUM_THREADS`` and pins only timing jobs, so a learning job
    given 8 on bob may still run on all 192: its ``LAB_CPUS`` and its affinity
    both say 192 (``lab run --cpus 8``, 2026-12-07)."""
    cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    allotted = environ.get("OMP_NUM_THREADS") if "LAB_JOB" in environ else None
    return {"cores": cores, "allotted": None if allotted is None else int(allotted)}


def _slim(state):
    """The trained state without what only training reads, the replay buffer
    and the last rollout, so a policy compiled on it stays small."""
    collector = state.collector_state
    return state.replace(
        collector_state=collector.replace(buffer_state=None, rollout=None)
    )


def diverged_runs(state, runs: int) -> list[int]:
    """The indices of the runs in ``state`` that diverged: a run whose trained
    floating-point values hold a NaN or an infinity, so the run's policy emits
    NaN actions. Reads every floating leaf whose leading axis holds the
    ``runs``; integer leaves and leaves the runs share are not read."""
    bad = np.zeros(runs, dtype=bool)
    for leaf in jax.tree.leaves(state):
        leaf = np.asarray(leaf)
        if (
            leaf.ndim
            and leaf.shape[0] == runs
            and np.issubdtype(leaf.dtype, np.floating)
        ):
            bad |= ~np.isfinite(leaf.reshape(runs, -1)).all(axis=1)
    return [int(i) for i in np.flatnonzero(bad)]


#: How many chunks a checkpointed run trains in: a save every eighth of the
#: budget, 25,600 steps (25 of PPO's iterations) at 204,800.
CHUNKS = 8


class TrainingCheckpoint:
    """Where a training run saves itself, after every ``every_steps`` steps (an
    eighth of its budget when None; whole iterations either way): Ajax's
    checkpoint of the training state (``ajax.checkpoint``), and beside it
    ``latest.json``, written last and atomically, naming it with the steps
    trained, the seconds they took and the run's stamp. A save of another run is
    not resumed."""

    def __init__(self, folder, every_steps: int | None = None):
        self.folder, self.every_steps = pathlib.Path(folder), every_steps
        self.stamp = None

    def load(self, skeleton, stamp):
        """``(state, steps, seconds)`` of the last save of the run ``stamp``,
        restored into ``skeleton()``, a 0-step state; None if there is none."""
        from ajax.checkpoint import restore_into

        self.stamp = stamp
        try:
            latest = json.loads((self.folder / "latest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if latest["stamp"] != stamp:
            return None
        state = restore_into(skeleton(), str(self.folder / latest["file"]))
        return state, latest["steps"], latest["seconds"]

    def save(self, state, steps: int, seconds: float) -> None:
        from ajax.checkpoint import save_checkpoint

        from target_gym.checkpoint import write_atomically

        name = f"state-{steps}.pkl"
        self.folder.mkdir(parents=True, exist_ok=True)
        save_checkpoint(state, str(self.folder / name))
        latest = {"file": name, "steps": steps, "seconds": seconds}
        latest["stamp"] = self.stamp
        write_atomically(self.folder / "latest.json", json.dumps(latest).encode())
        for old in self.folder.glob("state-*.pkl"):
            if old.name != name:
                old.unlink()

    def clear(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def _trained(agent, task, algorithm, runs, steps, checkpoint):
    """``(state, seconds, resumed_from)``: the run trained in one call, or in
    chunks with a save after each where ``checkpoint`` is given."""
    import ajax

    from target_gym.provenance import environment_fingerprint
    from target_gym.registry import REGISTRY

    seeds = agent_seeds(runs)
    if checkpoint is None:
        start = time.perf_counter()
        state, _ = agent.train(seed=seeds, n_timesteps=steps)
        jax.block_until_ready(jax.tree.leaves(state))
        return state, time.perf_counter() - start, None
    stamp = {"task": task, "algorithm": algorithm, "runs": runs, "steps": steps}
    stamp |= {"settings": settings(task, algorithm), "ajax": ajax.__version__}
    stamp |= {"seeds": seeds, "environment": ENVIRONMENT}
    stamp["plant"] = environment_fingerprint(REGISTRY[task])
    got = checkpoint.load(lambda: agent.train(seed=seeds, n_timesteps=0)[0], stamp)
    state, done, seconds = (None, 0, 0.0) if got is None else got
    resumed_from = None if got is None else done
    every = checkpoint.every_steps or max(steps // CHUNKS, 1)
    while done < steps:
        chunk = min(every, steps - done)
        start = time.perf_counter()
        state, _ = agent.train(
            seed=seeds, n_timesteps=chunk, initial_state=state, total_timesteps=steps
        )
        jax.block_until_ready(jax.tree.leaves(state))
        done, seconds = (
            _trained_steps(state, done + chunk),
            seconds + (time.perf_counter() - start),
        )
        checkpoint.save(state, done, seconds)
    return state, seconds, resumed_from


def _trained_steps(state, asked: int) -> int:
    """The steps the run has trained, by its own collector's counter: an
    on-policy agent trains whole rollouts, so a chunk shorter than one runs a
    whole one, and Ajax resumes from that counter, not from ``asked``."""
    counter = getattr(getattr(state, "collector_state", None), "timestep", None)
    return asked if counter is None else int(jnp.max(counter))


def train(
    task: str,
    algorithm: str,
    runs: int = RUNS,
    steps: int = BUDGET,
    checkpoint: TrainingCheckpoint | None = None,
):
    """``(policies, run)``: ``runs`` trained policies of ``algorithm`` (``"PPO"``
    or ``"SAC"``) on ``task``, and what the run was, its training wall-clock and
    the machine it ran on included. With ``checkpoint``, it trains in chunks and
    saves after each, resumes from the last save, and says where it resumed
    from (``resumed_from``, None for a run trained from the start)."""
    import ajax

    from target_gym.wrapper import make_training

    env, params = make_training(task)
    chosen = settings(task, algorithm)
    agent = getattr(ajax, algorithm)(env, env_params=params, **chosen)
    state, seconds, resumed_from = _trained(
        agent, task, algorithm, runs, steps, checkpoint
    )
    slim = _slim(state)
    policies = [Run(agent.policy(slim, seed_index=i)) for i in range(runs)]
    extra = {} if checkpoint is None else {"resumed_from": resumed_from}
    return policies, {
        "algorithm": algorithm,
        "library": "ajax",
        "version": ajax.__version__,
        "runs": runs,
        "agent_seeds": agent_seeds(runs),
        "steps": steps,
        "settings": chosen,
        "gamma_basis": gamma(task)[1],
        "environment": ENVIRONMENT,
        "training_seconds": round(seconds, 1),
        "diverged_runs": diverged_runs(slim, runs),
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            **cpus(),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
        },
        **extra,
    }
