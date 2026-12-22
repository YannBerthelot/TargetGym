"""PPO and SAC at one cheap budget: the learned baselines.

Ajax's PPO with the learning check's settings (``tests/rl/test_learning.py``)
and Ajax's SAC with its shipped ones, each trained on 30 seeds at once for
204,800 steps on the task's scored configuration (``tg.make``), on the measured
reward (docs/rl-protocol.md, section 2). No setting is tuned and no checkpoint
chosen: each run's last policy is scored as it ended, so no evaluation seed is
spent. The numbers are not a pass mark.

    policies, run = train("cstr", "PPO")
    result = tg.score("cstr", policies)   # the interval covers runs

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

__all__ = [
    "BUDGET",
    "RUNS",
    "SETTINGS",
    "MeasuredReward",
    "Run",
    "TrainingCheckpoint",
    "cpus",
    "train",
]

BUDGET = 204_800
RUNS = 30
#: Only the budget is ours; the rest is the learning check's for PPO and
#: Ajax's own defaults for SAC.
SETTINGS = {
    "PPO": {
        "n_envs": 16,
        "n_steps": 64,
        "batch_size": 256,
        "n_epochs": 4,
        "normalize_observations": True,
        "normalize_rewards": True,
    },
    "SAC": {},
}


def _measured(out):
    *head, info = out
    head[2] = info["measured_reward"]
    return (*head, info)


def MeasuredReward(env):
    """``env`` with ``info["measured_reward"]`` as its reward, the one a
    learner trains on; the score reads the true one."""
    from gymnax.wrappers.purerl import GymnaxWrapper

    class Measured(GymnaxWrapper):
        def __getattr__(self, name):
            # Ajax slides its auto-reset under this layer, and copies it
            # before ``_env`` is set.
            if name == "_env" or name.startswith("__"):
                raise AttributeError(name)
            return getattr(self._env, name)

        def step_env(self, key, state, action, params):
            return _measured(self._env.step_env(key, state, action, params))

        def step(self, key, state, action, params=None):
            return _measured(self._env.step(key, state, action, params))

    return Measured(env)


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

    seeds = list(range(runs))
    if checkpoint is None:
        start = time.perf_counter()
        state, _ = agent.train(seed=seeds, n_timesteps=steps)
        jax.block_until_ready(jax.tree.leaves(state))
        return state, time.perf_counter() - start, None
    stamp = {"task": task, "algorithm": algorithm, "runs": runs, "steps": steps}
    stamp |= {"settings": SETTINGS[algorithm], "ajax": ajax.__version__}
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

    import target_gym as tg

    env, params = tg.make(task)
    settings = SETTINGS[algorithm]
    agent = getattr(ajax, algorithm)(MeasuredReward(env), env_params=params, **settings)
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
        "steps": steps,
        "settings": settings,
        "training_seconds": round(seconds, 1),
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            **cpus(),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
        },
        **extra,
    }
