"""Run any controller on the benchmark: one policy interface, every task.

A controller is a :class:`Policy` - batched over episodes, its memory an
explicit carry::

    carry = policy.reset(key, obs, task)            # obs (n, obs_dim)
    action, carry = policy.act(carry, obs, t)       # action (n, n_act)

``task`` is a :class:`TaskInfo`: what the controller is told about the task
(the action bounds, which observation channels are the tracked outputs and
their targets, the sample time, the tracking floor, the episode length, and
any further declared information a benchmark family adds in ``extras``).
The true state is withheld; a policy that sets ``oracle = True`` - a
full-state ceiling, as the shipped MPC is - receives it as ``act(...,
state=state)``, so a benchmark row that sees more than a plant instruments
says so in its own code.

:func:`run_policy` runs a policy on one task, :func:`run_policy_on_benchmark`
on every registered task (or a chosen few), and both score the episodes with
this library's protocol (:mod:`target_gym.eval`). Episodes are PAIRED: the
reset states and every step's key depend only on ``(key, n, T)``, so two
policies run on the same key meet the same plants, the same set-point
schedules and the same noise, and their per-episode costs can be compared
episode by episode. The convention (:func:`episode_keys`):
``k_reset, k_steps = split(key)``, the episodes reset on ``split(k_reset, n)``
and step ``t`` of episode ``i`` on ``split(k_steps, T n).reshape(T, n, 2)[t,
i]``; the policy's own key is ``fold_in(key, 1)``. Each step gets its own key,
as in gymnax. It is the only loop here: seed ``s`` of ``runners.rollout``,
``eval.run_episode`` and the recorded baselines is the one-episode run on
``PRNGKey(s)``.

A policy may be written in JAX (jit its own ``act``; the loop runs on the
host so a policy that cannot be traced still fits) or in plain numpy.
:class:`CallablePolicy` adapts the shipped ``(obs, state) -> action``
controllers (``runners.baseline_policy``), so the PID reference runs through
the same function as everything else::

    from target_gym.benchmark import run_policy_on_benchmark, shipped_policy
    pid = run_policy_on_benchmark(shipped_policy("pid"), n_episodes=8)
    mine = run_policy_on_benchmark(MyPolicy(), n_episodes=8)
    mine["cstr"]["metrics"]["gain"], pid["cstr"]["metrics"]["gain"]

A policy that cannot run a task (a single-input controller on a
two-actuator plant) raises :class:`Unsupported` from ``reset``; the task's
row then carries the reason instead of numbers.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    Protocol,
    Sequence,
    runtime_checkable,
)

import numpy as np

from target_gym.eval import Episode, evaluate, fixed_lead, fixed_settle, hold_settings


class Unsupported(Exception):
    """Raised by ``Policy.reset`` for a task the policy cannot run."""


@dataclass(frozen=True)
class TaskInfo:
    """What a controller is told about a task, per episode where it varies.

    ``e_floor`` is ``(n, n_out)`` and ``dt`` / ``max_steps`` ``(n,)``, so a
    family whose episodes are different plants (per-episode parameters) is
    described by the same object as a single plant run ``n`` times.
    ``e_floor[:, j]`` is the tolerance on output ``value_index[j]``, in the
    observation's units (infinite where the task declares none).
    ``extras`` carries declared information a benchmark family adds beyond
    this library's (a trip envelope on the error, the loop's direction); a
    policy that needs one of them names it."""

    name: str
    n_episodes: int
    n_act: int
    value_index: tuple[int, ...]
    target_index: tuple[int, ...]
    action_low: np.ndarray
    action_high: np.ndarray
    dt: np.ndarray
    e_floor: np.ndarray
    max_steps: np.ndarray
    extras: Mapping[str, Any] = field(default_factory=dict)

    def in_band(self, obs) -> np.ndarray:
        """``(n, ...)`` bool: every output of the observations ``obs``
        ``(n, ..., obs_dim)`` is within its ``e_floor`` of its target."""
        obs = np.asarray(obs)
        value = obs[..., list(self.value_index)]
        err = np.abs(value - obs[..., list(self.target_index)])
        shape = (self.n_episodes,) + (1,) * (err.ndim - 2) + (err.shape[-1],)
        return (err <= self.e_floor.reshape(shape)).all(axis=-1)


@runtime_checkable
class Policy(Protocol):
    """A controller as the benchmark runs it (module docstring)."""

    name: str

    def reset(self, key: Any, obs: Any, task: TaskInfo) -> Any: ...

    def act(self, carry: Any, obs: Any, t: int) -> tuple[Any, Any]: ...


def _as_tuple(index) -> tuple[int, ...]:
    return (
        tuple(int(i) for i in index)
        if isinstance(index, (tuple, list))
        else (int(index),)
    )


#: Per task, the params field holding each observed output's tolerance, in
#: ``obs_value_index`` order, and the factor from that field's units
#: (the package's ``param_units.json``) to the observation's. The last field also covers any
#: further outputs (formation: one slot per wingman). A task not listed holds
#: every output to its ``e_floor``, already in the observation's units.
_OUTPUT_FLOORS: dict[str, tuple[tuple[str, float], ...]] = {
    "plane3d_heading": (("e_floor_altitude", 1.0),),
    "plane3d_circle": (("e_floor_altitude", 1.0),),
    "plane3d_racetrack": (("e_floor_altitude", 1.0),),
    "plane3d_figure8": (("e_floor_path", 1.0),),  # the distance to the curve
    "patrol": (("e_floor_slot", 1.0),),
    "patrol_range_bearing": (("e_floor_slot", 1.0),),  # its measured slot range
    "wake_surf": (("e_floor_slot", 1.0),),
    "formation": (("e_floor_altitude", 1.0), ("e_floor_slot", 1.0)),
    "distillation": (("e_floor_top", 1.0), ("e_floor_bottom", 1.0)),  # yD, xB
    "boiler_drum": (("e_floor_level", 1.0), ("e_floor_pressure", 1.0)),
    "hvac": (("comfort_tolerance", 1.0),),  # the reward's dead band; no e_floor
    "cement_kiln": (("e_floor", 100.0),),  # a mass fraction; observed in %
    "overhead_crane": (("band", 1.0),),  # the set-down spot's 4 cm [S05]; no e_floor
    "battery": (("e_floor", 1e-6),),  # W; observed in MW
    "wind_turbine": (("e_floor", 1e-6),),  # W; observed in MW
}


def task_info(
    name: str,
    env,
    params,
    n: int,
    per_episode_params: bool = False,
    extras: Mapping[str, Any] | None = None,
) -> TaskInfo:
    """The :class:`TaskInfo` of ``n`` episodes of ``env`` under ``params``
    (shared, or batched ``(n, ...)`` with ``per_episode_params``)."""
    import jax

    from target_gym.registry import control_step_seconds

    first = jax.tree.map(lambda x: x[0], params) if per_episode_params else params
    space = env.action_space(first)
    shape = space.shape if space.shape else (1,)
    vi, ti = _as_tuple(env.obs_value_index), _as_tuple(env.obs_target_index)

    def rows(value, width: int | None = None) -> np.ndarray:
        """``(n, width)``: a shared value repeated, a per-episode one as is."""
        v = np.asarray(value, float).reshape((n if per_episode_params else 1), -1)
        return np.broadcast_to(v, (n, v.shape[1] if width is None else width)).copy()

    if per_episode_params:
        dt = np.asarray(
            [
                control_step_seconds(env, jax.tree.map(lambda x, i=i: x[i], params))
                for i in range(n)
            ]
        )
    else:
        dt = np.full(n, control_step_seconds(env, params))
    floors = _OUTPUT_FLOORS.get(name, (("e_floor", 1.0),))
    e_floor = np.hstack(
        [rows(np.asarray(getattr(params, f, np.inf)) * k) for f, k in floors]
    )
    return TaskInfo(
        name=name,
        n_episodes=n,
        n_act=int(np.prod(shape)),
        value_index=vi,
        target_index=ti,
        action_low=np.broadcast_to(np.asarray(space.low, float), shape).copy(),
        action_high=np.broadcast_to(np.asarray(space.high, float), shape).copy(),
        dt=dt,
        e_floor=np.pad(e_floor, ((0, 0), (0, len(vi) - e_floor.shape[1])), "edge"),
        max_steps=rows(params.max_steps_in_episode)[:, 0].astype(int),
        extras=dict(extras or {}),
    )


#: A step is a change when it moves a target this many times further than the
#: target's median step over the episode. A schedule holds between changes, so
#: its median step is zero; a drift moves every step and never reaches ten times
#: its median.
_CHANGE_OVER_MEDIAN_STEP = 10.0
#: Relative movement below which a held target has only been rounded.
_ROUNDING = 1e-6


def target_changes(
    targets: np.ndarray, first: np.ndarray, restarts: np.ndarray | None = None
) -> np.ndarray:
    """``(T,)`` bool: a new target became active at the step, the rule
    :func:`target_gym.eval.run_episode` splits cycles by. Some target moved
    since the previous step by more than ``_CHANGE_OVER_MEDIAN_STEP`` times
    its median step over the episode, and by more than rounding. Every step of
    a schedule counts however small next to the target's value; a drifting or
    smooth target, which moves about as much every step, never does. A run of
    such steps is one move, counted where it starts, so a ramp is not a change
    per step.

    A restart after a trip is a fresh draw of the plant, not a move: the target
    jumps because of the run, not the schedule. It shows for two steps, the
    reset's own target on the step of the trip, then the schedule's level at the
    clock on the next. ``restarts`` ``(T,)`` marks the trips, and both steps are
    left out, so a policy that trips is held over the same steps as one that does
    not. A scheduled move landing on either step cannot be told from the restart,
    and is not counted. ``targets`` ``(T, n_out)``, ``first`` the targets at reset.
    """
    targets = np.asarray(targets, float)
    kept = np.ones(len(targets), bool)
    if restarts is not None:
        tripped = np.asarray(restarts, bool)
        kept = ~(tripped | np.concatenate([[False], tripped[:-1]]))
    changes = np.zeros(len(targets), bool)
    if not kept.any():
        return changes
    prev = np.vstack([np.asarray(first, float)[None], targets[:-1]])
    step = np.abs(targets - prev)
    scale = np.abs(np.vstack([prev, targets])).max(axis=0)
    floor = np.maximum(
        _CHANGE_OVER_MEDIAN_STEP * np.median(step[kept], axis=0), _ROUNDING * scale
    )
    moved = (step[kept] > floor).any(axis=1)
    changes[kept] = moved & ~np.concatenate([[False], moved[:-1]])
    return changes


def episode_keys(key, n: int, n_steps: int):
    """The keys of ``n`` episodes of ``n_steps`` on ``key``: the reset keys
    ``(n, 2)`` and the step keys ``(n_steps, n, 2)`` (module docstring)."""
    import jax

    k_reset, k_steps = jax.random.split(key)
    steps = jax.random.split(k_steps, n_steps * n).reshape(n_steps, n, 2)
    return jax.random.split(k_reset, n), steps


def seed_keys(seeds, n_steps: int):
    """The keys of one episode per seed: the reset keys ``(len(seeds), 2)`` and
    the step keys ``(n_steps, len(seeds), 2)``, seed ``s``'s being
    ``episode_keys(PRNGKey(s), 1, n_steps)``. They are joined on the host because
    ``jnp.concatenate`` over the seeds compiles one program with an operand per
    seed, in time growing about as the cube of their number."""
    import jax
    import jax.numpy as jnp

    pairs = [episode_keys(jax.random.PRNGKey(int(s)), 1, n_steps) for s in seeds]
    reset = np.concatenate([np.asarray(r) for r, _ in pairs])
    steps = np.concatenate([np.asarray(k) for _, k in pairs], axis=1)
    return jnp.asarray(reset), jnp.asarray(steps)


def seed_params(env, params, seed: int):
    """The parameters seed ``seed`` runs on: ``params``, or what the plant's
    ``params_for_seed`` makes of them where its protocol places something by
    the seed (the compressor's machine, one per tenth of its range over ten
    seeds). Every protocol run that resets a seed goes through here, so a seed
    names the same episode in ``run_policy``, the ceiling and the scripts."""
    hook = getattr(env, "params_for_seed", None)
    return params if hook is None else hook(params, seed)


def _per_seed(env, params, seeds, batched: bool):
    """``seed_params`` for each seed, stacked on a leading episode axis;
    ``batched`` params already have that axis."""
    import jax
    import jax.numpy as jnp

    rows = [
        seed_params(env, jax.tree.map(lambda x: x[i], params) if batched else params, s)
        for i, s in enumerate(seeds)
    ]
    return jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *rows)


@functools.lru_cache(maxsize=None)
def _batched(env, per_episode_params: bool):
    """The vmapped, jitted reset, step and reward terms of ``env``, built once
    per process, so a run compiles them once rather than on every call. The
    step freezes a terminated episode inside the jit, one dispatch per step."""
    import jax
    import jax.numpy as jnp

    from target_gym.base import true_obs as plant_now

    pa = 0 if per_episode_params else None
    step_all = jax.vmap(env.step_env, in_axes=(0, 0, 0, pa))
    true_obs = jax.vmap(lambda state, p: plant_now(env, state, p), in_axes=(0, pa))
    instrumented = bool(getattr(env, "readings", ()))

    def advance(keys, state, obs, action, params, done):
        obs_n, state_n, r, term, info = step_all(keys, state, action, params)
        live = ~done

        def freeze(new, old):
            return jnp.where(
                jnp.reshape(live, live.shape + (1,) * (new.ndim - 1)), new, old
            )

        obs_n, state_n = freeze(obs_n, obs), jax.tree.map(freeze, state_n, state)
        true = true_obs(state_n, params) if instrumented else obs_n
        return obs_n, state_n, true, r, term, info

    terms_fn = getattr(env, "reward_terms", None)
    return (
        jax.jit(jax.vmap(env.reset_env, in_axes=(0, pa))),
        jax.jit(advance),
        None if terms_fn is None else jax.jit(jax.vmap(terms_fn, in_axes=(0, pa))),
    )


def run_policy(
    policy: Policy,
    env,
    params,
    task: TaskInfo,
    key=None,
    n_steps: int | None = None,
    per_episode_params: bool = False,
    record: Mapping[str, Callable[[Any, Any, Any], Any]] | None = None,
    seeds: Sequence[int] | None = None,
    checkpoint=None,
) -> dict[str, Any]:
    """``task.n_episodes`` closed-loop episodes of ``policy`` on ``env``.

    Returns per-episode, per-step arrays ``(n, T)``: ``reward``, ``tripped``
    (``info["tripped"]``, False where the plant reports none), ``in_band``
    (every tracked error within ``e_floor``, on the true outputs, since this
    KPI describes the plant and not its instruments), ``applied`` ``(n, T,
    n_act)``, what the actuator did with each action, ``target_change``,
    ``action`` ``(n, T, n_act)``, ``value`` / ``target`` ``(n, T, n_out)`` (the
    outputs as the policy read them, and their targets, after the step;
    ``value0`` / ``target0``
    ``(n, n_out)`` at the reset), ``terminated`` (latched from
    the step on which the episode terminated), and ``info_error`` where the
    plant reports its true tracking error; ``action_low`` / ``action_high``, the
    box the plant clips to; per episode ``length`` (its own
    ``max_steps``, cut at a termination); ``terms`` (name -> ``(n, T)``) where
    the plant reports its reward terms; the policy's final ``carry``;
    ``wall_s``. A terminated episode is
    frozen: its plant stops, its reward is 0 afterwards and its record ends.

    ``record``: named per-step quantities a study wants beside the reward,
    each ``fn(state, params, tripped) -> scalar`` for one episode (vmapped
    here) on the state after the step, its parameters, and whether the step
    tripped (False where the plant reports no trips; after a trip the state is
    the restarted plant, so ``tripped`` is how a function scores that step).
    Returned as ``records`` (name -> ``(n, T)``). A plant that stores what it
    buys (``env.stored_value(state, params)``) has that value recorded too, as
    ``stored_value``, for its evaluation's edge charge (``evaluation.Evaluation``).

    ``seeds`` replaces ``key``: episode ``i`` is then the one-episode run on
    ``PRNGKey(seeds[i])``, as ``runners.rollout`` and ``eval.run_episode`` run
    seed ``s``, and the policy's key is the first seed's.

    ``checkpoint`` (a ``target_gym.checkpoint.EpisodeCheckpoint``) keeps the
    run: it resumes from its last save, and saves when due, so that a run killed
    and run again on it, with a policy built the same way, is the run never
    interrupted, bit for bit. The plant's last ``state`` is returned too."""
    import jax
    import jax.numpy as jnp

    n = task.n_episodes
    T = int(task.max_steps.max()) if n_steps is None else int(n_steps)
    if seeds is not None and hasattr(env, "params_for_seed"):
        params = _per_seed(env, params, seeds, per_episode_params)
        per_episode_params = True
    pa = 0 if per_episode_params else None
    if seeds is None:
        reset_keys, step_keys = episode_keys(key, n, T)
    else:
        if len(seeds) != n:
            raise ValueError(f"{len(seeds)} seeds for {n} episodes")
        key = jax.random.PRNGKey(seeds[0])
        reset_keys, step_keys = seed_keys(seeds, T)
    try:
        reset, advance, terms_b = _batched(env, per_episode_params)
    except TypeError:  # an unhashable env: built for this run alone
        reset, advance, terms_b = _batched.__wrapped__(env, per_episode_params)
    obs, state = reset(reset_keys, params)
    first_value = np.asarray(obs)[:, list(task.value_index)]
    first_target = np.asarray(obs)[:, list(task.target_index)]
    carry = policy.reset(jax.random.fold_in(key, 1), obs, task)
    oracle = bool(getattr(policy, "oracle", False))
    stored = getattr(env, "stored_value", None)
    if stored is not None:  # what an evaluation's edge charge reads
        record = {"stored_value": lambda s, p, _: stored(s, p), **(record or {})}
    record_b = {
        k: jax.jit(jax.vmap(fn, in_axes=(0, pa, 0))) for k, fn in (record or {}).items()
    }
    records_rec: dict[str, list] = {k: [] for k in record_b}
    vi, ti = list(task.value_index), list(task.target_index)
    done = np.zeros(n, bool)
    length = np.minimum(task.max_steps, T).astype(int)
    names = ("reward", "tripped", "terminated", "action", "applied", "value", "target")
    rec: dict[str, list] = {k: [] for k in names}
    err_rec, band_rec, terms_rec = [], [], {}
    t0, start = time.perf_counter(), 0
    resumed = None if checkpoint is None else checkpoint.load()
    if resumed is not None:
        from target_gym.checkpoint import CannotRestore, restore

        if (resumed["T"], resumed["n"]) != (T, n) or not np.array_equal(
            resumed["key"], np.asarray(key)
        ):
            raise ValueError(f"{checkpoint.path} is a save of another run")
        try:
            _, carry = restore((policy, carry), resumed["memory"])
        except CannotRestore as why:
            import warnings

            warnings.warn(f"cannot resume from {checkpoint.path} ({why}): afresh")
            resumed = None
    if resumed is not None:
        start, obs, state, done, length = (
            resumed[k] for k in ("t", "obs", "state", "done", "length")
        )
        rec, err_rec, band_rec = resumed["rec"], resumed["err"], resumed["band"]
        terms_rec, records_rec = resumed["terms"], resumed["records"]
        t0 -= resumed["wall_s"]
    for t in range(start, T):
        if oracle:
            action, carry = policy.act(carry, obs, t, state=state)
        else:
            action, carry = policy.act(carry, obs, t)
        action = jnp.reshape(jnp.asarray(action, jnp.float32), (n, task.n_act))
        obs, state, true, r, term, info = advance(
            step_keys[t], state, obs, action, params, jnp.asarray(done)
        )
        o = np.asarray(obs)
        rec["reward"].append(np.where(done, 0.0, np.asarray(r, float)))
        tripped = info.get("tripped") if isinstance(info, dict) else None
        tripped = np.zeros(n, bool) if tripped is None else np.asarray(tripped, bool)
        rec["tripped"].append(tripped & ~done)
        for k, fn in record_b.items():
            records_rec[k].append(
                np.asarray(fn(state, params, jnp.asarray(tripped)), float)
            )
        rec["action"].append(np.asarray(action))
        applied = info.get("applied_action") if isinstance(info, dict) else None
        applied = action if applied is None else applied
        rec["applied"].append(np.reshape(np.asarray(applied), (n, task.n_act)))
        rec["value"].append(o[:, vi])
        rec["target"].append(o[:, ti])
        band_rec.append(task.in_band(np.asarray(true)))
        if isinstance(info, dict) and "error" in info:
            err_rec.append(np.asarray(info["error"], float))
        step_terms = info.get("reward_terms") if isinstance(info, dict) else None
        if step_terms is None and terms_b is not None:
            step_terms = terms_b(state, params)
        for k, v in (step_terms or {}).items():
            terms_rec.setdefault(k, []).append(np.asarray(v, float))
        newly = np.asarray(term, bool) & ~done
        length = np.where(newly, np.minimum(length, t + 1), length)
        done |= np.asarray(term, bool)
        rec["terminated"].append(done.copy())
        if checkpoint is not None and checkpoint.due(t + 1):
            from target_gym.checkpoint import memory

            checkpoint.save(
                {
                    "t": t + 1, "T": T, "n": n, "key": np.asarray(key),
                    "obs": obs, "state": state, "done": done, "length": length,
                    "rec": rec, "err": err_rec, "band": band_rec,
                    "terms": terms_rec, "records": records_rec,
                    "memory": memory((policy, carry)),
                    "wall_s": time.perf_counter() - t0,
                }
            )  # fmt: skip
    out: dict[str, Any] = {k: np.stack(v, axis=1) for k, v in rec.items()}
    out["in_band"] = np.stack(band_rec, axis=1)
    out["target_change"] = np.stack(
        [
            target_changes(out["target"][i], first_target[i], out["tripped"][i])
            for i in range(n)
        ]
    )
    if err_rec:
        out["info_error"] = np.stack(err_rec, axis=1)
    out["terms"] = {k: np.stack(v, axis=1) for k, v in terms_rec.items()}
    out["records"] = {k: np.stack(v, axis=1) for k, v in records_rec.items()}
    out["value0"], out["target0"] = first_value, first_target
    out["action_low"], out["action_high"] = task.action_low, task.action_high
    out["length"] = length
    out["lead"] = fixed_lead(task.name)
    out["carry"] = carry  # the policy's final carry, for its own diagnostics
    out["state"] = state  # the plant's last state
    out["wall_s"] = time.perf_counter() - t0
    return out


def episodes_of(rollout: Mapping[str, Any]) -> list[Episode]:
    """The protocol's :class:`~target_gym.eval.Episode` records of a
    :func:`run_policy` rollout, each cut at its own length. The actions are
    what the actuator applied, as fractions of their span. A quantity the
    rollout recorded joins the terms."""
    out = []
    low = np.ravel(rollout["action_low"])
    span = np.ravel(rollout["action_high"]) - low
    named = {**rollout["terms"], **rollout.get("records", {})}
    for i, L in enumerate(np.asarray(rollout["length"], int)):
        actions = np.asarray(rollout["applied"][i, :L], float)
        out.append(
            Episode(
                cost=-np.asarray(rollout["reward"][i, :L], float),
                in_band=np.asarray(rollout["in_band"][i, :L], bool),
                target_change=np.asarray(rollout["target_change"][i, :L], bool),
                failed=np.asarray(rollout["tripped"][i, :L], bool),
                terms={k: np.asarray(v[i, :L], float) for k, v in named.items()},
                actions=np.clip((actions - low) / span, 0.0, 1.0),
                lead=rollout.get("lead", 0),
            )
        )
    return out


def score(
    rollout: Mapping[str, Any],
    burn_in,
    settle: int | None = None,
) -> dict[str, Any]:
    """The protocol's numbers for a rollout: ``metrics`` (``eval.evaluate``
    over the episodes pooled, the library's convention for one plant run
    several times; with a ``burn_in`` per episode, the mean over episodes of
    each one's own metrics; holds after ``settle`` steps, the plant's
    ``eval.fixed_settle`` in the benchmark) and the per-episode ``gain`` / ``failure_rate``
    arrays, for paired comparisons between policies run on the same seed;
    ``records``: each recorded quantity's mean over each episode's own steps
    (the burn-in included), per episode."""
    eps = episodes_of(rollout)
    b = np.asarray(burn_in, int)
    per = [
        evaluate([e], burn_in=int(np.broadcast_to(b, (len(eps),))[i]), settle=settle)
        for i, e in enumerate(eps)
    ]
    if b.ndim == 0:
        metrics = evaluate(eps, burn_in=int(b), settle=settle)
    else:
        keys = [k for k in per[0] if np.isscalar(per[0][k])]
        metrics = {k: float(np.nanmean([m[k] for m in per])) for k in keys}
    lengths = np.asarray(rollout["length"], int)
    records = {
        k: np.asarray([v[i, :L].mean() for i, L in enumerate(lengths)], float)
        for k, v in (rollout.get("records") or {}).items()
    }
    return {
        "metrics": {k: float(v) for k, v in metrics.items()},
        "gain": np.asarray([m["gain"] for m in per], float),
        "failure_rate": np.asarray([m["failure_rate"] for m in per], float),
        "records": records,
    }


def run_policy_on_benchmark(
    policy: Policy,
    tasks: Iterable[str] | None = None,
    n_episodes: int = 8,
    seed: int = 0,
    n_steps: int | None = None,
    test_params: bool = True,
    declare: Callable[[str, Any, Any], Mapping[str, Any]] | None = None,
    record: Callable[[str, Any, Any], Mapping[str, Callable] | None] | None = None,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """``policy`` on every registered task (or ``tasks``), ``n_episodes`` each,
    scored by the protocol at the task's burn-in (``eval.hold_settings``,
    capped at half the episode as ``eval.evaluate_controller`` does).

    Returns per task ``{"metrics", "gain", "failure_rate", "n_episodes",
    "n_steps", "wall_s"}`` (``metrics["failure_rate"]`` pooled over the
    episodes' cycles, ``failure_rate`` per episode) and ``"diagnostics"``
    where the policy has a ``diagnostics(carry) -> dict`` method (called on
    the final carry), or ``{"unsupported": reason}`` when the policy raised
    :class:`Unsupported`. The task's key is ``fold_in(PRNGKey(seed), task
    index in the registry)``, so a task's episodes do not depend on which
    other tasks were run.

    ``test_params`` (default): the task as the registry defines it,
    ``spec.make_test_params()`` - the parameters this library records its
    baselines and measures its burn-ins on. False runs
    ``env.default_params``, which is the same configuration: each
    environment's defaults are its scored configuration.
    ``declare(name, env, params)``: the information a
    study declares to the controller beyond this library's
    (:attr:`TaskInfo.extras`), per task. ``record(name, env, params)``: the
    per-step quantities to record on that task (:func:`run_policy`'s
    ``record``), returned per episode in the row's ``records``."""
    import jax

    from target_gym.registry import REGISTRY

    names = list(REGISTRY) if tasks is None else list(tasks)
    order = {name: i for i, name in enumerate(REGISTRY)}
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        spec = REGISTRY[name]
        env = spec.make_env()
        params = spec.make_test_params() if test_params else env.default_params
        extras = None if declare is None else declare(name, env, params)
        info = task_info(name, env, params, n_episodes, extras=extras)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), order[name])
        try:
            rollout = run_policy(
                policy, env, params, info, key, n_steps=n_steps,
                record=None if record is None else record(name, env, params),
            )  # fmt: skip
        except Unsupported as e:
            results[name] = {"unsupported": str(e)}
            if verbose:
                print(f"  {name}: unsupported ({e})", flush=True)
            continue
        T = int(rollout["reward"].shape[1])
        burn_in = min(hold_settings(name)["burn_in"], T // 2)
        row = score(rollout, burn_in, settle=fixed_settle(name))
        row.update(n_episodes=n_episodes, n_steps=T, wall_s=float(rollout["wall_s"]))
        if hasattr(policy, "diagnostics"):
            row["diagnostics"] = policy.diagnostics(rollout["carry"])
        results[name] = row
        if verbose:
            m = row["metrics"]
            print(
                f"  {name}: gain {m['gain']:.4g}, failure rate {m['failure_rate']:.3f} "
                f"({row['wall_s']:.0f} s)",
                flush=True,
            )
    return results


class CallablePolicy:
    """A :class:`Policy` from per-episode ``(obs, state) -> action`` callables
    (``make()`` builds a fresh one for each episode at reset). They run one
    episode at a time on the host; ``oracle`` passes each its episode's true
    state (the shipped MPC reads it)."""

    def __init__(
        self,
        make: Callable[[TaskInfo], Callable | None],
        name: str,
        oracle: bool = False,
    ):
        self.make, self.name, self.oracle = make, name, oracle

    def reset(self, key, obs, task: TaskInfo):
        del key, obs
        calls = [self.make(task) for _ in range(task.n_episodes)]
        if any(c is None for c in calls):
            raise Unsupported(f"{self.name} is not shipped for {task.name}")
        return calls

    def act(self, carry, obs, t, state=None):
        import jax

        o = np.asarray(obs)
        out = []
        for i, call in enumerate(carry):
            s = None if state is None else jax.tree.map(lambda x, i=i: x[i], state)
            out.append(np.atleast_1d(np.asarray(call(o[i], s), float)))
        return np.stack(out), carry


def shipped_policy(kind: str = "pid", test_params: bool = True) -> CallablePolicy:
    """The controller this library ships for each task (``"pid"`` or
    ``"mpc"``, ``runners.baseline_policy``) as a :class:`Policy`; a task
    without one, or not registered here, is :class:`Unsupported`. The MPC
    plans on the task's parameters, so ``test_params`` must match the run's
    (:func:`run_policy_on_benchmark`: the registered task by default).

    ``bind(env, params, seeds)`` sets the run's own params, as
    ``reference_ladder.run_suite`` binds each scenario's: the oracle is the
    problem definition, so it then plans on the scenario's values, those the
    state does not carry included. The expert reads only
    its observations, so binding leaves it as it is."""
    from target_gym.registry import REGISTRY
    from target_gym.runners.runners import baseline_policy

    bound = {}

    def make(task: TaskInfo):
        spec = REGISTRY.get(task.name)
        if spec is None:  # not one of this library's tasks: nothing is shipped for it
            return None
        if "params" in bound:
            params = bound["params"]
        elif test_params:
            params = spec.make_test_params()
        else:
            params = spec.make_env().default_params
        return baseline_policy(spec, kind, params)

    def bind(env, params, seeds):
        del env, seeds
        bound["params"] = params

    policy = CallablePolicy(make, name=kind, oracle=(kind == "mpc"))
    policy.bind = bind
    return policy


__all__ = [
    "CallablePolicy",
    "Policy",
    "TaskInfo",
    "Unsupported",
    "episode_keys",
    "episodes_of",
    "run_policy",
    "run_policy_on_benchmark",
    "score",
    "shipped_policy",
    "target_changes",
    "task_info",
]
