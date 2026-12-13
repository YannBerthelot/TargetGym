"""Figures and videos for every registered environment.

One runner, driven by :data:`target_gym.registry.REGISTRY`; nothing here names
an environment. Three pieces of the environment interface make that possible:

``obs_value_index`` / ``obs_target_index``
    Class attributes on every environment giving the observation slots that
    hold the tracked variable and its setpoint (a tuple for multi-loop plants).
``action_space(params)``
    Supplies the bounds a constant-action sweep should span.
``EnvSpec.make_pid`` / ``make_mpc``
    The baselines, already registered.

Setpoints are varied by *seed*: every environment samples its own target on
reset, so a handful of seeds gives a spread from its own distribution.

Usage
-----
    python -m target_gym.runners.runners                      # everything
    python -m target_gym.runners.runners --env cstr reactor
    python -m target_gym.runners.runners --only figures
"""

from __future__ import annotations

import argparse
import inspect
import os
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from target_gym.registry import REGISTRY


def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=256):
    """Return a truncated colormap from minval to maxval."""
    new_cmap = cm.colors.LinearSegmentedColormap.from_list(
        f"trunc({cmap.name},{minval:.2f},{maxval:.2f})",
        cmap(np.linspace(minval, maxval, n)),
    )
    return new_cmap


FIGURE_DIR = "figures"
VIDEO_DIR = "videos"


# ---------------------------------------------------------------------------
# Generic rollout machinery
# ---------------------------------------------------------------------------


def reads_state(policy: Callable) -> bool:
    """True when ``policy`` is given the simulator's true state: only a
    ``target_gym.FullState``, never decided from a signature (outside review
    M3). Any other policy is called with the observation alone, and one that
    cannot be is refused, so it is never handed the state by accident."""
    from target_gym.api import FullState

    if isinstance(policy, FullState):
        return True
    try:
        params = inspect.signature(policy).parameters.values()
    except (TypeError, ValueError):  # builtins and C callables have no signature
        return False
    positional = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
    required = [p for p in params if p.kind in positional and p.default is p.empty]
    if len(required) > 1:
        raise TypeError(
            f"{getattr(policy, '__name__', policy)!r} needs {len(required)} "
            "arguments, but a policy is called with the observation alone. To "
            "give it the simulator's true state as its second, wrap it: "
            "target_gym.FullState(policy)."
        )
    return False


def _as_tuple(index) -> tuple[int, ...]:
    """Normalise an observation index that may be a scalar or a tuple."""
    return tuple(index) if isinstance(index, (tuple, list)) else (int(index),)


def _action_bounds(env, params) -> tuple[np.ndarray, np.ndarray]:
    """Low and high action bounds, broadcast to the action shape."""
    space = env.action_space(params)
    shape = space.shape if space.shape else (1,)
    return (
        np.broadcast_to(np.asarray(space.low, dtype=float), shape).copy(),
        np.broadcast_to(np.asarray(space.high, dtype=float), shape).copy(),
    )


def one_episode(
    spec,
    params,
    policy: Callable,
    seed: int = 0,
    task=None,
    record=None,
    env=None,
    checkpoint=None,
) -> dict:
    """``benchmark.run_policy``'s one-episode run of ``policy`` on
    ``PRNGKey(seed)``, the loop every helper here runs.

    ``policy`` is called as ``policy(obs)``, or as ``policy(obs, state)`` when
    it is a ``target_gym.FullState`` (:func:`reads_state`) -- the MPC baselines
    read the true state. It gets the NumPy view of the observation: given a
    JAX array, every operation in a host PID is a separate un-jitted dispatch.
    ``task`` overrides the :class:`~target_gym.benchmark.TaskInfo`
    (``eval.run_episode``'s band), and ``record`` names per-step quantities to
    keep, as ``run_policy`` has it, and so does ``checkpoint``, which keeps the
    run so that a killed run resumes. The result's ``read_state`` says whether
    the policy was given the state. ``env`` runs that environment instead of
    the task's own (a hidden plant, ``target_gym.transfer``).
    """
    from target_gym.benchmark import CallablePolicy, run_policy, task_info

    env = spec.make_env() if env is None else env
    wants_state = reads_state(policy)
    call = policy if wants_state else (lambda obs, state: policy(obs))
    adapter = CallablePolicy(lambda _task: call, name="policy", oracle=wants_state)
    task = task_info(spec.name, env, params, 1) if task is None else task
    key = jax.random.PRNGKey(seed)
    out = run_policy(
        adapter, env, params, task, key, record=record, checkpoint=checkpoint
    )
    out["read_state"] = wants_state
    return out


def _before_each_step(out: dict, key: str) -> np.ndarray:
    """``(n, T, k)``: the series as each step saw it, the reset's first."""
    return np.concatenate([out[key + "0"][:, None], out[key][:, :-1]], axis=1)


def rollout(spec, params, policy: Callable, seed: int = 0, return_trips: bool = False):
    """Run one episode (:func:`one_episode`), returning tracked values,
    targets and rewards.

    A trip never ends the window (``base.failure_kernel``): the step is
    charged the trip cost and the plant restarts. With ``return_trips`` the
    number of trips in the window is returned as a fourth value.

    Returns
    -------
    values : ``(T, n_tracked)`` array of the tracked variable(s) before each step
    targets : ``(T, n_tracked)`` array of their setpoint(s) before each step
    rewards : ``(T,)`` array
    """
    out = one_episode(spec, params, policy, seed)
    L = int(out["length"][0])
    values = _before_each_step(out, "value")[0, :L]
    targets = _before_each_step(out, "target")[0, :L]
    rewards = out["reward"][0, :L]
    if return_trips:
        return values, targets, rewards, int(out["tripped"][0, :L].sum())
    return values, targets, rewards


def baseline_policy(spec, kind: str, params=None) -> Callable | None:
    """A shipped baseline as one ``(obs, state=None) -> action`` callable.

    Both kinds take ``(obs, state)``, so one evaluation loop serves either,
    and a learned policy written to the same shape drops in beside them. **The
    PID reads only ``obs``**, as a plant controller does. **The MPC reads only
    ``state``**, the true simulator state, and is returned as a
    ``target_gym.FullState``: it is given the state, and its runs say so. It
    is a full-state reference, not a peer.

    ``kind`` is ``"pid"`` or ``"mpc"``. Returns ``None`` when the environment
    does not ship that baseline; every registered environment ships both.
    """
    if kind == "pid":
        if not spec.has_pid:
            return None
        pid = spec.make_pid()
        if hasattr(pid, "reset"):
            pid.reset()
        call = pid if callable(pid) else pid.step
        return lambda obs, state=None: np.atleast_1d(call(obs))

    if kind == "mpc":
        if not spec.has_mpc:
            return None
        params = spec.make_test_params() if params is None else params
        # The planner predicts the mean disturbance: ``plan_params`` zeroes
        # ``spec.noise_fields``, as the batched recorder does.
        from target_gym.experts.mpc import plan_params

        mpc = spec.make_mpc(
            spec.make_env(), plan_params(spec, params), disturbances=params
        )
        mpc.reset()
        from target_gym.api import FullState

        return FullState(lambda obs, state: np.atleast_1d(mpc.step(obs, state)))

    raise ValueError(f"kind must be 'pid' or 'mpc', not {kind!r}")


class _BatchedPlanner:
    """A ``GradientMPC`` as a benchmark policy, its solve vmapped over the
    episodes. The carry is the warm start, shifted by one step with the last
    action repeated, exactly as ``GradientMPC.step`` does for one episode."""

    name = "mpc"
    oracle = True

    def __init__(self, mpc):
        self.mpc = mpc
        self._optimize = jax.jit(jax.vmap(mpc._optimize, in_axes=(0, 0)))

    def reset(self, key, obs, task):
        return jnp.zeros((task.n_episodes, self.mpc.horizon, self.mpc.action_dim))

    def act(self, carry, obs, t, state=None):
        plan = self._optimize(jnp.concatenate([carry[:, 1:], carry[:, -1:]], 1), state)
        return plan[:, 0], plan


def rollout_mpc_batch(spec, params, n_seeds: int):
    """Run ``n_seeds`` MPC episodes at once, vmapped over the seed axis; seed
    ``s`` is the episode :func:`rollout` runs on it.

    Only for ``GradientMPC``, whose ``_optimize(actions_init, state)`` is a
    pure function and vmaps as it stands; the shared solver's ``Oracle`` and
    the other planners keep host state between solves and are parallelised by
    process instead. Any other planner raises ``TypeError``.

    Returns ``(values, targets, rewards, trips)``: the first three with a
    leading seed axis, matching :func:`rollout`, and the trips per seed
    (``info["tripped"]``; a trip never ends the window).
    """
    from target_gym.benchmark import run_policy, task_info
    from target_gym.experts.mpc import GradientMPC, plan_params

    env = spec.make_env()
    mpc = spec.make_mpc(env, plan_params(spec, params), disturbances=params)
    if not isinstance(mpc, GradientMPC):
        kind = f"{type(mpc).__module__}.{type(mpc).__qualname__}"
        raise TypeError(
            f"rollout_mpc_batch vmaps a GradientMPC; {spec.name} plans with "
            f"{kind}, which keeps state between solves: run rollout per seed"
        )
    planner = _BatchedPlanner(mpc)
    task = task_info(spec.name, env, params, n_seeds)
    out = run_policy(planner, env, params, task, seeds=range(n_seeds))
    return (
        _before_each_step(out, "value"),
        _before_each_step(out, "target"),
        out["reward"],
        out["tripped"].sum(axis=1),
    )


def constant_policy(value, env, params) -> Callable:
    """A policy holding *value*, expressed as a fraction of the action range.

    ``value`` runs -1 to 1 and is mapped onto each dimension's own bounds, so
    one sweep specification is meaningful across environments whose actions
    are voltages, valve fractions or degrees of elevator.
    """
    low, high = _action_bounds(env, params)
    mid, half = (high + low) / 2.0, (high - low) / 2.0
    action = mid + float(value) * half
    return lambda _obs: jnp.asarray(action)


def pid_policy(spec) -> Callable | None:
    """The registered PID baseline, reset and ready."""
    if not spec.has_pid:
        return None
    pid = spec.make_pid()
    if hasattr(pid, "reset"):
        pid.reset()
    # Some factories return an object exposing ``step``, others a callable.
    call = pid if callable(pid) else pid.step
    return lambda obs: call(obs)


def mpc_policy(spec, env, params) -> Callable | None:
    """The registered MPC baseline, reset and ready: it plans on the true
    state, so it is a ``FullState`` (outside review M3)."""
    from target_gym.api import FullState
    from target_gym.experts.mpc import plan_params

    if not spec.has_mpc:
        return None
    mpc = spec.make_mpc(env, plan_params(spec, params), disturbances=params)
    mpc.reset()
    policy = FullState(lambda obs, state: np.atleast_1d(mpc.step(obs, state)))
    # Expose the planner, so a caller can read its solver health afterwards.
    policy.controller = mpc  # type: ignore[attr-defined]
    return policy


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _tracked_labels(env, n: int) -> list[str]:
    """Axis labels for the tracked channels, if the environment names them."""
    names = getattr(env, "tracked_names", None)
    if names and len(names) == n:
        return list(names)
    return [f"tracked {i}" for i in range(n)] if n > 1 else ["tracked value"]


def figure_sweep(name: str, params=None, resolution: int = 9, plot: bool = True):
    """Constant-action sweep: what the plant does open-loop, across its range."""
    spec = REGISTRY[name]
    env = spec.make_env()
    params = params or _media_params(spec)
    levels = np.linspace(-1.0, 1.0, resolution)

    runs = [rollout(spec, params, constant_policy(u, env, params))[0] for u in levels]
    if not plot:
        return runs

    n_ch = runs[0].shape[1]
    fig, axes = plt.subplots(n_ch, 1, figsize=(10, 4 * n_ch), squeeze=False)
    cmap = truncate_colormap(cm.viridis, 0.0, 0.85)
    norm = mcolors.Normalize(vmin=-1.0, vmax=1.0)
    for ch in range(n_ch):
        ax = axes[ch][0]
        for u, values in zip(levels, runs):
            ax.plot(values[:, ch], color=cmap(norm(u)), lw=1.2)
        ax.set_xlabel("Time step")
        ax.set_ylabel(_tracked_labels(env, n_ch)[ch])
    axes[0][0].set_title(f"{name}: open-loop response across the action range")
    fig.colorbar(
        cm.ScalarMappable(cmap=cmap, norm=norm),
        ax=axes.ravel().tolist(),
        label="action (fraction of range)",
    )
    _save(fig, f"{FIGURE_DIR}/{name}/sweep")
    return runs


def figure_pid(name: str, params=None, n_seeds: int = 6, plot: bool = True):
    """Closed-loop PID response, one trace per sampled setpoint."""
    spec = REGISTRY[name]
    if not spec.has_pid:
        return None
    env = spec.make_env()
    params = params or _media_params(spec)

    policy = pid_policy(spec)
    assert policy is not None  # guarded by has_pid above
    runs = [rollout(spec, params, policy, seed=s) for s in range(n_seeds)]
    if not plot:
        return runs

    n_ch = runs[0][0].shape[1]
    fig, axes = plt.subplots(n_ch, 1, figsize=(10, 4 * n_ch), squeeze=False)
    cmap = truncate_colormap(cm.viridis, 0.0, 0.85)
    for ch in range(n_ch):
        ax = axes[ch][0]
        for i, (values, targets, _) in enumerate(runs):
            c = cmap(i / max(len(runs) - 1, 1))
            ax.plot(values[:, ch], color=c, lw=1.2)
            # The setpoint is what the trace is trying to reach; drawing it
            # dashed in the same colour is what makes tracking error legible.
            ax.plot(targets[:, ch], color=c, lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel("Time step")
        ax.set_ylabel(_tracked_labels(env, n_ch)[ch])
    axes[0][0].set_title(f"{name}: PID tracking across {n_seeds} sampled setpoints")
    _save(fig, f"{FIGURE_DIR}/{name}/pid_response")
    return runs


#: Playback rate for the gallery clips. Ten, not the 30 the GIF was written at.
#: These are heavily time-lapsed already -- a 3D aircraft episode is 800 s of
#: flight -- so the constraint is legibility, not smoothness.
GIF_FPS = 10


_MEDIA_MIN_STEPS = 600
_MEDIA_MAX_STEPS = 1200

#: Environments whose motion is meant to be read as motion, and the clip's
#: playback speed for them.
#:
#: For these the clip shows the *opening* of an episode at a fixed speed-up
#: rather than a whole episode time-lapsed. An aircraft episode is 800 s of
#: flight; squeezed into a 200-frame clip at 10 fps it played at forty times
#: real time, which reads as an aerobatic display rather than an airliner on
#: 8 km lobes. Ten seconds of flight per second of playback is fast enough to
#: show a full turn and slow enough that the attitude changes are legible.
#:
#: The process environments deliberately keep the full-episode time-lapse.
#: Their subject is a setpoint change playing out over twenty minutes or six
#: hours, and the first ten seconds of one says nothing at all. The point of a
#: gallery clip is to convey the task, and for those the task *is* the whole
#: episode.
_MEDIA_REALTIME_GROUPS = ("plane", "patrol", "formation")
MEDIA_SPEEDUP = 10.0
MEDIA_SECONDS = 10.0


def _media_params(spec):
    """Parameters for a figure or a video: the scored configuration
    (``spec.make_test_params()``), with the episode lengthened to something
    worth watching."""
    params = spec.make_test_params()
    steps = int(params.max_steps_in_episode)
    default_steps = int(spec.params_cls().max_steps_in_episode)
    # Long enough to watch, short enough to read: the longer of the scored
    # and default lengths, then bounded (the aircraft default to 10,000).
    target = int(np.clip(max(steps, default_steps), _MEDIA_MIN_STEPS, _MEDIA_MAX_STEPS))
    if target != steps:
        params = params.replace(max_steps_in_episode=target)
    return params


def _clip_params(spec):
    """Parameters for a gallery clip, which is not the same as for a figure.

    A figure wants the whole episode: it is a record of what the controller did
    from start to finish. A clip wants whatever length reads best as a moving
    picture, and for the environments in ``_MEDIA_REALTIME_GROUPS`` that is a
    short opening at a fixed speed rather than the episode compressed to fit.
    """
    params = _media_params(spec)
    if not spec.name.startswith(_MEDIA_REALTIME_GROUPS):
        return params
    # One rendered frame per simulated step, so the speed-up is delta_t times
    # the frame rate and the length is however many steps fill MEDIA_SECONDS of
    # playback. The renderer's own frame_stride comes out at ``stride`` for
    # this length, which is what makes the arithmetic hold.
    dt = float(getattr(params, "delta_t", 1.0))
    stride = max(1, round(MEDIA_SPEEDUP / (dt * GIF_FPS)))
    steps = int(round(MEDIA_SECONDS * GIF_FPS * stride))

    # A task whose setpoint moves needs the clip to contain a change, or it
    # shows an aircraft holding a level and says nothing about what is being
    # asked of it. Ten times real time covers 100 s; a level lasts 300 s. So
    # the clip is lengthened to two of them and the speed-up rises to suit --
    # the aircraft is pinned mid-panel in these views and has no attitude to
    # misread, which is what made a fast time-lapse unwatchable on the 3D tasks.
    pattern = int(getattr(params, "target_pattern", 0))
    overrides = {}
    if pattern == 1:
        # The ladder's tread is the episode divided by ``target_steps``, so
        # simply shortening the episode would compress the schedule and show a
        # faster sequence of levels than the environment ever asks for. Scaling
        # ``target_steps`` with the clip keeps each tread the length it really
        # has, and the clip is then a window onto the task rather than a
        # different one.
        spec_params = spec.make_test_params()
        tread = float(spec_params.max_steps_in_episode) / max(
            float(getattr(spec_params, "target_steps", 1.0)), 1.0
        )
        steps = max(steps, int(round(2.0 * tread)))
        overrides["target_steps"] = max(1, int(round(steps / tread)))
    elif pattern in (3, 4):
        # The sinusoid and the chirp are written against ``target_period`` in
        # seconds, so they keep their shape whatever the episode length.
        period = float(getattr(params, "target_period", 0.0))
        if period > 0:
            steps = max(steps, int(round(2.0 * period / dt)))

    return params.replace(max_steps_in_episode=steps, **overrides)


def figure_comparison(name: str, params=None, n_seeds: int = 5, plot: bool = True):
    """Cumulative return of the best constant action, the PID and the MPC."""
    spec = REGISTRY[name]
    env = spec.make_env()
    params = params or _media_params(spec)

    # Bracketing constants rather than a fine sweep: the point of the bar is
    # that the baselines beat open loop, not to find the optimal constant.
    constants = (-0.5, 0.0, 0.5)
    scores: dict[str, list[float]] = {"Constant": [], "PID": [], "MPC": []}
    for seed in range(n_seeds):
        best = max(
            float(rollout(spec, params, constant_policy(c, env, params), seed)[2].sum())
            for c in constants
        )
        scores["Constant"].append(best)
        pid = pid_policy(spec)
        if pid is not None:
            scores["PID"].append(float(rollout(spec, params, pid, seed)[2].sum()))
        mpc = mpc_policy(spec, env, params)
        if mpc is not None:
            scores["MPC"].append(float(rollout(spec, params, mpc, seed)[2].sum()))
    scores = {k: v for k, v in scores.items() if v}
    if not plot:
        return scores

    labels = list(scores)
    means = [float(np.mean(scores[k])) for k in labels]
    stds = [float(np.std(scores[k])) for k in labels]
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(labels))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=6,
        color=["steelblue", "darkorange", "seagreen"][: len(labels)],
        alpha=0.85,
    )
    rng = np.random.default_rng(0)
    for i, k in enumerate(labels):
        ax.scatter(
            x[i] + rng.uniform(-0.15, 0.15, len(scores[k])),
            scores[k],
            color="black",
            s=20,
            alpha=0.5,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Cumulative reward")
    ax.set_title(f"{name}: cumulative reward over {n_seeds} seeds (mean ± std)")
    _save(fig, f"{FIGURE_DIR}/{name}/comparison")
    return scores


def _save(fig, stem: str) -> None:
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------


def retime_gif(path: str, fps: int = GIF_FPS) -> str:
    """Rewrite a GIF's frame delays in place, leaving the frames alone.

    Slowing playback is free, where adding frames grows the file. Done here
    rather than in ``utils.save_video`` because ``utils`` is in the
    fingerprints, and editing it would stale every recorded baseline.
    """
    from PIL import Image, ImageSequence

    with Image.open(path) as im:
        frames = [f.copy() for f in ImageSequence.Iterator(im)]
    if not frames:
        return path
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=int(round(1000 / max(fps, 1))),
        loop=0,
        optimize=True,
    )
    return path


def video(name: str, params=None, seed: int = 0) -> str | None:
    """Render one PID episode to ``videos/<name>/pid_output.gif``."""
    spec = REGISTRY[name]
    policy = pid_policy(spec)
    if policy is None:
        return None
    env = spec.make_env()
    params = params or _clip_params(spec)
    folder = f"{VIDEO_DIR}/{name}"
    os.makedirs(folder, exist_ok=True)
    # FPS=30, the rate ``utils.save_video`` writes at; at the default 60,
    # moviepy would drop every other frame.
    written = env.save_video(
        policy, seed, params=params, folder=folder, format="gif", FPS=30
    )
    # save_video names its output episode_000.gif; the gallery and
    # scripts/shorten_gifs.py both expect pid_output.gif.
    final = os.path.join(folder, "pid_output.gif")
    os.replace(written, final)
    return retime_gif(final)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_figures(envs: Sequence[str] | None = None) -> None:
    for name in tqdm(list(envs or REGISTRY), desc="figures"):
        tqdm.write(f"\n── {name} ──")
        figure_sweep(name)
        figure_pid(name)
        figure_comparison(name)


def run_videos(envs: Sequence[str] | None = None) -> None:
    for name in tqdm(list(envs or REGISTRY), desc="videos"):
        tqdm.write(f"\n── {name} ──")
        video(name)


def run_all(envs: Sequence[str] | None = None) -> None:
    run_figures(envs)
    run_videos(envs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate figures and videos for target-gym environments."
    )
    parser.add_argument(
        "--env",
        nargs="*",
        choices=list(REGISTRY),
        default=None,
        metavar="ENV",
        help="environments to run (default: all)",
    )
    parser.add_argument(
        "--only",
        choices=["videos", "figures"],
        default=None,
        help="run only videos or only figures (default: both)",
    )
    args = parser.parse_args()
    # Headless for the command line only: a library import keeps the caller's
    # backend.
    matplotlib.use("Agg")
    {"videos": run_videos, "figures": run_figures}.get(args.only, run_all)(args.env)


if __name__ == "__main__":
    main()
