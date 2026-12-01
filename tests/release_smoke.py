"""Smoke checks on the installed package, one per install (RELEASING.md §2, step 4).

The release's package gate (``.github/workflows/package.yml``) installs the
built wheel in a fresh environment outside the checkout and runs this with
that environment's Python, once per install:

    python tests/release_smoke.py core     # target-gym alone
    python tests/release_smoke.py render   # target-gym[render]

It is a script, not a pytest module, so the suite never collects it.

Contract (the public API in ``target_gym/__init__.py`` and ``api.py``, the
extras in ``pyproject.toml``, and the CHANGELOG's promises for them):

core
    Importing ``target_gym`` loads neither extra, and the package ships its
    ``py.typed`` marker. ``list_envs()`` names every task, and on each one the
    expert flies a whole scored episode within the action bounds, on finite
    rewards. Each task frozen at v1 is a Gymnasium ID that resets and steps,
    and its reference, scored again by ``tg.score`` on its v1 record's seeds,
    costs per scenario what the record says, with the same trips: the wheel
    carries the manifests and the records, and its plants and scoring are the
    ones frozen. ``make_gymnasium`` and ``FormationMARL`` step. ``make_oracle``
    builds every oracle, and each plans a finite action.

    Only a frozen task's numbers are compared: 0.8.0 keeps the recorded rows of
    the other tasks in the package without holding them current (CHANGELOG,
    "Registered, not scored").
render
    With the extra, an aircraft and a process plant each write a video.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

# Before JAX, pygame and matplotlib are imported: the gate's runners have no
# GPU and no display.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")

import jax  # noqa: E402
import numpy as np  # noqa: E402

import target_gym as tg  # noqa: E402

EXTRA_MODULES = ("pygame", "moviepy")

# How far a frozen task's reference may cost, per scenario, from its v1 record
# when scored again on another machine: tests/test_v1_freeze.py's STEP_RTOL.
# Float32 rounding across CPUs moved a smooth cost by 4.3e-8 to 2.9e-6
# (2026-11-29), and cstr's off-spec charge is a step function, whose one-step
# flip on one seed moves a scenario's mean by about 1e-4; 1e-3 allows about
# ten flips, and a scored window shifted by one step moves hvac's by 2e-5 to
# 2.6e-4 and its reference's integral 1 % faster by 3.7e-4 to 3.0e-3.
FROZEN_RTOL = 1e-3


def _expert_episode(name):
    """Seed 0's scored episode, flown by the expert in one jitted scan."""
    from target_gym.benchmark import episode_keys

    env, params = tg.make(name)
    expert = tg.make_expert(name)
    space = env.action_space(params)
    reset_keys, step_keys = episode_keys(
        jax.random.PRNGKey(0), 1, int(params.max_steps_in_episode)
    )

    def step(carry, step_key):
        obs, env_state, memory = carry
        action, memory = expert.step(memory, obs)
        obs, env_state, reward, _, _ = env.step_env(step_key, env_state, action, params)
        return (obs, env_state, memory), (action, reward)

    @jax.jit
    def episode():
        obs, env_state = env.reset_env(reset_keys[0], params)
        return jax.lax.scan(step, (obs, env_state, expert.reset()), step_keys[:, 0])

    _, (actions, rewards) = episode()
    actions, rewards = np.asarray(actions), np.asarray(rewards)
    assert np.isfinite(rewards).all(), f"{name}: a reward is not finite"
    low, high = np.asarray(space.low), np.asarray(space.high)
    assert (actions >= low - 1e-6).all() and (actions <= high + 1e-6).all(), (
        f"{name}: the expert left the action bounds"
    )
    return float(rewards.sum())


def check_core():
    loaded = [m for m in EXTRA_MODULES if m in sys.modules]
    assert not loaded, f"importing target_gym loaded {loaded}"

    # Type checkers read the annotations of a package only if it ships this
    # marker (PEP 561).
    assert (pathlib.Path(tg.__file__).parent / "py.typed").is_file()

    names = tg.list_envs()
    assert names, "list_envs() is empty"
    for name in names:
        print(f"{name}: expert episode {_expert_episode(name):.6g}")

    check_frozen()

    gym_env = tg.make_gymnasium("plane")
    obs, _ = gym_env.reset(seed=0)
    assert gym_env.observation_space.contains(obs)
    obs, reward, terminated, truncated, _ = gym_env.step(gym_env.action_space.sample())
    assert np.isfinite(reward) and gym_env.observation_space.contains(obs)

    marl = tg.FormationMARL()
    _, marl_params = tg.make("formation")
    key = jax.random.PRNGKey(0)
    obs, state = marl.reset(key, marl_params)
    actions = {agent: marl.action_space(agent).sample(key) for agent in marl.agents}
    obs, state, rewards, dones, _ = marl.step(key, state, actions, marl_params)
    assert set(rewards) == set(marl.agents) and "__all__" in dones

    from target_gym.registry import REGISTRY

    for name in names:
        if not REGISTRY[name].has_mpc:
            continue
        oracle = tg.make_oracle(name)
        env, params = tg.make(name)
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = np.asarray(oracle.step(obs, state))
        assert np.isfinite(action).all(), f"{name}: the oracle planned {action}"
        print(f"{name}: oracle planned {action}")


def check_frozen():
    import gymnasium

    from target_gym import v1

    frozen = sorted(v1.frozen())
    assert frozen, "the wheel carries no frozen task"
    for task in frozen:
        env = gymnasium.make(v1.gym_id(task))
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs), f"{task}: reset left the space"
        obs, reward, _, _, _ = env.step(env.action_space.sample())
        assert np.isfinite(reward) and env.observation_space.contains(obs)

        rec = v1.record(task)
        assert rec is not None, f"{task} is frozen with no v1 record in the wheel"
        want = {row["scenario"]: row for row in rec["lines"]["expert"]["scenarios"]}
        got = tg.score(task, tg.make_reference(task), seeds=tuple(rec["seeds"]))
        assert {row["scenario"] for row in got["scenarios"]} == set(want), task
        for row in got["scenarios"]:
            was = want[row["scenario"]]
            assert np.isclose(
                row["J_reference"], was["J_reference"], rtol=FROZEN_RTOL
            ), (
                f"{task} {row['scenario']}: the reference costs "
                f"{row['J_reference']:.6g}, recorded {was['J_reference']:.6g}"
            )
            assert row["reference_trips"] == was["reference_trips"], (
                f"{task} {row['scenario']}: the reference trips "
                f"{row['reference_trips']}, recorded {was['reference_trips']}"
            )
        print(f"{task}: {v1.gym_id(task)} steps, and its reference costs as recorded")


def check_render():
    with tempfile.TemporaryDirectory() as folder:
        for name in ("plane", "cstr"):
            env, params = tg.make(name, max_steps_in_episode=10)
            path = env.save_video(
                tg.make_expert(name),
                seed=0,
                folder=folder,
                episode_index=0,
                params=params,
                format="gif",
            )
            size = pathlib.Path(path).stat().st_size
            assert size > 0, f"{name}: the video at {path} is empty"
            print(f"{name}: wrote {size} bytes")


CHECKS = {"core": check_core, "render": check_render}

if __name__ == "__main__":
    CHECKS[sys.argv[1]]()
    print(f"{sys.argv[1]}: ok")
