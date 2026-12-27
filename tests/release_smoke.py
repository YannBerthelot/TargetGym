"""Smoke checks on the installed package, one per install (RELEASING.md §2, step 4).

The release's package gate (``.github/workflows/package.yml``) installs the
built wheel in a fresh environment outside the checkout and runs this with
that environment's Python, once per install:

    python tests/release_smoke.py core     # target-gym alone
    python tests/release_smoke.py render   # target-gym[render]
    python tests/release_smoke.py confirm  # target-gym[confirm]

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
    ones frozen. A task in ``TRIPS_ONLY`` is held to its scenarios and trips
    alone, as tests/test_v1_freeze.py holds it. ``make_gymnasium`` and ``FormationMARL`` step. ``make_oracle``
    builds every oracle on the scored configuration, and one oracle of each
    solver type plans a finite action within the bounds on a short episode.

    Only a frozen task's numbers are compared: 0.8.0 keeps the recorded rows of
    the other tasks in the package without holding them current (CHANGELOG,
    "Registered, not scored").
render
    With the extra, an aircraft and a process plant each write a video.
confirm
    With the extra, ``transfer.confirmation.verify_signature`` accepts a real
    quicknet round's signature (as both public relays served round 35199393)
    and refuses the same signature for the next round.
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

EXTRA_MODULES = ("pygame", "moviepy", "py_ecc")

# How far a frozen task's reference may cost, per scenario, from its v1 record
# when scored again on another machine: tests/test_v1_freeze.py's STEP_RTOL.
# Float32 rounding across CPUs moved a smooth cost by 4.3e-8 to 2.9e-6
# (2026-11-29), and cstr's off-spec charge is a step function, whose one-step
# flip on one seed moves a scenario's mean by about 1e-4; 1e-3 allows about
# ten flips, and a scored window shifted by one step moves hvac's by 2e-5 to
# 2.6e-4 and its reference's integral 1 % faster by 3.7e-4 to 3.0e-3.
FROZEN_RTOL = 1e-3

# The scenarios where a frozen task's reference is held to its trips only, not
# to its costs: tests/test_v1_freeze.py's TRIPS_ONLY, which a test there keeps
# equal to this set (audit tests-2, owner 2026-12-25). plane's severe zone
# carries float rounding into a different band excursion: on 2026-12-19 its
# reference there cost 1.36363 on GitHub's Python 3.11 and 1.39566 on its 3.14,
# recorded 1.37917. plane's other scenarios are held to their costs.
TRIPS_ONLY = {("plane", "severe_zone")}

# The oracles that plan, one per solver type: each type's cheapest to compile
# on a 4-core runner (bob, 2026-12-01). The gate checks what differs between
# the wheel and the repository, its files and its dependencies, so every
# oracle builds and each solver's code plans once. Each task's planning is the
# repository's to test (tests/experts/test_mpc_baselines.py, on every PR).
# Planning all 19 at their shipped horizons took 65 min and 22 GB, against the
# runner's 45 min and 16 GB (owner, picker 2026-12-01, "One per solver type").
# A solver type with no oracle here fails the check.
PLANNED_ORACLES = (
    "first_order",  # the shared solver, target_gym.oracles.controller.Oracle
    "plane3d_figure8",  # GradientMPC
    "patrol_range_bearing",  # PatrolTwinOracle
    "glass_furnace",  # GlassOracle
    "reactor",  # DayOracle
    "hvac",  # WindowOracle
    "battery",  # BaselineOracle
    "formation",  # FormationOracle
)
# A short episode caps the shared solver's horizon, and glass_furnace's plan,
# so the compile shrinks: distillation's peak fell from 22 GB to 9 GB.
PLAN_STEPS = 20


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

    # Every oracle builds as a user builds it, which reads its data files.
    solver = {}
    for name in names:
        if REGISTRY[name].has_mpc:
            cls = type(tg.make_oracle(name))
            solver[name] = f"{cls.__module__}.{cls.__qualname__}"
            print(f"{name}: oracle built, {solver[name]}")
    missing = sorted(set(PLANNED_ORACLES) - set(solver))
    assert not missing, f"PLANNED_ORACLES names tasks with no oracle: {missing}"
    unplanned = sorted(set(solver.values()) - {solver[n] for n in PLANNED_ORACLES})
    assert not unplanned, f"no oracle in PLANNED_ORACLES plans with {unplanned}"

    for name in PLANNED_ORACLES:
        env, params = tg.make(name)
        params = params.replace(max_steps_in_episode=PLAN_STEPS)
        oracle = tg.make_oracle(name, params)
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = np.atleast_1d(np.asarray(oracle.step(obs, state), float))
        space = env.action_space(params)
        low, high = np.asarray(space.low), np.asarray(space.high)
        assert np.isfinite(action).all(), f"{name}: the oracle planned {action}"
        assert (action >= low - 1e-6).all() and (action <= high + 1e-6).all(), (
            f"{name}: the oracle planned {action}, outside [{low}, {high}]"
        )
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
            assert (task, row["scenario"]) in TRIPS_ONLY or np.isclose(
                row["J_reference"], was["J_reference"], rtol=FROZEN_RTOL
            ), (
                f"{task} {row['scenario']}: the reference costs "
                f"{row['J_reference']:.6g}, recorded {was['J_reference']:.6g}"
            )
            assert row["reference_trips"] == was["reference_trips"], (
                f"{task} {row['scenario']}: the reference trips "
                f"{row['reference_trips']}, recorded {was['reference_trips']}"
            )
        print(
            f"{task}: {v1.gym_id(task)} steps, and its reference's costs and trips match"
        )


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


def check_confirm():
    from target_gym.transfer import confirmation

    signature = (
        "81b0217464208b975ed35e26263244c241590a9955e6f00b47562e6523a9a4c1"
        "5681d4d56b747442acef388f262ccbb8"
    )
    assert confirmation.verify_signature(35199393, signature) is True
    assert confirmation.verify_signature(35199394, signature) is False
    print("quicknet round 35199393: signature verified")


CHECKS = {"core": check_core, "render": check_render, "confirm": check_confirm}

if __name__ == "__main__":
    CHECKS[sys.argv[1]]()
    print(f"{sys.argv[1]}: ok")
