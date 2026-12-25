"""
Tests for the runner module: generic rollouts and figure modes,
obs_value_index / obs_target_index / tracked_names attributes, and
MPC / make_pid / make_mpc env methods.
"""

import os
import subprocess
import sys

import jax
import numpy as np
import pytest

from target_gym import (
    CSTR,
    BuildingHVAC,
    CSTRParams,
    FirstOrderParams,
    FirstOrderSystem,
    FourTank,
    FourTankParams,
    HVACParams,
)
from target_gym.hvac.oracle import make_hvac_mpc
from target_gym.oracles.controller import Oracle
from target_gym.pc_gym.distillation.oracle import make_distillation_mpc
from target_gym.pc_gym.first_order.oracle import make_first_order_mpc
from target_gym.pc_gym.four_tank.oracle import make_four_tank_mpc
from target_gym.plane.env import PlaneParams
from target_gym.plane.env_jax import Airplane2D
from target_gym.registry import REGISTRY
from target_gym.runners import runners as R

N = 10  # minimal steps for speed


# ---------------------------------------------------------------------------
# Generic rollouts and figure modes
#
# These used to be four near-identical pairs of tests, one per per-environment
# runner module. The runner is now registry-driven, so the same coverage is a
# parametrisation -- and it extends to every environment rather than the four
# that happened to have a module.
# ---------------------------------------------------------------------------

RUNNER_ENVS = ["plane", "cstr", "first_order", "four_tank"]


@pytest.mark.parametrize("name", RUNNER_ENVS)
def test_rollout_with_pid_tracks_shapes_and_stays_finite(name):
    spec = REGISTRY[name]
    params = spec.make_test_params(max_steps_in_episode=N)
    values, targets, rewards = R.rollout(spec, params, R.pid_policy(spec), seed=0)

    n_tracked = len(R._as_tuple(spec.make_env().obs_value_index))
    assert values.shape == (N, n_tracked)
    assert targets.shape == (N, n_tracked)
    assert rewards.shape == (N,)
    assert np.all(np.isfinite(values)), f"{name}: non-finite tracked value"
    assert np.all(np.isfinite(rewards)), f"{name}: non-finite reward"


@pytest.mark.parametrize("name", RUNNER_ENVS)
def test_figure_modes_run_headless(name):
    """The figure modes must complete without a display or a writable figures/."""
    spec = REGISTRY[name]
    params = spec.make_test_params(max_steps_in_episode=N)
    assert R.figure_sweep(name, params=params, resolution=3, plot=False)
    assert R.figure_pid(name, params=params, n_seeds=2, plot=False)


@pytest.mark.medium
def test_importing_the_runners_keeps_the_callers_matplotlib_backend():
    """Only the command line picks a headless backend; a library import must
    leave the caller's own backend alone."""
    code = (
        "import matplotlib; import target_gym.runners.runners; "
        "print(matplotlib.get_backend())"
    )
    env = {**os.environ, "MPLBACKEND": "svg"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().lower() == "svg"


# ---------------------------------------------------------------------------
# obs_value_index / obs_target_index attributes
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# GradientMPC — unit tests
# ---------------------------------------------------------------------------


# The shared solver compiles for each, 5 to 30 s: medium.
@pytest.mark.medium
@pytest.mark.parametrize(
    "env_cls,params_cls,make_fn,make_kwargs,action_dim",
    [
        # hvac since cstr-v8, which ships no planner (owner, 2026-11-24).
        (BuildingHVAC, HVACParams, make_hvac_mpc, {}, 1),
        (FirstOrderSystem, FirstOrderParams, make_first_order_mpc, {}, 1),
        (FourTank, FourTankParams, make_four_tank_mpc, {}, 2),
    ],
)
def test_mpc_step_returns_finite(env_cls, params_cls, make_fn, make_kwargs, action_dim):
    """MPC.step() returns a finite scalar (or array for MIMO)."""
    env = env_cls(integration_method="rk4_1")
    params = params_cls(max_steps_in_episode=N)
    mpc = make_fn(env, params, **make_kwargs)

    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, params)
    action = mpc.step(obs, state)

    if action_dim == 1:
        assert np.isfinite(float(action)), "MPC action is not finite"
    else:
        arr = np.array(action)
        assert arr.shape == (action_dim,), (
            f"Expected shape ({action_dim},), got {arr.shape}"
        )
        assert np.all(np.isfinite(arr)), "MPC action contains non-finite values"


# The column's oracle (the shared solver since 2026-11-14, ad3b6854) compiles
# its planner on first use: tens of seconds on a cold cache.
@pytest.mark.medium
def test_the_column_oracle_moves_finitely_and_reset_restarts_it():
    """The oracle answers a reset state with a finite [L, V] move, and after
    ``reset()`` it answers that state as a fresh oracle does."""
    spec = REGISTRY["distillation"]
    env, params = spec.make_env(), spec.make_test_params(max_steps_in_episode=N)
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)

    used = make_distillation_mpc(env, params)
    first = np.asarray(used.step(obs, state))
    for _ in range(3):  # move it off its start
        used.step(obs, state)
    used.reset()
    again = np.asarray(used.step(obs, state))
    fresh = np.asarray(make_distillation_mpc(env, params).step(obs, state))

    assert first.shape == (2,)
    assert np.all(np.isfinite(first))
    np.testing.assert_allclose(again, fresh, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------------------
# make_pid / make_mpc env methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_cls,params_cls",
    [
        (CSTR, CSTRParams),
        (FirstOrderSystem, FirstOrderParams),
        (FourTank, FourTankParams),
    ],
)
def test_env_make_pid_returns_controller(env_cls, params_cls):
    """env.make_pid() still returns a usable PID controller, and warns."""
    env = env_cls()
    with pytest.warns(DeprecationWarning, match="make_expert"):
        pid = env.make_pid()
    assert pid is not None
    # A HostController: step(obs) -> action, plus reset()
    assert callable(getattr(pid, "step", None))


def test_plane_env_make_pid_returns_controller():
    env = Airplane2D()
    with pytest.warns(DeprecationWarning, match="make_expert"):
        pid = env.make_pid()
    assert pid is not None
    assert callable(getattr(pid, "step", None))


@pytest.mark.parametrize(
    "env_cls,params_cls,make_kwargs,expected_type",
    [
        (BuildingHVAC, HVACParams, {}, Oracle),
        (FirstOrderSystem, FirstOrderParams, {}, Oracle),
        (FourTank, FourTankParams, {}, Oracle),
    ],
)
def test_env_make_mpc_returns_controller(
    env_cls, params_cls, make_kwargs, expected_type
):
    """env.make_mpc() returns the correct MPC controller type."""
    env = env_cls()
    params = params_cls(max_steps_in_episode=N)
    mpc = env.make_mpc(params=params, **make_kwargs)
    assert isinstance(mpc, expected_type)


def test_plane_env_make_mpc_returns_controller():
    # The 2D plant's oracle, on plane_sine: plane ships none until its oracle
    # is rebuilt for the Amendment 2 score (registry baselines_note).
    from target_gym.plane.env_jax import PlaneSine

    env = PlaneSine()
    params = PlaneParams(max_steps_in_episode=N)
    assert isinstance(env.make_mpc(params=params), Oracle)


# ---------------------------------------------------------------------------
# Full-state access is explicit (outside review M3, 2026-11-27)
#
# Contract: a policy reads the simulator's true state only when it says so, by
# being wrapped as ``target_gym.FullState(policy)``. Any other callable gets the
# observation alone, whatever its signature, and the run records which of the two
# it was. A callable that needs a second argument but is not wrapped is refused,
# so it can never be handed the state by accident.
# ---------------------------------------------------------------------------


def _short(name="first_order"):
    spec = REGISTRY[name]
    return spec, spec.make_test_params(max_steps_in_episode=N)


def test_a_policy_with_an_optional_second_argument_gets_the_observation_alone():
    spec, params = _short()
    seen = []

    def policy(obs, deterministic=True):
        seen.append(deterministic)
        return np.zeros(1)

    out = R.one_episode(spec, params, policy)
    assert len(seen) == N
    assert all(d is True for d in seen)
    assert out["read_state"] is False


def test_a_full_state_policy_is_given_the_true_state():
    import target_gym as tg

    spec, params = _short()
    _, reset_state = spec.make_env().reset(jax.random.PRNGKey(0), params)
    seen = []

    def oracle(obs, state):
        seen.append(state)
        return np.zeros(1)

    out = R.one_episode(spec, params, tg.FullState(oracle))
    assert len(seen) == N
    assert all(type(s) is type(reset_state) for s in seen)
    assert out["read_state"] is True


def test_a_policy_needing_two_arguments_must_say_it_reads_the_state():
    spec, params = _short()

    def policy(obs, state):
        return np.zeros(1)

    with pytest.raises(TypeError, match="FullState"):
        R.one_episode(spec, params, policy)


def test_the_shipped_oracle_reads_the_state_and_the_expert_does_not():
    import target_gym as tg

    spec, params = _short()
    assert isinstance(R.baseline_policy(spec, "mpc", params), tg.FullState)
    assert not isinstance(R.baseline_policy(spec, "pid", params), tg.FullState)


def test_the_recorders_mpc_reads_the_state_and_keeps_its_planner():
    """``mpc_policy``, what scripts/record_baselines.py rolls out, is an MPC on
    the true state, so it says so, and it still exposes its planner for the
    solver report the recorder reads afterwards."""
    import target_gym as tg

    spec, params = _short()
    policy = R.mpc_policy(spec, spec.make_env(), params)
    assert isinstance(policy, tg.FullState)
    assert callable(policy.controller.solver_report)
    assert R.one_episode(spec, params, policy)["read_state"] is True


def test_an_episode_record_says_whether_its_policy_read_the_state():
    import target_gym as tg
    from target_gym import eval as E

    spec, params = _short()
    plain = E.run_episode(spec, params, lambda obs: np.zeros(1))
    full = E.run_episode(spec, params, tg.FullState(lambda obs, s: np.zeros(1)))
    assert (plain.read_state, full.read_state) == (False, True)


# ---------------------------------------------------------------------------
# Clips
#
# Contract, from the docs-deploy workflow and the 0.9.0 release decision (pilot,
# 2026-12-22): the deploy renders one clip per registered environment with
# ``runners --only videos --env <name>``. An environment with no renderer yet is
# named in ``runners.NO_CLIP_YET`` with the reason, and ``video`` skips those
# names and no others; any other environment without ``save_video`` still fails.
# ---------------------------------------------------------------------------


def test_every_environment_renders_a_clip_unless_named_as_having_none_yet():
    missing = [
        name
        for name, spec in REGISTRY.items()
        if not hasattr(spec.make_env(), "save_video") and name not in R.NO_CLIP_YET
    ]
    assert not missing, f"no save_video and not in runners.NO_CLIP_YET: {missing}"


def test_an_environment_named_as_having_no_clip_yet_really_has_none():
    """Fails once the environment is wired to render: take it out of the set
    then, so the deploy renders its clip and its page shows it."""
    renders = [
        name
        for name in R.NO_CLIP_YET
        if hasattr(REGISTRY[name].make_env(), "save_video")
    ]
    assert not renders, f"in runners.NO_CLIP_YET but renders: {renders}"


@pytest.mark.parametrize("name", sorted(R.NO_CLIP_YET))
def test_the_clip_step_skips_an_environment_with_no_clip_yet(
    name, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    assert R.video(name) is None
    assert not (tmp_path / R.VIDEO_DIR / name).exists()
