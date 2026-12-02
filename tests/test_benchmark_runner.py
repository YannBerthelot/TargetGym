"""The policy interface and the benchmark runner (``target_gym.benchmark``):
episodes are paired across policies, records are the protocol's, a policy
that cannot run a task says so, only an oracle sees the state, and a family
of per-episode plants is described and cut per episode."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import benchmark as B
from target_gym import eval as E
from target_gym.base import true_obs
from target_gym.cement_kiln.env import discharge_lime
from target_gym.energy.wind_turbine.env import electrical_power as wind_power
from target_gym.registry import REGISTRY


class Hold:
    """Holds a constant action; records the observations it was reset on."""

    name = "hold"

    def __init__(self, value: float = 0.0):
        self.value, self.seen = value, []

    def reset(self, key, obs, task):
        self.seen.append(np.asarray(obs))
        return jnp.full((task.n_episodes, task.n_act), self.value)

    def act(self, carry, obs, t):
        return carry, carry


class SingleInputOnly(Hold):
    name = "siso"

    def reset(self, key, obs, task):
        if task.n_act != 1:
            raise B.Unsupported(f"{task.n_act} actuators")
        return super().reset(key, obs, task)


class Oracle(Hold):
    name = "oracle"
    oracle = True

    def act(self, carry, obs, t, state=None):
        self.state = state
        return carry, carry


def _setup(name, n):
    spec = REGISTRY[name]
    env = spec.make_env()
    params = spec.make_test_params()
    return env, params, B.task_info(name, env, params, n)


def test_a_core_task_keeps_its_benchmark_key():
    """The key is fold_in(PRNGKey(seed), position in REGISTRY), whatever order
    the tasks are named in. TargetFoundation derives the same keys, so the
    positions are pinned as literals."""
    seen = {}

    class KeyHold(Hold):
        def reset(self, key, obs, task):
            seen[task.name] = key
            return super().reset(key, obs, task)

    B.run_policy_on_benchmark(
        KeyHold(), tasks=["battery", "cstr"], n_episodes=2, n_steps=1, verbose=False
    )
    for name, index in (("cstr", 9), ("battery", 20)):
        task_key = jax.random.fold_in(jax.random.PRNGKey(0), index)
        # run_policy hands the policy fold_in(task_key, 1)
        assert (seen[name] == jax.random.fold_in(task_key, 1)).all(), name


def test_a_policy_satisfies_the_protocol():
    assert isinstance(Hold(), B.Policy)
    assert isinstance(B.shipped_policy("pid"), B.Policy)


def test_task_info_describes_the_task():
    env, params, info = _setup("four_tank", 3)
    assert info.n_act == 2 and info.n_episodes == 3
    assert info.e_floor.shape == (3, len(info.value_index))
    assert (info.max_steps == int(params.max_steps_in_episode)).all()
    assert info.dt.shape == (3,) and (info.dt > 0).all()


# The band (``TaskInfo.e_floor`` and ``TaskInfo.in_band``). Contract, from the
# TaskInfo and run_policy docstrings: output j of ``value_index`` is within
# band when its error is at most its own tolerance, in the observation's
# units, and a step is in band when every output is. The tolerances are the
# params' floor fields, in the units ``PARAM_UNITS`` gives them.


def _off_target(name, **offsets):
    """A hand-built state of ``name``: its reset state with the given fields
    moved, as ``field=fn(state, params)``; its observation, params, task."""
    env, params, task = _setup(name, 1)
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    state = state.replace(**{k: fn(state, params) for k, fn in offsets.items()})
    # The band is a claim about the plant, so read it without the instruments.
    return true_obs(env, state, params)[None], params, task


# Two outputs, each moved ``a`` and ``b`` floors off its target.
_TWO_OUTPUTS = {
    # The drum level (m, target 0) against ``e_floor_level``, the drum
    # pressure (bar) against ``e_floor_pressure``.
    "boiler_drum": lambda a, b: dict(
        level=lambda s, p: jnp.asarray(a * p.e_floor_level),
        pressure=lambda s, p: s.target_pressure + b * p.e_floor_pressure,
    ),
    # The top and bottom products, the column's last and first stages, against
    # ``e_floor_top`` and ``e_floor_bottom``.
    "distillation": lambda a, b: dict(
        x=lambda s, p: (
            s.x.at[-1]
            .set(s.target_yD + a * p.e_floor_top)
            .at[0]
            .set(s.target_xB + b * p.e_floor_bottom)
        )
    ),
}


@pytest.mark.parametrize(
    "a, b, inside",
    [
        (0.5, 0.5, True),  # both within half their own floor
        (2.0, 0.0, False),  # the first two floors off: under the second's
        (0.0, 2.0, False),  # the second two floors off
    ],
)
@pytest.mark.parametrize("name", sorted(_TWO_OUTPUTS))
def test_each_output_is_held_to_its_own_floor(name, a, b, inside):
    obs, _, task = _off_target(name, **_TWO_OUTPUTS[name](a, b))
    assert task.in_band(obs).tolist() == [inside]


@pytest.mark.parametrize("off, inside", [(0.5, True), (2.0, False)])
@pytest.mark.parametrize(
    "name, moved, ref",
    [
        # e_floor in W, the power observed in MW
        ("battery", "power", lambda s, p: s.target_power),
        ("wind_turbine", "target_power", lambda s, p: wind_power(s.omega, s.torque, p)),
        # e_floor a mass fraction, the free lime observed in %
        ("cement_kiln", "target_lime", lambda s, p: discharge_lime(s)),
    ],
)
def test_a_floor_is_held_in_the_observations_units(name, moved, ref, off, inside):
    """The output's error set to ``off`` floors, in the floor's own units: the
    field ``moved`` put at ``ref + off * e_floor``."""
    obs, _, task = _off_target(
        name, **{moved: lambda s, p: ref(s, p) + off * p.e_floor}
    )
    assert task.in_band(obs).tolist() == [inside]


def test_every_wingman_is_held_to_the_slot_floor():
    """formation observes the lead's altitude, then each wingman's slot error."""
    env, params, task = _setup("formation", 1)
    assert env.num_wingmen == 2
    np.testing.assert_array_equal(
        task.e_floor,
        [[params.e_floor_altitude, params.e_floor_slot, params.e_floor_slot]],
    )


@pytest.mark.parametrize("off, inside", [(0.5, True), (2.0, False)])
def test_the_figure8_is_held_to_its_distance_from_the_path(off, inside):
    """The aircraft starts at the tip of the right lobe, the path's outermost
    point along the figure's axis (``target_heading``), so moving it ``d``
    outward along that axis puts it ``d`` from the path, against
    ``e_floor_path``."""
    obs, _, task = _off_target(
        "plane3d_figure8",
        x=lambda s, p: s.x + off * p.e_floor_path * jnp.cos(s.target_heading),
        y=lambda s, p: s.y + off * p.e_floor_path * jnp.sin(s.target_heading),
    )
    assert task.in_band(obs).tolist() == [inside]


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_task_declares_a_tolerance_on_each_output(name):
    _, _, task = _setup(name, 2)
    assert task.e_floor.shape == (2, len(task.value_index))
    assert (np.isfinite(task.e_floor) & (task.e_floor > 0)).all()


def test_episodes_are_paired_across_policies_and_runs():
    """The same seed: two policies are reset on the same observations, and the
    same policy twice gives the same record."""
    env, params, info = _setup("cstr", 3)
    key = jax.random.PRNGKey(3)
    a, b = Hold(0.0), Hold(0.5)
    ra = B.run_policy(a, env, params, info, key)
    B.run_policy(b, env, params, info, key)
    np.testing.assert_array_equal(a.seen[0], b.seen[0])
    ra2 = B.run_policy(Hold(0.0), env, params, info, key)
    for k in ("reward", "value", "target", "tripped"):
        np.testing.assert_array_equal(ra[k], ra2[k])


def test_records_are_the_protocols():
    env, params, info = _setup("cstr", 2)
    r = B.run_policy(Hold(0.0), env, params, info, jax.random.PRNGKey(0))
    eps = B.episodes_of(r)
    assert len(eps) == 2
    np.testing.assert_array_equal(eps[0].cost, -r["reward"][0])
    np.testing.assert_array_equal(eps[1].failed, r["tripped"][1])
    s = B.score(r, burn_in=10)
    assert s["metrics"]["gain"] == pytest.approx(E.evaluate(eps, burn_in=10)["gain"])
    assert s["gain"].shape == (2,)
    held = B.score(r, burn_in=10, settle=7)["metrics"]["hold"]
    assert held == pytest.approx(E.evaluate(eps, burn_in=10, settle=7)["hold"])


def test_a_task_the_policy_cannot_run_is_reported_not_run():
    res = B.run_policy_on_benchmark(
        SingleInputOnly(), tasks=["first_order", "four_tank"], n_episodes=1,
        test_params=True, verbose=False,
    )  # fmt: skip
    assert "metrics" in res["first_order"]
    assert res["four_tank"] == {"unsupported": "2 actuators"}


def test_only_an_oracle_sees_the_state():
    env, params, info = _setup("cstr", 2)
    p = Oracle()
    B.run_policy(p, env, params, info, jax.random.PRNGKey(0), n_steps=3)
    leaves = jax.tree.leaves(p.state)
    assert leaves and all(x.shape[0] == 2 for x in leaves)


def test_per_episode_plants_are_described_and_cut_per_episode():
    """A family: each episode its own parameters and its own length."""
    env, params, _ = _setup("first_order", 1)
    batch = jax.tree.map(lambda x: jnp.stack([jnp.asarray(x)] * 2), params)
    T = int(params.max_steps_in_episode)
    batch = batch.replace(max_steps_in_episode=jnp.asarray([T, T // 2]))
    info = B.task_info("first_order", env, batch, 2, per_episode_params=True)
    assert list(info.max_steps) == [T, T // 2]
    r = B.run_policy(
        Hold(), env, batch, info, jax.random.PRNGKey(0), per_episode_params=True
    )
    assert list(r["length"]) == [T, T // 2]
    assert [len(e.cost) for e in B.episodes_of(r)] == [T, T // 2]


def test_a_study_declares_its_extras_per_task():
    seen = {}

    class Reads(Hold):
        def reset(self, key, obs, task):
            seen[task.name] = dict(task.extras)
            return super().reset(key, obs, task)

    B.run_policy_on_benchmark(
        Reads(), tasks=["cstr"], n_episodes=1, test_params=True, verbose=False,
        declare=lambda name, env, params: {"direction": name},
    )  # fmt: skip
    assert seen == {"cstr": {"direction": "cstr"}}


class Countdown:
    """A plant that terminates on the step its clock reaches ``params.stop``."""

    obs_value_index, obs_target_index = 0, 1

    def action_space(self, params):
        from gymnax.environments import spaces

        return spaces.Box(-1.0, 1.0, (1,), jnp.float32)

    def reset_env(self, key, params):
        return jnp.zeros(2), jnp.asarray(0)

    def step_env(self, key, state, action, params):
        t = state + 1
        obs = jnp.stack([t.astype(jnp.float32), jnp.asarray(0.0)])
        return obs, t, jnp.asarray(-1.0), t >= params.stop, {}


def test_a_termination_is_recorded_latched_and_ends_the_record():
    from typing import NamedTuple

    class Params(NamedTuple):
        stop: jax.Array
        max_steps_in_episode: jax.Array
        e_floor: jax.Array

    env = Countdown()
    params = Params(jnp.asarray([2, 4]), jnp.asarray([6, 6]), jnp.ones(2))
    info = B.task_info("countdown", env, params, 2, per_episode_params=True)
    r = B.run_policy(
        Hold(), env, params, info, jax.random.PRNGKey(0), per_episode_params=True
    )
    np.testing.assert_array_equal(
        r["terminated"], np.arange(6)[None] >= np.asarray([[1], [3]])
    )
    assert list(r["length"]) == [2, 4]
    np.testing.assert_array_equal(r["reward"] != 0, np.arange(6)[None] < [[2], [4]])


def test_nothing_is_shipped_for_a_task_this_library_does_not_register():
    env, params, info = _setup("cstr", 1)
    info = B.TaskInfo(**{**info.__dict__, "name": "not_a_task"})
    with pytest.raises(B.Unsupported, match="not_a_task"):
        B.shipped_policy("pid").reset(jax.random.PRNGKey(0), None, info)


def test_the_default_is_the_registered_task():
    """plane and plane_sine share one environment; only their registered
    parameters (``make_test_params``) make them two tasks, and the runner
    runs those by default. (plane_energy now shares plane's band and length.)"""
    seen = {}

    class Reads(Hold):
        def reset(self, key, obs, task):
            seen[task.name] = (task.e_floor[0, 0], int(task.max_steps[0]))
            return super().reset(key, obs, task)

    B.run_policy_on_benchmark(
        Reads(), tasks=["plane", "plane_sine"], n_episodes=1, n_steps=1, verbose=False
    )
    assert seen["plane"] != seen["plane_sine"]
    for name in ("plane", "plane_sine"):
        params = REGISTRY[name].make_test_params()
        assert seen[name] == (float(params.e_floor), int(params.max_steps_in_episode))


def test_a_policys_diagnostics_are_recorded_with_its_row():
    class Counts(Hold):
        def diagnostics(self, carry):
            return {"final_action": float(np.asarray(carry)[0, 0])}

    res = B.run_policy_on_benchmark(
        Counts(0.25), tasks=["cstr"], n_episodes=1, n_steps=3, verbose=False
    )
    assert res["cstr"]["diagnostics"] == {"final_action": 0.25}


def test_the_shipped_controller_runs_as_a_policy():
    """The shipped PID through the runner (``CallablePolicy``, the registered
    task's parameters): finite actions within the bounds."""
    env, params, info = _setup("cstr", 2)
    r = B.run_policy(
        B.shipped_policy("pid"), env, params, info, jax.random.PRNGKey(0), n_steps=3
    )
    a = r["action"]
    # Two episodes, three steps, cstr's two moves (version 8: water and feed).
    assert a.shape == (2, 3, 2) and np.isfinite(a).all()
    assert (a >= info.action_low).all() and (a <= info.action_high).all()


@pytest.mark.medium
def test_the_shipped_oracle_bound_to_a_run_plans_on_its_params():
    """The oracle is the problem definition (owner, 2026-11-23), so bound to a
    run (``bind(env, params, seeds)``, as ``reference_ladder.run_suite`` binds
    each scenario's) it plans on that run's params, not the registered task's.
    hvac's cold snap holds the outdoor mean at -5 C against the registered 5 C:
    the bound oracle's first move from the reset is the one an oracle built on
    the cold snap's params makes, and not the registered one's."""
    from target_gym.runners.runners import baseline_policy

    spec = REGISTRY["hvac"]
    env, run = spec.make_env(), spec.make_test_params(T_out_mean=-5.0)
    info, key = B.task_info("hvac", env, run, 1), jax.random.PRNGKey(0)

    def first_move(policy):
        return B.run_policy(policy, env, run, info, key, n_steps=1)["action"][0, 0]

    bound = B.shipped_policy("mpc")
    bound.bind(env, run, (0,))
    own = B.CallablePolicy(
        lambda task: baseline_policy(spec, "mpc", run), "mpc", oracle=True
    )
    moved = first_move(bound)
    np.testing.assert_allclose(moved, first_move(own), rtol=1e-6)
    assert not np.allclose(moved, first_move(B.shipped_policy("mpc")), rtol=1e-3)


def test_a_burn_in_per_episode_is_each_episodes_own():
    """``score`` with a burn-in per episode: each episode scored with its own,
    the metrics the mean over episodes."""
    env, params, info = _setup("cstr", 2)
    r = B.run_policy(Hold(0.0), env, params, info, jax.random.PRNGKey(0))
    s = B.score(r, burn_in=np.array([10, 30]))
    eps = B.episodes_of(r)
    expected = [E.evaluate([e], burn_in=b)["gain"] for e, b in zip(eps, (10, 30))]
    np.testing.assert_allclose(s["gain"], expected)
    assert s["metrics"]["gain"] == pytest.approx(np.mean(expected))


def test_recorded_quantities_are_per_step_and_see_the_trip():
    """A study's per-step quantities: evaluated on the state after each step,
    told whether the step tripped, and averaged over each episode's steps."""
    env, params, info = _setup("cstr", 2)
    record = {
        "time": lambda s, p, tripped: jnp.asarray(s.time, jnp.float32),
        "trip": lambda s, p, tripped: tripped.astype(jnp.float32),
    }
    r = B.run_policy(
        Hold(0.0), env, params, info, jax.random.PRNGKey(0), n_steps=5, record=record
    )
    assert r["records"]["time"].shape == (2, 5)
    np.testing.assert_array_equal(r["records"]["time"][0], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(r["records"]["trip"], r["tripped"].astype(float))
    s = B.score({**r, "length": np.array([5, 5])}, burn_in=1)
    np.testing.assert_allclose(s["records"]["time"], [3.0, 3.0])


def test_the_benchmark_passes_a_studys_records_per_task():
    res = B.run_policy_on_benchmark(
        Hold(), tasks=["cstr"], n_episodes=2, n_steps=4, verbose=False,
        record=lambda name, env, params: {"one": lambda s, p, tripped: jnp.float32(1.0)},
    )  # fmt: skip
    np.testing.assert_allclose(res["cstr"]["records"]["one"], [1.0, 1.0])


def test_episode_keys_are_the_benchmarks_convention():
    """``k_reset, k_steps = split(key)``; episode i resets on
    ``split(k_reset, n)[i]`` and takes step t on
    ``split(k_steps, T n).reshape(T, n, 2)[t, i]``. TargetFoundation derives
    the same keys."""
    key = jax.random.PRNGKey(7)
    resets, steps = B.episode_keys(key, n=3, n_steps=4)
    k_reset, k_steps = jax.random.split(key)
    np.testing.assert_array_equal(resets, jax.random.split(k_reset, 3))
    np.testing.assert_array_equal(steps, jax.random.split(k_steps, 12).reshape(4, 3, 2))


@pytest.mark.parametrize("name", ["battery", "ph_neutralization", "cstr"])
def test_every_loop_runs_the_benchmarks_episodes(name):
    """One loop, one key convention: seed s is ``run_policy``'s one-episode
    run on ``PRNGKey(s)``, whether it comes from ``runners.rollout``,
    ``eval.run_episode`` or the benchmark. A fresh key every step, so on a
    noisy plant the noise is not one key's."""
    from target_gym.runners import runners as R

    spec = REGISTRY[name]
    env = spec.make_env()
    params = spec.make_test_params(max_steps_in_episode=30)
    info = B.task_info(name, env, params, 1)
    ref = B.run_policy(
        B.shipped_policy("pid"), env, params, info, jax.random.PRNGKey(3)
    )
    values, targets, rewards = R.rollout(spec, params, R.pid_policy(spec), seed=3)
    # Before the first step: the observation the convention's reset key gives.
    resets, _ = B.episode_keys(jax.random.PRNGKey(3), 1, 30)
    obs0 = np.asarray(env.reset_env(resets[0], params)[0])
    np.testing.assert_array_equal(values[0], obs0[list(info.value_index)])
    np.testing.assert_array_equal(targets[0], obs0[list(info.target_index)])
    np.testing.assert_array_equal(rewards, ref["reward"][0])
    np.testing.assert_array_equal(values[1:], ref["value"][0, :-1])
    np.testing.assert_array_equal(targets[1:], ref["target"][0, :-1])
    ep = E.run_episode(spec, params, R.baseline_policy(spec, "pid", params), seed=3)
    np.testing.assert_array_equal(ep.cost, -ref["reward"][0])
    np.testing.assert_array_equal(ep.in_band, ref["in_band"][0])
    np.testing.assert_array_equal(ep.target_change, ref["target_change"][0])


@pytest.mark.large
def test_the_batched_oracle_runs_the_same_episodes():
    """``rollout_mpc_batch`` vmaps the gradient planner over seeds; each seed is
    the episode ``rollout`` runs with the host planner, up to the float
    rounding a vmapped solve may differ by. ``plane3d_circle`` still has one,
    with no PID warm start or guide, which the batched path would bypass;
    distillation left it for the shared solver."""
    from target_gym.runners import runners as R

    spec = REGISTRY["plane3d_circle"]
    params = spec.make_test_params(max_steps_in_episode=4)
    values, targets, rewards, trips = R.rollout_mpc_batch(spec, params, 2)
    for s in range(2):
        mpc = R.baseline_policy(spec, "mpc", params)
        v, t, r, n_trips = R.rollout(spec, params, mpc, seed=s, return_trips=True)
        np.testing.assert_array_equal(t, targets[s])
        # float32: the vmapped and the single solve round differently, and the
        # descent's iterations compound it (2e-5 over these 4 steps). The other
        # seed's episode moves the rewards by 43 to 90 %, so 1e-4 still tells the
        # episodes apart.
        np.testing.assert_allclose(r, rewards[s], rtol=1e-4)
        assert n_trips == trips[s]


def test_the_batched_rollout_refuses_a_planner_it_cannot_vmap():
    """``rollout_mpc_batch`` is only for ``GradientMPC``, whose solve is a pure
    function of the warm start and the state. The shared solver's ``Oracle``
    keeps host state between solves (its rungs and cold retries), so the batched
    path refuses it by name. ``distillation`` plans on the shared solver."""
    from target_gym.runners import runners as R

    spec = REGISTRY["distillation"]
    params = spec.make_test_params(max_steps_in_episode=4)
    with pytest.raises(TypeError, match="GradientMPC"):
        R.rollout_mpc_batch(spec, params, 2)


def test_a_trip_steps_terms_are_the_ones_its_reward_charged():
    """docs/reward-shaping.md: the reward is minus the sum of its terms, on every
    step. A trip restarts the plant inside the step, and the step's terms are
    still the tripping state's, failure charge included, not the fresh plant's.
    ``unstable_cstr`` at full initiator runs away and trips."""
    spec = REGISTRY["unstable_cstr"]
    params = spec.make_test_params()
    ep = E.run_episode(spec, params, lambda obs: np.ones(1, np.float32), seed=0)
    assert ep.failed.any(), "full initiator was meant to trip the reactor"
    total = sum(ep.terms.values())
    # float32 sums of a handful of terms: the reward contract's own tolerance.
    np.testing.assert_allclose(total, ep.cost, rtol=1e-5, atol=1e-6)
    assert (ep.terms["failure"][ep.failed] > 0).all()
