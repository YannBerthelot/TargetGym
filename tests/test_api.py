"""The front door: ``target_gym.make`` and its siblings.

One way in per need, each resolved through the registry, so the top level and
the registry cannot disagree about what a task, its scored configuration or
its expert is.
"""

from __future__ import annotations

import re

import chex
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import registry

FRONT_DOOR = (
    "make",
    "make_expert",
    "make_oracle",
    "make_gymnasium",
    "list_envs",
    "score_policy",
)


def test_front_door_is_exported():
    assert set(FRONT_DOOR) <= set(tg.__all__)


def test_score_policy_is_the_scoring_one():
    from target_gym import scoring

    assert tg.score_policy is scoring.score_policy


def test_list_envs_is_the_registry():
    assert tg.list_envs() == registry.env_names()
    aircraft = tg.list_envs("aircraft")
    assert "plane" in aircraft and "cstr" not in aircraft
    with pytest.raises(KeyError):
        tg.list_envs("no_such_group")


@pytest.mark.parametrize("name", registry.env_names())
def test_make_returns_the_shared_env_and_the_scored_params(name):
    """The scored params: on a scored task, its heaviest scenario's, from the
    scenario definition and the score's weights; elsewhere the defaults.
    (Restated 2026-12-26 for rl-api-2, owner's answer "Restate to heaviest
    (Recommended)".)"""
    from target_gym import certified, charter, scenarios

    spec = registry.get(name)
    env, params = tg.make(name)
    assert env is spec.make_env()
    expected = spec.make_test_params()
    if name in charter.FLAGSHIP:
        weights = certified.weights(name)
        heaviest = max(weights, key=weights.get)
        scenario = {s.name: s for s in scenarios.suite(spec)}[heaviest]
        expected = spec.make_test_params(**scenario.overrides)
    chex.assert_trees_all_equal(params, expected)


def test_make_overrides_single_fields():
    _, params = tg.make("cstr", max_steps_in_episode=7)
    assert params.max_steps_in_episode == 7


def test_make_names_the_registered_tasks_on_a_typo():
    with pytest.raises(KeyError, match="registered"):
        tg.make("plnae")


def test_make_expert_is_the_scored_expert_in_every_form():
    env, params = tg.make("cstr")
    obs, _ = env.reset_env(jax.random.PRNGKey(0), params)
    obs = np.asarray(obs)
    expert = tg.make_expert("cstr")
    scored = registry.get("cstr").make_pid()(obs)
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(expert.host()(obs), scored)
    with pytest.warns(DeprecationWarning):
        policy = expert.batched()
    actions, _ = policy(policy.init_state(1), obs[None])
    np.testing.assert_allclose(np.asarray(actions)[0], scored, rtol=1e-5)


# The expert is used like the environment (owner's decision, 2026-11-03):
#   memory = expert.reset()                     fresh memory for one episode
#   action, memory = expert.step(memory, obs)   the scored expert's action
# The same step runs in a Python loop, under jit and lax.scan, and batched with
# jax.vmap(expert.step) from expert.reset(n). One task per controller shape:
# a single loop, two loops, the aircraft guidance, the compressor's guarded
# pair, a battery's derating, and the multi-agent formation.
SHAPES = [
    "cstr",
    "four_tank",
    "plane3d_heading",
    "compressor_surge",
    "battery",
    "formation",
]


def _scored_episode(name, steps):
    """Observations along ``steps`` steps flown by the scored host expert, and
    its actions: the reference the new form must reproduce."""
    spec = registry.get(name)
    env, params = spec.make_env(), spec.make_test_params()
    pid = spec.make_pid()
    pid.reset()
    key = jax.random.PRNGKey(0)
    obs, state = env.reset_env(key, params)
    step = jax.jit(env.step_env)
    span = env.action_space(params)
    span = np.maximum(np.asarray(span.high) - np.asarray(span.low), 1e-12)
    seen, actions = [], []
    for _ in range(steps):
        seen.append(np.asarray(obs))
        actions.append(np.atleast_1d(pid(np.asarray(obs))))
        obs, state, _, _, _ = step(key, state, jnp.asarray(actions[-1]), params)
    return np.stack(seen), np.stack(actions), span


@pytest.mark.parametrize("name", SHAPES)
def test_expert_steps_as_the_scored_expert_from_reset(name):
    seen, scored, span = _scored_episode(name, 60)
    expert = tg.make_expert(name)
    memory = expert.reset()
    worst = 0.0
    for obs, want in zip(seen, scored):
        action, memory = expert.step(memory, obs)
        got = np.atleast_1d(np.asarray(action))
        worst = max(worst, float(np.max(np.abs(got - want) / span)))
    # 1e-3 of the action range: JAX steps in float32 where the scored host
    # PID keeps some float64, as test_make_expert_is_the_scored_pid allows.
    assert worst < 1e-3, f"{name}: {worst:.3g} of the action range"


@pytest.mark.parametrize("name", SHAPES)
def test_vmapped_expert_from_a_batched_reset_steps_each_env_alike(name):
    seen, _, _ = _scored_episode(name, 3)
    expert = tg.make_expert(name)
    batched, _ = jax.vmap(expert.step)(expert.reset(3), jnp.asarray(seen))
    for i, obs in enumerate(seen):
        single, _ = expert.step(expert.reset(), obs)
        # Same float32 operations batched or not.
        np.testing.assert_allclose(batched[i], single, rtol=1e-6, atol=1e-7)


def test_expert_runs_inside_a_jitted_scan_as_in_a_python_loop():
    seen, _, _ = _scored_episode("cstr", 30)
    expert = tg.make_expert("cstr")

    def body(memory, obs):
        action, memory = expert.step(memory, obs)
        return memory, action

    scanned = jax.jit(lambda obs: jax.lax.scan(body, expert.reset(), obs)[1])(
        jnp.asarray(seen)
    )
    memory, looped = expert.reset(), []
    for obs in seen:
        action, memory = expert.step(memory, obs)
        looped.append(action)
    # XLA may fuse the scan's float32 arithmetic differently from one step.
    np.testing.assert_allclose(scanned, np.stack(looped), rtol=1e-5, atol=1e-6)


def test_old_expert_forms_warn_and_still_work():
    seen, scored, _ = _scored_episode("cstr", 1)
    expert = tg.make_expert("cstr")
    with pytest.warns(DeprecationWarning, match=r"reset\(\).*step"):
        host = expert.host()
    np.testing.assert_array_equal(np.atleast_1d(host(seen[0])), scored[0])
    with pytest.warns(DeprecationWarning, match=r"reset\(\).*step"):
        policy = expert.batched()
    assert hasattr(policy, "init_state")
    with pytest.warns(DeprecationWarning, match=r"reset\(\)"):
        memory = expert.init_state
    with pytest.warns(DeprecationWarning, match=r"step"):
        action, _ = expert.act(memory, seen[0])
    np.testing.assert_allclose(np.atleast_1d(action), scored[0], rtol=1e-5)


def test_make_oracle_plans_on_the_scored_params():
    # hvac since cstr-v8, which ships no planner (owner, 2026-11-24).
    oracle = tg.make_oracle("hvac")
    assert hasattr(oracle, "step") and hasattr(oracle, "reset")


@pytest.mark.parametrize("name", ["plane", "cstr", "battery"])
def test_make_gymnasium_runs_any_task_on_the_scored_params(name):
    genv = tg.make_gymnasium(name)
    assert isinstance(genv, gym.Env)
    chex.assert_trees_all_equal(genv.env_params, tg.make(name)[1])
    obs, _ = genv.reset(seed=0)
    assert genv.observation_space.contains(obs)
    obs, reward, terminated, truncated, _ = genv.step(genv.action_space.sample())
    assert obs.shape == genv.observation_space.shape
    assert isinstance(reward, float)


def test_duplicate_expert_paths_warn_and_still_work():
    env, _ = tg.make("cstr")
    with pytest.warns(DeprecationWarning, match="make_expert"):
        assert callable(env.make_pid())
    with pytest.warns(DeprecationWarning, match="make_expert"):
        assert hasattr(env.expert_policy, "init_state")


def test_old_gymnasium_names_warn_and_still_work():
    with pytest.warns(DeprecationWarning, match="make_gymnasium"):
        cls = tg.GymnasiumPlane
    assert isinstance(cls(), gym.Env)
    with pytest.warns(DeprecationWarning, match="make_gymnasium"):
        assert isinstance(tg.gym_wrapper_factory(tg.CSTR)(), gym.Env)


# ``tg.make(name, scenario=...)`` (owner, picker 2026-11-27, "Heaviest scenario +
# scenario="). Contract, from ``target_gym.scenarios``: a scenario is a set of
# parameter overrides on the scored configuration, and its weight is its share of
# operating time. pH's normal day has no acid upset and no flow swing, its bad day
# has both at 20 %, and the shares are 0.80, 0.15 and 0.05
# (pc_gym/ph_neutralization/scenarios.py).


def test_make_gives_a_scenario_as_its_overrides_on_the_scored_params():
    _, normal = tg.make("ph_neutralization", scenario="normal")
    _, bad = tg.make("ph_neutralization", scenario="bad_day")
    assert (normal.acid_upset_size, normal.flow_swing) == (0.0, 0.0)
    assert (bad.acid_upset_size, bad.flow_swing) == (0.2, 0.2)


@pytest.mark.parametrize("name", tg.FLAGSHIP)
def test_make_changes_only_what_each_scenario_overrides(name):
    from target_gym import scenarios

    spec = registry.get(name)
    for s in scenarios.suite(spec):
        env, params = tg.make(name, scenario=s.name)
        assert env is spec.make_env()
        chex.assert_trees_all_equal(params, spec.make_test_params(**s.overrides))


def test_make_applies_its_own_overrides_after_the_scenarios():
    _, params = tg.make("ph_neutralization", scenario="bad_day", flow_swing=0.05)
    assert (params.acid_upset_size, params.flow_swing) == (0.2, 0.05)


def test_make_names_the_tasks_scenarios_on_a_typo():
    with pytest.raises(KeyError, match="bad_day"):
        tg.make("ph_neutralization", scenario="bad day")


def test_list_scenarios_gives_each_scenarios_share_of_operating_time():
    shares = tg.list_scenarios("ph_neutralization")
    assert shares == pytest.approx(
        {"normal": 0.80, "bad_day": 0.15, "buffer_loss": 0.05}
    )
    assert list(shares) == ["normal", "bad_day", "buffer_loss"]


def test_make_gymnasium_takes_a_scenario():
    genv = tg.make_gymnasium("ph_neutralization", scenario="bad_day")
    chex.assert_trees_all_equal(
        genv.env_params, tg.make("ph_neutralization", scenario="bad_day")[1]
    )


# --- citing a result ---------------------------------------------------------
# Contract (docs/api.md's "Citing a result"; the shape agreed with the post-tag
# clean-up, 2026-12-26): ``tg.cite(task)`` is what a result on ``task`` cites.
# A frozen task cites its Gymnasium ID, ``v1.gym_id(task)``, which follows the
# task's current frozen version; any other task cites its development stamp,
# the registry's ``<task>-v<N>`` written ``<task>-dev<N>``. The package version
# stands beside either, as ", target-gym <version>".


def test_a_frozen_task_cites_its_gymnasium_id_and_the_package_version():
    from target_gym import v1

    assert tg.cite("cstr") == f"{v1.gym_id('cstr')}, target-gym {tg.__version__}"
    assert re.fullmatch(r"TargetGym/cstr-v\d+", v1.gym_id("cstr"))


@pytest.mark.parametrize("name", registry.env_names())
def test_every_task_cites_its_frozen_id_or_its_development_stamp(name):
    from target_gym import v1

    cited, version = tg.cite(name).split(", target-gym ")
    assert version == tg.__version__
    if name in v1.frozen():
        assert re.fullmatch(rf"TargetGym/{name}-v\d+", cited)
    else:
        number = registry.get(name).versioned_name.rpartition("-v")[2]
        assert cited == f"{name}-dev{number}"


def test_citing_an_unknown_task_raises():
    with pytest.raises(KeyError):
        tg.cite("no_such_task")
