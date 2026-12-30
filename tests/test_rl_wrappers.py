"""The training-side wrappers (``target_gym.wrapper``), from their contracts.

Contracts, from docs/rl-protocol.md sections 2 and 9 and the audit of
2026-12-25 (rl-api-4, 5, 9, 10, 11, 14), not from the code:

- a learner trains on ``info["measured_reward"]``: ``MeasuredReward`` returns it
  as the reward, on a gymnax environment and on a Gymnasium one, and keeps the
  true reward as ``info["raw_reward"]``;
- ``ScaledEnv`` and ``MeasuredReward`` compose in either order: the reward is
  the measured one over the task's constant, ``info["measured_reward"]`` is
  scaled with it, and ``info["raw_reward"]`` stays the true, unscaled reward;
- ``ScoredReward``'s return over one episode is the scored objective in total
  form: zero on the steps the score does not read, the reward on the window's
  steps, less the store's value lost across the window (credited too where the
  task credits a fuller store), charged once at the window's last step. So its
  undiscounted return is minus the window's length times the cost
  ``evaluation.episode_cost`` reads;
- ``make_mix`` draws each episode's scenario from the score's weights (the
  reactor's folded four included), for every scored task, overhead_crane too,
  and an episode drawn into a scenario is the episode ``tg.make(name,
  scenario=s)`` runs;
- an unseeded Gymnasium environment draws its first key from its own entropy,
  so two copies do not replay one world;
- a mix's step and reset cost what its scenarios' own steps and resets cost,
  however many copies a learner runs: the work a plant does on its parameters
  alone is done once per scenario, not once per copy, as on ``tg.make``'s
  parameters (a kiln PPO line ran 30 times slower on the mix, 2026-12-30);
- ``make_training`` is section 2's training environment in one call: the
  score's scenario mix, the measured reward as the reward, and the scored
  window (nothing before it), with or without the Gymnasium API.

The fake plant below is a stand-in for a task, with a reward, a measured reward
and a store whose values are known by hand, so the expected numbers are worked
out from the contract, not read off the wrappers.
"""

from __future__ import annotations

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import environment, spaces

import target_gym as tg
from target_gym import scaled
from target_gym.evaluation import Evaluation
from target_gym.plane.env import PlaneParams
from target_gym.plane.env_jax import Airplane2D
from target_gym.wrapper import (
    GymnasiumEnv,
    MeasuredReward,
    MixParams,
    ScenarioMix,
    ScoredReward,
    make_mix,
    make_training,
)


@struct.dataclass
class FakeState:
    x: jax.Array
    time: jax.Array


@struct.dataclass
class FakeParams:
    x0: float = 0.0
    offset: float = 0.5  # measured reward = true reward + offset
    max_steps_in_episode: int = 6


class FakePlant(environment.Environment):
    """x moves by the action; reward -x^2; the store's value is x."""

    @property
    def default_params(self):
        return FakeParams()

    def reset_env(self, key, params):
        state = FakeState(x=jnp.float32(params.x0), time=jnp.int32(0))
        return jnp.array([state.x]), state

    def step_env(self, key, state, action, params):
        x = state.x + jnp.asarray(action, jnp.float32)[0]
        new = FakeState(x=x, time=state.time + 1)
        reward = -(x**2)
        info = {"measured_reward": reward + params.offset, "last_state": new}
        return jnp.array([x]), new, reward, jnp.bool_(False), info

    def is_truncated(self, state, params):
        return state.time >= params.max_steps_in_episode

    def stored_value(self, state, params):
        return state.x

    def action_space(self, params=None):
        return spaces.Box(-10.0, 10.0, (1,), jnp.float32)

    def observation_space(self, params=None):
        return spaces.Box(-jnp.inf, jnp.inf, (1,), jnp.float32)


def _episode(env, params, actions):
    """Each step's ``(reward, info)`` over one episode of ``actions``, without
    the auto-reset, from a fixed key."""
    key = jax.random.PRNGKey(0)
    _, state = env.reset_env(key, params)
    out = []
    for a in actions:
        _, state, reward, _, info = env.step_env(key, state, jnp.array([a]), params)
        out.append((float(reward), info))
    return out


# --- MeasuredReward (rl-api-5) ------------------------------------------------


def test_the_measured_reward_is_what_a_gymnax_learner_gets():
    env, params = FakePlant(), FakeParams(x0=1.0)
    (reward, info), *_ = _episode(MeasuredReward(env), params, [1.0])
    # x = 2 after the step: true reward -4, measured -4 + 0.5.
    assert reward == pytest.approx(-3.5)
    assert float(info["raw_reward"]) == pytest.approx(-4.0)


def test_the_measured_reward_is_what_a_gymnasium_learner_gets():
    env = MeasuredReward(GymnasiumEnv(FakePlant(), FakeParams(x0=1.0)))
    assert isinstance(env, gym.Env)
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.array([1.0], np.float32))
    assert reward == pytest.approx(-3.5)
    assert float(info["raw_reward"]) == pytest.approx(-4.0)


# --- ScaledEnv with MeasuredReward (rl-api-14) --------------------------------


@pytest.fixture
def fake_scale(monkeypatch):
    monkeypatch.setitem(
        scaled.SCALES, "fake", scaled.Scale(low=(-10.0,), high=(10.0,), reward=10.0)
    )


@pytest.mark.parametrize("outer", ["measured", "scaled"])
def test_scaling_and_the_measured_reward_compose_in_either_order(fake_scale, outer):
    env, params = FakePlant(), FakeParams(x0=1.0)
    if outer == "measured":
        wrapped = MeasuredReward(scaled.ScaledEnv(env, "fake"))
    else:
        wrapped = scaled.ScaledEnv(MeasuredReward(env), "fake")
    (reward, info), *_ = _episode(wrapped, params, [1.0])
    # Measured -3.5 over the constant 10; the true reward -4 unscaled.
    assert reward == pytest.approx(-0.35)
    assert float(info["measured_reward"]) == pytest.approx(-0.35)
    assert float(info["raw_reward"]) == pytest.approx(-4.0)


# --- ScoredReward (rl-api-9) --------------------------------------------------

WINDOW = Evaluation(unscored_steps=2, scored_steps=3, edge_charge="stored_value")


def test_the_scored_reward_charges_the_store_lost_across_the_window():
    # x from 10 down by 1 a step: 9, 8, 7, 6, 5, 4; rewards -81 .. -16. The
    # window is steps 2 to 4; the store is 8 before it and 5 after it, so 3 is
    # lost and charged on step 4. Steps 0, 1 and 5 are not scored.
    env = ScoredReward(FakePlant(), evaluation=WINDOW)
    out = _episode(env, FakeParams(x0=10.0), [-1.0] * 6)
    np.testing.assert_allclose([r for r, _ in out], [0, 0, -49, -36, -28, 0])
    np.testing.assert_allclose(
        [float(i["measured_reward"]) for _, i in out], [0, 0, -48.5, -35.5, -27.5, 0]
    )
    np.testing.assert_allclose(
        [float(i["raw_reward"]) for _, i in out], [-81, -64, -49, -36, -25, -16]
    )


def test_a_fuller_store_earns_nothing_unless_the_task_credits_it():
    # x from 0 up by 1 a step: 1 .. 6. The store is 2 before the window and 5
    # after it: 3 gained, credited only with edge_credit.
    actions, params = [1.0] * 6, FakeParams(x0=0.0)
    plain = _episode(ScoredReward(FakePlant(), evaluation=WINDOW), params, actions)
    np.testing.assert_allclose([r for r, _ in plain], [0, 0, -9, -16, -25, 0])
    credit = Evaluation(2, 3, edge_charge="stored_value", edge_credit=True)
    got = _episode(ScoredReward(FakePlant(), evaluation=credit), params, actions)
    np.testing.assert_allclose([r for r, _ in got], [0, 0, -9, -16, -22, 0])


def test_unscored_steps_keep_their_reward_when_not_masked():
    env = ScoredReward(FakePlant(), evaluation=WINDOW, mask_unscored=False)
    out = _episode(env, FakeParams(x0=10.0), [-1.0] * 6)
    np.testing.assert_allclose([r for r, _ in out], [-81, -64, -49, -36, -28, -16])


def test_a_window_from_the_reset_charges_against_the_reset_store():
    # The reactor's runs: no unscored step, the store valued at the reset (10),
    # the window ending with the episode (after 3 steps, x = 7): 3 lost.
    runs = Evaluation(0, None, edge_charge="stored_value", edge_credit=True)
    env = ScoredReward(FakePlant(), evaluation=runs)
    out = _episode(env, FakeParams(x0=10.0, max_steps_in_episode=3), [-1.0] * 3)
    np.testing.assert_allclose([r for r, _ in out], [-81, -64, -52])


def test_the_edge_charge_is_scaled_with_the_reward_it_joins(fake_scale):
    env = ScoredReward(scaled.ScaledEnv(FakePlant(), "fake"), evaluation=WINDOW)
    out = _episode(env, FakeParams(x0=10.0), [-1.0] * 6)
    np.testing.assert_allclose([r for r, _ in out], [0, 0, -4.9, -3.6, -2.8, 0])


def test_the_scored_reward_resets_its_window_with_the_episode():
    env, params = ScoredReward(FakePlant(), evaluation=WINDOW), FakeParams(x0=10.0)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)
    rewards = []
    for _ in range(12):  # two episodes through gymnax's auto-resetting step
        _, state, reward, *_ = env.step(key, state, jnp.array([-1.0]), params)
        rewards.append(float(reward))
    np.testing.assert_allclose(rewards, [0, 0, -49, -36, -28, 0] * 2)


@pytest.mark.medium
def test_the_scored_return_is_minus_the_window_times_the_scored_cost():
    """On hvac, whose window is 672 steps after a 288-step burn-in, with an edge
    charge on the slab's stored heat: a heating-off policy drains the slab, so
    the charge is paid, and the wrapper's return matches the score's reading of
    the same episode (``scorecard.rollouts`` and ``episode_costs``)."""
    from target_gym import evaluation, registry, scorecard
    from target_gym.benchmark import seed_keys

    name, seed = "hvac", 200
    env, params = tg.make(name)
    spec = registry.get(name)
    low = jnp.asarray(env.action_space(params).low, jnp.float32)

    class Off:  # every actuator at the bottom of its range
        def reset(self, n=None):
            return jnp.zeros(()) if n is None else jnp.zeros((n,))

        def step(self, memory, obs):
            return jnp.broadcast_to(low, env.action_space(params).shape), memory

    out = scorecard.rollouts(spec, params, Off(), [seed])
    J = float(scorecard.episode_costs(spec, out)[0])
    window = evaluation.scored_window(spec, int(out["length"][0]))
    lost = (
        out["stored_value"][0, window.start - 1]
        - out["stored_value"][0, window.stop - 1]
    )
    assert lost > 0, "the policy must drain the store for the charge to show"

    wrapped = ScoredReward(env, name)
    T = int(params.max_steps_in_episode)
    reset_keys, step_keys = seed_keys([seed], T)
    _, state = wrapped.reset_env(reset_keys[0], params)
    action = jnp.broadcast_to(low, env.action_space(params).shape)

    def body(state, key):
        _, state, reward, _, _ = wrapped.step_env(key, state, action, params)
        return state, reward

    _, rewards = jax.lax.scan(body, state, step_keys[:, 0])
    scored = window.stop - window.start
    # float32 sums over 1152 steps: about 1e-5 relative.
    np.testing.assert_allclose(float(jnp.sum(rewards)), -scored * J, rtol=1e-4)


# --- make_mix (rl-api-10, rl-api-11) ------------------------------------------


def test_the_mix_draws_scenarios_by_the_scores_weights():
    from target_gym import certified

    env, params = make_mix("overhead_crane")
    weights = certified.weights("overhead_crane")
    assert params.names == tuple(weights)
    n = 4000
    keys = jax.random.split(jax.random.PRNGKey(1), n)
    _, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    drawn = np.bincount(np.asarray(states.scenario), minlength=len(weights)) / n
    p = np.array(list(weights.values()))
    # Binomial standard error at n = 4000; 4.5 sigma keeps a false alarm
    # below 1e-5 per scenario.
    np.testing.assert_array_less(np.abs(drawn - p), 4.5 * np.sqrt(p * (1 - p) / n))


def test_the_reactors_mix_uses_the_scores_four_folded_scenarios():
    from target_gym import certified

    _, params = make_mix("reactor")
    weights = certified.weights("reactor")
    assert params.names == tuple(weights) and len(weights) == 4
    np.testing.assert_allclose(np.asarray(params.weights), list(weights.values()))


def test_an_episode_drawn_into_a_scenario_is_that_scenarios_episode():
    name = "overhead_crane"
    env, params = make_mix(name)
    key = jax.random.PRNGKey(3)
    obs, state = env.reset_env(key, params)
    scenario = params.names[int(state.scenario)]
    plain, p = tg.make(name, scenario=scenario)
    # The mix spends the first half of the key on the draw.
    _, inner_key = jax.random.split(key)
    obs_p, state_p = plain.reset_env(inner_key, p)
    np.testing.assert_allclose(obs, obs_p, rtol=1e-6)
    action = jnp.zeros(plain.action_space(p).shape)
    step, step_p = jax.jit(env.step_env), jax.jit(plain.step_env)
    for k in jax.random.split(key, 5):
        obs, state, r, *_ = step(k, state, action, params)
        obs_p, state_p, r_p, *_ = step_p(k, state_p, action, p)
        np.testing.assert_allclose(obs, obs_p, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(r, r_p, rtol=1e-6, atol=1e-9)


def test_the_mix_states_its_episode_length_as_gymnax_params_do():
    # gymnax's EnvParams carry a scalar max_steps_in_episode, which learners
    # read for the episode's length (Ajax tells one system per copy from a
    # params whose every leaf has a leading axis by its absence).
    _, params = make_mix("plane")
    _, plain = tg.make("plane")
    assert np.ndim(params.max_steps_in_episode) == 0
    assert int(params.max_steps_in_episode) == int(plain.max_steps_in_episode)


def test_mix_params_are_a_static_argument_as_gymnax_params_are():
    # tg.make's params hash by value, and learners such as Ajax hand them to
    # jax.jit as static configuration: two equal mixes are one key, another
    # mix is another.
    _, a = make_mix("cstr")
    _, b = make_mix("cstr")
    _, other = make_mix("cstr", max_steps_in_episode=100)
    assert (a == b) is True and hash(a) == hash(b)
    assert (a == other) is False
    weights = jax.jit(lambda p: jnp.sum(p.weights), static_argnums=0)
    assert float(weights(a)) == pytest.approx(1.0)


@struct.dataclass
class HeavyParams:
    m: jax.Array  # a 32 x 32 matrix; the plant raises it to the 16th power
    max_steps_in_episode: int = 6


class HeavyPlant(FakePlant):
    """x moves by the 16th power of ``params.m`` times x: a step whose work on
    its parameters alone (four 32 x 32 squarings) dwarfs its work on the state."""

    @property
    def default_params(self):
        return HeavyParams(m=jnp.eye(32, dtype=jnp.float32))

    def reset_env(self, key, params):
        x = jnp.linalg.matrix_power(params.m, 16)[0, 0]
        state = FakeState(x=x, time=jnp.int32(0))
        return jnp.array([state.x]), state

    def step_env(self, key, state, action, params):
        x = jnp.linalg.matrix_power(params.m, 16)[0, 0] * state.x + action[0]
        new = FakeState(x=x, time=state.time + 1)
        return jnp.array([x]), new, -(x**2), jnp.bool_(False), {}


def _flops(fn, *args):
    """XLA's count of floating-point operations in ``fn`` compiled on ``args``."""
    cost = jax.jit(fn).lower(*args).compile().cost_analysis()
    return float((cost[0] if isinstance(cost, list) else cost)["flops"])


def _heavy_mix(scenarios):
    rows = HeavyParams(
        m=jnp.stack([jnp.eye(32) * (1 + i) for i in range(scenarios)]),
        max_steps_in_episode=jnp.full(scenarios, 6, jnp.int32),
    )
    params = MixParams(
        rows=rows,
        weights=jnp.full(scenarios, 1.0 / scenarios),
        max_steps_in_episode=jnp.int32(6),
        names=tuple(f"s{i}" for i in range(scenarios)),
    )
    return ScenarioMix(HeavyPlant(), params), params


@pytest.mark.parametrize("scenarios", [1, 3])
@pytest.mark.parametrize("method", ["step", "reset"])
def test_a_mix_does_its_scenarios_parameter_work_once_however_many_copies_run(
    scenarios, method
):
    # One 32 x 32 squaring is about 2 * 32**3 = 65,536 flops, and the plant does
    # four per step or reset; the work on x is a few flops a copy. So a step
    # over 64 copies costs about what it costs over one if the parameter work
    # is done once per scenario, and 64 times as much if it is done per copy.
    env, params = _heavy_mix(scenarios)
    one = jax.random.split(jax.random.PRNGKey(0), 1)
    many = jax.random.split(jax.random.PRNGKey(0), 64)

    # The parameters are an argument, as a learner that does not hold them
    # static passes them, so XLA cannot fold the parameter work away.
    def run(keys):
        reset = jax.vmap(env.reset_env, (0, None))
        if method == "reset":
            return reset, (keys, params)
        _, states = reset(keys, params)
        actions = jnp.zeros((keys.shape[0], 1))
        return jax.vmap(env.step_env, (0, 0, 0, None)), (keys, states, actions, params)

    flops = []
    for keys in (one, many):
        fn, args = run(keys)
        flops.append(_flops(fn, *args))
    # Per copy, the parameter work would make 64 copies cost about 60 times
    # one copy; done once per scenario, about once. Twice is the bound.
    assert flops[1] < 2 * flops[0]


def test_the_mix_runs_behind_the_gymnasium_api():
    env = GymnasiumEnv(*make_mix("overhead_crane"))
    obs, _ = env.reset(seed=0)
    obs2, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs2.shape == env.observation_space.shape
    assert isinstance(reward, float) and "scenario" in info


# --- make_training (rl-api-1, 5, 9, 10) ---------------------------------------


def _steps(env, params, n, seed=0):
    """``n`` steps of ``env`` at the middle of its action box: each step's
    reward, measured reward, true reward and whether it was scored."""
    key = jax.random.PRNGKey(seed)
    _, state = env.reset(key, params)
    action = jnp.zeros(env.action_space(params).shape)
    step = jax.jit(env.step)
    out = []
    for k in jax.random.split(key, n):
        _, state, r, _, _, info = step(k, state, action, params)
        out.append(
            (r, info["measured_reward"], info["raw_reward"], info["scored_step"])
        )
    return [np.asarray(x) for x in zip(*out)]


def test_a_training_reward_is_the_measured_one_on_the_scores_scenarios():
    from target_gym import certified

    env, params = make_training("distillation")
    assert params.names == tuple(certified.weights("distillation"))
    # distillation's score reads every step and charges no store, so each
    # step's reward is its measured reward, which reads the analysers' noisy
    # compositions, so the true reward differs.
    reward, measured, raw, _ = _steps(env, params, 20)
    np.testing.assert_array_equal(reward, measured)
    assert not np.array_equal(reward, raw)


def test_a_training_episode_gives_nothing_before_the_scored_window():
    # hvac's score skips the first 288 steps (its evaluation's unscored_steps).
    env, params = make_training("hvac")
    reward, measured, raw, scored = _steps(env, params, 5)
    assert not scored.any()
    np.testing.assert_array_equal(reward, 0.0)
    np.testing.assert_array_equal(measured, 0.0)
    assert np.all(raw != 0.0)


@pytest.mark.parametrize("task", ["hvac", "plane"])
def test_the_training_environment_observes_a_state_as_its_reset_does(task):
    # gymnax's contract: get_obs(state, params) is the state's observation,
    # which a learner reads (Ajax's experts and observers do).
    env, params = make_training(task)
    obs, state = env.reset(jax.random.PRNGKey(4), params)
    np.testing.assert_array_equal(env.get_obs(state, params), obs)


def test_the_training_environment_runs_behind_the_gymnasium_api():
    env = GymnasiumEnv(*make_training("overhead_crane"))
    obs, _ = env.reset(seed=0)
    obs2, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs2.shape == env.observation_space.shape
    assert reward == pytest.approx(float(info["measured_reward"]))
    assert "scenario" in info


# --- Gymnasium seeding (rl-api-4) ---------------------------------------------


def test_unseeded_gymnasium_copies_start_in_different_worlds():
    def copy():
        return GymnasiumEnv(Airplane2D(), PlaneParams(turbulence_sigma=2.0))

    a, _ = copy().reset()
    b, _ = copy().reset()
    assert not np.array_equal(a, b)
    vec = gym.vector.SyncVectorEnv([copy, copy])
    obs, _ = vec.reset()
    assert not np.array_equal(obs[0], obs[1])


def test_a_seed_still_names_one_world_across_copies():
    def copy():
        return GymnasiumEnv(Airplane2D(), PlaneParams(turbulence_sigma=2.0))

    np.testing.assert_array_equal(copy().reset(seed=7)[0], copy().reset(seed=7)[0])
