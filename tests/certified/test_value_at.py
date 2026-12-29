"""State values (``certified.value_at``, ``values_at``).

Contract (docs/certified-evaluation.md, "The value of a state"): V(s, t) is the
expected remaining scored cost from simulator state ``s`` before step ``t`` to
the window's end, in ``value``'s units. That is the per-step costs from step
``t`` on that fall inside the scored window, plus the remaining edge charge,
all over the window's length N. Given the full state, the only randomness left
is the step keys. So:

- at the episode's end it is 0;
- averaged over reset states at t = 0, it is ``value``;
- V(s_t) = E[c_t [t in window] / N + V(s_{t+1})] wherever the edge charge
  cannot change between the two (no charge, or before the window);
- on the reactor's stream, whose steps take no key, V(s) is one deterministic
  run: any seed gives the same mean, se 0, on the design model and on a plant;
- its last step's value is that step's cost plus its stock change, over N,
  worked out by hand from one ``step_env``;
- without ``memory``, the policy starts afresh at ``s``: its reset, then its
  ``start`` on the state, on the default runs and on ``replay_seed``'s one
  path alike.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified, scoring_runs
from target_gym.benchmark import episode_keys
from target_gym.evaluation import scored_window
from target_gym.registry import REGISTRY


def _run(env, params, policy, key, steps, step_key=True):
    """The reference from a reset on ``key`` for ``steps`` steps: the state,
    observation and memory before step ``steps``."""
    obs, state = env.reset_env(key, params)
    memory = policy.reset()
    if callable(getattr(policy, "start", None)):
        memory = policy.start(memory, state)

    def body(c, k):
        obs, state, memory = c
        action, memory = policy.step(memory, obs)
        obs, state, *_ = env.step_env(k if step_key else None, state, action, params)
        return (obs, state, memory), None

    keys = jax.random.split(jax.random.fold_in(key, 7), max(steps, 1))[:steps]
    (obs, state, memory), _ = jax.lax.scan(body, (obs, state, memory), keys)
    return state, obs, memory


def _design(task, scenario):
    ref = tg.make_reference(task)
    return REGISTRY[task].make_env(), ref.params(scenario), ref


def test_a_host_policy_is_refused():
    env, params, _ = _design("cstr", "normal")
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)
    with pytest.raises(TypeError):
        certified.value_at(
            "cstr", tg.FullState(lambda o, s: np.zeros(2)), state, obs, 0, "normal"
        )


@pytest.mark.medium
def test_at_the_episodes_end_nothing_is_left():
    env, params, ref = _design("cstr", "normal")
    T = int(params.max_steps_in_episode)
    state, obs, memory = _run(env, params, ref, jax.random.PRNGKey(1), 5)
    v = certified.value_at("cstr", ref, state, obs, T, "normal", memory=memory)
    assert v.mean == 0.0 and v.se == 0.0


@pytest.mark.medium
# hvac: a warm-up and a store; distillation: held analysers; wind_turbine: its
# auto is MC, the default value_at is checked against.
@pytest.mark.parametrize("task", ["cstr", "hvac", "distillation", "wind_turbine"])
def test_over_reset_states_it_averages_to_the_value(task):
    env, params, ref = _design(task, "normal")
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    rows = certified.values_at(task, ref, states, obs, 0, "normal", episodes=4, seed=5)
    means = np.array([r.mean for r in rows])
    v = certified.value(task, ref, "normal", method="mc", episodes=256, seed=6)
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se


@pytest.mark.medium
@pytest.mark.parametrize("task, t", [("cstr", 300), ("hvac", 100)])
def test_a_state_is_worth_its_next_step_and_the_states_after(task, t):
    # hvac at step 100 is in its warm-up (window from 288): the step costs
    # nothing and its edge charge still lies ahead, the same for both states.
    scenario = "normal"
    env, params, ref = _design(task, scenario)
    state, obs, memory = _run(env, params, ref, jax.random.PRNGKey(11), t)
    here = certified.value_at(
        task, ref, state, obs, t, scenario, memory=memory, episodes=256, seed=1
    )
    action, memory1 = ref.step(memory, obs)
    keys = jax.random.split(jax.random.PRNGKey(12), 64)
    step = jax.vmap(env.step_env, in_axes=(0, None, None, None))
    obs1, state1, reward, _, _ = step(keys, state, action, params)
    window = scored_window(REGISTRY[task], int(params.max_steps_in_episode))
    n = window.stop - window.start
    cost = -np.asarray(reward) * (window.start <= t < window.stop) / n
    after = certified.values_at(
        task, ref, state1, obs1, t + 1, scenario,
        memory=jax.tree.map(lambda m: jnp.stack([m] * 64), memory1),
        episodes=4, seed=2,
    )  # fmt: skip
    nxt = cost + np.array([r.mean for r in after])
    se = np.hypot(here.se, nxt.std(ddof=1) / np.sqrt(nxt.size))
    # cstr's steps draw nothing the reference feels, so both sides are exact and
    # differ only by float32 order over up to 960 summed costs (about 1e-6 rel).
    assert abs(here.mean - nxt.mean()) < 4 * se + 1e-6 * abs(here.mean)


def _stream(scenario="baseload", plant=None):
    params = REGISTRY["reactor"].make_test_params()
    env = None if plant is None else plant.env
    params = params if plant is None else plant.apply(params)
    s, p = scoring_runs.stream("reactor", scenario, params=params, env=env)
    return s, p


@pytest.mark.medium
@pytest.mark.parametrize("on_plant", [False, True])
def test_on_the_reactors_stream_a_state_holds_its_future(on_plant):
    from target_gym import transfer

    plant = None
    if on_plant:
        plant = transfer.plant(transfer.list_plants("reactor", "dev", 1)[0])
    s, p = _stream(plant=plant)
    ref = tg.make_reference("reactor")
    state, obs, memory = _run(s, p, ref, jax.random.PRNGKey(4), 200, False)
    kw = dict(memory=memory, plant=plant, episodes=2)
    a = certified.value_at("reactor", ref, state, obs, 200, "baseload", seed=0, **kw)
    b = certified.value_at("reactor", ref, state, obs, 200, "baseload", seed=9, **kw)
    assert a.mean == b.mean and a.se == 0.0 and b.se == 0.0


@pytest.mark.medium
def test_the_reactors_last_step_is_worth_its_cost_and_stock_change():
    s, p = _stream()
    ref = tg.make_reference("reactor")
    T = scoring_runs.scored_steps("reactor")
    state, obs, memory = _run(s, p, ref, jax.random.PRNGKey(4), T - 1, False)
    v = certified.value_at("reactor", ref, state, obs, T - 1, "baseload", memory=memory)
    action, _ = ref.step(memory, obs)
    _, last, reward, _, _ = s.step_env(None, state, action, p)
    stock = scoring_runs._value("reactor", s)
    by_hand = (-float(reward) + float(stock(state, p)) - float(stock(last, p))) / T
    assert v.mean == pytest.approx(by_hand, rel=1e-5, abs=1e-9)


# --- audit 2026-12-25: mixed steps (tests-5), start (oracle-14), noise (oracle-8)


@pytest.mark.medium
def test_states_at_different_steps_in_one_batch_are_each_worth_their_remaining_cost():
    # cstr under its reference: no step draw reaches its episode (above), so a
    # state's remaining cost is one path: the costs one episode met from that
    # step on, summed by hand, over N = 960 (cstr scores every step).
    env, params, ref = _design("cstr", "normal")
    T = int(params.max_steps_in_episode)
    obs, state = env.reset_env(jax.random.PRNGKey(21), params)

    def body(c, k):
        obs, state, memory = c
        action, memory_n = ref.step(memory, obs)
        obs_n, state_n, r, _, _ = env.step_env(k, state, action, params)
        return (obs_n, state_n, memory_n), (obs, state, memory, -r)

    keys = jax.random.split(jax.random.PRNGKey(22), T)
    (obs_T, state_T, mem_T), (obs_k, state_k, mem_k, cost) = jax.lax.scan(
        body, (obs, state, ref.reset()), keys
    )
    picks = [0, 300, T - 1]

    def at(seq, last):  # the picks' entries, then the state after the last step
        return jax.tree.map(
            lambda x, y: jnp.concatenate([x[jnp.array(picks)], y[None]]), seq, last
        )

    rows = certified.values_at(
        "cstr", ref, at(state_k, state_T), at(obs_k, obs_T), jnp.array(picks + [T]),
        "normal", memory=at(mem_k, mem_T), episodes=2,
    )  # fmt: skip
    cost = np.asarray(cost, float)
    for row, t in zip(rows, picks):
        assert row.mean == pytest.approx(cost[t:].sum() / T, rel=1e-5), t
    assert rows[-1].mean == 0.0 and rows[-1].se == 0.0


class _StartsHigh:
    """Holds its memory as its action: low after a reset, high once it has read
    the state at the start (as a policy reading the actuators there would)."""

    def reset(self, n=None):
        return -jnp.ones(2) if n is None else -jnp.ones((n, 2))

    def start(self, memory, state):
        return jnp.ones_like(memory) + 0.0 * jnp.asarray(state.time, jnp.float32)

    def step(self, memory, obs):
        return memory, memory


@pytest.mark.medium
def test_without_memory_a_policy_starts_at_the_state_as_value_starts_it():
    env, params, _ = _design("cstr", "normal")
    T = int(params.max_steps_in_episode)
    obs, state = env.reset_env(jax.random.PRNGKey(6), params)
    pol = _StartsHigh()
    v = certified.value_at("cstr", pol, state, obs, T - 1, "normal", episodes=16)
    keys = jax.random.split(jax.random.PRNGKey(12), 64)
    action = pol.start(pol.reset(), state)  # the action value's episodes take
    step = jax.vmap(env.step_env, in_axes=(0, None, None, None))
    reward = np.asarray(step(keys, state, action, params)[2], float)
    want = -reward / T
    se = np.hypot(v.se, want.std(ddof=1) / np.sqrt(want.size))
    assert abs(v.mean - want.mean()) < 4 * se + 1e-6 * abs(want.mean())


@pytest.mark.medium
def test_a_replay_without_memory_starts_the_policy_at_the_state():
    # value_at(..., replay_seed=i) starts the policy as its runs do (above).
    # From T - 1 the replay is one step, on seed i's own step key.
    env, params, _ = _design("cstr", "normal")
    T = int(params.max_steps_in_episode)
    seed = 201
    reset_keys, step_keys = episode_keys(jax.random.PRNGKey(seed), 1, T)
    obs, state = env.reset_env(reset_keys[0], params)
    pol = _StartsHigh()
    v = certified.value_at("cstr", pol, state, obs, T - 1, "normal", replay_seed=seed)
    action = pol.start(pol.reset(), state)
    reward = env.step_env(step_keys[T - 1, 0], state, action, params)[2]
    assert v.mean == pytest.approx(-float(reward) / T, rel=1e-5) and v.se == 0.0


@pytest.mark.medium
def test_a_states_value_holds_its_noise_path_unless_asked_to_resample_it():
    # distillation: its steps draw nothing the reference feels but the readings'
    # noise, keyed by the state's sensor_key, so the runs from a state agree
    # exactly; drawn afresh per run, the readings differ and so do the runs.
    env, params, ref = _design("distillation", "normal")
    keys = jax.random.split(jax.random.PRNGKey(5), 4)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    kw = dict(episodes=4, seed=1)
    held = certified.values_at("distillation", ref, states, obs, 0, "normal", **kw)
    fresh = certified.values_at(
        "distillation", ref, states, obs, 0, "normal", resample_noise=True, **kw
    )
    assert all(r.se == 0.0 for r in held)
    assert all(r.se > 0.0 for r in fresh)


def _steers_on_the_gps(n):
    """Every action channel set from reading 11 (the racetrack's GPS x, where
    its plants' ``gps_noise_x`` acts) through a sine, which feels a
    metre of noise at any distance, so the runs' cost feels that noise."""
    return certified.Policy(
        lambda theta, m, o: (jnp.full((n,), 0.3 * jnp.sin(o[11])), m),
        lambda theta: jnp.int32(0),
    )


@pytest.mark.medium
def test_resampled_noise_leaves_no_trace_of_the_states_own_plant_noise():
    # re-audit 3: a hidden plant's noise operators (the racetrack's GPS noise)
    # draw from a key the plant keeps in the state. ``resample_noise`` draws
    # every measurement-noise path afresh per run, so two states that differ
    # only in their noise keys (the readings' and the plant's) are worth the
    # same on the same runs. Held, the keys are part of the state and the two
    # values differ. The policy steers on the GPS reading, so the cost feels it.
    from target_gym import transfer

    task, scenario = "plane3d_racetrack", "normal"
    plant = transfer.plant(transfer.PlantId(task, "dev", 0, 2))
    params = plant.apply(tg.make_reference(task).params(scenario))
    obs, a = plant.env.reset_env(jax.random.PRNGKey(1), params)
    other = jax.random.key_data(jax.random.PRNGKey(2))
    b = a.replace(
        sensor_key=jax.random.fold_in(other, 3),
        transfer={**a.transfer, "_key": other},
    )
    pol = _steers_on_the_gps(plant.env.action_space(params).shape[0])
    kw = dict(plant=plant, episodes=4, seed=7)

    def both(**more):
        return [
            certified.value_at(task, pol, s, obs, 1160, scenario, **kw, **more).mean
            for s in (a, b)
        ]

    held, fresh = both(), both(resample_noise=True)
    assert held[0] != held[1]
    assert fresh[0] == fresh[1]
