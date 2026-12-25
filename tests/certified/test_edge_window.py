"""The edge charge off the reactor's stream (audit 2026-12-25: oracle-1, tests-6).

Contract (``evaluation.episode_cost``, as ``tg.score`` reads it): the edge
charge is the store's value after the step before the window (step ``a - 1``)
less its value after the window's last step (step ``b - 1``), credited both
ways where the evaluation credits a fuller store and otherwise only when
positive, spread over the window's ``N = b - a`` steps. hvac's window is
``[288, 960)`` of 1152 steps (hvac/scenarios.py), so its two tail days after
step 959 change neither the cost nor the charge. So:

- ``value_at`` on hvac before step ``b - 1``:
  ``V = E[c + max(S - stock(s'), 0)] / N``, ``S`` the store at the window's
  start (``start_value``; by default the state's own), ``s'`` the next state;
- on a task whose charge is credited, before its last step ``T - 1``:
  ``V = E[c + stock(s) - stock(s')] / N``;
- on hvac before step ``a - 1``, a step outside the window that fixes the
  start store: ``V(s) = E[V_a(s', start_value=stock(s'))]``;
- the ``Evaluator``'s value reads the same window and charge, so two policies
  that differ only after the window have the same value on the same seed;
- ``value_at(..., replay_seed=i)`` reads the same charge on seed ``i``'s own
  path: from step ``b - 1`` on hvac, ``(c + max(S - stock(s'), 0)) / N`` with
  ``c`` and ``s'`` from step 959 on that seed's step key.

Oracles: one ``step_env`` by hand over many keys, or on one seed's key
(``benchmark.episode_keys``); the invariance of the scored cost to what
happens after the window.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.benchmark import episode_keys
from target_gym.registry import REGISTRY

A, B, N = 288, 960, 672  # hvac's window


class _OffThenOn:
    """hvac's supply water at its lowest through the scored days, at its
    highest from step 960 on: the store drains in the window and refills only
    in the tail. Memory counts the steps."""

    def reset(self, n=None):
        return jnp.zeros((), jnp.int32) if n is None else jnp.zeros((n,), jnp.int32)

    def step(self, memory, obs):
        return jnp.where(memory >= B, 1.0, -1.0) * jnp.ones(1), memory + 1


def _run(env, params, policy, memory, key, steps):
    """``policy`` from a reset on ``key`` for ``steps`` steps: the state,
    observation and memory before step ``steps``."""
    obs, state = env.reset_env(key, params)

    def body(c, k):
        obs, state, memory = c
        action, memory = policy.step(memory, obs)
        obs, state, *_ = env.step_env(k, state, action, params)
        return (obs, state, memory), None

    keys = jax.random.split(jax.random.fold_in(key, 7), steps)
    (obs, state, memory), _ = jax.lax.scan(body, (obs, state, memory), keys)
    return state, obs, memory


def _one_step(env, params, state, action, n=256):
    """Each next state's cost and store after one step from ``state``."""
    keys = jax.random.split(jax.random.PRNGKey(12), n)
    step = jax.vmap(env.step_env, in_axes=(0, None, None, None))
    _, after, reward, _, _ = step(keys, state, action, params)
    stock = jax.vmap(env.stored_value, in_axes=(0, None))(after, params)
    return -np.asarray(reward, float), np.asarray(stock, float)


def _close(v, x):
    se = np.hypot(v.se, x.std(ddof=1) / np.sqrt(x.size))
    assert abs(v.mean - x.mean()) < 4 * se + 1e-6 * abs(v.mean)


@pytest.mark.medium
@pytest.mark.parametrize("given", [False, True])
def test_hvacs_last_scored_step_charges_the_store_after_it(given):
    env, params = (
        REGISTRY["hvac"].make_env(),
        tg.make_reference("hvac").params("normal"),
    )
    pol = _OffThenOn()
    state, obs, memory = _run(
        env, params, pol, pol.reset(), jax.random.PRNGKey(3), B - 1
    )
    # The window's start store: the state's own by default, or one given.
    S = float(env.stored_value(state, params)) + (5.0 if given else 0.0)
    kw = dict(start_value=S) if given else {}
    v = certified.value_at(
        "hvac", pol, state, obs, B - 1, "normal", memory=memory, episodes=64, **kw
    )
    action, _ = pol.step(memory, obs)
    cost, stock = _one_step(env, params, state, action)
    _close(v, (cost + np.maximum(S - stock, 0.0)) / N)


@pytest.mark.medium
@pytest.mark.parametrize("given", [False, True])
def test_a_replayed_seed_charges_the_store_after_hvacs_last_scored_step(given):
    # One path, so the hand value is exact: step 959 on the seed's own key, then
    # the tail days, where the policy refills the store and the charge must not
    # look. Reading the store at the episode's end would charge nothing.
    seed = 202
    env, params = (
        REGISTRY["hvac"].make_env(),
        tg.make_reference("hvac").params("normal"),
    )
    T = int(params.max_steps_in_episode)
    reset_keys, step_keys = episode_keys(jax.random.PRNGKey(seed), 1, T)
    pol = _OffThenOn()
    obs, state = env.reset_env(reset_keys[0], params)

    def body(c, k):  # the seed's own episode up to step b - 1, as tg.score runs it
        obs, state, memory = c
        action, memory = pol.step(memory, obs)
        obs, state, *_ = env.step_env(k, state, action, params)
        return (obs, state, memory), None

    (obs, state, memory), _ = jax.lax.scan(
        body, (obs, state, pol.reset()), step_keys[: B - 1, 0]
    )
    S = float(env.stored_value(state, params)) + (5.0 if given else 0.0)
    kw = dict(start_value=S) if given else {}
    v = certified.value_at(
        "hvac", pol, state, obs, B - 1, "normal", memory=memory, replay_seed=seed,
        **kw,
    )  # fmt: skip
    action, _ = pol.step(memory, obs)
    _, after, reward, _, _ = env.step_env(step_keys[B - 1, 0], state, action, params)
    stock = float(env.stored_value(after, params))
    want = (-float(reward) + max(S - stock, 0.0)) / N
    assert v.mean == pytest.approx(want, rel=1e-5) and v.se == 0.0


@pytest.mark.medium
@pytest.mark.parametrize("u", [-1.0, 1.0], ids=["store_drains", "store_fills"])
def test_a_credited_charge_before_the_last_step_is_the_stores_change(u):
    # pH credits a fuller store. Both valves shut, its tanks lose about 0.07 of
    # stored value in a step at no other cost; both open, they gain about 0.05
    # at a cost of 0.12 (one step by hand, 256 keys): either way the charge is
    # some 50 times its spread over the keys.
    task, scenario = "ph_neutralization", "normal"
    env, params = REGISTRY[task].make_env(), tg.make_reference(task).params(scenario)
    a, b, T = certified.window(task, scenario)
    assert b == T  # its window runs to the episode's end

    def policy(obs):
        return u * jnp.ones(2)

    obs, state = env.reset_env(jax.random.PRNGKey(4), params)
    v = certified.value_at(task, policy, state, obs, T - 1, scenario, episodes=64)
    cost, stock = _one_step(env, params, state, u * jnp.ones(2))
    _close(v, (cost + float(env.stored_value(state, params)) - stock) / (b - a))


@pytest.mark.medium
def test_hvacs_step_before_the_window_fixes_the_start_store():
    env, params = (
        REGISTRY["hvac"].make_env(),
        tg.make_reference("hvac").params("normal"),
    )
    ref = tg.make_reference("hvac")
    state, obs, memory = _run(
        env, params, ref, ref.reset(), jax.random.PRNGKey(5), A - 1
    )
    here = certified.value_at(
        "hvac", ref, state, obs, A - 1, "normal", memory=memory, episodes=128, seed=1
    )
    action, memory1 = ref.step(memory, obs)
    keys = jax.random.split(jax.random.PRNGKey(13), 64)
    # Step A - 1 lies outside the window: its cost is not read.
    obs1, state1, _, _, _ = jax.vmap(env.step_env, in_axes=(0, None, None, None))(
        keys, state, action, params
    )
    start = jax.vmap(env.stored_value, in_axes=(0, None))(state1, params)
    after = certified.values_at(
        "hvac", ref, state1, obs1, A, "normal", start_value=start, episodes=4, seed=2,
        memory=jax.tree.map(lambda m: jnp.stack([m] * 64), memory1),
    )  # fmt: skip
    _close(here, np.array([r.mean for r in after]))


def _tail_policy():
    """hvac's supply water at its highest through the warm-up, at its lowest
    in the window (the store drains), then ``theta`` in the tail days: +1
    refills the store, -1 lets it drain on. Memory counts the steps."""

    def step(theta, memory, obs):
        a = jnp.where(memory < A, 1.0, jnp.where(memory < B, -1.0, theta))
        return a * jnp.ones(1), memory + 1

    return certified.Policy(step, lambda theta: jnp.zeros((), jnp.int32))


@pytest.mark.medium
def test_the_evaluators_hvac_value_ignores_what_happens_after_the_window():
    # Two policies that differ only in the tail days: tg.score reads neither
    # the tail's cost nor its store, so on one seed (the same episodes up to
    # step 959) their values agree, to float32 rounding. Reading the store at
    # the episode's end would charge the draining one about 2 % more (one
    # episode by hand: a charge of 0.03 against 0.01 a step, on a window cost
    # near 1).
    thetas = jnp.array([1.0, -1.0])
    ev = certified.Evaluator(
        "hvac", _tail_policy(), thetas, scenarios=["normal"], method="mc",
        episodes=8, population=2,
    )  # fmt: skip
    refill, drain = (out["design"] for out in ev(thetas, seed=1))
    assert refill.mean == pytest.approx(drain.mean, rel=1e-6)
