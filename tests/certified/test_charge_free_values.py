"""State values without the edge charge, for comparison with critics trained
on the reward (re-audit 1 of 2026-12-26, item 2).

Contract (``value_at`` docstring, docs "What a critic estimates"): the reward
carries no edge charge (``evaluation.Evaluation``), so ``charge=False`` gives
the remaining scored cost alone: ``V_t(s)`` less ``C_t / N``. So:

- on hvac before its last scored step ``b - 1``, on one seed's own path
  (``replay_seed``), the charged value less the charge-free one is
  ``max(S - stock(s'), 0) / N``, with ``S`` the state's store and ``s'`` the
  state after step 959 on that seed's step key, and the charge-free value is
  that step's cost over ``N``;
- on fresh runs from the same state, the two differ by
  ``E[max(S - stock(s'), 0)] / N``, checked against one ``step_env`` by hand
  over many keys;
- on plane, whose edge charge is credited (a gain counts), the same holds
  on one seed's own path at its last step ``T - 1`` with the charge
  ``(S - stock(s')) / N``, no floor (re-audit 2 of 2026-12-26: a second
  charged task beside hvac);
- on cstr, which has no edge charge, both give the same value.

Oracles: one ``step_env`` by hand and hvac's ``stored_value``.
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

A, B, N = 288, 960, 672  # hvac's window (hvac/scenarios.py)


class _Coast:
    """hvac's supply water at its lowest throughout: the store drains."""

    def reset(self):
        return jnp.zeros((), jnp.int32)

    def step(self, memory, obs):
        return -jnp.ones(1), memory + 1


def _on_seed(seed, steps, task="hvac", pol=None):
    """The seed's own episode, as ``tg.score`` runs it, up to step ``steps``."""
    env = REGISTRY[task].make_env()
    params = tg.make_reference(task).params("normal")
    T = int(params.max_steps_in_episode)
    reset_keys, step_keys = episode_keys(jax.random.PRNGKey(seed), 1, T)
    pol = _Coast() if pol is None else pol
    obs, state = env.reset_env(reset_keys[0], params)

    def body(c, k):
        obs, state, memory = c
        action, memory = pol.step(memory, obs)
        obs, state, *_ = env.step_env(k, state, action, params)
        return (obs, state, memory), None

    (obs, state, memory), _ = jax.lax.scan(
        body, (obs, state, pol.reset()), step_keys[:steps, 0]
    )
    return env, params, pol, state, obs, memory, step_keys[:, 0]


@pytest.mark.medium
def test_a_replayed_path_without_the_charge_is_its_cost_alone():
    seed = 204
    env, params, pol, state, obs, memory, keys = _on_seed(seed, B - 1)
    kw = dict(memory=memory, replay_seed=seed)
    charged = certified.value_at("hvac", pol, state, obs, B - 1, "normal", **kw)
    free = certified.value_at(
        "hvac", pol, state, obs, B - 1, "normal", charge=False, **kw
    )
    action, _ = pol.step(memory, obs)
    _, after, reward, _, _ = env.step_env(keys[B - 1], state, action, params)
    S = float(env.stored_value(state, params))
    lost = max(S - float(env.stored_value(after, params)), 0.0)
    assert lost > 0  # the store drains, so the check has a charge to remove
    assert free.mean == pytest.approx(-float(reward) / N, rel=1e-5)
    assert charged.mean - free.mean == pytest.approx(lost / N, rel=1e-4)


@pytest.mark.medium
def test_a_credited_charge_leaves_a_replayed_path_its_cost_alone():
    seed, (a, b, T) = 206, certified.window("plane", "normal")
    assert b == T  # the charge reads the store after the episode's last step
    env, params, pol, state, obs, memory, keys = _on_seed(
        seed, T - 1, "plane", tg.make_reference("plane")
    )
    kw = dict(memory=memory, replay_seed=seed)
    charged = certified.value_at("plane", pol, state, obs, T - 1, "normal", **kw)
    free = certified.value_at(
        "plane", pol, state, obs, T - 1, "normal", charge=False, **kw
    )
    action, _ = pol.step(memory, obs)
    _, after, reward, _, _ = env.step_env(keys[T - 1], state, action, params)
    S = float(env.stored_value(state, params))
    lost = S - float(env.stored_value(after, params))  # credited: no floor
    n = b - a
    assert lost != 0  # one step moves the store, so a charge is there to remove
    assert free.mean == pytest.approx(-float(reward) / n, rel=1e-5)
    assert charged.mean - free.mean == pytest.approx(lost / n, rel=1e-4, abs=1e-9)


@pytest.mark.medium
def test_fresh_runs_without_the_charge_drop_the_expected_charge():
    env, params, pol, state, obs, memory, _ = _on_seed(205, B - 1)
    kw = dict(memory=memory, episodes=64, seed=1)
    charged = certified.value_at("hvac", pol, state, obs, B - 1, "normal", **kw)
    free = certified.value_at(
        "hvac", pol, state, obs, B - 1, "normal", charge=False, **kw
    )
    action, _ = pol.step(memory, obs)
    keys = jax.random.split(jax.random.PRNGKey(12), 256)
    _, after, _, _, _ = jax.vmap(env.step_env, in_axes=(0, None, None, None))(
        keys, state, action, params
    )
    S = float(env.stored_value(state, params))
    stock = np.asarray(jax.vmap(env.stored_value, in_axes=(0, None))(after, params))
    lost = np.maximum(S - stock, 0.0) / N
    # The same runs on both sides: the difference holds only the charge, whose
    # mean over the runs is within 4 of its errors of the hand mean.
    se = np.hypot(lost.std(ddof=1) / np.sqrt(lost.size), charged.se + free.se)
    assert abs((charged.mean - free.mean) - lost.mean()) < 4 * se + 1e-9


def test_a_task_without_an_edge_charge_has_one_value_either_way():
    env = REGISTRY["cstr"].make_env()
    params = tg.make_reference("cstr").params("normal")
    obs, state = env.reset_env(jax.random.PRNGKey(0), params)
    ref = tg.make_reference("cstr")
    kw = dict(episodes=4, seed=2)
    a = certified.value_at("cstr", ref, state, obs, 10, "normal", **kw)
    b = certified.value_at("cstr", ref, state, obs, 10, "normal", charge=False, **kw)
    assert a.mean == b.mean and a.se == b.se
