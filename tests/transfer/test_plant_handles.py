"""A plant as a caller holds it: through gymnax's ``reset`` and ``step`` with
no params, and through pickle.

Contract (``transfer.make_plant`` and ``PlantEnv``'s docstrings, audit items
s2r-4 and s2r-21, 2026-12-25):

- ``env.reset(key)`` and ``env.step(key, state, action)`` without params run
  that plant's own params (``env.default_params``), as on any gymnax
  environment. Plants of one split compare equal so that they share one
  compilation; that must not make one plant run another's values.
- A plant's params and states survive a pickle round trip leaf for leaf, so a
  checkpointed host run (``Checkpoint.save`` pickles the loop's state) works
  on a hidden plant.
"""

import pickle

import chex
import jax
import jax.numpy as jnp
import numpy as np

from target_gym import transfer


def test_reset_without_params_runs_each_plants_own_params(first_order):
    # x_bias differs on every dev plant at level 3, so each plant's first
    # reading differs. The first call fills the cache the second one hits.
    key = jax.random.PRNGKey(0)
    pairs = [transfer.make_plant("first_order", "dev", i, 3) for i in (0, 5)]
    assert pairs[0][0] == pairs[1][0]  # one compilation for both
    for env, params in pairs:
        chex.assert_trees_all_equal(env.reset(key)[0], env.reset(key, params)[0])
    a, b = (env.reset(key)[0] for env, _ in pairs)
    assert not np.array_equal(a, b)


def test_step_without_params_runs_each_plants_own_params(first_order):
    key, action = jax.random.PRNGKey(1), jnp.array([0.4])
    for index in (2, 6):
        env, params = transfer.make_plant("first_order", "dev", index, 3)
        _, state = env.reset(key, params)
        got = env.step(key, state, action)
        want = env.step(key, state, action, params)
        chex.assert_trees_all_equal(got[0], want[0])  # the reading
        chex.assert_trees_all_equal(got[2], want[2])  # the reward


def test_a_plants_params_and_state_survive_pickle(first_order):
    env, params = transfer.make_plant("first_order", "test", 3, 2)
    _, state = env.reset_env(jax.random.PRNGKey(0), params)
    state = env.step_env(jax.random.PRNGKey(1), state, jnp.array([0.3]), params)[1]
    for obj in (params, state):
        back = pickle.loads(pickle.dumps(obj))
        assert type(back) is type(obj)
        chex.assert_trees_all_equal(back, obj)
    # The round-tripped pair still steps as the original does.
    out = env.step_env(jax.random.PRNGKey(2), state, jnp.array([0.1]), params)
    again = env.step_env(
        jax.random.PRNGKey(2),
        pickle.loads(pickle.dumps(state)),
        jnp.array([0.1]),
        pickle.loads(pickle.dumps(params)),
    )
    chex.assert_trees_all_equal(out[0], again[0])
