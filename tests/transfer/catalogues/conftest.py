"""Shared check for the hidden plants' subclasses: at magnitude 0 a subclass is
its design model bit for bit, with params traced (the scoring path) and closed
over as constants (XLA folds those differently; see the bit-identity note in
``docs/proposals/sim-to-real-0.8.0.md``, section 3)."""

import dataclasses

import jax
import numpy as np
import pytest


def run_window(env, params, key, actions, fields, traced):
    """Reset on ``key``, step ``actions``; return each step's observation,
    reward, done and the state's ``fields``."""

    def run(params, key, actions):
        _, state = env.reset_env(key, params)

        def body(state, xs):
            i, action = xs
            k = jax.random.fold_in(key, i)
            obs, state, reward, done, _ = env.step_env(k, state, action, params)
            return state, (obs, reward, done, [getattr(state, f) for f in fields])

        steps = np.arange(actions.shape[0])
        return jax.lax.scan(body, state, (steps, actions))[1]

    if traced:
        return jax.jit(run)(params, key, actions)
    return jax.jit(lambda key, actions: run(params, key, actions))(key, actions)


@pytest.fixture
def same_as_design():
    """Assert that ``hidden`` with ``hidden_params`` steps ``actions`` exactly
    as ``design`` with ``params``, in the mode ``traced`` names."""

    def check(design, params, hidden, hidden_params, actions, traced, seed=0):
        key = jax.random.PRNGKey(seed)
        _, state = design.reset_env(key, params)
        fields = [f.name for f in dataclasses.fields(state)]
        want = run_window(design, params, key, actions, fields, traced)
        got = run_window(hidden, hidden_params, key, actions, fields, traced)
        for a, b in zip(
            jax.tree_util.tree_leaves(want), jax.tree_util.tree_leaves(got)
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    return check
