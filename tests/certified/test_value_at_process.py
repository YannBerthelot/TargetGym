"""ph_neutralization's and compressor_surge's state values
(``certified.value_at``), the lens brief's value-oracle item 4 (2026-12-07).

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, V(s) is ``value``. Each task's normal day carries a cost
on every episode, and its reset draws what the episode will meet (pH's buffer
flow and upsets, the compressor's machine and schedule), so the reset states
differ in what they are worth.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY


@pytest.mark.parametrize(
    "task",
    ["ph_neutralization", pytest.param("compressor_surge", marks=pytest.mark.medium)],
)
def test_over_reset_states_it_averages_to_the_value(task):
    ref = tg.make_reference(task)
    env, params = REGISTRY[task].make_env(), ref.params("normal")
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    rows = certified.values_at(task, ref, states, obs, 0, "normal", episodes=4, seed=5)
    means = np.array([r.mean for r in rows])
    v = certified.value(task, ref, "normal", method="mc", episodes=256, seed=6)
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
