"""glass_furnace's state values (``certified.value_at``, ``values_at``).

Contract (docs/certified-evaluation.md, "The value of a state", as in
``test_value_at.py``): V(s, t) is the expected remaining scored cost from state
``s`` before step ``t``, in ``value``'s units. Averaged over reset states at t = 0
it is ``value``. glass_furnace's reset draws its walks and its event times from
the key and starts from the packaged settled state, so reset states differ and
their values scatter about the task's value.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY

TASK = "glass_furnace"


@pytest.mark.medium
def test_over_reset_states_it_averages_to_the_value():
    ref = tg.make_reference(TASK)
    env, params = REGISTRY[TASK].make_env(), ref.params("normal")
    keys = jax.random.split(jax.random.PRNGKey(3), 16)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    rows = certified.values_at(TASK, ref, states, obs, 0, "normal", episodes=2, seed=5)
    means = np.array([r.mean for r in rows])
    v = certified.value(TASK, ref, "normal", method="mc", episodes=64, seed=6)
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
