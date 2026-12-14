"""cement_kiln's state values (``certified.value_at``).

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, V(s) is the task's value, within error. On the kiln that
average must carry what its score reads of a window (``cement_kiln.scenarios``):
nothing of the first 120 steps, the burn-in in which most windows start over the
day's limit, and the kiln's heat charged both ways at the window's end.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY


@pytest.mark.medium
def test_over_reset_states_the_kilns_state_value_averages_to_its_value():
    ref = tg.make_reference("cement_kiln")
    env, params = REGISTRY["cement_kiln"].make_env(), ref.params("normal")
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)

    rows = certified.values_at(
        "cement_kiln", ref, states, obs, 0, "normal", episodes=4, seed=5
    )
    v = certified.value("cement_kiln", ref, "normal", method="mc", episodes=256, seed=6)

    means = np.array([r.mean for r in rows])
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
