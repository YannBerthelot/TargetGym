"""overhead_crane's state values (``certified.value_at``).

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, V(s) is the task's value, within error. The off-centre
pick draws the most at its reset (the move, the rope and the swing's size and
phase), so its reset states spread the value most.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY


@pytest.mark.medium
def test_over_reset_states_the_cranes_state_value_averages_to_its_value():
    ref = tg.make_reference("overhead_crane")
    env, params = REGISTRY["overhead_crane"].make_env(), ref.params("off_centre")
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)

    rows = certified.values_at(
        "overhead_crane", ref, states, obs, 0, "off_centre", episodes=4, seed=5
    )
    v = certified.value(
        "overhead_crane", ref, "off_centre", method="mc", episodes=256, seed=6
    )

    means = np.array([r.mean for r in rows])
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
