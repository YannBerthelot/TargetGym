"""unstable_cstr's state values (``certified.value_at``), the lens brief's item
2.4 (2026-12-07).

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, V(s) is ``value``. The check runs on ``feed_temperature``:
the normal day's expected cost is about 1e-6 kg a step, almost every episode
costing exactly 0 (the freeze's census, 4,096 episodes), so its mean resolves
nothing. The feed's 5 K step lands at a second each reset draws, so the reset
states differ in what they are worth.
"""

import jax
import numpy as np

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY

TASK, SCENARIO = "unstable_cstr", "feed_temperature"


def test_over_reset_states_it_averages_to_the_value():
    ref = tg.make_reference(TASK)
    env, params = REGISTRY[TASK].make_env(), ref.params(SCENARIO)
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    rows = certified.values_at(TASK, ref, states, obs, 0, SCENARIO, episodes=4, seed=5)
    means = np.array([r.mean for r in rows])
    v = certified.value(TASK, ref, SCENARIO, method="mc", episodes=256, seed=6)
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
