"""State values (``certified.value_at``) on boiler_drum, four_tank and battery.

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, V(s) is the task's value, within error. Each task is
checked in a scenario where its reference has a cost to average: the boiler's
reference costs exactly 0 on its normal days, so it is checked on the fan
runback, which carries most of its value.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY


@pytest.mark.medium
@pytest.mark.parametrize(
    "task, scenario",
    [("boiler_drum", "id_fan_runback"), ("four_tank", "normal"), ("battery", "normal")],
)
def test_over_reset_states_the_state_value_averages_to_the_value(task, scenario):
    ref = tg.make_reference(task)
    env, params = REGISTRY[task].make_env(), ref.params(scenario)
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)

    rows = certified.values_at(task, ref, states, obs, 0, scenario, episodes=4, seed=5)
    v = certified.value(task, ref, scenario, method="mc", episodes=256, seed=6)

    means = np.array([r.mean for r in rows])
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
