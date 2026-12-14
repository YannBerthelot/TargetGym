"""State values on the 2D airliner tasks (lens program, 2026-12-07, lens 2.4).

Contract (docs/certified-evaluation.md, "The value of a state"): averaged over
reset states at t = 0, ``value_at`` is ``value``, the reference's expected
cost on the design model, within their combined error. tests/certified/
test_value_at.py holds cstr and hvac to it; these are plane, with its end
energy charged both ways, and plane_energy and plane_sine, whose references
are their shipped experts.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY


@pytest.mark.medium
@pytest.mark.parametrize("task", ["plane", "plane_energy", "plane_sine"])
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
