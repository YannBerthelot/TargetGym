"""The 3D airliner's state values (lens program, 2026-12-07: ``value_at``
works on each task).

Contract (docs/certified-evaluation.md, "The value of a state"): V(s, t) is
the expected remaining scored cost from simulator state ``s`` before step
``t``, plus the remaining edge charge, over the window's length. Averaged over
reset states at t = 0 it is ``value``. The racetrack's window charges and
credits the flight energy it ends with against what it began with
(``plane3d.hold.stored_value``), so both sides carry that charge there; the
expert ends its windows with about the energy it began with, so the charge is
under this test's resolution (dropping it from ``value_at`` passed). Its wind
scenario checks that a scenario's params reach the state's runs as they reach
``value``'s (``value_at`` on the normal scenario's params failed it). The heading, circle and figure-8 run on their frozen
references, their shipped experts.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified
from target_gym.registry import REGISTRY

CASES = [
    ("plane3d_racetrack", "normal"),
    ("plane3d_racetrack", "high_hold_wind"),
    ("plane3d_heading", "normal"),
    ("plane3d_circle", "normal"),
    ("plane3d_figure8", "normal"),
]


@pytest.mark.medium
@pytest.mark.parametrize("task, scenario", CASES)
def test_over_reset_states_a_states_value_averages_to_the_value(task, scenario):
    ref = tg.make_reference(task)
    env, params = REGISTRY[task].make_env(), ref.params(scenario)
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, params)
    rows = certified.values_at(task, ref, states, obs, 0, scenario, episodes=4, seed=5)
    means = np.array([r.mean for r in rows])
    v = certified.value(task, ref, scenario, method="mc", episodes=256, seed=6)
    # Both are means of independent episodes: the reset states' spread over
    # their 64 means, and value's own standard error.
    se = np.hypot(means.std(ddof=1) / np.sqrt(means.size), v.se)
    assert abs(means.mean() - v.mean) < 4 * se
