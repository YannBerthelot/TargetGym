"""The 2D aircraft's actuators start where the plant is (``base.canonical_reset``:
"``initial_action(state, params)`` starts its actuator where the plant is").

The reset puts the aircraft established, in trim (plane/PHYSICS.md, Amendment 2,
rule 17), so the action that holds it there is its trim (``trim_action``). A
hidden plant's actuator operators start their memory from ``actuator_held``
(``transfer.plants``): at zeros, a throttle lag opened every episode climbing
from mid-lever to trim (aircraft probes, 2026-12-05).
"""

import jax
import numpy as np
import pytest

import target_gym as tg


@pytest.mark.parametrize("task", ["plane", "plane_energy"])
def test_the_actuators_start_at_the_trim_the_reset_flies(task):
    env, params = tg.make(task)
    _, state = env.reset_env(jax.random.PRNGKey(7), params)
    np.testing.assert_allclose(
        np.asarray(state.actuator_held),
        np.asarray(env.trim_action(state, params)),
        rtol=1e-6,
    )
