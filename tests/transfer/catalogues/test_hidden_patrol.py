"""patrol's and patrol_range_bearing's hidden deviation: the air carries the
lead's wake.

Contract (patrol/PHYSICS.md, the wake: "What it leaves out: ... the gust
carrying the pair"): the design model leaves the lead's wake on its track,
since under a second old it has had little time to move (``wake_drift`` 0).
The hidden plant carries it with the air the lead left it in, a share
``wake_carried`` of Taylor's frozen field, which ``wake_surf`` flies whole
(``wake_drift`` 1). So a hidden plant carrying share s is the design model with
``wake_drift`` s, step for step; at 0 it is the design model bit for bit.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.patrol import (
    CarriedWakeParams,
    CarriedWakePatrol,
    CarriedWakeRangeBearing,
)

HIDDEN = {"patrol": CarriedWakePatrol, "patrol_range_bearing": CarriedWakeRangeBearing}


def _actions(n):
    return jax.random.uniform(jax.random.PRNGKey(1), (n, 3), minval=-0.3, maxval=0.3)


@pytest.mark.parametrize("task", sorted(HIDDEN))
@pytest.mark.parametrize("traced", [True, False])
def test_no_carry_is_the_design_model_bit_for_bit(same_as_design, task, traced):
    design, params = tg.make(task)
    hidden = widen(params, CarriedWakeParams)
    same_as_design(design, params, HIDDEN[task](), hidden, _actions(6), traced)


@pytest.mark.parametrize("task", sorted(HIDDEN))
@pytest.mark.parametrize("share", [0.5, 1.0])
def test_a_carried_wake_is_the_design_model_with_its_drift(same_as_design, task, share):
    design, params = tg.make(task)
    hidden = widen(params, CarriedWakeParams, wake_carried=share)
    drifting = params.replace(wake_drift=share)
    same_as_design(design, drifting, HIDDEN[task](), hidden, _actions(6), True)


def test_the_carry_moves_the_wake():
    # Guards the test above against a carry that does nothing: after a few
    # steps of the lead's gusts, the carried wake's samples are elsewhere.
    _, params = tg.make("patrol")
    env, key = CarriedWakePatrol(), jax.random.PRNGKey(4)

    def wake_after(share):
        p = widen(params, CarriedWakeParams, wake_carried=share)
        _, state = env.reset_env(key, p)
        for action in _actions(5):
            _, state, *_ = env.step_env(key, state, action, p)
        return np.asarray(state.wake_history)

    assert np.abs(wake_after(1.0) - wake_after(0.0)).max() > 1e-3
