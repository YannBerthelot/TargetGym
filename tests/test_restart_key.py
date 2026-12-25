"""``base.restart_key``: the key a trip at step ``time`` restarts the plant from.

Contract (``restart_key``'s docstring and the ``_RESTART`` comment in base.py):
- it is a pure function of the episode key and the step, so a run reproduces;
- each step gives a different restart key, so trips under one rollout key do
  not replay one restart;
- it is never the key a plant draws a step's noise from,
  ``fold_in(key, state.time)``, for any step.
"""

import jax
import numpy as np

from target_gym.base import restart_key

KEY = jax.random.PRNGKey(7)
STEPS = range(0, 64)


def _data(key):
    return tuple(np.asarray(jax.random.key_data(key)).ravel().tolist())


def test_the_same_key_and_step_give_the_same_restart_key():
    assert _data(restart_key(KEY, 12)) == _data(restart_key(KEY, 12))


def test_each_step_restarts_from_a_key_of_its_own():
    keys = {_data(restart_key(KEY, t)) for t in STEPS}
    assert len(keys) == len(STEPS)


def test_a_restart_key_is_never_a_step_noise_key():
    noise = {_data(jax.random.fold_in(KEY, t)) for t in STEPS}
    restarts = {_data(restart_key(KEY, t)) for t in STEPS}
    assert not noise & restarts
