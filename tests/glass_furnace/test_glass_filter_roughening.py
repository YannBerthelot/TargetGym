"""The observation-only MPC's filter roughens its copies after a resample (2026-12-08),
written before the code.

Contract (the pilot's ruling of 2026-12-08 on the seed-202 trace, notes
glass-seed202-trace-2026-12-08.md; Gordon, Salmond and Smith, IEE Proc. F 140, 1993,
section 4.2): a resample copies the heavy copies over the light ones, so it leaves
duplicates, and with walks that move slowly the cloud collapses onto one history and
stops answering its readings. So after each resample every copy's walks and its gas
swing's onset take a normal jitter of sd K * (their range over the copies) * N^(-1/d),
K = 0.2 and d = 6 (five walks and the onset). A walk the readings tell exactly (the pull
and the silo's supply) has no range, so it takes none.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym.glass_furnace import env_jax as E
from target_gym.glass_furnace import oracle as O
from target_gym.registry import REGISTRY

SPEC = REGISTRY["glass_furnace"]
pytestmark = pytest.mark.medium  # a few hundred steps of the 2D plant and its copies
N = 8  # few copies, so that the weights soon call for a resample


def _first_resample(steps=400):
    """A plant run at the design valve on its own readings, its filter of ``N``
    copies stepped alongside: the filter's carry just after its first resample."""
    env = SPEC.make_env()
    p = SPEC.make_test_params()
    filt = O.ReadingsFilter(env, p, N)
    key = jax.random.PRNGKey(3)
    y, state = env.reset_env(key, p)
    carry = filt.start(O.OWN, y, jnp.float32(O.NEVER))
    action = E.to_action(jnp.float32(0.47), p)
    step = jax.jit(env.step_env)
    for t in range(steps):
        y, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        carry, count = filt.step(carry, action, y, jnp.float32(O.NEVER))
        if float(count) < N / 2:
            return carry
    return None


def test_a_resample_leaves_no_two_copies_alike():
    carry = _first_resample()
    assert carry is not None  # the premise: the weights called for a resample
    states, logw, _ = carry
    assert np.all(np.asarray(logw) == 0.0)  # resampled: the weights start afresh
    walk = np.asarray(states.walk)
    unknown = [E.WALKS.index(w) for w in ("gas", "thickness", "sulfate")]
    for i in unknown:
        assert len(np.unique(walk[:, i])) == N  # the duplicates were moved apart
    onset = np.asarray(states.events[:, 1])
    assert len(np.unique(onset)) == N
    np.testing.assert_allclose(
        np.asarray(states.event_until[:, 1]) - onset, SPEC.make_test_params().event_hold_h,
        rtol=1e-6,
    )  # fmt: skip
    for i in (E.WALKS.index("pull"), E.WALKS.index("cullet")):
        assert len(np.unique(walk[:, i])) == 1  # told by the readings: no jitter
