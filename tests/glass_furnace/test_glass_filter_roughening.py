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
from target_gym.glass_furnace.physical_scenarios import GAS_STEP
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


def test_a_roughened_gas_onset_stays_in_the_reset_laws_window():
    # Contract (the gas-swing trace of 2026-12-10, notes
    # glass-gas-swing-trace-2026-12-10.md): the reset law draws the gas swing's onset
    # uniformly in ``pull_change_window_h``, so the posterior has no mass outside it,
    # and a roughened copy's onset stays in it. A jitter sized on the copies' range
    # alone grows that range at each resample while the swing is yet to come, as no
    # reading tells a future onset: on gas_rich seed 201 the copies' onsets ran to
    # 290 h by hour 30 and to 76 000 h by the week's end, so the filter never planned
    # on the swing. Copies stepped as in ``_first_resample``, through several
    # resamples.
    env = SPEC.make_env()
    p = SPEC.make_test_params()
    lo, hi = p.pull_change_window_h
    filt = O.ReadingsFilter(env, p, N)
    key = jax.random.PRNGKey(3)
    y, state = env.reset_env(key, p)
    carry = filt.start(O.OWN, y, jnp.float32(O.NEVER))
    action = E.to_action(jnp.float32(0.47), p)
    step = jax.jit(env.step_env)
    resamples, onsets = 0, []
    for t in range(400):
        y, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        carry, count = filt.step(carry, action, y, jnp.float32(O.NEVER))
        resamples += float(count) < N / 2
        onsets.append(np.asarray(carry[0].events[:, 1]))
    assert resamples >= 5  # the premise: the copies were roughened again and again
    onsets = np.stack(onsets)
    assert onsets.min() >= lo and onsets.max() <= hi


def test_walks_the_readings_barely_tell_stay_near_their_stationary_spread():
    # Contract (the v7 probe of 2026-12-12, gas_rich and gas_lean seed 200): the
    # chromatograph's reading makes the filter resample nearly every step, and a
    # roughening sized on the copies before the resample, far-off copies included,
    # widened a walk the readings barely tell at each resample: by 62 h on gas_rich 200
    # the blanket's thickness walk spread from -1.49 to 4.00 across the copies (its
    # stationary spread is 0.10), one copy's plant went NaN, and every weight with it.
    # The walks' stationary law (``walk_sd``) puts a copy more than 6 spreads out with
    # odds of 2e-9: no copy goes there, at any step. The MPC's 512 copies, two days of
    # the gas_rich scenario at the design valve.
    n = O.PARTICLES
    env = SPEC.make_env()
    p = SPEC.make_test_params(gas_swing=GAS_STEP)
    sd = np.asarray(p.walk_sd)
    filt = O.ReadingsFilter(env, p, n)
    key = jax.random.PRNGKey(3)
    y, state = env.reset_env(key, p)
    carry = filt.start(O.OWN, y, jnp.float32(O.NEVER))
    action = E.to_action(jnp.float32(0.47), p)
    step = jax.jit(env.step_env)
    resamples, worst = 0, 0.0
    for t in range(1440):
        y, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        carry, count = filt.step(carry, action, y, jnp.float32(O.NEVER))
        resamples += float(count) < n / 2
        worst = max(worst, float(np.max(np.abs(np.asarray(carry[0].walk)) / sd)))
    assert resamples >= 500  # the premise: resampled again and again
    assert worst <= 6.0
