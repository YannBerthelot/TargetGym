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


def test_copies_yet_to_swing_keep_the_reset_laws_spread_of_onsets():
    # Contract (the gas_lean seed 200 trace of 2026-12-11, notes
    # glass-gas-swing-trace-2026-12-10.md): a copy whose gas swing has not started ran
    # as it would under any later onset, so no reading tells that onset. Its posterior
    # is the reset law, uniform over ``pull_change_window_h``, cut to the hours not yet
    # passed, and after each resample the copies yet to swing keep that spread.
    # Resampled and jittered alone they collapsed onto a few onsets: on gas_lean seed
    # 200 every copy's onset lay past 62 h at 46 h, and the swing at 47.8 h went into
    # the gas walk. Here no copy can have started (13 h of steps; the window opens at
    # 24 h), so at each resample the onsets are uniform on the window: they span over
    # half of it, and their mean over all resamples is the window's middle (64 copies,
    # at least 5 resamples: the mean's sd is under 1.2 h; 5 h allowed).
    n = 64
    env = SPEC.make_env()
    p = SPEC.make_test_params(gas_swing=-GAS_STEP)
    lo, hi = p.pull_change_window_h
    filt = O.ReadingsFilter(env, p, n)
    key = jax.random.PRNGKey(3)
    y, state = env.reset_env(key, p)
    carry = filt.start(O.OWN, y, jnp.float32(O.NEVER))
    action = E.to_action(jnp.float32(0.47), p)
    step = jax.jit(env.step_env)
    at_resamples = []
    for t in range(400):
        y, state, *_ = step(jax.random.fold_in(key, t), state, action, p)
        carry, count = filt.step(carry, action, y, jnp.float32(O.NEVER))
        if float(count) < n / 2:
            at_resamples.append(np.asarray(carry[0].events[:, 1]))
    assert len(at_resamples) >= 5  # the premise: the copies were resampled
    spans = [o.max() - o.min() for o in at_resamples]
    assert min(spans) >= (hi - lo) / 2
    assert abs(np.mean(at_resamples) - (lo + hi) / 2) <= 5.0


def test_a_resample_keeps_a_started_swing_started_and_redraws_one_to_come():
    # Contract (as above): after a resample a copy whose swing has started keeps an
    # onset in the hours passed, inside the window, as its walk was weighed with the
    # swing on; a copy whose swing is yet to come takes an onset uniform over the hours
    # left in the window. 256 copies at 60 h, their onsets spread evenly over the
    # window (24 to 96 h): half started, half to come (128 uniform draws over 36 h: the
    # mean's sd is 0.92 h; 3.5 h allowed).
    n, now = 256, 60.0
    env = SPEC.make_env()
    p = SPEC.make_test_params(gas_swing=-GAS_STEP)
    lo, hi = p.pull_change_window_h
    states = jax.vmap(lambda k: env.reset_env(k, p)[1])(
        jax.random.split(jax.random.PRNGKey(5), n)
    )
    onsets = jnp.linspace(lo, hi, n, dtype=jnp.float32)
    states = states.replace(
        time=jnp.full(n, round(now * 3600.0 / p.delta_t), states.time.dtype),
        events=states.events.at[:, 1].set(onsets),
        event_until=states.event_until.at[:, 1].set(onsets + p.event_hold_h),
    )
    out = np.asarray(O.roughened(states, jax.random.PRNGKey(6), n, p).events[:, 1])
    started = np.asarray(onsets) <= now
    assert np.all(out[started] <= now) and np.all(out[started] >= lo)
    to_come = out[~started]
    assert np.all(to_come > now) and np.all(to_come <= hi)
    assert to_come.max() - to_come.min() >= (hi - now) / 2
    assert abs(to_come.mean() - (now + hi) / 2) <= 3.5
