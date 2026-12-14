"""glass_furnace's hidden deviation, the crown couple's firing-reversal swing.

Contract (glass_furnace/PHYSICS.md, known deviation 9 and the combustion row: a
side-port furnace reverses its firing every 25 min, which the design model
averages; Balandis and Nizeviciene 2011: the crown cycles through 25 to 30 C):
the crown couple, observation 0, reads ``reversal_ripple`` kelvin about the
design model's reading, a swing that repeats each full firing cycle, the left
ports then the right (50 min), between -ripple and +ripple, and averages to
nothing over a cycle. Every other observation and the plant itself
(``base.true_obs``) are the design model's. At 0 the plant is the design model bit
for bit.
"""

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.base import true_obs
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.glass_furnace import (
    CROWN,
    ReversalGlassFurnace,
    ReversalParams,
)

RIPPLE = 15.0  # K: half of the source's 30 C swing
CYCLE_STEPS = 25  # 2 x 25 min of firing in 120 s steps
# float32 near 1830 K: an ulp is 1.2e-4 K, and a reading is a sum of three terms.
ULP_TOL = 1e-3


@pytest.mark.parametrize("traced", [True, False])
def test_no_swing_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("glass_furnace")
    # Sized from the action space, four since the levers (owner, 2026-12-08).
    size = design.action_space(params).shape
    actions = jax.random.uniform(jax.random.PRNGKey(1), (6, *size), minval=-1, maxval=1)
    hidden = widen(params, ReversalParams)
    same_as_design(design, params, ReversalGlassFurnace(), hidden, actions, traced)


@pytest.fixture(scope="module")
def two_cycles():
    """The design model and the swinging plant on the same keys and a held valve,
    for two full firing cycles: each step's observation, and the plant's own."""
    design, params = tg.make("glass_furnace")
    hidden, wide = ReversalGlassFurnace(), widen(params, ReversalParams)
    wide = wide.replace(reversal_ripple=RIPPLE)
    # Sized from the action space (owner, 2026-12-08).
    action = np.zeros(design.action_space(params).shape, np.float32)

    def run(env, p):
        key = jax.random.PRNGKey(4)
        obs, state = env.reset_env(key, p)

        def body(state, i):
            obs, state, *_ = env.step_env(jax.random.fold_in(key, i), state, action, p)
            return state, (obs, true_obs(env, state, p))

        return jax.lax.scan(body, state, np.arange(2 * CYCLE_STEPS))[1]

    def numbers(env, p):
        return tuple(np.asarray(x) for x in jax.jit(lambda: run(env, p))())

    return numbers(design, params), numbers(hidden, wide)


def test_only_the_crown_reading_moves(two_cycles):
    (seen, plant), (seen_h, plant_h) = two_cycles
    others = [c for c in range(seen.shape[1]) if c != CROWN]
    np.testing.assert_array_equal(seen_h[:, others], seen[:, others])
    np.testing.assert_array_equal(plant_h, plant)


def test_the_crown_swings_by_the_ripple_each_full_cycle(two_cycles):
    (seen, _), (seen_h, _) = two_cycles
    swing = seen_h[:, CROWN].astype(np.float64) - seen[:, CROWN]
    assert np.all(np.abs(swing) <= RIPPLE + ULP_TOL)
    # It repeats after a full cycle, and spans most of the band within one: 25
    # samples of a 50 min cycle come within one step (120 s of 1500 s) of each end.
    np.testing.assert_allclose(swing[CYCLE_STEPS:], swing[:CYCLE_STEPS], atol=ULP_TOL)
    assert np.ptp(swing[:CYCLE_STEPS]) >= 2 * RIPPLE * (1 - 120 / 1500) - ULP_TOL
    # Averaged over a cycle it reads nothing extra (a symmetric swing).
    assert abs(swing[:CYCLE_STEPS].mean()) < 0.05 * RIPPLE
    # Down as a cycle starts (the reading after step 25 is at 3000 s) and up half a
    # cycle later (after steps 12 and 13, at 1440 and 1560 s, a step from 1500 s).
    np.testing.assert_allclose(swing[CYCLE_STEPS - 1], -RIPPLE, atol=ULP_TOL)
    assert min(swing[11], swing[12]) >= RIPPLE * (1 - 4 * 60 / 3000) - ULP_TOL
