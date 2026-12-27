"""An antithetic twin sees one consistent noise path, its reset reading included.

Contract (``certified.mirrored``, docs/certified-evaluation.md, "Two
refinements"): under ``"+anti"`` the twin runs the episode again with every
normal step draw mirrored, so the twin is an episode of the same law as the
original. A reading the plant holds between samples keeps one noise draw for
its whole sample period (``base._noisy`` keys the draw by the update index).
The reset's observation is the first reading of that period, so the twin must
show the mirrored draw there too: otherwise its held analyser reads ``+eps`` at
``t = 0`` and ``-eps`` at ``t = 1``, a path no episode of the plant has.

Oracle: on distillation an analyser (obs channels 0 and 1, sampled every 5
steps) reads the same value at ``t = 0`` and ``t = 1`` in any episode of the
plant. A policy that changes its move only when that reading changes between
the two steps therefore scores exactly as one that never reacts, in both
rollouts of every pair. Both run as two members of one population, in one
compiled program, so equal means equal to the bit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym import certified

TASK, SCENARIO = "distillation", "normal"


def _watching(ref):
    """The reference, but with its move halved at step 1 when ``theta`` is 1
    and an analyser reading differs from the one at the reset."""

    def reset(theta):
        return ref.reset(), jnp.int32(0), jnp.zeros(2)

    def step(theta, memory, obs):
        inner, k, first = memory
        first = jnp.where(k == 0, obs[:2], first)
        changed = (k == 1) & jnp.any(obs[:2] != first)
        action, inner = ref.step(inner, obs)
        action = action * (1.0 - 0.5 * theta * changed)
        return action, (inner, k + 1, first)

    return certified.Policy(step, reset)


@pytest.mark.medium
def test_a_held_reading_holds_from_the_reset_in_both_rollouts_of_a_pair():
    ref = tg.make_reference(TASK)
    ev = certified.Evaluator(
        TASK, _watching(ref), jnp.zeros(2, jnp.float32), scenarios=[SCENARIO],
        method="rqmc+anti", episodes=8, replicates=4, population=2,
    )  # fmt: skip
    blind, watching = ev(jnp.array([0.0, 1.0], jnp.float32), seed=0)
    a = blind["scenarios"][SCENARIO]
    b = watching["scenarios"][SCENARIO]
    np.testing.assert_array_equal(np.asarray(b.blocks), np.asarray(a.blocks))
