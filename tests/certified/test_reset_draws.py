"""Which reset draws RQMC places on its points.

Contract (``certified.reset_draws``, ``certified.scripted_reset``): RQMC puts
its Sobol points on the reset's draws that can vary, and holds the inert ones
at 0.5. ``scripted_reset`` throws away the observation ``reset_env`` returns
and reads its own from the state, so a draw that only feeds that discarded
observation cannot change the episode. Such a draw is inert: given a Sobol
dimension it would only push the draws that matter to later, weaker ones
(audit item oracle-17, hvac's eight sensor normals ahead of its weather).

Held as two properties of the reset's state, which is all a scripted reset
passes on:

- every draw marked live moves the state when it moves from 0.1 to 0.9;
- no draw marked inert moves it (so holding it at 0.5 biases nothing).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import certified
from target_gym.registry import get


def _state(env, params, u):
    return certified.scripted_reset(env)(jnp.asarray(u), jax.random.PRNGKey(0), params)[
        1
    ]


def _same(a, b) -> bool:
    return all(
        bool(np.array_equal(np.asarray(x), np.asarray(y)))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


@pytest.mark.medium
@pytest.mark.parametrize("task", ["hvac", "cstr"])
def test_a_reset_draw_is_live_exactly_when_it_moves_the_reset_state(task):
    spec = get(task)
    env, params = spec.make_env(), spec.make_test_params()
    log = certified.reset_draws(env, params)
    width = sum(d["size"] for d in log)
    moves = []
    for d in log:
        lo, hi = np.full(width, 0.5), np.full(width, 0.5)
        lo[d["start"] : d["start"] + d["size"]] = 0.1
        hi[d["start"] : d["start"] + d["size"]] = 0.9
        moves.append(not _same(_state(env, params, lo), _state(env, params, hi)))
    live = [not d["inert"] for d in log]
    assert live == moves, [
        (d["kind"], d["size"], d["inert"], m) for d, m in zip(log, moves)
    ]
