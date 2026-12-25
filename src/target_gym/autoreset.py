"""gymnax's ``step``, with its auto-reset computed only when an episode ends.

gymnax's ``Environment.step`` draws a fresh ``reset_env`` on every step and
keeps it where the episode ended. Under ``vmap`` that is a reset for every
environment of the batch on every step, though episodes end once every few
hundred steps or more: about half a step's time on the aircraft
(docs/performance.md, "The auto-reset").

:func:`step` returns the same values from the same ``step_env`` and
``reset_env``, on the same keys. Unbatched, the reset sits in a ``lax.cond``
on the episode's end. Under ``vmap`` a batching rule runs the reset for the
whole batch, and keeps it where an episode ended, only on a step where some
episode of the batch ended; on the other steps the step's own state passes
through untouched. (``vmap`` of a plain ``lax.cond`` runs both branches.)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax


def _select(pred, fresh, kept):
    return jax.tree.map(lambda x, y: lax.select(pred, x, y), fresh, kept)


def lazy_select(pred, fn, kept, *args):
    """``fn(*args)`` where ``pred``, else ``kept``: ``fn``'s output has
    ``kept``'s structure.

    Unbatched it is a ``lax.cond``. Under ``vmap`` (``vmap`` of a plain cond
    runs both branches) ``fn`` runs for the whole batch, and is kept where
    ``pred``, only if ``pred`` holds somewhere in the batch; otherwise ``kept``
    passes through untouched.
    """

    @jax.custom_batching.custom_vmap
    def chosen(pred, kept, args):
        return lax.cond(pred, lambda: fn(*args), lambda: kept)

    @chosen.def_vmap
    def batched(axis_size, in_batched, pred, kept, args):
        def full(x, batched):
            return x if batched else jnp.broadcast_to(x, (axis_size, *jnp.shape(x)))

        pred = full(pred, in_batched[0])
        kept = jax.tree.map(full, kept, in_batched[1])
        axes = jax.tree.map(lambda b: 0 if b else None, in_batched[2])

        def fresh():
            if any(jax.tree.leaves(in_batched[2])):
                out = jax.vmap(fn, in_axes=axes)(*args)
            else:  # the same output for every member of the batch
                out = jax.tree.map(lambda x: full(x, False), fn(*args))
            return jax.vmap(_select)(pred, out, kept)

        out = lax.cond(jnp.any(pred), fresh, lambda: kept)
        return out, jax.tree.map(lambda _: True, out)

    return chosen(pred, kept, args)


def step(env, key, state, action, params=None):
    """gymnax's ``Environment.step`` for ``env``: ``(obs, state, reward,
    terminated, truncated, info)``, the episode reset where it ended, and
    ``info`` given ``terminated``, ``truncated`` and ``final_observation``."""
    if params is None:
        params = env.default_params
    key_step, key_reset = jax.random.split(key)
    obs_st, state_st, reward, terminated, info = env.step_env(
        key_step, state, action, params
    )
    truncated = env.is_truncated(state_st, params)
    done = jnp.logical_or(terminated, truncated)
    obs, state = lazy_select(done, env.reset_env, (obs_st, state_st), key_reset, params)
    info = {
        **info,
        "terminated": terminated,
        "truncated": truncated,
        "final_observation": obs_st,
    }
    return obs, state, reward, terminated, truncated, info
