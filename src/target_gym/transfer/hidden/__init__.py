"""Documented deviations, one module a task: subclasses of the task's
environment that add physics its design model leaves out (its ``PHYSICS.md``
lists them), each with a magnitude whose zero is the design model bit for bit
(``docs/proposals/sim-to-real-0.8.0.md``, section 3). They live outside the
task packages, so no fingerprint hashes them."""

import dataclasses

import jax
import jax.numpy as jnp


def widen(params, cls, **hidden):
    """``params`` (a task's scored params) as ``cls``, the hidden subclass of
    its type, with the ``hidden`` fields set and every other field kept."""
    kept = {f.name: getattr(params, f.name) for f in dataclasses.fields(params)}
    return cls(**kept, **hidden)


def pick(on, deviated, design):
    """``deviated`` where ``on``, else ``design``, leaf by leaf. A ``where``
    returns its operand exactly, so at magnitude 0 the result is the design
    model's to the bit, whatever XLA folds."""
    return jax.tree_util.tree_map(lambda a, b: jnp.where(on, a, b), deviated, design)
