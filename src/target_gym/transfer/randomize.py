"""Domain randomisation on the dev split's catalogue (audit item s2r-15,
2026-12-25): train on as many plants as you like, spread as the dev plants
are, while the test plants stay held out.

``randomized(task, level)`` returns a plant environment and ``sample(key)``,
which draws a fresh plant's params inside ``jax.jit`` and ``jax.vmap``: the
dev split's entries, each at ``level`` on a uniform drawn from ``key``, by
the dev plants' law (``Entry.value``). The eight dev plants stay a fixed set
to develop and choose on, and an error class only the test split carries is
never drawn.

Not hashed into any fingerprint.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from target_gym.transfer.plants import LEVELS, _realised, entries, make_plant


class Randomized(NamedTuple):
    """``env``, the plant environment every sample runs on; ``sample(key)``,
    a fresh plant's params; ``draws``, the uniforms a sample draws, by name
    (entries naming one ``draw`` share one)."""

    env: Any
    sample: Callable[[jax.Array], Any]
    draws: tuple[str, ...]


def randomized(task: str, level: int = 1, *, params=None) -> Randomized:
    """Plants of ``task`` drawn at ``level`` from the dev split's entries.

    ``sample(key)`` gives a plant's params: each entry's uniform ``u`` from
    ``key`` (folded with the draw's name), its value as a dev plant's for
    that ``u``, a field moved by it and an integer field rounded, all inside
    ``jax.jit`` and ``jax.vmap``. ``env`` runs any sample, as it runs the dev
    plants: ``jax.vmap(sample)(keys)`` gives a batch of plants for a batch
    of environments. ``params`` is the design configuration the plants
    perturb, by default the scored one (``tg.make``), else a scenario's,
    as in ``make_plant``.
    """
    if level not in LEVELS:
        raise ValueError(f"level {level} not in {LEVELS}")
    env, design = make_plant(task, "dev", 0, 0, params=params)
    carried = entries(task, "dev")
    by_entry = {e.name: e.draw or e.name for e in carried}
    draws = tuple(sorted(set(by_entry.values())))
    salts = {d: zlib.crc32(d.encode()) & 0x7FFFFFFF for d in draws}

    def sample(key):
        u = {
            d: jax.random.uniform(jax.random.fold_in(key, salts[d]), (), jnp.float32)
            for d in draws
        }
        return _realised(design, carried, level, {n: u[d] for n, d in by_entry.items()})

    return Randomized(env, sample, draws)
