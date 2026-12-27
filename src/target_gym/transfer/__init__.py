"""The sim-to-real transfer track (docs/proposals/sim-to-real-0.8.0.md).

``make_plant(task, split, index, level)`` returns a hidden plant: the task's
spaces and score, with the catalogue's perturbations drawn in.
``evaluate(task, policy, split, level)`` scores a policy over a split's plants.
``randomized(task, level)`` samples fresh plants spread as the dev plants are,
inside ``jax.jit`` and ``jax.vmap``, to train on.
``report`` reads the transfer records: whether one is stale, and the figures
the catalogue pages print.
"""

from target_gym.transfer import report
from target_gym.transfer.perturbations import Entry
from target_gym.transfer.plants import (
    PlantId,
    apply,
    catalogue,
    list_plants,
    make_plant,
    register,
)
from target_gym.transfer.protocol import evaluate, plant
from target_gym.transfer.randomize import randomized

__all__ = [
    "Entry",
    "PlantId",
    "apply",
    "catalogue",
    "evaluate",
    "list_plants",
    "make_plant",
    "plant",
    "randomized",
    "register",
    "report",
]
