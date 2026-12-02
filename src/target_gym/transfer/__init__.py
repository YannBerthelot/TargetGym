"""The sim-to-real transfer track (docs/proposals/sim-to-real-0.8.0.md).

``make_plant(task, split, index, level)`` returns a hidden plant: the task's
spaces and score, with the catalogue's perturbations drawn in.
``evaluate(task, policy, split, level)`` scores a policy over a split's plants.
"""

from target_gym.transfer.perturbations import Entry
from target_gym.transfer.plants import (
    PlantId,
    catalogue,
    list_plants,
    make_plant,
    register,
)

__all__ = ["Entry", "PlantId", "catalogue", "list_plants", "make_plant", "register"]
