"""patrol's and patrol_range_bearing's documented deviation: the air carries
the lead's wake.

The design model leaves the lead's wake on the lead's track (patrol/PHYSICS.md,
the wake: "What it leaves out: ... the gust carrying the pair"), since at 3 to
5 spans in trail it is under a second old. A real wake moves with the air the
lead left it in, as ``wake_surf`` flies it (Taylor's frozen field,
``wake_drift`` 1). Here a share ``wake_carried`` of that drift is drawn in.
"""

from flax import struct

from target_gym.patrol.env import PatrolParams
from target_gym.patrol.env_jax import PlanePatrol, PlanePatrolRangeBearing
from target_gym.transfer.hidden import pick


@struct.dataclass
class CarriedWakeParams(PatrolParams):
    #: The share of the air's motion the lead's wake takes, 0 to 1. 0 leaves it
    #: on the lead's track, the design model.
    wake_carried: float = 0.0


class _Carried:
    """The wake drift the design model leaves at 0, set to ``wake_carried``."""

    @property
    def default_params(self) -> CarriedWakeParams:
        return CarriedWakeParams(max_steps_in_episode=200)

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        drift = pick(p.wake_carried != 0.0, p.wake_carried, p.wake_drift)
        return super().step_env(key, state, action, p.replace(wake_drift=drift))


class CarriedWakePatrol(_Carried, PlanePatrol):
    """``patrol`` with its lead's wake carried by the air."""


class CarriedWakeRangeBearing(_Carried, PlanePatrolRangeBearing):
    """``patrol_range_bearing`` with its lead's wake carried by the air."""
