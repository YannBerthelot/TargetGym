"""glass_furnace's documented deviation: the crown couple reads the firing reversal.

A regenerative side-port furnace fires from one side's ports, then reverses to the
other's every 20 to 30 min; the design model averages the reversal away (its 25 min
and 40 s gap, glass_furnace/PHYSICS.md, the combustion row) and lists the couples'
"reversal ripple" among its known deviations (number 9). A real crown cycles: in
Balandis and Nizeviciene's furnace the crown's temperature moved through a 25 to 30 C
interval with the flame's periodic changes (Sci. Sintering 43, 2011, pp. 301-302).
Here the crown couple, observation 0, reads ``reversal_ripple`` kelvin about the
design model's reading: down at the start of a full firing cycle (the left ports, then
the right), up half a cycle later, a symmetric triangle over the 50 min. The plant is
not changed, only what the couple reads, and nothing is drawn, so a reset makes
exactly the design model's draws.
"""

import jax.numpy as jnp
from flax import struct

from target_gym.glass_furnace.env_jax import GlassFurnace, GlassFurnaceParams
from target_gym.transfer.hidden import pick

#: Observation 0: the crown couple (K).
CROWN = 0
#: A full firing cycle (s): one reversal of each side, the design's 25 min each.
CYCLE = 2 * 25 * 60.0


@struct.dataclass
class ReversalParams(GlassFurnaceParams):
    #: Half the crown couple's swing over a firing cycle (K). 0 is the design
    #: model's cycle-averaged reading.
    reversal_ripple: float = 0.0


class ReversalGlassFurnace(GlassFurnace):
    """``glass_furnace`` whose crown couple reads the firing reversal's swing; the
    same observation, action and score."""

    @property
    def default_params(self) -> ReversalParams:
        return ReversalParams()

    def get_obs(self, state, params=None):
        p = self.default_params if params is None else params
        obs = super().get_obs(state, p)
        phase = jnp.mod(state.time * p.delta_t, CYCLE) / CYCLE
        swing = 1.0 - 4.0 * jnp.abs(phase - 0.5)  # -1 at a cycle's start, +1 halfway
        rippled = obs.at[CROWN].add(p.reversal_ripple * swing)
        return pick(p.reversal_ripple != 0, rippled, obs)


# The plant with no instrument in the way (``base.true_obs``) stays the design
# model's: the design's crown is the cycle's mean, and the swing is what the couple
# sees of it.
ReversalGlassFurnace.get_obs.__wrapped__ = GlassFurnace.get_obs.__wrapped__
