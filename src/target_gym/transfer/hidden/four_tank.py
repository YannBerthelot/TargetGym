"""four_tank's documented deviation D2: the pumps' gains move with the
operating point.

The design's pumps deliver ``k v`` at once, with Johansson's gains at the
non-minimum phase point P+, 3.14 and 3.29 cm^3/(V s) [S1]. The same rig was
identified at 3.33 and 3.35 at its other operating point P- [S1, Table 2, as
reproduced in arXiv 2304.04763]: the gain varies with the operating point
(PHYSICS.md, D2). The hidden rig's gains sit ``pump_gain_shift`` of the way
from P+'s to P-'s, from its reset through every step.
"""

from flax import struct

from target_gym.pc_gym.four_tank.env import FourTankParams
from target_gym.pc_gym.four_tank.env_jax import FourTank

#: Johansson's gains at P- (m^3/s per V) [S1: 3.33, 3.35 cm^3/(V s)].
K_MINUS = (3.33e-6, 3.35e-6)


@struct.dataclass
class PumpGainParams(FourTankParams):
    #: The share of the way from the P+ gains to the P- gains. 0 is the design
    #: model; ``k + 0.0 * d`` is ``k`` to the bit.
    pump_gain_shift: float = 0.0


def _pumped(params):
    """The design params the hidden rig runs on: its pump gains moved."""
    s = params.pump_gain_shift
    return params.replace(
        k1=params.k1 + s * (K_MINUS[0] - params.k1),
        k2=params.k2 + s * (K_MINUS[1] - params.k2),
    )


class PumpGainFourTank(FourTank):
    """The design rig with its pump gains moved (module docstring)."""

    @property
    def default_params(self) -> PumpGainParams:
        return PumpGainParams()

    def reset_env(self, key, params=None):
        params = self.default_params if params is None else params
        return super().reset_env(key, _pumped(params))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        return super().step_env(key, state, action, _pumped(params))
