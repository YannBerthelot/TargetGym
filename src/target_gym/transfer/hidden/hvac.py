"""hvac's documented deviation: the heat pump's capacity moves with its
temperatures.

The design model gives the heat source one size whatever the water it makes
(hvac/PHYSICS.md, section 7). A brine-to-water heat pump's output rises with
its brine and falls with its supply: Dimplex's SI 90TU gives 45.5 kW at
B0/W35, 42.5 at B0/W45, 40.9 at B0/W55 and 37.3 at B-5/W45 on its first
compressor (EN 14511 data sheet, p. 1). Here the source's size is
``source_capacity`` at B0/W35, the rating point the task's brine sits at,
times ``1 + brine_slope T_brine + supply_slope (35 - T_supply)``, with
``T_supply`` the water the plant made the step before (15 min). The data
sheet's slopes, 5.2 kW over 5 K of brine and 3.0 kW over W35 to W45, both on
the 45.5 kW rating, put B-5/W45 at 37.3 kW, as it reads.
"""

from flax import struct

from target_gym.hvac.env import HVACParams
from target_gym.hvac.env_jax import BuildingHVAC

#: The rating point's supply (C): EN 14511's W35, where ``source_capacity``
#: holds.
RATED_SUPPLY = 35.0


@struct.dataclass
class CapacityParams(HVACParams):
    #: Capacity gained per kelvin of brine above B0, a fraction of the rating.
    capacity_brine_slope: float = 0.0
    #: Capacity gained per kelvin of supply below W35, a fraction of the
    #: rating (lost above it). Both 0 is the design model's fixed size.
    capacity_supply_slope: float = 0.0


class CapacityHVAC(BuildingHVAC):
    """``hvac`` whose heat source follows its data sheet's temperatures; the
    same observation, action and score."""

    @property
    def default_params(self) -> CapacityParams:
        return CapacityParams()

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        factor = (
            1.0
            + p.capacity_brine_slope * p.T_brine
            + p.capacity_supply_slope * (RATED_SUPPLY - state.T_supply)
        )
        # At slopes 0 the factor is exactly 1: the design model's size.
        size = p.source_capacity * factor
        return super().step_env(key, state, action, p.replace(source_capacity=size))
