"""battery's documented deviation: capacity fade.

The design's cells hold their nameplate 280 Ah for life (PHYSICS.md, section
8: "No capacity fade"). Fielded lithium units lose capacity:
- a 50 MW-class system's median bank fell from 99.8 % to 95.4 % state of
  health in two years (Mun, Noh and Lee, Energies 18 (2025) 5640, section 3.3);
- home storage loses 2 to 3 points of usable capacity a year (Figgener et al.,
  Nature Energy 9 (2024) 1438);
- one Tier-1 supply contract puts end of life at 65 % state of health (Jehle,
  pv magazine USA, 13 Nov 2026).

The hidden unit's cells hold ``capacity_fade`` points (%) less of their
nameplate, from its reset through every step, and the unit's energy goes down
with them. It has as many cells as before, so each still carries its share of
the power. Its BMS knows the faded capacity. The catalogue stops at 25 points:
a unit holding the task's contract both ways needs 71 % of nameplate (the
reset's margin, the response volume over the capacity, on each side).
"""

from flax import struct

from target_gym.energy.battery.env import BatteryParams
from target_gym.energy.battery.env_jax import GridBattery


@struct.dataclass
class FadeParams(BatteryParams):
    #: Points of nameplate capacity lost (%). 0 is the design model, since
    #: ``x * (1.0 - 0.0 / 100.0)`` is ``x`` to the bit.
    capacity_fade: float = 0.0


def _faded(params):
    """The design params the hidden unit runs on: its capacity faded."""
    kept = 1.0 - params.capacity_fade / 100.0
    return params.replace(
        energy_capacity=params.energy_capacity * kept,
        cell_capacity_Ah=params.cell_capacity_Ah * kept,
    )


class FadedBattery(GridBattery):
    """The design unit with its capacity faded (module docstring)."""

    @property
    def default_params(self) -> FadeParams:
        return FadeParams()

    def reset_env(self, key, params=None):
        params = self.default_params if params is None else params
        return super().reset_env(key, _faded(params))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        return super().step_env(key, state, action, _faded(params))
