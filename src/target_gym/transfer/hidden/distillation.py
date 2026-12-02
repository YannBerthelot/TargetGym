"""distillation's documented deviation D1: tray temperature with column pressure.

The design model's tray temperature is an exact function of composition at one
pressure (distillation/PHYSICS.md, D1); on a real column it "significantly"
moves with pressure and needs a correction [D3]. Here the column runs
``pressure_offset`` (a fraction) off the pressure its tray curve was set at, as
a column floats with its cooling water over the seasons, and the stage-15 tray
(observation 6) sits at ``T (1 + offset) ** PRESSURE_EXPONENT``. The pressure is
not observed (PHYSICS.md, D2). Compositions are left at the design model's: D1
names the temperature.
"""

import math

import jax.numpy as jnp
from flax import struct

from target_gym.pc_gym.distillation.env import DistillationParams
from target_gym.pc_gym.distillation.env_jax import DistillationColumn

#: Observation 6: the stage-15 tray temperature (K).
TRAY = 6


def _kelvin(fahrenheit):
    return (fahrenheit - 32.0) * 5.0 / 9.0 + 273.15


#: d ln T / d ln P, from the only measured pair opened: a de-ethanizer's
#: bottoms tray read 191.7 F at 400 psia and 195.1 F at 440 psia (Linsley, Oil
#: & Gas Journal, 24 March 1997). 0.0546.
PRESSURE_EXPONENT = math.log(_kelvin(195.1) / _kelvin(191.7)) / math.log(440 / 400)


@struct.dataclass
class PressureParams(DistillationParams):
    #: Column pressure off the pressure the tray curve was set at, a fraction
    #: of it. 0 is the design model's constant pressure.
    pressure_offset: float = 0.0


def _at_pressure(obs, params):
    moved = obs[TRAY] * (1.0 + params.pressure_offset) ** PRESSURE_EXPONENT
    return obs.at[TRAY].set(jnp.where(params.pressure_offset != 0, moved, obs[TRAY]))


class PressureColumn(DistillationColumn):
    """``distillation`` at a column pressure off its design; the same
    observation, action and score."""

    @property
    def default_params(self) -> PressureParams:
        return PressureParams()

    def get_obs(self, state, params=None):
        params = self.default_params if params is None else params
        return _at_pressure(super().get_obs(state, params), params)


def _true_obs(env, state, params=None):
    """The plant with no instrument in the way (``base.true_obs``): the tray's
    temperature moves with the pressure, so this carries it too."""
    params = env.default_params if params is None else params
    raw = DistillationColumn.get_obs.__wrapped__(env, state, params)
    return _at_pressure(raw, params)


PressureColumn.get_obs.__wrapped__ = _true_obs
