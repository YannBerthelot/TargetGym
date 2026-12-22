"""boiler_drum's documented deviation: the feedwater's temperature.

The design's feedwater enters at a fixed 240 C (``h_feedwater``, 1.037 MJ/kg;
PHYSICS.md, section 3: ours), where [S1] reads the feedwater temperature as an
input. A unit with its HP heaters isolated runs its economizer inlet 46 F
(25.6 K) colder (Labbe, POWER, 1 Feb 2013, "Energy Control Test Results"). The
hidden boiler is the design boiler with its feedwater ``feedwater_drop`` kelvin
colder, from its reset through every step: ``h_feedwater`` less 4.62 kJ/kg a
kelvin, water's mean heat capacity at 8.5 MPa between 214.4 and 240 C (NIST
Chemistry WebBook: 919.9 and 1038.2 kJ/kg).
"""

from flax import struct

from target_gym.boiler_drum.env import BoilerDrumParams
from target_gym.boiler_drum.env_jax import BoilerDrum

#: J/(kg K): (1038.2 - 919.9) kJ/kg over 25.6 K, NIST's isobar at 8.5 MPa.
CP_FEEDWATER = 4620.0


@struct.dataclass
class ColdFeedParams(BoilerDrumParams):
    #: How much colder than 240 C the feedwater enters (K). 0 is the design
    #: model; ``h - 4620 * 0.0`` is ``h`` to the bit.
    feedwater_drop: float = 0.0


def _fed(params):
    """The design params the hidden boiler runs on: ``h_feedwater`` lowered."""
    return params.replace(
        h_feedwater=params.h_feedwater - CP_FEEDWATER * params.feedwater_drop
    )


class ColdFeedBoiler(BoilerDrum):
    """The design boiler on colder feedwater (module docstring)."""

    @property
    def default_params(self) -> ColdFeedParams:
        return ColdFeedParams()

    def reset_env(self, key, params=None):
        params = self.default_params if params is None else params
        return super().reset_env(key, _fed(params))

    def step_env(self, key, state, action, params=None):
        params = self.default_params if params is None else params
        return super().step_env(key, state, action, _fed(params))
