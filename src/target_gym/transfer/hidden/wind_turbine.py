"""wind_turbine's documented deviation: the nacelle anemometer's transfer function.

The design model's nacelle anemometer (observation 6) carries the error its
transfer function leaves as white noise, 0.36 m/s (wind_turbine/PHYSICS.md,
Readings; REALITY.md [S6]). A real transfer function is a fit, so its error is
systematic: it under-reads more in high turbulence and shifts with stability
[S6]. Here the anemometer reads ``1 + nacelle_tf_error`` times the design
model's reading. The wind is not changed, only the instrument, and nothing is
drawn, so a reset makes exactly the design model's draws.
"""

from flax import struct

from target_gym.energy.wind_turbine.env import WindTurbineParams
from target_gym.energy.wind_turbine.env_jax import WindTurbine

#: Observation 6: the nacelle anemometer (m/s).
ANEMOMETER = 6


@struct.dataclass
class NacelleTFParams(WindTurbineParams):
    #: The transfer function's error, a fraction of the reading. 0 is the
    #: design model's anemometer.
    nacelle_tf_error: float = 0.0


class NacelleTFWindTurbine(WindTurbine):
    """``wind_turbine`` whose nacelle anemometer misreads by a share of the
    wind; the same observation, action and score."""

    @property
    def default_params(self) -> NacelleTFParams:
        return NacelleTFParams()

    def get_obs(self, state, params=None):
        params = self.default_params if params is None else params
        obs = super().get_obs(state, params)
        # At 0 the factor is exactly 1, so the reading is the design model's.
        return obs.at[ANEMOMETER].multiply(1.0 + params.nacelle_tf_error)


# The plant with no instrument in the way (``base.true_obs``) stays the design
# model's: the error is the anemometer's, not the wind's.
NacelleTFWindTurbine.get_obs.__wrapped__ = WindTurbine.get_obs.__wrapped__
