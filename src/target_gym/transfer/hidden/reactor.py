"""reactor's documented deviation D7: the boronmeter's scatter.

The design model's boronmeter reads 20 min late but exact (reactor/PHYSICS.md,
D7). Areva's patent gives the on-line meter a noise "of the order of 7%"
[S12, US 8,489,338]. Here observation 7 carries that scatter, relative to the
reading, with a fresh draw each control step. The draw comes from the
episode's sensor key, so every policy on one episode meets the same scatter.
"""

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.reactor.env import ReactorParams
from target_gym.reactor.env_jax import Reactor

#: Observation 7: core boron (ppm) as the boronmeter read it 20 min ago.
BORON = 7
#: Salt for the meter's draws, apart from the readings' own streams.
_SALT = 0x424F524E


@struct.dataclass
class BoronMeterParams(ReactorParams):
    #: The meter's scatter, one standard deviation as a fraction of its
    #: reading. 0 is the design model's exact meter.
    boron_meter_noise: float = 0.0


class BoronMeterReactor(Reactor):
    """``reactor`` with a scattering boronmeter; the same observation, action
    and score."""

    @property
    def default_params(self) -> BoronMeterParams:
        return BoronMeterParams()

    def get_obs(self, state, params=None):
        params = self.default_params if params is None else params
        obs = super().get_obs(state, params)
        key = jax.random.fold_in(
            jax.random.fold_in(state.sensor_key, _SALT), state.time
        )
        draw = jax.random.normal(key, (), obs.dtype)
        read = obs[BORON] * (1.0 + params.boron_meter_noise * draw)
        on = params.boron_meter_noise > 0
        return obs.at[BORON].set(jnp.where(on, read, obs[BORON]))


# The plant with no instrument in the way (``base.true_obs``) stays the design
# model's: the scatter is the meter's, not the core's.
BoronMeterReactor.get_obs.__wrapped__ = Reactor.get_obs.__wrapped__
