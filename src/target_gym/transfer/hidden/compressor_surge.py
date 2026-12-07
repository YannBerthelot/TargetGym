"""compressor_surge's documented deviation D3: the plenum's gas at discharge
temperature.

The design model takes the plenum's speed of sound at suction temperature
(compressor_surge/PHYSICS.md, D3). The plenum holds gas the compressor has just
compressed, at least as warm as isentropic compression leaves it:
``T = T01 (1 + dp / P01)^((gamma - 1) / gamma)``, 23.7 K above suction on the
rated peak. A warmer gas has a faster speed of sound, so the plenum's
compliance ``V_p / a^2`` falls and the Helmholtz frequency rises, about 4 % on
the peak. Here the plenum carries the share ``plenum_heating`` of that rise, at
the header pressure the step starts from; the duct's suction density, the
characteristic and every reading are the design model's.
"""

import jax.numpy as jnp
from flax import struct

from target_gym.compressor_surge.env import CompressorSurgeParams
from target_gym.compressor_surge.env_jax import CompressorSurge


@struct.dataclass
class PlenumParams(CompressorSurgeParams):
    #: The share of the isentropic temperature rise the plenum's gas carries.
    #: 0 is the design model's plenum at suction temperature.
    plenum_heating: float = 0.0


def plenum_temperature(dp, params: PlenumParams):
    """The plenum's gas temperature (K) at header pressure ``dp`` (Pa, gauge)."""
    isentropic = (1.0 + dp / params.P01) ** ((params.gamma - 1.0) / params.gamma)
    return params.T01 * (1.0 + params.plenum_heating * (isentropic - 1.0))


class DischargePlenumCompressor(CompressorSurge):
    """``compressor_surge`` whose plenum holds its gas at discharge temperature;
    the same observation, action and score."""

    @property
    def default_params(self) -> PlenumParams:
        return PlenumParams()

    def step_env(self, key, state, action, params=None):
        p = self.default_params if params is None else params
        # The plenum's term is gamma R T01 / V_p: a temperature T in it is
        # V_p T01 / T in the design's form. A where returns V_p exactly when
        # nothing is heated, whatever XLA folds.
        warm = p.V_p * p.T01 / plenum_temperature(state.dp, p)
        V_p = jnp.where(p.plenum_heating > 0, warm, p.V_p)
        return super().step_env(key, state, action, p.replace(V_p=V_p))
