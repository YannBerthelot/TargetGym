"""reactor's documented deviation D7: the boronmeter's scatter.

The design model's boronmeter reads 20 min late but exact (reactor/PHYSICS.md,
D7). Areva's patent gives the on-line meter a noise "of the order of 7%"
[S12, US 8,489,338]. Here observation 7 carries that scatter, relative to the
reading, with a fresh draw each control step.

The draw is made in ``step_env``, from the episode's ``sensor_key`` (the reset
key folded with a constant) and the step, and carried in the state for
``get_obs``. So a reset makes exactly the design model's random draws (the
evaluator pairs episodes on them) and reads the meter exact, and a step needs
no step key.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

from target_gym.reactor.env import ReactorParams, ReactorState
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


@struct.dataclass
class BoronMeterState(ReactorState):
    #: The standard normal draw on the reading this state reports; 0 at a
    #: reset. Hidden: it only scales observation 7.
    boron_meter_draw: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros((), jnp.float32), kw_only=True
    )


class BoronMeterReactor(Reactor):
    """``reactor`` with a scattering boronmeter; the same observation, action
    and score."""

    @property
    def default_params(self) -> BoronMeterParams:
        return BoronMeterParams()

    def reset_env(self, key, params=None):
        obs, state = super().reset_env(key, params)
        kept = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
        return obs, BoronMeterState(**kept)

    def step_env(self, key, state, action, params=None):
        meter = jax.random.fold_in(state.sensor_key, _SALT)
        draw = jax.random.normal(jax.random.fold_in(meter, state.time + 1), ())
        return super().step_env(
            key, state.replace(boron_meter_draw=draw), action, params
        )

    def get_obs(self, state, params=None):
        params = self.default_params if params is None else params
        obs = super().get_obs(state, params)
        # The reset hands the design state in before it carries the meter.
        draw = state.boron_meter_draw if isinstance(state, BoronMeterState) else 0.0
        # At 0 the factor is exactly 1, so the reading is the design model's.
        return obs.at[BORON].multiply(1.0 + params.boron_meter_noise * draw)


# The plant with no instrument in the way (``base.true_obs``) stays the design
# model's: the scatter is the meter's, not the core's.
BoronMeterReactor.get_obs.__wrapped__ = Reactor.get_obs.__wrapped__
