"""plane3d_racetrack's hidden plant: the hold's limits read on indicated values.

The crew flies the level and the speed on what the altimeter and the airspeed
indicator show, and ATC judges the level on the transponder's report of the
same altimetry; the engines burn on the aircraft's true state (owner,
2026-12-06, "Bands on indicated values"). On the design model the indicated and
the true values differ only by the readings' noise. Here an altimeter error and
an airspeed error, drawn per plant (``transfer.catalogues.plane3d_racetrack``),
reach the observation and the limits alike: the level band reads the indicated
height, the holding cap the indicated speed's CAS; the path and track bands
read the GNSS, and the fuel the true state. The aircraft starts established
where its altimeter shows the level (``OnIndicatedLevel``): starting on the true
level, an episode opened up to 21 m off what the crew sees, and with the static
port's delay near its top the reference's climb back cost 61 % on one plant
(the transfer record, 2026-12-08). At no error the plant is the design model
bit for bit.
"""

import jax
import jax.numpy as jnp
from flax import struct

from target_gym import reward as R
from target_gym.plane3d import hold
from target_gym.plane3d.env import PlaneParams3D, check_is_terminal_3d
from target_gym.plane3d.env_jax import Plane3DRacetrack
from target_gym.transfer.hidden import pick, widen


@struct.dataclass
class IndicatedParams(PlaneParams3D):
    #: Indicated less true height, m.
    altimeter_error: float = 0.0
    #: Indicated over true airspeed, less 1.
    airspeed_error: float = 0.0
    #: The airspeed reading's drift, m/s a second since the window began.
    airspeed_drift: float = 0.0


def _drift(state, params):
    """The airspeed reading's drift so far, m/s."""
    return params.airspeed_drift * state.time * params.delta_t


def _indicated(state, params):
    """``state`` as the instruments show it: ``altimeter_error`` higher, its
    airspeed ``1 + airspeed_error`` times the true one plus the drift so far,
    the wind as it is (the rule agreed with the aircraft session: the limits
    read the true value with the bias and the drift, not the noise or delay)."""
    wx, wy, wz = (
        params.wind_x + state.gust_x,
        params.wind_y + state.gust_y,
        params.wind_z + state.gust_z,
    )
    air = jnp.sqrt(
        (state.x_dot - wx) ** 2 + (state.y_dot - wy) ** 2 + (state.z_dot - wz) ** 2
    )
    k = 1.0 + params.airspeed_error + _drift(state, params) / jnp.maximum(air, 1.0)
    return state.replace(
        z=state.z + params.altimeter_error,
        x_dot=wx + k * (state.x_dot - wx),
        y_dot=wy + k * (state.y_dot - wy),
        z_dot=wz + k * (state.z_dot - wz),
    )


class OnIndicatedLevel:
    """Mixin for a 3D task's env class: the aircraft starts established where
    its altimeter shows the level, ``altimeter_error`` below it, as a crew
    flying the level on the altimeter is."""

    def _established(self, key, base_kwargs, params, heading, speed=None):
        level = base_kwargs["target_altitude"]
        shown = dict(base_kwargs, target_altitude=level - params.altimeter_error)
        out = super()._established(key, shown, params, heading, speed=speed)
        return dict(out, target_altitude=level)


class IndicatedHold(OnIndicatedLevel, Plane3DRacetrack):
    """The racetrack with its limits on indicated values (module docstring)."""

    @property
    def default_params(self) -> IndicatedParams:
        return widen(super().default_params, IndicatedParams)

    def _off(self, params):
        return (
            (params.altimeter_error != 0.0)
            | (params.airspeed_error != 0.0)
            | (params.airspeed_drift != 0.0)
        )

    def _observe(self, state, params):
        obs = super()._observe(state, params)
        read = obs.at[2].add(params.altimeter_error)
        read = read.at[23].set(
            read[23] * (1.0 + params.airspeed_error) + _drift(state, params)
        )
        return pick(self._off(params), read, obs)

    def _indicated_terms(self, state, params, tripped=None):
        """The terms with the level band and the cap on indicated values, the
        path, track and fuel on the true state; a trip charged as the design's."""
        if tripped is None:
            tripped, _ = check_is_terminal_3d(state, params)
        clear = jnp.zeros((), bool)
        shown = _indicated(state, params)
        true = hold.reward_terms(state, params, tripped=clear)
        seen = hold.reward_terms(shown, params, tripped=clear)
        level = hold.altitude_cost(shown, params) - hold.altitude_cost(state, params)
        deviated = {
            "tracking": true["tracking"] + level,
            "running": seen["running"],
            "economy": true["economy"],
        }
        return R.with_trip(deviated, tripped, R.trip_cost(params))

    def _terms(self, state, params, tripped=None):
        design = hold.reward_terms(state, params, tripped=tripped)
        deviated = self._indicated_terms(state, params, tripped)
        return pick(self._off(params), deviated, design)

    def compute_reward(self, state, params):
        # The design reward as the design model computes it, closed off from
        # the pick: fused into it, JAX 0.11.2 on CPU rounded its last bit apart
        # from the design model's own program (level 0 under the expert).
        design = jax.lax.optimization_barrier(super().compute_reward(state, params))
        deviated = R.select(
            params.reward_version,
            design,
            R.total(self._indicated_terms(state, params)),
        )
        return pick(self._off(params), deviated, design)
