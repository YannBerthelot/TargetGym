"""plane3d_racetrack's hidden plant: the hold's limits read on indicated values.

The crew flies the level and the speed on what the altimeter and the airspeed
indicator show, and ATC judges the level on the transponder's report of the
same altimetry; the engines burn on the aircraft's true state (owner,
2026-12-06, "Bands on indicated values"). On the design model the indicated and
the true values differ only by the readings' noise. Here an altimeter error and
an airspeed error, drawn per plant (``transfer.catalogues.plane3d_racetrack``),
reach the observation and the limits alike: the level band reads the indicated
height, the holding cap the indicated speed's CAS; the path and track bands
read the GNSS, and the fuel the true state. At no error the plant is the design
model bit for bit.
"""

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


def _indicated(state, params):
    """``state`` as the instruments show it: ``altimeter_error`` higher, its
    airspeed ``1 + airspeed_error`` times the true one, the wind as it is."""
    wx, wy, wz = (
        params.wind_x + state.gust_x,
        params.wind_y + state.gust_y,
        params.wind_z + state.gust_z,
    )
    k = 1.0 + params.airspeed_error
    return state.replace(
        z=state.z + params.altimeter_error,
        x_dot=wx + k * (state.x_dot - wx),
        y_dot=wy + k * (state.y_dot - wy),
        z_dot=wz + k * (state.z_dot - wz),
    )


class IndicatedHold(Plane3DRacetrack):
    """The racetrack with its limits on indicated values (module docstring)."""

    @property
    def default_params(self) -> IndicatedParams:
        return widen(super().default_params, IndicatedParams)

    def _off(self, params):
        return (params.altimeter_error != 0.0) | (params.airspeed_error != 0.0)

    def _observe(self, state, params):
        obs = super()._observe(state, params)
        read = obs.at[2].add(params.altimeter_error)
        read = read.at[23].multiply(1.0 + params.airspeed_error)
        return pick(self._off(params), read, obs)

    def _limits(self, state, params, tripped=None):
        """The terms with the level band and the cap on indicated values, the
        path, track and fuel on the true state; a trip charged as the design's."""
        design = hold.reward_terms(state, params, tripped=tripped)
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
        deviated = R.with_trip(deviated, tripped, R.trip_cost(params))
        return pick(self._off(params), deviated, design)

    def _terms(self, state, params, tripped=None):
        return self._limits(state, params, tripped)

    def compute_reward(self, state, params):
        design = super().compute_reward(state, params)
        deviated = R.select(
            params.reward_version, design, R.total(self._limits(state, params))
        )
        return pick(self._off(params), deviated, design)
