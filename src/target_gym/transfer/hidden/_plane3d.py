"""The 3D airliner's hidden plants: a task's limits read on indicated values
(owner, 2026-12-06, "Bands on indicated values"; applied across the 3D family
by the pilot's ruling of 2026-12-07). The racetrack's own plant is
``plane3d_racetrack.IndicatedHold``; heading, circle and figure-8 share this
mixin, with the same params (``IndicatedParams``) and the same reading of
the instruments (``_indicated``).

A task's subclass names the channel its observation reads the airspeed at
(``AIRSPEED``, None where it reads none) and its terms (``TERMS``), and says
which terms read the indicated state (``_deviated``). At no error the plant
is the design model bit for bit (``pick``).
"""

import jax
import jax.numpy as jnp

from target_gym import reward as R
from target_gym.plane3d.env import check_is_terminal_3d
from target_gym.transfer.hidden import pick, widen
from target_gym.transfer.hidden.plane3d_racetrack import (
    IndicatedParams,
    OnIndicatedLevel,
    _drift,
    _indicated,
)


class Indicated(OnIndicatedLevel):
    """Mixin for a 3D task's env class: its limits on indicated values, the
    aircraft established on the level its altimeter shows."""

    #: The observation channel of the true airspeed, or None.
    AIRSPEED: int | None = None

    @property
    def default_params(self) -> IndicatedParams:
        return widen(super().default_params, IndicatedParams)

    def _off(self, params):
        return (
            (params.altimeter_error != 0.0)
            | (params.airspeed_error != 0.0)
            | (params.airspeed_drift != 0.0)
        )

    def _read(self, obs, state, params):
        """The observation as the instruments show it: the height
        ``altimeter_error`` high, the airspeed ``1 + airspeed_error`` times the
        true one plus the drift so far."""
        read = obs.at[2].add(params.altimeter_error)
        if self.AIRSPEED is not None:
            k = self.AIRSPEED
            read = read.at[k].set(
                read[k] * (1.0 + params.airspeed_error) + _drift(state, params)
            )
        return read

    def _observe(self, state, params):
        obs = super()._observe(state, params)
        return pick(self._off(params), self._read(obs, state, params), obs)

    def _deviated(self, state, shown, params, clear):
        """The terms with the limits read on ``shown``, the indicated state."""
        raise NotImplementedError

    def _indicated_terms(self, state, params, tripped=None):
        """The terms with the limits on indicated values, a trip charged as the
        design model's."""
        if tripped is None:
            tripped, _ = check_is_terminal_3d(state, params)
        clear = jnp.zeros((), bool)
        deviated = self._deviated(state, _indicated(state, params), params, clear)
        return R.with_trip(deviated, tripped, R.trip_cost(params))

    def _terms(self, state, params, tripped=None):
        design = self.TERMS(state, params, tripped=tripped)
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
