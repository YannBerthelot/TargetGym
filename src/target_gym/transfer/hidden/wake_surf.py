"""wake_surf's documented deviation: the wind estimate's error moves over a
window.

The design model holds the follower's wind-estimate error for a 30-minute
window, where the sources show it moving without giving a rate (patrol/
PHYSICS.md, "Known deviations from the record"; NASA's ride paper names
"variations in winds or navigation data" among the causes of its crossings
[N4 III.D]). Here the error grows at ``wind_estimate_drift`` m/s an hour from
the window's start. The station the follower is given moves across the track
by that error times the pair's assigned time in trail, as the held error's
does (``WakeSurf.get_obs``), and its offset from that station the other way.
The plant's own state is the design model's: only what it is told moves.
"""

import jax.numpy as jnp
from flax import struct

from target_gym.patrol.env import WakeSurfParams, lead_cruise_speed
from target_gym.patrol.env_jax import WakeSurf
from target_gym.transfer.hidden import pick


@struct.dataclass
class DriftingEstimateParams(WakeSurfParams):
    #: The wind estimate's error gained an hour, m/s, either way. 0 holds it,
    #: the design model.
    wind_estimate_drift: float = 0.0


class DriftingEstimate(WakeSurf):
    """``wake_surf`` whose station given drifts with its wind estimate; the
    same observation, action and score."""

    @property
    def default_params(self) -> DriftingEstimateParams:
        return DriftingEstimateParams(max_steps_in_episode=1800)

    def get_obs(self, state, params=None):
        p = self.default_params if params is None else params
        obs = super().get_obs(state, p)
        in_trail = state.slot_back / lead_cruise_speed(state.lead.target_altitude, p)
        hours = jnp.asarray(state.time, obs.dtype) * p.delta_t / 3600.0
        moved = p.wind_estimate_drift * hours * in_trail
        right = obs[11] - moved
        across = jnp.sqrt(right**2 + obs[12] ** 2 + 1e-8)
        drifted = obs.at[17].add(moved).at[11].set(right).at[24].set(across)
        return pick(p.wind_estimate_drift != 0.0, drifted, obs)

    # The plant's own observation is the design model's (``true_obs``).
    get_obs.__wrapped__ = WakeSurf.get_obs.__wrapped__
