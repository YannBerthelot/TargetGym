"""plane3d_circle's hidden plant: the level band read on the indicated height
(``_plane3d``). The crew holds the level on the altimeter and ATC judges it on
the transponder's report of the same altimetry; the path band reads the GNSS
position. At no error the plant is the design model bit for bit.
"""

from target_gym.plane3d.env import altitude_cost, compute_reward_terms_circle
from target_gym.plane3d.env_jax import Plane3DCircle
from target_gym.transfer.hidden._plane3d import Indicated


class IndicatedCircle(Indicated, Plane3DCircle):
    """The circle with its level band on the indicated height."""

    TERMS = staticmethod(compute_reward_terms_circle)

    def _deviated(self, state, shown, params, clear):
        true = compute_reward_terms_circle(state, params, tripped=clear)
        level = altitude_cost(shown, params) - altitude_cost(state, params)
        return {"tracking": true["tracking"] + level}
