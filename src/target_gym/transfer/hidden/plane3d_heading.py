"""plane3d_heading's hidden plant: the level band and the speed band read on
indicated values (``_plane3d``). The crew flies the level and the assigned
speed on the altimeter and the airspeed indicator, and ATC judges the level on
the transponder's report of the same altimetry; the heading band reads the
heading, which an airspeed error does not turn, and the fuel burns on the true
state. At no error the plant is the design model bit for bit.
"""

from target_gym.plane3d.env import altitude_cost, compute_reward_terms_heading
from target_gym.plane3d.env_jax import Plane3DHeading
from target_gym.transfer.hidden._plane3d import Indicated


class IndicatedHeading(Indicated, Plane3DHeading):
    """The heading task with its limits on indicated values."""

    AIRSPEED = 16
    TERMS = staticmethod(compute_reward_terms_heading)

    def _deviated(self, state, shown, params, clear):
        true = compute_reward_terms_heading(state, params, tripped=clear)
        seen = compute_reward_terms_heading(shown, params, tripped=clear)
        level = altitude_cost(shown, params) - altitude_cost(state, params)
        return {
            "tracking": true["tracking"] + level,
            "running": seen["running"],
            "economy": true["economy"],
        }
