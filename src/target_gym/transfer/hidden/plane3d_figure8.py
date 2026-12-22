"""plane3d_figure8's hidden plant: the path read on the indicated height
(``_plane3d``). The curve climbs and descends, so its distance is read on the
GNSS position across and the altimeter up: the observation's height, its
offset to the curve's nearest point and its distance, and the path band, all
read the indicated height. At no error the plant is the design model bit for
bit.
"""

from target_gym.plane3d.env import compute_reward_terms_figure8
from target_gym.plane3d.env_jax import Plane3DFigureEight
from target_gym.transfer.hidden._plane3d import Indicated


def _lifted(state, params):
    """``state`` at the height its altimeter shows."""
    return state.replace(z=state.z + params.altimeter_error)


class IndicatedFigure8(Indicated, Plane3DFigureEight):
    """The figure-8 with its path on the indicated height."""

    TERMS = staticmethod(compute_reward_terms_figure8)

    def _read(self, obs, state, params):
        return Plane3DFigureEight._observe(self, _lifted(state, params), params)

    def _deviated(self, state, shown, params, clear):
        lifted = _lifted(state, params)
        return {
            "tracking": compute_reward_terms_figure8(lifted, params, tripped=clear)[
                "tracking"
            ]
        }
