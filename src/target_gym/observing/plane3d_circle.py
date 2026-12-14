"""plane3d_circle's observation-only MPC, the line ``scripts/record_v1.py``
records: the 3D planner on full control, fed the shared estimator's belief
(``observing._plane3d``). The circle's centre is the origin, and the GNSS
offset from it reads the position.
"""

from target_gym.observing import _plane3d
from target_gym.plane3d.env_jax import Plane3DCircle
from target_gym.plane3d.oracle_hold import FILTERED


def _known(state, obs):
    """The level and the radius (obs 10 and 13)."""
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_radius=obs[13].astype(state.target_radius.dtype),
    )


TASK = _plane3d.Task(
    Plane3DCircle,
    FILTERED,
    dict(_plane3d.FLIGHT, x=11, y=12, power=14, stick=15, aileron=16),
    _known,
)


def observing_filter(env, params, plan):
    return _plane3d.observing_filter(env, params, plan, TASK)


def observation_only_mpc(env, params, plan, **kwargs):
    return _plane3d.observation_only_mpc(env, params, plan, TASK, **kwargs)
