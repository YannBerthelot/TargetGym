"""plane3d_figure8's observation-only MPC, the line ``scripts/record_v1.py``
records: the 3D planner on full control, fed the shared estimator's belief
(``observing._plane3d``). The figure-8 reads its position only as the offset
to the nearest point of a curve whose orientation the reset draws; the reset
puts the aircraft on the curve's tip, on its tangent, which the first
observation reads. Its offsets and distance to the curve carry their
coordinates' float32 rounding (``_plane3d.Task.offsets``).
"""

import jax.numpy as jnp

from target_gym.observing import _plane3d
from target_gym.plane3d.env_jax import Plane3DFigureEight
from target_gym.plane3d.oracle_hold import FILTERED


def _known(state, obs):
    """The level and the size (obs 10 and 11); the orientation is the reset's."""
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_radius=obs[11].astype(state.target_radius.dtype),
    )


def _start(mean, obs):
    """The reset's tip of the curve: at radius ``a`` and orientation ``o`` it is
    ``a (cos o, sin o)``, flown on its tangent ``o + pi / 2`` (obs 15); the
    aircraft is the nearest point less its offset to it (obs 12 and 13)."""
    o = obs[15] - jnp.pi / 2
    a = obs[11]
    return mean.replace(
        target_heading=o.astype(mean.target_heading.dtype),
        x=(a * jnp.cos(o) - obs[12]).astype(mean.x.dtype),
        y=(a * jnp.sin(o) - obs[13]).astype(mean.y.dtype),
    )


TASK = _plane3d.Task(
    Plane3DFigureEight,
    FILTERED,
    dict(_plane3d.FLIGHT, power=16, stick=17, aileron=18),
    _known,
    _start,
    offsets=(12, 13, 14, 19),  # the offsets to the curve and the distance to it
)


def observing_filter(env, params, plan):
    return _plane3d.observing_filter(env, params, plan, TASK)


def observation_only_mpc(env, params, plan, **kwargs):
    return _plane3d.observation_only_mpc(env, params, plan, TASK, **kwargs)
