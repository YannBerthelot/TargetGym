"""plane3d_heading's observation-only MPC, the line ``scripts/record_v1.py``
records: the 3D planner on full control, fed the shared estimator's belief
(``observing._plane3d``). The heading reads no GNSS fix, so the filter leaves
the position out; the vectors come every 150 s, and the capture allowance reads
the turn each was cleared for and when, which the observation shows.
"""

import jax.numpy as jnp

from target_gym.observing import _plane3d
from target_gym.plane3d.env import wrap_angle
from target_gym.plane3d.env_jax import Plane3DHeading
from target_gym.plane3d.oracle_hold import FILTERED


def _known(state, obs):
    """The level and the vector in hand (obs 10 and 11). A new vector is the
    turn from the heading flown (obs 18, the IRS's), given now."""
    new = obs[11] != state.target_heading
    turn = jnp.abs(wrap_angle(obs[11] - obs[18]))
    return state.replace(
        target_altitude=obs[10].astype(state.target_altitude.dtype),
        target_heading=obs[11].astype(state.target_heading.dtype),
        heading_change=jnp.where(new, turn, state.heading_change).astype(
            state.heading_change.dtype
        ),
        clearance_time=jnp.where(new, state.time, state.clearance_time).astype(
            state.clearance_time.dtype
        ),
    )


TASK = _plane3d.Task(
    Plane3DHeading,
    tuple(f for f in FILTERED if f not in ("x", "y")),
    dict(_plane3d.FLIGHT, power=12, stick=13, aileron=14),
    _known,
)


def observing_filter(env, params, plan):
    return _plane3d.observing_filter(env, params, plan, TASK)


def observation_only_mpc(env, params, plan, **kwargs):
    return _plane3d.observation_only_mpc(env, params, plan, TASK, **kwargs)
