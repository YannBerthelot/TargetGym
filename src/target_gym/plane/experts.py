"""The expert (the PID slot) for
the 2D aircraft tasks (plane, plane_sine, plane_energy).

The oracle (the MPC slot) is in ``oracle.py``, so that the expert and
the oracle each have a fingerprint of their own
(``provenance.expert_fingerprint``, ``provenance.oracle_fingerprint``).
"""

import jax.numpy as jnp
from flax import struct

from target_gym.experts import pid as _pid_mod
from target_gym.plane.dynamics import PITCH_DEMAND_MAX
from target_gym.plane.experts_tecs import (
    AIRLINER,
    AIRLINER_CRUISE,
    TECSParams,
    TECSState,
    tecs_step,
)

# ---------------------------------------------------------------------------
# The expert: TECS, whose pitch demand the plant's inner loop holds (host NumPy
# and jax.jit). It is what a fixed-wing autopilot flies for height and speed
# (PX4, ArduPilot), and the 3D expert's longitudinal half (plane3d.experts).
# ---------------------------------------------------------------------------


@struct.dataclass
class PlaneTECSParams:
    """TECS (``experts_tecs``), with the angle of attack its pitch demand
    allows kept inside ``alpha_max``."""

    alpha_max: float = 0.19
    dt: float = 1.0
    tecs: TECSParams = AIRLINER
    #: AIM's level-off (``level_off``), on the clearance task only: a level
    #: change's last 1,000 ft. A tracked profile (plane_sine) is no clearance.
    level_off: bool = struct.field(pytree_node=False, default=False)


@struct.dataclass
class PlaneTECSState:
    """TECS's state."""

    tecs: TECSState = struct.field(default_factory=TECSState)


#: ATC's level-off [AIM 4-4-10]: "attempt to climb/descend at a rate of between
#: 500 and 1,500 fpm for the last 1,000 feet". The recipe flies the middle of
#: that range, 1,000 fpm, as TECS_CLMB_MAX and TECS_SINK_MAX inside the last
#: 1,000 ft (``plane_energy``'s expert levels off as AIM asks).
LEVEL_OFF_HEIGHT = 1000.0 * 0.3048
LEVEL_OFF_RATE = 1000.0 * 0.3048 / 60.0


def level_off(tecs: TECSParams, z, level, xp=jnp) -> TECSParams:
    """``tecs`` with its climb and sink limits at ``LEVEL_OFF_RATE`` while the
    aircraft at ``z`` is within ``LEVEL_OFF_HEIGHT`` of its cleared ``level``."""
    near = xp.abs(level - z) < LEVEL_OFF_HEIGHT
    return tecs.replace(
        climb_max=xp.where(
            near, xp.minimum(tecs.climb_max, LEVEL_OFF_RATE), tecs.climb_max
        ),
        sink_max=xp.where(
            near, xp.minimum(tecs.sink_max, LEVEL_OFF_RATE), tecs.sink_max
        ),
    )


def plane_tecs_step(params, state, obs, xp=jnp):
    """One step of the expert: ``([throttle, pitch demand], new_state)``."""
    z, z_dot, gamma = obs[..., 1], obs[..., 2], obs[..., 5]
    # TECS holds airspeed, from air data [TECS], not ground speed.
    v = obs[..., 10]
    tecs_params = (
        level_off(params.tecs, z, obs[..., 6], xp) if params.level_off else params.tecs
    )
    power, pitch, tecs = tecs_step(
        tecs_params, state.tecs, z, z_dot, v, obs[..., 6], obs[..., 9], 0.0, xp
    )
    theta_cmd = xp.clip(pitch, gamma - params.alpha_max, gamma + params.alpha_max)
    action = xp.stack([power, theta_cmd / PITCH_DEMAND_MAX], axis=-1)
    return action, PlaneTECSState(tecs=tecs)


def make_plane_pid_controller() -> _pid_mod.Controller:
    """The 2D aircraft's expert, TECS, as a ``Controller``, on the constants of
    the class band, 3 000 to 8 000 m at 290 KCAS (``plane_sine``)."""
    return _pid_mod.Controller(PlaneTECSParams(), PlaneTECSState(), plane_tecs_step)


def make_plane_cruise_pid_controller() -> _pid_mod.Controller:
    """plane's expert: TECS on the cruise band's constants, FL290 to FL350 at
    M 0.78 (``experts_tecs.AIRLINER_CRUISE``)."""
    return _pid_mod.Controller(
        PlaneTECSParams(tecs=AIRLINER_CRUISE), PlaneTECSState(), plane_tecs_step
    )


def make_plane_energy_pid_controller() -> _pid_mod.Controller:
    """plane_energy's expert: TECS with AIM's level-off on each clearance."""
    return _pid_mod.Controller(
        PlaneTECSParams(level_off=True), PlaneTECSState(), plane_tecs_step
    )
