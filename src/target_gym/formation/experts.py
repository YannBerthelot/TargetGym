"""The formation's expert (the PID slot).

The PID (:func:`make_formation_pid_controller`) flies the lead seat as a
formation lead flies: the 3D heading task's course hold and pitch on height,
aimed at the heading the route commands. Each wingman seat
flies the patrol's formation hold.

The oracle in the MPC slot (``FormationOracle``) is in ``oracle.py``.
"""

import jax.numpy as jnp
import numpy as np
from flax import struct

from target_gym.experts.pid import (
    Controller,
    _wrap_angle,
)
from target_gym.formation.env import (
    LEAD_OBS_BASE,
    WINGMAN_OBS,
)
from target_gym.patrol.experts import (
    _E_RIGHT,
    _E_UP,
    _PSI,
    _REL_HEADING,
    _RV_FWD,
    _RV_RIGHT,
    _SLOT_RIGHT,
    HOLD,
    HORNET_TECS,
    FormationHoldParams,
    FormationHoldState,
    HornetGuidanceParams,
    _lead_axes,
    patrol_hold_step,
)
from target_gym.plane.dynamics import BANK_DEMAND_MAX
from target_gym.plane3d.experts import (
    Plane3DGuidanceState,
    _cruise_speed,
    _fly,
)

# ---------------------------------------------------------------------------
# The PID team: a steady lead and the patrol's formation hold in each seat
# ---------------------------------------------------------------------------


@struct.dataclass
class FormationLeadParams(HornetGuidanceParams):
    """The lead's autopilot: the heading task's course hold and TECS on
    height and the 3D tasks' speed schedule. A formation lead flies smooth and
    predictable, and with the engine's 1.7 s lag TECS's throttle does. It
    rolls at the parade rate of roll, ``parade_roll`` rad/s: its bank demand
    moves no faster, so its wingmen, who see a turn only once it starts, can
    match it. VT-6's Formation Supplement: "A smooth, continuous roll rate of
    3-5 seconds to reach 30 degrees AOB (or roll level out of turn) is a good
    benchmark" [VT-6]; its fast end, 30 deg in 3 s (owner, 2026-11-12). It
    turns at no more than the parade turn's 30 deg of bank (``max_bank_rad``,
    :data:`LEAD`), the bank parade turns are trained at [TW-4, VT-6]."""

    parade_roll: float = float(np.deg2rad(30.0) / 3.0)


@struct.dataclass
class FormationLeadState(Plane3DGuidanceState):
    """The autopilot's memory, and the bank it last demanded."""

    bank: float = 0.0


def formation_lead_step(params, state, obs, xp=jnp):
    """The lead seat: course hold on the route's commanded heading with its
    turn rate (``obs[15]``, rad per step) fed forward, and TECS; the bank
    demand moved toward its target at no more than the parade rate of roll,
    from the bank flown when the autopilot engages, and TECS engaged on the
    trim it finds."""
    v_ground = xp.sqrt(obs[0] ** 2 + obs[1] ** 2 + 1e-6)
    turn = obs[15] / params.dt + _wrap_angle(obs[11] - obs[9], xp) / params.tau_hdg
    target = _cruise_speed(params, obs, xp)
    # It engages in the trim it finds, the power and pitch it reads (owner,
    # 2026-11-24): on the airliner's trim constants it sank 14 to 20 m first.
    action, memory = _fly(
        params, state, obs, xp, obs[10], v_ground * turn, target, power=obs[12]
    )
    previous = xp.where(state.tecs.started > 0.0, state.bank, obs[6])
    step = params.parade_roll * params.dt
    bank = xp.clip(action[2] * BANK_DEMAND_MAX, previous - step, previous + step)
    action = xp.concatenate([action[:2], xp.reshape(bank / BANK_DEMAND_MAX, (1,))])
    return action, memory.replace(bank=bank)


@struct.dataclass
class FormationTeamParams:
    lead: FormationLeadParams
    wingman: FormationHoldParams


@struct.dataclass
class FormationTeamState:
    """The lead's memory and one formation hold's per wingman."""

    lead: FormationLeadState
    wingmen: tuple


#: The slot's height in a wingman's observation (the patrol's 16-18: back,
#: right, up).
_SLOT_UP = 18
G = 9.81


def turn_into_wing(seat, omega, xp=jnp):
    """A wingman's observation with its slot where TW-4's parade turns put it
    (formation/PHYSICS.md, [TW-4]). On the inside of the lead's turn ("Turns
    Into Wing") it matches the lead's bank and rolls about the lead's
    longitudinal axis, so its slot turns with the lead's wings: ``L`` out, it
    sits ``L sin(bank)`` lower and ``L cos(bank)`` out. On the outside ("Turns
    Away From Wing (VMC)") it rotates about its own axis and keeps its slot.
    The lead's bank is its coordinated turn's, ``tan(bank) = V w / g``, from
    the lead's turn rate ``omega`` (rad/s, the hold's estimate) and speed. The
    hold reads the moved slot (obs 17, 18) and its offset from it (obs 11, 12)."""
    psi_lead = seat[_PSI] + seat[_REL_HEADING]
    fwd, right = _lead_axes(psi_lead, xp)
    v_lead = seat[0:2] - seat[_RV_FWD] * fwd - seat[_RV_RIGHT] * right
    bank = xp.arctan(xp.sqrt(v_lead @ v_lead) * omega / G)
    # Positive bank turns toward minus the right axis: ``toward`` is the side
    # the lead's wing goes down on.
    toward = -xp.sign(bank)
    r, u = seat[_SLOT_RIGHT], seat[_SLOT_UP]
    c, s = xp.cos(xp.abs(bank)), xp.sin(xp.abs(bank))
    inside = toward * r > 0.0
    r_turn = xp.where(inside, r * c + toward * u * s, r)
    u_turn = xp.where(inside, -toward * r * s + u * c, u)
    # One-hot moves, so numpy (the host controller) runs it as JAX does.
    axis = np.eye(WINGMAN_OBS, dtype=np.float32)
    lateral = (r_turn - r) * (axis[_SLOT_RIGHT] - axis[_E_RIGHT])
    return seat + lateral + (u_turn - u) * (axis[_SLOT_UP] - axis[_E_UP])


def formation_team_step(params, state, obs, xp=jnp):
    """The lead seat on the lead's observation, then the patrol's formation
    hold on each wingman's 26 values (the patrol's full observation), its slot
    moved for the lead's turn as TW-4's parade turns fly it (``turn_into_wing``,
    on the hold's last estimate of the lead's turn rate)."""
    k = len(state.wingmen)
    lead_dim = LEAD_OBS_BASE + 3 * k
    action, lead = formation_lead_step(params.lead, state.lead, obs, xp)
    actions, wingmen = [action], []
    for i, memory in enumerate(state.wingmen):
        seat = obs[lead_dim + WINGMAN_OBS * i : lead_dim + WINGMAN_OBS * (i + 1)]
        seat = turn_into_wing(seat, memory.omega, xp)
        action, memory = patrol_hold_step(params.wingman, memory, seat, xp)
        actions.append(action)
        wingmen.append(memory)
    return xp.concatenate(actions), FormationTeamState(
        lead=lead, wingmen=tuple(wingmen)
    )


#: The lead's tuning, on the formation's training seeds 100-109 with the
#: wingmen flying :data:`HOLD`, checked on held-out seeds 200-209
#: (scripts/tune_formation_hold.py, [lead pitch]). TECS flies the pitch on
#: height alone (the airliner's ``spd_weight`` 0), a little faster than the
#: heading task's (``time_const`` 1.5 against 2). It rolls at the parade rate
#: (``parade_roll``, 2026-11-12), which replaced a 2 s ease onto each leg's
#: turn rate chosen as the shortest of 2, 4 and 8 s with no trip, and banks at
#: most the parade turn's 30 deg (2026-11-12): at the autopilot's 45 deg, the
#: wingmen's own limit, it left them no bank to keep their slots through a
#: reversal (formation/PHYSICS.md). Every other autopilot value is the 3D
#: heading task's (scripts/tune_aircraft_guidance.py).
LEAD = FormationLeadParams(
    tecs=HORNET_TECS.replace(time_const=1.5),
    max_bank_rad=float(np.deg2rad(30.0)),
)


def make_formation_pid_controller(num_wingmen: int = 2) -> Controller:
    """The formation's expert as a :class:`Controller`: the steady lead
    (:data:`LEAD`) and the patrol's formation hold (:data:`HOLD`) in every
    wingman seat."""
    state = FormationTeamState(
        lead=FormationLeadState(),
        wingmen=tuple(FormationHoldState() for _ in range(num_wingmen)),
    )
    return Controller(
        FormationTeamParams(lead=LEAD, wingman=HOLD), state, formation_team_step
    )
