"""
Wind turbine: the NREL 5 MW reference turbine above rated wind, with its tower.

See ``PHYSICS.md`` in this directory for every number's source, and
``REALITY.md`` for the plant record ([Sn] tags below point there).

Model
-----
A rigid drivetrain on a tower whose top moves fore-aft in its first bending
mode, both driven by the rotor's aerodynamics in the wind the rotor sees, the
free wind less the tower top's velocity::

    J dw/dt   = tau_aero - N tau_gen
    m x''     = F_thrust - c x' - k x
    v_rel     = v - x'
    tau_aero  = 0.5 rho A v_rel^3 Cp(lambda, beta) / w      lambda = w R / v_rel
    F_thrust  = 0.5 rho A v_rel^2 Ct(lambda, beta)
    P_elec    = eta N tau_gen w
    v         = mean + SF[hub turbulence] + gust     (the rotor's spatial filter, S24)

Cp and Ct are ROSCO's published tables for this rotor (``cp_table``). The
tower is S1's first fore-aft mode (0.3240 Hz, 1 % structural damping) on the
modal mass of S16. Pitch and generator torque move toward their commands at
S1's rate limits. Above about 20 % overspeed [S17] the safety system feathers
the blades at the pitch rate, whatever the controller sends [S4], and the
turbine is down until its restart, 2 h, longer than a window: at most one trip
a window. Below it, from about 10 % overspeed [S29], the control system's
supervisor blends a feather into the controller's commands, smoothly in the
rotor's speed and acceleration, so that no controller reaches the trip.

Task
----
Above rated wind, hold rated power with pitch and torque without overspeeding,
while the thrust swings the tower (REALITY.md sec. 6). The score is the energy
delivered off the rating, in MWh, and a trip costs the production of a restart.
"""

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax.scipy.ndimage import map_coordinates
from jax.tree_util import Partial as partial

from target_gym import reward as R
from target_gym.base import EnvParams, EnvState, actuator_field
from target_gym.energy.wind_turbine.cp_table import (
    CP_MAX,
    CP_TABLE_FEATHER,
    CT_TABLE_FEATHER,
    PITCH_STEP,
    TSR_FIRST,
    TSR_STEP,
)
from target_gym.integration import integrate_dynamics
from target_gym.utils import convert_raw_action_to_range

RPM_PER_RAD_S = 60.0 / (2.0 * jnp.pi)

#: The extreme operating gust's duration, s (IEC 61400-1 via [S13]).
EOG_SECONDS = 10.5
#: Salt for the mean wind's draw, apart from the turbulence's ``fold_in(key, t)``.
_MEAN_WIND = 0x4D45414E
#: Salt for the anemometer's point turbulence, apart from the hub's own draw.
_POINT = 0x504F494E
#: Open turning points the tower's rainflow count keeps (ours: a ring-down at the
#: tower's 5 to 8 % damping nests one range a half cycle, and the 16th is under a
#: tenth of the first).
RAINFLOW_DEPTH = 16


#: The scored prices that ``failure_cost`` is derived from (WindTurbineParams).
ENERGY_PRICE = 39.0  # $/MWh [S27 slide 62]
RESET_CALLOUT = 1000.0  # $, ours
RESTART_STEPS = 28800  # 2 h of 0.25 s steps [S28 Table 1]
#: 20 years of 0.25 s steps, the design life the rates are spread over.
LIFE_STEPS = 20.0 * 365.25 * 24.0 * 3600.0 / 0.25


@struct.dataclass
class WindTurbineParams(EnvParams):
    # ---- Rotor [S1 Table 1-1] ----
    R: float = 63.0  # m, rotor radius (126 m diameter)
    rho: float = 1.225  # kg/m^3, air density

    # ---- Dynamic inflow: Oye's lag on the rotor's induced velocity ----
    # tau1 = 1.1 / (1 - 1.3 min(a, 0.5)) R / U0, as OpenFAST's AeroDyn DBEMT
    # writes it (REALITY.md [S22]); one lumped rotor-average lag, so tau2 and
    # its radial split are not modelled. 1 on, 0 the quasi-steady tables.
    dynamic_inflow: float = 1.0
    oye_k1: float = 1.1
    oye_k2: float = 1.3

    # ---- The rotor's spatial filter on the turbulence [S24 Eq. 5.7] ----
    # H(s) = (sqrt2 + b s) / ((sqrt2 + b sqrt(a) s)(1 + b s / sqrt(a))), b =
    # gamma R / V: the disc averages the hub's turbulence (``rotor_turbulence``).
    # 1 on, 0 the hub's point wind over the whole rotor.
    rotor_averaging: float = 1.0
    #: gamma, the decay factor over the disc, and a [S24].
    rotor_decay: float = 1.3
    rotor_filter_a: float = 0.55

    # ---- Drivetrain [S1 Table 5-1] ----
    J_rotor: float = 38_759_228.0  # kg m^2
    J_gen: float = 534.116  # kg m^2, generator side
    N_gear: float = 97.0  # gearbox ratio
    eta_gen: float = 0.944  # generator efficiency

    # ---- Ratings [S1 Table 1-1, p. 19] ----
    P_rated: float = 5.0e6  # W
    v_rated: float = 11.4  # m/s
    omega_rated_rpm: float = 12.1
    v_cut_out: float = 25.0  # m/s

    # ---- Tower, first fore-aft mode ----
    #: First tower fore-aft frequency, Hz [S1 Table 9-1, FAST].
    tower_frequency_hz: float = 0.3240
    #: Rotor plus nacelle plus a quarter of the tower, 110,000 + 240,000 +
    #: 0.25 x 347,460 kg [S16 Sect. 2.1.1 and App. B; masses from S1 Table 1-1].
    tower_modal_mass: float = 436_865.0
    #: Structural damping, fraction of critical [S1 Sec. 6, Table 6-2].
    tower_damping_ratio: float = 0.01

    # ---- Actuators [S1 p. 26, Table 7-2] ----
    pitch_min: float = 0.0  # deg
    pitch_max: float = 90.0  # deg, feather
    pitch_rate_max: float = 8.0  # deg/s
    torque_max: float = 47_402.91  # N m, generator side, 10 % above rated
    torque_rate_max: float = 15_000.0  # N m/s

    # ---- Wind (IEC 61400-1 normal turbulence, via [S13], [S19]) ----
    #: Mean hub wind range, m/s: S2's above-rated load cases, 13 to 25 m/s.
    v_mean_range: Tuple[float, float] = (13.0, 25.0)
    #: Turbulence intensity reference (ours: class B, the NREL 5 MW's class is
    #: not in REALITY.md; the owner picks the class).
    turbulence_iref: float = 0.14
    #: Turbulence scale parameter Lambda1, m, above 60 m hub height [S13].
    turbulence_lambda1: float = 42.0
    #: Kaimal longitudinal length scale over Lambda1 [S19].
    kaimal_factor: float = 8.1
    #: The mean wind's correlation time in a stream, s: its score is an
    #: Ornstein-Uhlenbeck process of this time, and the mean wind its quantile
    #: on ``v_mean_range``, uniform in the long run as a window draws it
    #: (``mean_wind``). At a switch the range's ends move to the new regime's
    #: over the same time, a first-order lag, so the mean wind does not jump
    #: (owner, 2026-11-11). 0, as a window has it: the mean wind holds its draw.
    v_mean_tau: float = 0.0
    #: Reference wind of the class, m/s (ours: class I, 50 m/s [S13]); only
    #: the gust's 1.35 (Ve1 - V) branch reads it, which never binds here.
    v_ref: float = 50.0
    #: 1 for one extreme operating gust in the episode, 0 for none. A 1-year
    #: event [S13], so none on a normal day; a scenario of its own.
    gust: float = 0.0
    #: When it starts, s, drawn by the seed (ours: anywhere a full gust fits
    #: after the first minute).
    gust_window: Tuple[float, float] = (60.0, 580.0)

    # ---- Safety system ----
    #: Overspeed level as a multiple of rated speed: "approximately 20 %
    #: above the rated speed of the generator" [S17]. Past it the pitch
    #: system feathers independently of the controller [S4]: a trip. The
    #: turbine stays down, feathered, for its restart (``restart_steps``).
    overspeed_factor: float = 1.20
    #: The control system's overspeed supervisor below it: 1 on, 0 off. Past
    #: the highest permissible operating speed, "for instance 10% above the
    #: nominal value", the control system takes the turbine out of operation
    #: before the safety system acts [S29]. Here it pitches toward feather, the
    #: generator loaded to the set point, blended into the controller's commands
    #: by s = sigmoid(h / eps) (``supervisor_level``; owner, 2026-12-02).
    supervisor: float = 1.0
    #: Its speed, as a multiple of rated [S29].
    supervisor_speed: float = 1.10
    #: eps, as a fraction of rated speed (ours): s is 5e-5 at 1.05 times rated,
    #: at zero acceleration, and over 0.9999 at 1.15.
    supervisor_width: float = 0.005
    #: |dP/dtheta| at fine pitch, W/rad: S1's published sensitivity, 2 I w0
    #: zeta wn / (N KP(0)) [S1 Table 7-2, pp. 22-25], the least along Region 3
    #: (it doubles by 6.3 deg), so the slowest the pitch brakes the rotor.
    supervisor_sensitivity: float = 25.52e6

    # ---- Episode ----
    #: Fraction of rated power the turbine is asked for (ROSCO's rating R,
    #: [S9 Ex. 29]); 1 on a normal day [S1 Sec. 7]. Read by the agent.
    rating: float = 1.0
    #: A curtailment: the rating falls to ``derate_to`` at a time drawn in
    #: ``derate_window`` (s), a de-rate step [S11 Fig. ES-8] to a set point
    #: followed within a TSO-set time [S10 Art. 13(6)]. 1 for none. The size
    #: is ours: 10 %, S11's continuous AGC de-rate (p. xix).
    derate_to: float = 1.0
    derate_window: Tuple[float, float] = (60.0, 300.0)
    #: How long a curtailment holds before the rating returns, s. Only a stream
    #: sets it (scenarios.py); in a window the de-rate holds to the end.
    derate_hold: float = 1.0e9
    #: 0.25 s steps (ours: controllers run at 80 to 100 Hz [S1, S3]; 12 per
    #: tower period).
    delta_t: float = 0.25
    #: 10 min: one SCADA interval [S7] and one load case [S2 Table 2].
    max_steps_in_episode: int = 2400

    # ---- Score (rule 15), in dollars: lost production, tower and pitch wear ----
    # Every price sourced but the callout (owner, 2026-11-29, "Published load,
    # source all"; 2026-11-30, the brackets' picks).
    reward_version: int = 4
    #: Value of lost production, $/MWh: NREL's land-based LCOE for 2022 [S27
    #: slide 62], the review the costs below come from. Bracketed by wind's 2023
    #: market value across regions, 13 to 60 $/MWh (PHYSICS.md sec. 3).
    energy_price: float = ENERGY_PRICE
    #: Installed cost, $/kW [S27 slide 60].
    capex_per_kw: float = 1750.0
    #: The turbine's share of it, and the tower's and the pitch system's shares
    #: of the turbine: 969, 245 and 12 $/kW of the 1750 [S27 slide 60].
    turbine_share: float = 969.0 / 1750.0
    tower_share: float = 245.0 / 969.0
    pitch_share: float = 12.0 / 969.0
    #: Design life, years [S20, the LCOE's 20 year lifetime; S25's DEL basis].
    design_life_years: float = 20.0
    #: Tower top height, m [S1 Table 6-2], the lever of the base moment.
    tower_height: float = 87.6
    #: S-N slope for the damage-equivalent load: the average of the welded
    #: tower curve's two slopes, 3 and 5 (DNV-RP-C203 type E) [S23].
    fatigue_exponent: float = 4.0
    #: The design rates, (MN m)^m of rainflow damage and deg per step: 20 years
    #: at these use the tower and the pitch system up exactly. The tower's is a
    #: published 20-year load: a DEL of 86 MN m over 2e6 cycles at slope 4, the
    #: NREL 5 MW under ROSCO's feedback, class 1A, the fourth-power mean over
    #: the 12 to 24 m/s bins at neutral stability [S25 Fig. 13]. The pitch's is
    #: the top of ROSCO's accumulated travel there, 0.41 to 0.77 deg/s [S25
    #: Figs. 13 and 14, read off the figures]; no design travel is published.
    tower_damage_design: float = 2.0e6 * 86.0**4 / LIFE_STEPS
    pitch_travel_design: float = 0.19
    #: A trip's restart: an overspeed trip needs a manual reset [S21]; 2 h,
    #: inside a fleet's 1.3 to 2.5 h mean downtime per event [S28 Table 1]. At
    #: 0.25 s steps.
    restart_steps: int = RESTART_STEPS
    #: The manual reset's callout, $: ours, no figure found (owner, 2026-11-30,
    #: accepted unsourced).
    reset_callout: float = RESET_CALLOUT
    #: Per step of a restart, $: rated production lost at ``energy_price``,
    #: plus the callout spread over the restart. Derived from the same numbers
    #: as those fields, so the scored prices agree; a caller who changes one of
    #: them changes this too.
    failure_cost: float = (
        5.0 * 0.25 / 3600.0 * ENERGY_PRICE + RESET_CALLOUT / RESTART_STEPS
    )
    # Kept for the time-in-band KPI tables (benchmark._OUTPUT_FLOORS) and the
    # oracle's resolution; the score does not read them.
    e_floor: float = 1680.0  # W
    precision_floor: float = 1.7e3  # W, a class 0.1S meter at 5 MW


#: Units of the WindTurbineParams fields, for the generated environment pages.
PARAM_UNITS = {
    "R": "m",
    "dynamic_inflow": "-",
    "oye_k1": "-",
    "oye_k2": "-",
    "rotor_averaging": "-",
    "rotor_decay": "-",
    "rotor_filter_a": "-",
    "rho": "kg/m^3",
    "J_rotor": "kg m^2",
    "J_gen": "kg m^2",
    "N_gear": "-",
    "eta_gen": "-",
    "P_rated": "W",
    "v_rated": "m/s",
    "omega_rated_rpm": "rpm",
    "v_cut_out": "m/s",
    "tower_frequency_hz": "Hz",
    "tower_modal_mass": "kg",
    "tower_damping_ratio": "-",
    "pitch_min": "deg",
    "pitch_max": "deg",
    "pitch_rate_max": "deg/s",
    "torque_max": "N m",
    "torque_rate_max": "N m/s",
    "turbulence_iref": "-",
    "turbulence_lambda1": "m",
    "kaimal_factor": "-",
    "v_mean_tau": "s",
    "v_ref": "m/s",
    "gust": "-",
    "derate_to": "-",
    "derate_hold": "s",
    "energy_price": "$/MWh",
    "capex_per_kw": "$/kW",
    "turbine_share": "-",
    "tower_share": "-",
    "pitch_share": "-",
    "design_life_years": "years",
    "tower_height": "m",
    "fatigue_exponent": "-",
    "tower_damage_design": "(MN m)^m per step",
    "reset_callout": "$",
    "pitch_travel_design": "deg per step",
    "overspeed_factor": "-",
    "supervisor": "-",
    "supervisor_speed": "-",
    "supervisor_width": "-",
    "supervisor_sensitivity": "W/rad",
    "rating": "-",
    "reward_version": "-",
    "restart_steps": "steps",
    "failure_cost": "$ per step",
    "e_floor": "W",
    "precision_floor": "W",
}


@struct.dataclass
class WindTurbineState(EnvState):
    omega: float  # rotor speed (rad/s)
    pitch: float  # blade pitch (deg)
    torque: float  # generator torque (N m)

    v_wind: float  # the free wind the rotor sees, averaged over its disc (m/s)
    v_mean: float  # the episode's mean wind (m/s)

    torque_cmd: float
    #: The rating's power, ``rating * P_rated`` (W).
    target_power: float
    #: Electrical output (W), always ``electrical_power(omega, torque)``. A field
    #: so the meter can be its own reading.
    power: float
    #: Tower-top fore-aft displacement (m), velocity (m/s), acceleration (m/s^2).
    x_tower: float = 0.0
    v_tower: float = 0.0
    a_tower: float = 0.0
    #: The rotor-average induced velocity (m/s), which lags its quasi-steady
    #: value by Oye's tau1 (``induction``).
    w_induced: float = 0.0
    #: The hub's turbulence: the point wind's deviation from the mean (m/s),
    #: without the gust.
    v_turb: float = 0.0
    #: The spatial filter's two lags of it (m/s); the rotor sees their blend
    #: (``rotor_turbulence``).
    v_lag_fast: float = 0.0
    v_lag_slow: float = 0.0
    #: The hub's point wind as the rotor sees it (m/s): the mean, the rotor's
    #: turbulence, the part of a point's turbulence the disc averages away
    #: (``v_point`` less its rotor-filtered value) and the gust. The nacelle
    #: anemometer stands a few metres behind the rotor and reads it [S6].
    v_hub: float = 0.0
    #: A second draw of the hub's turbulence process, independent of
    #: ``v_turb`` (m/s), and the spatial filter's two lags of it.
    v_point: float = 0.0
    v_point_fast: float = 0.0
    v_point_slow: float = 0.0
    #: 1 while the turbine is down after a trip: the safety system has fed the
    #: blades to feather and holds them there until the restart.
    feathered: float = 0.0
    #: Steps the turbine has been down, the trip's own step the first; 0 when up.
    down_steps: jax.Array = 0
    #: The overspeed supervisor's level s for the next step (``supervisor_level``),
    #: which the agent reads.
    supervision: float = 0.0
    #: When this episode's gust and curtailment start, s (-1 for none).
    gust_t0: float = -1.0
    derate_t0: float = -1.0
    #: The mean wind's standard-normal score: ``v_mean`` is its quantile on the
    #: scenario's ``v_mean_range`` (``mean_wind``).
    v_mean_z: float = 0.0
    #: The ends of the range ``v_mean`` is the quantile on, m/s: the scenario's
    #: ``v_mean_range``, or on their way to it after a stream's switch.
    v_mean_lo: float = 0.0
    v_mean_hi: float = 0.0
    #: Each event carries its own size, so it runs to its end through a switch
    #: (docs/proposals/long-strata.md, S1): the gust's V_gust as it started (m/s;
    #: 0 reads it off the params, as a window does), the de-rate's rating and when
    #: it returns (s).
    gust_size: float = 0.0
    derate_level: float = 1.0
    derate_until: float = 1.0e9
    #: The steps the gust's and the de-rate's times count from: 0 in a window; a
    #: stream sets each at its event's onset, so float32 keeps them exact.
    gust_c0: jax.Array = 0
    derate_c0: jax.Array = 0
    #: Tower-base moment (N m) last step, the way it last moved (+1, -1, 0), its
    #: open turning points (N m, bottom first, ``moment_depth`` of them) and the
    #: damage the last step added, (MN m)^m: the rainflow count's increase
    #: (``rainflow_step``; PHYSICS.md, Score).
    moment: float = 0.0
    moment_dir: float = 0.0
    moment_stack: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(RAINFLOW_DEPTH)
    )
    moment_depth: jax.Array = 1
    damage: float = 0.0
    #: How far the pitch moved over the last step (deg).
    pitch_travel: float = 0.0

    actuator_held: jax.Array = actuator_field(2)


def rotor_area(params: WindTurbineParams):
    return jnp.pi * params.R**2


def omega_rated(params: WindTurbineParams):
    return params.omega_rated_rpm * 2.0 * jnp.pi / 60.0


def tower_stiffness(params: WindTurbineParams):
    """k = m (2 pi f)^2: the modal stiffness that puts the mode at f."""
    return params.tower_modal_mass * (2.0 * jnp.pi * params.tower_frequency_hz) ** 2


def tower_damping(params: WindTurbineParams):
    """c = 2 zeta sqrt(k m), N s/m."""
    return (
        2.0
        * params.tower_damping_ratio
        * jnp.sqrt(tower_stiffness(params) * params.tower_modal_mass)
    )


def _table(table, tip_speed_ratio, pitch_deg):
    """Bilinear between the table's nodes, held at its edges (beyond 30 deg
    and outside 2 to 14.5 in tip speed ratio, PHYSICS.md, Deviations)."""
    lam, beta = jnp.broadcast_arrays(tip_speed_ratio, pitch_deg)
    return map_coordinates(
        jnp.asarray(table, lam.dtype),
        [(lam - TSR_FIRST) / TSR_STEP, beta / PITCH_STEP],
        order=1,
        mode="nearest",
    )


def power_coefficient(tip_speed_ratio, pitch_deg, params: WindTurbineParams):
    """Cp(lambda, beta) from ROSCO's table. Negative where the rotor brakes."""
    return _table(CP_TABLE_FEATHER, tip_speed_ratio, pitch_deg)


def thrust_coefficient(tip_speed_ratio, pitch_deg, params: WindTurbineParams):
    """Ct(lambda, beta) from ROSCO's table."""
    return _table(CT_TABLE_FEATHER, tip_speed_ratio, pitch_deg)


def aerodynamic_torque(omega, v_wind, pitch_deg, params: WindTurbineParams):
    """Rotor torque and power in the wind ``v_wind`` the rotor sees."""
    w = jnp.maximum(omega, 1e-3)
    v = jnp.maximum(v_wind, 1e-3)
    cp = power_coefficient(w * params.R / v, pitch_deg, params)
    power = 0.5 * params.rho * rotor_area(params) * v**3 * cp
    return power / w, power


def rotor_thrust(omega, v_wind, pitch_deg, params: WindTurbineParams):
    """Rotor thrust (N) in the wind ``v_wind`` the rotor sees."""
    w = jnp.maximum(omega, 1e-3)
    v = jnp.maximum(v_wind, 1e-3)
    ct = thrust_coefficient(w * params.R / v, pitch_deg, params)
    return 0.5 * params.rho * rotor_area(params) * v**2 * ct


def induction(omega, v_wind, pitch_deg, params: WindTurbineParams):
    """The quasi-steady rotor-average induced velocity (m/s) and Oye's time
    constant (s), from the thrust table: momentum theory, a = (1 - sqrt(1 -
    Ct)) / 2, up to Ct = 0.96, and above it Buhl's empirical correction, a =
    0.143 + sqrt(0.0203 - 0.6427 (0.889 - Ct)), which meets it there in value
    and slope (as AeroDyn applies it, REALITY.md [S22])."""
    w = jnp.maximum(omega, 1e-3)
    v = jnp.maximum(v_wind, 1e-3)
    # No floor at Ct = 0: momentum theory runs smoothly into the propeller
    # state (negative Ct and induction) at high tip-speed ratios.
    ct = thrust_coefficient(w * params.R / v, pitch_deg, params)
    low = jnp.minimum(ct, 0.96)
    high = jnp.maximum(ct, 0.96)
    a = jnp.where(
        ct <= 0.96,
        0.5 * (1.0 - jnp.sqrt(1.0 - low)),
        0.143 + jnp.sqrt(0.0203 - 0.6427 * (0.889 - high)),
    )
    tau = params.oye_k1 / (1.0 - params.oye_k2 * jnp.minimum(a, 0.5)) * params.R / v
    return a * v, tau


def balance_pitch(omega, v_wind, power, params: WindTurbineParams):
    """The feather-side pitch leaving ``power`` (W) in the wind at this speed,
    to 0.01 deg: scanning up from fine pitch to feather by 1 deg, then by 0.1
    and 0.01 deg in the cell found. To feather, on the tables carried there
    (PHYSICS.md D3): a reset's rotor wind reaches 36 m/s, where 30 deg still
    leaves more than rated. Short scans, since every step's restart runs it."""
    low = 0.0
    for step, count in ((1.0, 91.0), (0.1, 11.0), (0.01, 11.0)):
        grid = low + jnp.arange(count) * step
        _, available = aerodynamic_torque(omega, v_wind, grid, params)
        top = grid[jnp.argmax(available < power)]
        low = jnp.maximum(top - step, 0.0)
    return top


def electrical_power(omega, torque, params: WindTurbineParams):
    """Generator electrical output; torque is generator-side."""
    return params.eta_gen * params.N_gear * torque * omega


def drivetrain_inertia(params: WindTurbineParams):
    """Inertia referred to the rotor shaft."""
    return params.J_rotor + params.N_gear**2 * params.J_gen


def power_limit_torque(omega, power, params: WindTurbineParams):
    """The generator torque that delivers ``power`` (W, electrical) at rotor
    speed ``omega``: the converter's limit at that set point."""
    return power / (params.eta_gen * params.N_gear * jnp.maximum(omega, 1e-3))


def rated_generator_torque(params: WindTurbineParams):
    """Generator torque that delivers rated power at rated speed."""
    return params.P_rated / (params.eta_gen * params.N_gear * omega_rated(params))


def turbulence_sigma(v_mean, params: WindTurbineParams):
    """sigma1 = Iref (0.75 V + 5.6), m/s [S13]."""
    return params.turbulence_iref * (0.75 * v_mean + 5.6)


def turbulence_time_constant(v_mean, params: WindTurbineParams):
    """The Kaimal spectrum's integral time scale, L_u / V, s: its value at zero
    frequency, 4 sigma^2 L_u / V, is an Ornstein-Uhlenbeck process's 4 sigma^2 T."""
    return params.kaimal_factor * params.turbulence_lambda1 / v_mean


def rotor_filter(v_mean, params: WindTurbineParams):
    """The spatial filter [S24 Eq. 5.7] in partial fractions, ``share / (1 +
    T_fast s) + (1 - share) / (1 + T_slow s)``: (T_fast, T_slow, share), the
    times in s. At 18 m/s: 2.4 s, 6.1 s and 0.22."""
    b = params.rotor_decay * params.R / v_mean
    root = jnp.sqrt(params.rotor_filter_a)
    t_fast, t_slow, t_lead = b * root / jnp.sqrt(2.0), b / root, b / jnp.sqrt(2.0)
    return t_fast, t_slow, (t_fast - t_lead) / (t_fast - t_slow)


def rotor_blend(lag_fast, lag_slow, v_turb, v_mean, params: WindTurbineParams):
    """The turbulence the rotor sees (m/s) from the filter's two lags, or the
    hub's own with ``rotor_averaging`` off."""
    share = rotor_filter(v_mean, params)[2]
    averaged = share * lag_fast + (1.0 - share) * lag_slow
    return jnp.where(params.rotor_averaging > 0.5, averaged, v_turb)


def rotor_turbulence(lag_fast, lag_slow, v_turb, v_mean, params: WindTurbineParams):
    """One step of the spatial filter on the hub's turbulence ``v_turb``, each
    lag stepped exactly with that value held over the step: (lag_fast,
    lag_slow, the turbulence the rotor sees)."""
    t_fast, t_slow, _ = rotor_filter(v_mean, params)
    keep_fast = jnp.exp(-params.delta_t / t_fast)
    keep_slow = jnp.exp(-params.delta_t / t_slow)
    lag_fast = keep_fast * lag_fast + (1.0 - keep_fast) * v_turb
    lag_slow = keep_slow * lag_slow + (1.0 - keep_slow) * v_turb
    return lag_fast, lag_slow, rotor_blend(lag_fast, lag_slow, v_turb, v_mean, params)


def established_lags(key, v_turb, v_mean, params: WindTurbineParams):
    """The filter's two lags as a long run leaves them, given the hub's
    turbulence ``v_turb``: the stepped turbulence and its two stepped lags are
    jointly normal, so this is their stationary law conditioned on it. With c_i
    = Cov(lag_i, u) / var and q_ij = Cov(lag_i, lag_j) / var, from the
    recursions' own fixed point (d the turbulence's decay, e_i a lag's)::

        c_i  = (1 - e_i) / (1 - e_i d)
        q_ij = (e_i (1 - e_j) d c_i + e_j (1 - e_i) d c_j + (1 - e_i)(1 - e_j))
               / (1 - e_i e_j)
    """
    p = params
    t_fast, t_slow, _ = rotor_filter(v_mean, p)
    d = jnp.exp(-p.delta_t / turbulence_time_constant(v_mean, p))
    e = jnp.exp(-p.delta_t / jnp.stack([t_fast, t_slow]))
    c = (1.0 - e) / (1.0 - e * d)
    cross = e[:, None] * (1.0 - e[None, :]) * d * c[:, None]
    q = (cross + cross.T + (1.0 - e[:, None]) * (1.0 - e[None, :])) / (
        1.0 - e[:, None] * e[None, :]
    )
    cov = turbulence_sigma(v_mean, p) ** 2 * (q - c[:, None] * c[None, :])
    l11 = jnp.sqrt(jnp.maximum(cov[0, 0], 0.0))
    l21 = jnp.where(l11 > 0.0, cov[0, 1] / jnp.maximum(l11, 1e-12), 0.0)
    l22 = jnp.sqrt(jnp.maximum(cov[1, 1] - l21**2, 0.0))
    z = jax.random.normal(key, (2,))
    return c[0] * v_turb + l11 * z[0], c[1] * v_turb + l21 * z[0] + l22 * z[1]


def gust_magnitude(v_hub, params: WindTurbineParams):
    """The extreme operating gust's V_gust, m/s [S13]."""
    v_e1 = 0.8 * 1.4 * params.v_ref
    diameter = 2.0 * params.R
    return jnp.minimum(
        1.35 * (v_e1 - v_hub),
        3.3
        * turbulence_sigma(v_hub, params)
        / (1.0 + 0.1 * diameter / params.turbulence_lambda1),
    )


def gust(t, v_hub, t0, params: WindTurbineParams, size=0.0):
    """The gust's departure from the mean at time ``t`` (s), for a gust that
    starts at ``t0`` (none if negative) [S13]. ``size`` is its V_gust as it
    started (m/s); 0 reads it off the params at ``v_hub``."""
    tau = t - t0
    on = (t0 >= 0.0) & (tau >= 0.0) & (tau <= EOG_SECONDS)
    shape = jnp.sin(3.0 * jnp.pi * tau / EOG_SECONDS) * (
        1.0 - jnp.cos(2.0 * jnp.pi * tau / EOG_SECONDS)
    )
    magnitude = jnp.where(size > 0.0, size, gust_magnitude(v_hub, params))
    return jnp.where(on, -0.37 * magnitude * shape, 0.0)


def mean_wind(state: "WindTurbineState", key, params: WindTurbineParams):
    """The mean wind's next ``(score, value, range's low end, high end)``. In a
    stream (``v_mean_tau`` > 0) the score is an Ornstein-Uhlenbeck process,
    stationary N(0, 1), and the mean wind its quantile on the range: uniform on
    ``v_mean_range`` in the long run, the law a window draws it from
    (docs/proposals/long-strata.md, E4). The range's ends close their gap to
    ``v_mean_range`` at the score's rate, so after a switch the mean wind moves
    to the new regime's over ``v_mean_tau``. In a window all hold."""
    p = params
    tau = jnp.maximum(p.v_mean_tau, p.delta_t)
    a = jnp.exp(-p.delta_t / tau)
    eps = jax.random.normal(
        jax.random.fold_in(jax.random.fold_in(key, state.time), _MEAN_WIND)
    )
    z = a * state.v_mean_z + jnp.sqrt(-jnp.expm1(-2.0 * p.delta_t / tau)) * eps
    lo, hi = p.v_mean_range
    lo = lo + (state.v_mean_lo - lo) * a
    hi = hi + (state.v_mean_hi - hi) * a
    v = lo + (hi - lo) * jax.scipy.special.ndtr(z)
    moves = p.v_mean_tau > 0.0
    return (
        jnp.where(moves, z, state.v_mean_z),
        jnp.where(moves, v, state.v_mean),
        jnp.where(moves, lo, state.v_mean_lo),
        jnp.where(moves, hi, state.v_mean_hi),
    )


def tower_base_moment(x_tower, params: WindTurbineParams):
    """Fore-aft bending moment at the tower base, N m: the mode's elastic force
    at the top times the tower's height."""
    return tower_stiffness(params) * x_tower * params.tower_height


def _open_ranges(stack, depth, last):
    """Each open range (MN m), bottom first: between neighbours in the stack, and
    from its top to ``last``; 0 past the top."""
    index = jnp.arange(stack.shape[0])
    partner = jnp.where(index + 1 < depth, jnp.roll(stack, -1), last)
    return jnp.where(index < depth, jnp.abs(partner - stack) / 1.0e6, 0.0)


def rainflow_step(stack, depth, moment, direction, new, exponent):
    """One step of the tower's rainflow count (ASTM E1049, three-point rule) as
    the base moment goes from ``moment`` to ``new`` (N m).

    ``stack`` holds the open turning points, bottom first, ``depth`` of them, the
    record's first point at the bottom; ``direction`` is the way the moment last
    moved. Returns (stack, depth, direction, damage): the damage is the increase
    of the record's count so far, in (MN m)^m, with every open range a half cycle
    and ``new`` the record's last point. That count never falls: where a range Y
    closes under X, the ranges W, Y, X become the cycle Y and one range V = W - Y
    + X, and V^m + Y^m >= W^m + X^m.

    A reversal makes ``moment`` a turning point. Then, against ``new``: while the
    range X from the top to ``new`` is at least the range Y under it, Y closes,
    as a half cycle if it holds the record's first point (which goes), else as a
    cycle (both its points go). A turning point that finds the stack full first
    closes the innermost pair as a cycle (PHYSICS.md, D5)."""
    size = stack.shape[0]
    slot = jnp.arange(size)
    before = _open_ranges(stack, depth, moment)
    way = jnp.sign(new - moment)
    turned = (direction != 0.0) & (way != 0.0) & (way != direction)
    full = turned & (depth >= size)
    inner = jnp.abs(stack[size - 1] - stack[size - 2]) / 1.0e6
    closed = jnp.where(full, inner**exponent, 0.0)
    depth = jnp.where(full, depth - 2, depth)
    stack = jnp.where(turned & (slot == depth), moment, stack)
    depth = jnp.where(turned, depth + 1, depth)
    for _ in range(size):
        top = stack[jnp.maximum(depth - 1, 0)]
        under = stack[jnp.maximum(depth - 2, 0)]
        y = jnp.abs(top - under)
        close = (depth >= 2) & (jnp.abs(new - top) >= y)
        first = close & (depth == 2)
        count = jnp.where(first, 0.5, 1.0)
        closed = closed + jnp.where(close, count * (y / 1.0e6) ** exponent, 0.0)
        stack = jnp.where(first & (slot == 0), stack[1], stack)
        depth = jnp.where(first, 1, jnp.where(close, depth - 2, depth))
    after = _open_ranges(stack, depth, new)
    damage = closed + 0.5 * jnp.sum(after**exponent - before**exponent)
    direction = jnp.where(way == 0.0, direction, way)
    return stack, depth, direction, jnp.maximum(damage, 0.0)


def compute_velocity(
    position, action, v_wind, params: WindTurbineParams, power_limit=None
):
    """RHS for ``[omega, pitch, torque, x_tower, v_tower]``, and the induced
    velocity as a sixth state when given. ``action`` is the step's ``(pitch
    rate, torque rate)``, constant over the step. With ``power_limit`` (W) the
    converter loads the rotor with no more torque than delivers it at this
    speed, wherever the torque's ramp has got to.

    With the sixth state the tables, which hold equilibrium induction, are read
    at the wind that gives the rotor plane its lagging inflow, ``v_rel - (w -
    w_qs)``: an up-step in wind or a pitch move changes the loads at once and
    then relaxes as the wake catches up, Oye's overshoot.
    """
    p = params
    omega, pitch, torque, x, xdot = (position[i] for i in range(5))
    v_rel = v_wind - xdot
    rates = [action[0], action[1]]
    if position.shape[0] > 5:
        w_qs, tau = induction(omega, v_rel, pitch, p)
        w = position[5]
        v_eff = v_rel - p.dynamic_inflow * (w - w_qs)
        dw = (w_qs - w) / tau
    else:
        v_eff = v_rel
    tau_aero, _ = aerodynamic_torque(omega, v_eff, pitch, p)
    thrust = rotor_thrust(omega, v_eff, pitch, p)
    load = (
        torque
        if power_limit is None
        else jnp.minimum(torque, power_limit_torque(omega, power_limit, p))
    )
    domega = (tau_aero - p.N_gear * load) / drivetrain_inertia(p)
    accel = (
        thrust - tower_damping(p) * xdot - tower_stiffness(p) * x
    ) / p.tower_modal_mass
    out = [domega, *rates, xdot, accel]
    if position.shape[0] > 5:
        out.append(dw)
    return jnp.stack(out), None


def rotor_acceleration(state: "WindTurbineState", params: WindTurbineParams):
    """d omega / dt at ``state``, rad/s^2, in the free wind the rotor last saw:
    the tower top held still. A turbine's controllers act on a speed with the
    structure's motion filtered out of it [S1 Sec. 7.1; S2 Sect. 2.1]; read
    through the tower top's velocity, the supervisor closed a loop through the
    tower and rang it at its first mode (2026-12-04)."""
    position = jnp.stack(
        [
            state.omega,
            state.pitch,
            state.torque,
            state.x_tower,
            jnp.zeros_like(state.v_tower),
            state.w_induced,
        ]
    )
    return compute_velocity(position, (0.0, 0.0), state.v_wind, params)[0][0]


def supervisor_margin(omega, acceleration, params: WindTurbineParams):
    """The overspeed supervisor's h, rad/s, at rotor speed ``omega`` (rad/s)
    accelerating at ``acceleration`` (rad/s^2): omega + a^2 / (2 alpha) less
    ``supervisor_speed`` times rated. a is the acceleration made smooth, eps
    softplus(acceleration / eps) per second (eps ``supervisor_width`` times
    rated speed), and alpha the slowest the pitch brakes the rotor at its rate:
    S1's sensitivity at fine pitch (``supervisor_sensitivity``) over the rated
    speed and the drivetrain's inertia. So a^2 / (2 alpha) is how far the rotor
    runs on while the pitch, turned toward feather now, takes back its
    acceleration."""
    p = params
    rated = omega_rated(p)
    width = p.supervisor_width * rated
    alpha = (
        p.supervisor_sensitivity
        / rated
        * jnp.radians(p.pitch_rate_max)
        / drivetrain_inertia(p)
    )
    lead = width * jax.nn.softplus(acceleration / width)
    return omega + lead**2 / (2.0 * alpha) - p.supervisor_speed * rated


#: The supervisor's look-ahead, steps: 4 s, longer than the pitch takes from
#: fine pitch to its balance in the strongest wind a reset draws (36 deg at 8
#: deg/s).
SUPERVISOR_STEPS = 16
#: The extreme operating gust's rise envelope per unit of V_gust, on a 0.05 s grid
#: of lead times: the most the gust's shape (``gust``) climbs within each lead,
#: from any point of it, never falling as the lead grows.
_LEAD = 0.05
_SHAPE = -0.37 * (
    np.sin(3.0 * np.pi * np.arange(0.0, EOG_SECONDS, _LEAD) / EOG_SECONDS)
    * (1.0 - np.cos(2.0 * np.pi * np.arange(0.0, EOG_SECONDS, _LEAD) / EOG_SECONDS))
)
_LATER = np.arange(_SHAPE.size)[:, None] + np.arange(_SHAPE.size + 1)[None, :]
GUST_RISE = np.maximum.accumulate(
    np.max(_SHAPE[np.minimum(_LATER, _SHAPE.size - 1)] - _SHAPE[:, None], axis=0)
)


def gust_rise(lead, v_mean, params: WindTurbineParams):
    """The most the extreme operating gust at mean wind ``v_mean`` can raise the
    wind within ``lead`` s from any point of it, m/s (``GUST_RISE``)."""
    lead = jnp.asarray(lead)
    # In the lead's own dtype: a float64 table under a float32 lead (or the
    # reverse, under x64) meets a compiled interp of the other's shape.
    table = jnp.asarray(GUST_RISE, lead.dtype)
    index = jnp.arange(GUST_RISE.size, dtype=lead.dtype) * _LEAD
    return gust_magnitude(v_mean, params) * jnp.interp(lead, index, table)


def run_on(state: "WindTurbineState", params: WindTurbineParams):
    """The highest speed the rotor reaches, rad/s, if its pitch turns toward
    feather now at its rate and the generator loads to the set point, in the
    free wind the rotor sees now (the tower top held still, as in
    ``rotor_acceleration``), its wake held where it is, rising as fast as the
    extreme operating gust can (``gust_rise``, the design gust of the turbine's
    class at this mean wind [S13]): the rotor's own torque balance over
    ``SUPERVISOR_STEPS`` steps, read as a smooth maximum (a log-sum-exp at a
    tenth of the supervisor's width, at most 0.3 of it over the maximum)."""
    p = params
    inertia = drivetrain_inertia(p)
    # The free wind, the tower top held still (``rotor_acceleration``).
    w_qs, _ = induction(state.omega, state.v_wind, state.pitch, p)
    v_eff = state.v_wind - p.dynamic_inflow * (state.w_induced - w_qs)

    def ahead(carry, rise):
        omega, pitch, torque = carry
        tau, _ = aerodynamic_torque(omega, v_eff + rise, pitch, p)
        load = jnp.minimum(torque, power_limit_torque(omega, state.target_power, p))
        omega = jnp.maximum(omega + p.delta_t * (tau - p.N_gear * load) / inertia, 1e-3)
        pitch = jnp.minimum(pitch + p.pitch_rate_max * p.delta_t, p.pitch_max)
        torque = jnp.minimum(torque + p.torque_rate_max * p.delta_t, p.torque_max)
        return (omega, pitch, torque), omega

    start = (state.omega, state.pitch, state.torque)
    leads = p.delta_t * jnp.arange(1.0, SUPERVISOR_STEPS + 1.0)
    _, omegas = jax.lax.scan(ahead, start, gust_rise(leads, state.v_mean, p))
    scale = 0.1 * p.supervisor_width * omega_rated(p)
    speeds = jnp.concatenate([jnp.reshape(state.omega, (1,)), omegas])
    return scale * jax.nn.logsumexp(speeds / scale)


def supervisor_level(state: "WindTurbineState", params: WindTurbineParams):
    """The overspeed supervisor's level s in [0, 1] at ``state``: how far the
    next step's commands are taken toward its protection (``compute_next_state``).
    s = sigmoid(h / eps), eps ``supervisor_width`` times rated speed, 0 with the
    supervisor off. h is the larger, smoothly, of two run-ons past the
    supervisor's speed, each of which misses a case the other holds (2026-12-02):

    - ``supervisor_margin``: speed and acceleration, braked no faster than S1's
      sensitivity at fine pitch allows. It holds a gust that rises while the
      pitch turns (the extreme operating gust after its dip), but at a tip-speed
      ratio near 4, in strong wind at fine pitch, turning toward feather first
      raises Cp, and a rotor slowed by feathering and then sent to fine pitch at
      20 to 25 m/s ran on to 1.21 to 1.37 times rated on it alone.
    - ``run_on``: the rotor's own torque balance under the feather, which reads
      that rise of Cp, in a wind rising as fast as the design gust can. Held
      where it was, a rotor slowed and pitched fine as the extreme gust began to
      rise ran on to 1.21 to 1.30 times rated (21 m/s, the gust's rise 9 m/s in
      2.5 s).

    On speed alone, a controller driving the pitch to fine at 25 m/s reaches
    1.29 times rated with the supervisor at 1.10."""
    p = params
    width = p.supervisor_width * omega_rated(p)
    bound = supervisor_margin(state.omega, rotor_acceleration(state, p), p)
    ahead = run_on(state, p) - p.supervisor_speed * omega_rated(p)
    scale = 0.1 * width
    h = scale * jnp.logaddexp(bound / scale, ahead / scale)
    return jnp.where(p.supervisor > 0.5, jax.nn.sigmoid(h / width), 0.0)


def _ramp(command, now, rate, dt):
    """The constant rate that moves an actuator toward ``command`` at most at
    ``rate``, ending on it if it is within reach this step [S1 Table 7-2]."""
    return jnp.clip((command - now) / dt, -rate, rate)


@partial(jax.jit, static_argnames=["integration_method"])
def compute_next_state(
    action_raw: jnp.ndarray,
    state: WindTurbineState,
    params: WindTurbineParams,
    key: jax.Array,
    integration_method: str = "rk4_4",
):
    """``action_raw`` is ``[pitch_raw, torque_raw]`` in [-1, 1]."""
    p = params
    pitch_cmd = convert_raw_action_to_range(
        action_raw[0], min_action=p.pitch_min, max_action=p.pitch_max
    )
    torque_cmd = convert_raw_action_to_range(
        action_raw[1], min_action=0.0, max_action=p.torque_max
    )
    # The overspeed supervisor blends its protection into the commands: feather,
    # and the generator loaded to the set point (``supervisor_level``).
    level = supervisor_level(state, p)
    pitch_cmd = (1.0 - level) * pitch_cmd + level * p.pitch_max
    torque_cmd = (1.0 - level) * torque_cmd + level * p.torque_max
    # The safety system, once tripped, feathers whatever the controller sends [S4].
    tripped = state.feathered > 0.5
    pitch_cmd = jnp.where(tripped, p.pitch_max, pitch_cmd)
    # The converter holds electrical power at or under the set point this step
    # ends on, the rating or a curtailment's level (owner, 2026-11-23; S1 holds
    # constant power in Region 3 and gives only a torque margin): through the
    # step it loads the rotor with no more torque than that (``compute_velocity``),
    # and the torque the step ends on is the one it delivers.
    t_derate = (state.time + 1 - state.derate_c0) * p.delta_t
    derated = (
        (state.derate_t0 >= 0.0)
        & (t_derate >= state.derate_t0)
        & (t_derate < state.derate_until)
    )
    rating = jnp.where(derated, state.derate_level, p.rating)
    set_point = rating * p.P_rated

    # Normal turbulence about the mean at the hub: an Ornstein-Uhlenbeck process
    # with the Kaimal integral time scale and IEC's sigma, stepped exactly. Drawn
    # from a key folded with ``state.time``, so a constant key still gives a
    # process. The rotor sees it through its spatial filter; the gust, one
    # coherent rise over the whole disc, reaches it whole.
    noise = jax.random.normal(jax.random.fold_in(key, state.time))
    decay = jnp.exp(-p.delta_t / turbulence_time_constant(state.v_mean, p))
    sigma = turbulence_sigma(state.v_mean, p)
    v_turb = state.v_turb * decay + sigma * jnp.sqrt(1.0 - decay**2) * noise
    lag_fast, lag_slow, v_rotor = rotor_turbulence(
        state.v_lag_fast, state.v_lag_slow, v_turb, state.v_mean, p
    )
    t_gust = (state.time + 1 - state.gust_c0) * p.delta_t
    gust_now = gust(t_gust, state.v_mean, state.gust_t0, p, state.gust_size)
    # 0.1 m/s: a numerical floor, never reached
    v_wind = jnp.maximum(state.v_mean + v_rotor + gust_now, 0.1)
    # The anemometer, a few metres behind the rotor, reads the wind the rotor
    # sees as it sees it, and the small-scale turbulence the disc averages away:
    # a point's turbulence less what the rotor's filter makes of it, from a draw
    # independent of the rotor's, so it neither leads nor trails the rotor's wind
    # (owner, 2026-11-29).
    point_noise = jax.random.normal(
        jax.random.fold_in(jax.random.fold_in(key, _POINT), state.time)
    )
    v_point = state.v_point * decay + sigma * jnp.sqrt(1.0 - decay**2) * point_noise
    point_fast, point_slow, point_seen = rotor_turbulence(
        state.v_point_fast, state.v_point_slow, v_point, state.v_mean, p
    )
    v_hub = jnp.maximum(state.v_mean + v_rotor + (v_point - point_seen) + gust_now, 0.1)

    rates = (
        _ramp(pitch_cmd, state.pitch, p.pitch_rate_max, p.delta_t),
        _ramp(torque_cmd, state.torque, p.torque_rate_max, p.delta_t),
    )
    new, _ = integrate_dynamics(
        positions=jnp.stack(
            [
                state.omega,
                state.pitch,
                state.torque,
                state.x_tower,
                state.v_tower,
                state.w_induced,
            ]
        ),
        delta_t=p.delta_t,
        compute_velocity=partial(
            compute_velocity,
            action=rates,
            v_wind=v_wind,
            params=p,
            power_limit=set_point,
        ),
        method=integration_method,
    )
    omega = jnp.maximum(new[0], 1e-3)  # numerical floor: tau_aero = P / omega
    # An actuator whose command is within reach ends the step on it (``_ramp``):
    # the sub-steps add up its rate's pieces, which in float32 can stop an ulp
    # short (89.9999924 deg for a feather to 90 at four sub-steps).
    reached = (
        jnp.abs(pitch_cmd - state.pitch) <= p.pitch_rate_max * p.delta_t,
        jnp.abs(torque_cmd - state.torque) <= p.torque_rate_max * p.delta_t,
    )
    pitch = jnp.clip(jnp.where(reached[0], pitch_cmd, new[1]), p.pitch_min, p.pitch_max)
    torque = jnp.clip(jnp.where(reached[1], torque_cmd, new[2]), 0.0, p.torque_max)
    torque = jnp.minimum(torque, power_limit_torque(omega, set_point, p))
    position = jnp.stack([omega, pitch, torque, new[3], new[4], new[5]])
    accel = compute_velocity(position, (0.0, 0.0), v_wind, p)[0][4]
    over = omega >= p.overspeed_factor * omega_rated(p)
    moment = tower_base_moment(new[3], p)
    stack, depth, direction, damage = rainflow_step(
        state.moment_stack,
        state.moment_depth,
        state.moment,
        state.moment_dir,
        moment,
        p.fatigue_exponent,
    )
    v_mean_z, v_mean, v_mean_lo, v_mean_hi = mean_wind(state, key, p)
    down = tripped | over

    stepped = state.replace(
        omega=omega,
        pitch=pitch,
        torque=torque,
        x_tower=new[3],
        v_tower=new[4],
        w_induced=new[5],
        a_tower=accel,
        v_wind=v_wind,
        v_hub=v_hub,
        v_point=v_point,
        v_point_fast=point_fast,
        v_point_slow=point_slow,
        v_turb=v_turb,
        v_lag_fast=lag_fast,
        v_lag_slow=lag_slow,
        v_mean=v_mean,
        v_mean_z=v_mean_z,
        v_mean_lo=v_mean_lo,
        v_mean_hi=v_mean_hi,
        torque_cmd=torque_cmd,
        power=electrical_power(omega, torque, p),
        target_power=set_point,
        feathered=jnp.where(down, 1.0, 0.0),
        down_steps=jnp.where(down, state.down_steps + 1, 0),
        moment=moment,
        moment_dir=direction,
        moment_stack=stack,
        moment_depth=depth,
        damage=damage,
        pitch_travel=jnp.abs(pitch - state.pitch),
        time=state.time + 1,
    )
    return stepped.replace(supervision=supervisor_level(stepped, p)), None


# Deliberately not jitted: callers that want it fused jit ``step_env``.
def get_obs(state: WindTurbineState, params: WindTurbineParams):
    """``[omega_rpm, pitch_deg, torque_pct, P_MW, rating_P_MW, a_fa, v_nacelle,
    supervisor]``.

    The turbine controller's readings: rotor speed, pitch, generator torque and
    power [S1 Sec. 7]; the rating's power, a set point known ahead [S9 Ex. 29];
    the nacelle accelerometer's fore-aft reading, m/s^2 [S3, S5]; the nacelle
    anemometer, m/s [S6], which stands a few metres behind the rotor and reads
    the hub's point wind as the rotor sees it: the rotor's wind and the
    small-scale turbulence the disc averages away; and the overspeed
    supervisor's level s, which the controller has (``supervisor_level``), so
    the agent can tell when its commands are taken over (target-mdp.md, A2).
    """
    p = params
    return jnp.array(
        [
            state.omega * RPM_PER_RAD_S,
            state.pitch,
            100.0 * state.torque / p.torque_max,
            state.power / 1.0e6,
            state.target_power / 1.0e6,
            state.a_tower,
            state.v_hub,
            state.supervision,
        ]
    )


def check_is_terminal(state: WindTurbineState, params: WindTurbineParams, xp=jnp):
    """A trip is the safety system's feather [S4]: no other limit trips. It
    is the step the turbine goes down; the steps it stays down are not trips."""
    terminated = (state.feathered > 0.5) & (state.down_steps == 1)
    truncated = state.time >= params.max_steps_in_episode
    return terminated, truncated


def wind_power(v_wind, params: WindTurbineParams):
    """Electrical power the wind carries at the table's peak Cp, W."""
    p = params
    return p.eta_gen * 0.5 * p.rho * rotor_area(p) * v_wind**3 * CP_MAX


def available_power(state, params: WindTurbineParams, xp=jnp):
    """What the wind makes available, W: the rating's power, or less where the
    wind at peak Cp falls short of it."""
    return xp.minimum(state.target_power, wind_power(state.v_wind, params))


def lost_production(state, params: WindTurbineParams, power, xp=jnp):
    """MWh short of the available power over one step; over-production is free."""
    short = xp.maximum(available_power(state, params, xp) - power, 0.0)
    return short / 1.0e6 * params.delta_t / 3600.0


def tower_cost(params: WindTurbineParams):
    """The tower's cost, $."""
    p = params
    return p.capex_per_kw * p.P_rated / 1e3 * p.turbine_share * p.tower_share


def pitch_system_cost(params: WindTurbineParams):
    """The pitch system's cost, $."""
    p = params
    return p.capex_per_kw * p.P_rated / 1e3 * p.turbine_share * p.pitch_share


def life_steps(params: WindTurbineParams):
    return params.design_life_years * 365.25 * 24.0 * 3600.0 / params.delta_t


def compute_reward_terms(
    state: WindTurbineState, params: WindTurbineParams, xp=jnp, tripped=None
):
    """The score's terms in dollars, each >= 0: production lost against what
    the wind made available, the tower's fatigue and the pitch system's wear,
    each at its share of the turbine's cost over its design life. A trip
    charges its restart once (``reward.with_trip``), and the steps the turbine
    is down after it cost nothing more: the restart's price covers them.

    ``tripped`` marks a measured copy (``base.measured_reward``): its trip comes
    from the true state, and its power from the meter.
    """
    p = params
    if tripped is None:
        tripped, _ = check_is_terminal(state, p, xp)
        power = electrical_power(state.omega, state.torque, p)
    else:
        power = state.power
    life = life_steps(p)
    terms = {
        "lost": lost_production(state, p, power, xp) * p.energy_price,
        "tower": tower_cost(p) * state.damage / (p.tower_damage_design * life),
        "pitch": pitch_system_cost(p)
        * state.pitch_travel
        / (p.pitch_travel_design * life),
    }
    down = state.feathered > 0.5
    terms = {k: xp.where(down, 0.0, v) for k, v in terms.items()}
    return R.with_trip(terms, tripped, R.trip_cost(p), xp)


def compute_reward(state: WindTurbineState, params: WindTurbineParams, xp=jnp):
    return R.total(compute_reward_terms(state, params, xp), xp)
