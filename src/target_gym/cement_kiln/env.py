"""
Cement rotary kiln — 1-D axial model with counter-current gas.

See ``PHYSICS.md`` in this directory for provenance, the parameter table and
the validation targets. Method: ``docs/PHYSICS_METHODOLOGY.md``.

Layout (a 3000 t/day dry-process kiln with preheater and precalciner)::

    hot meal (800 C, 92 % calcined)
        |
        v
    +===========================================================+
    |  solid  ---------------------------------------------->   |   clinker
    |  gas    <----------------------------------------------   | <-- burner
    +===========================================================+
        |                                                       ^
        v exhaust to the precalciner            secondary air from the cooler

The kiln is discretised into ``n_zones`` axial slices. Each carries four
dynamic states -- solid temperature, refractory temperature, calcination extent
and free lime -- and the gas is solved **quasi-steady** by a single sweep from
the burner end, which is justified because gas crosses the kiln in about 8 s
against 25 minutes for the solid.

Why this environment exists
---------------------------
It is the suite's **transport-delay** problem, and the delay is emergent rather
than a delay block:

* **Half an hour of dead time.** Solid states are advected down the kiln, so a
  fuel change reaches the discharge only after the material does. Nothing in
  the model contains a delay parameter -- it falls out of the advection.
* **Kiln speed moves the delay itself.** Speed sets residence time and holdup
  together, so the second input does not just add heat somewhere else: it
  changes the plant's dynamics. That makes it genuinely different from fuel,
  not a second knob on the same response.
* **Free lime is ferociously temperature-sensitive.** The clinkerisation rate
  has an activation energy of 280 kJ/mol, so the reaction time constant runs
  from 20 minutes at 1230 C to under a minute at 1480 C. Small burning-zone
  errors become large quality errors.
* **The kiln is operated nearly blind.** Four states per zone are dynamic and
  the observation exposes a handful of measurements: two pyrometers, a gas
  thermocouple and the discharge assay. The axial profile -- which is what
  actually determines the product -- is hidden.
* **Both failure modes are irrecoverable.** Overheat and the charge sinters
  into rings that block the kiln; go cold and the reaction stops, and a cold
  kiln takes hours to bring back.
"""

from typing import Tuple

import jax
import jax.numpy as jnp
from flax import struct
from jax.tree_util import Partial as partial

from target_gym import reward as R
from target_gym.base import EnvParams, EnvState, actuator_field
from target_gym.integration import integrate_dynamics
from target_gym.utils import (
    convert_raw_action_to_range,
    log_scaled_reward,
    ou_decay,
    stationary_innovation,
)

R_GAS = 8.314
SIGMA = 5.67e-8
N_ZONES = 16

# Ornstein-Uhlenbeck raw-meal feed disturbance. 1/theta is about 20 min, so a
# feed swing persists comparably to the kiln's own transport delay.
FEED_OU_THETA = 8.3e-4


@struct.dataclass
class CementKilnParams(EnvParams):
    delta_t: float = 30.0
    max_steps_in_episode: int = 700  # 5.8 h at dt = 30 s

    # ---- Reward (docs/reward-shaping.md; version 2) ----
    # Floor: the shipped MPC's long-run mean free-lime error under the shipped
    # raw-meal disturbance, 4.9e-5 (fraction; the lowest of three seeds,
    # 4.9 / 6.5 / 8.4e-5, PID 7.0-10.1e-4) over 1560 hold steps after a
    # 180-step burn-in, `scripts/measure_hold.py`; an upper bound on the
    # achievable floor. That is the current oracle,
    # planning on the mean feed with a larger sampling budget; it held 3.3e-4
    # before. e_tol = 0 provisionally: the free-lime specification band comes
    # from the plant's quality system and is to be supplied. Fuel above the
    # hold-phase rate (1.824 kg/s, PID; MPC 1.790) is charged at weight 1.
    reward_version: int = 2
    # The MPC holds 4.9e-5 in the shipped disturbance, below the 5e-4 free-lime
    # assay resolution: the instrument sets the scale.
    e_floor: float = 5e-4
    e_tol: float = 0.0  # provisional; quality-system band to be supplied
    tracking_exponent: float = 2.0
    c_hold: float = 1.824  # kg/s fuel while holding (PID)
    running_weight: float = 1.0
    #: A tripped kiln's cost per step: the clinker it does not make, the nominal
    #: raw meal less its carbonate's CO2 (``clinker_rate``) at ``clinker_value``,
    #: 35.1 kg/s x 30 s x EUR 58.8/t (v1 money score, owner 2026-12-05).
    failure_cost: float = 61.938
    #: Restart time priced into a trip (``reward.trip_cost``; 24 h at 30 s steps).
    #: Unsourced, kept by the owner on 2026-12-05 ("Keep 24 h, noted unsourced"):
    #: FLSmidth's start-up patent brackets a restart's heat from a 3 h stop to the
    #: 30 h preheat after re-bricking (US 4,910,684). Tripping never pays at 24 h
    #: or 30 h; at the 3 h end it could (PHYSICS.md, Score).
    restart_steps: int = 2880
    #: Tracking cost per step at the floor, in the reward's units.
    #: The oracle's best hold: the lowest per-seed hold cost the shipped MPC
    #: demonstrated, in the reward's units (the MPC's 4.89e-5 hold in 5e-4 units).
    rho_floor_tracking: float = (4.89e-5 / 5e-4) ** 2
    rho_floor: float = (4.89e-5 / 5e-4) ** 2
    #: True where e_floor is a resolution, not a measured or certified floor.
    floor_is_documented_minimum: bool = False

    # -- geometry -------------------------------------------------------------
    diameter: float = 4.0  # m
    length: float = 60.0  # m
    slope: float = 0.035  # -
    # Static: it sizes the state arrays and indexes slices, so it must not be
    # traced. A different value simply retraces.
    n_zones: int = struct.field(pytree_node=False, default=N_ZONES)

    # Cross-section at ~10 % fill. The bed covers 3.25 m of the 12.57 m
    # circumference, and that covered arc is the regenerative wall-to-bed
    # contact path -- a major heat route, not a correction.
    w_bed_gas: float = 2.906  # m  exposed bed chord (gas <-> solid)
    w_wall_gas: float = 9.313  # m  exposed wall arc (gas <-> wall)
    w_wall_bed: float = 3.253  # m  covered arc      (wall <-> solid)

    refractory_thickness: float = 0.20  # m
    rho_refractory: float = 2200.0  # kg/m3
    cp_refractory: float = 900.0  # J/(kg K)
    U_shell: float = 4.0  # W/(m2 K) through shell to ambient

    # -- material -------------------------------------------------------------
    raw_meal_nominal: float = 53.82  # kg/s raw meal to the preheater
    caco3_fraction: float = 0.79  # -    carbonate in raw meal
    calcination_upstream: float = 0.92  # -    done in the precalciner
    cp_solid: float = 1000.0  # J/(kg K)
    cp_gas: float = 1150.0  # J/(kg K)
    bulk_density: float = 1400.0  # kg/m3
    angle_of_repose: float = 35.0  # deg

    # -- thermochemistry ------------------------------------------------------
    h_calcination: float = 1780e3  # J/kg CaCO3
    h_clinkerisation: float = 420e3  # J/kg free lime converted
    A_calcination: float = 1.5199e5  # 1/s
    E_calcination: float = 170e3  # J/mol
    A_clinker: float = 4.7308e6  # 1/s
    E_clinker: float = 280e3  # J/mol

    # -- combustion -----------------------------------------------------------
    fuel_lhv: float = 26e6  # J/kg  coal
    air_fuel_ratio: float = 10.5  # kg gas per kg fuel
    excess_air: float = 1.15  # -
    flame_length: float = 15.0  # m
    emissivity_gas: float = 0.25  # -    CO2/H2O bands
    h_convective: float = 30.0  # W/(m2 K)
    h_wall_bed: float = 500.0  # W/(m2 K) covered-wall contact

    # -- boundary conditions --------------------------------------------------
    T_feed: float = 1073.0  # K  hot meal from the preheater (800 C)
    T_secondary_air: float = 1373.0  # K  from the clinker cooler (1100 C)
    T_ambient: float = 300.0  # K

    # -- actuators ------------------------------------------------------------
    fuel_min: float = 1.2  # kg/s
    precision_floor: float = 5e-4  # free-lime fraction, laboratory assay resolution
    fuel_max: float = 2.40  # kg/s
    rpm_min: float = 2.0
    rpm_max: float = 4.5
    fuel_nominal: float = 1.78  # kg/s
    rpm_nominal: float = 3.0

    # -- disturbance ----------------------------------------------------------
    feed_noise_std: float = 2.0  # kg/s stationary std of the feed swing

    # -- task -----------------------------------------------------------------
    #: The day's free-lime limit (state ``target_lime``), drawn per window: the
    #: sourced span is 0.6 to 2.0 % (Lafarge US 5,650,005; Pretoria Portland
    #: Cement US 6,790,034 rejects clinker above about 2 %), drawn in 1.0 to
    #: 2.0 % (owner, 2026-12-05, "Drawn limit, agent's own margin").
    target_lime_range: Tuple[float, float] = (0.010, 0.020)
    # Error scale for the MPC's tracking term, not read by ``compute_reward``.
    # See "Why the MPC does not minimise the reward" in docs/baselines.md.
    lime_band: float = 0.006  # fractional free lime
    T_bz_max: float = 1900.0  # K  ring formation / melting
    T_bz_min: float = 1620.0  # K  the kiln has gone cold: the charge stops
    #                                 clinkering and recovery takes hours,
    #                                 longer than an episode
    #: Discharge free lime at which the kiln is running raw and trips
    #: (provisional, 5 %). Below ``T_bz_min`` is not the only way to go cold:
    #: at minimum fuel the burning zone holds just above it while free lime
    #: climbs past 30 %, so without this limit a cold kiln was charged its
    #: tracking cost for as long as it ran, and ``failure_cost`` (sized on
    #: this 5 %) was worth only ~400 such steps.
    lime_max: float = 0.05
    # ``T_wall_max`` is gone. It terminated the episode 111 K above a
    # refractory the contract says runs several hundred degrees too hot,
    # because clinker coating is not modelled -- deviation D1 states plainly
    # that the wall temperature "should not be read as a prediction". A live
    # trip cannot rest on a disclaimed quantity, and it was not needed:
    # ``T_bz_max`` already catches ring formation, which is where the kiln
    # actually fails, and it is on the solid, which *is* validated.
    # Zeroed for the 0.6 line: this phase scores setpoint tracking alone.
    # A running cost is a real part of every one of these plants, but its
    # weight against tracking accuracy is a design decision this library has
    # not earned yet, and an arbitrary one turns a tracking benchmark into a
    # multi-objective problem whose Pareto point nobody chose. The glass
    # furnace showed the cost of getting it wrong: its MPC sat 6 K cold with
    # fuel at minimum 80% of the time, because a 0.1 fuel weight against a
    # quadratic tracking surrogate made that the optimum of the objective it
    # was given. The field and the term stay, so a weight can be restored
    # once there is a defensible way to set it. See docs/roadmap.md.
    fuel_weight: float = 0.0  # was 0.05
    # -- money (v1 item 2; docs/proposals/v1-cement-kiln.md, P1 to P5) --------
    #: Coal delivered to a European port, ARA CIF 2024 (IEA, Coal 2025, Prices
    #: and costs), USD per t at 6,000 kcal/kg NAR, 25.1208 GJ/t.
    coal_price_usd: float = 113.0
    coal_price_basis: float = 25.1208e9  # J/t
    usd_per_eur: float = 1.0824  # ECB reference rate, 2024 average
    #: Other bituminous coal, 94.6 t CO2/TJ (EU 2018/2066 Annex VI, IPCC 2006).
    co2_factor: float = 94.6e-12  # t CO2 per J
    co2_price: float = 64.8  # EUR/t, EU allowance, 2024 average (EEA)
    #: Clinker, extra-EU import value 2024 (Eurostat DS-045409, CN 25231000).
    clinker_value: float = 58.8  # EUR/t
    #: Off-spec clinker, whole value over the limit (owner, 2026-12-05,
    #: "Whole value if room holds both ends"), unsourced; and the bracket's low
    #: end, EUR per t per percent of free lime over the limit (-2 % strength
    #: per +1 % free lime, Alsop via ZKG 1/2021), 0 as scored.
    off_spec_value: float = 58.8  # EUR/t
    off_spec_per_percent: float = 0.0  # EUR/t per % free lime over the limit


#: Units of the CementKilnParams fields, for the generated environment pages.
PARAM_UNITS = {
    "reward_version": "-",
    "e_floor": "-",
    "e_tol": "-",
    "tracking_exponent": "-",
    "c_hold": "kg/s",
    "running_weight": "-",
    "failure_cost": "EUR",
    "restart_steps": "steps",
    "rho_floor_tracking": "reward",
    "rho_floor": "reward",
    "diameter": "m",
    "length": "m",
    "slope": "-",
    "n_zones": "-",
    "w_bed_gas": "m",
    "w_wall_gas": "m",
    "w_wall_bed": "m",
    "refractory_thickness": "m",
    "rho_refractory": "kg/m^3",
    "cp_refractory": "J/(kg K)",
    "U_shell": "W/(m^2 K)",
    "raw_meal_nominal": "kg/s",
    "caco3_fraction": "-",
    "calcination_upstream": "-",
    "cp_solid": "J/(kg K)",
    "cp_gas": "J/(kg K)",
    "bulk_density": "kg/m^3",
    "angle_of_repose": "deg",
    "h_calcination": "J/kg",
    "h_clinkerisation": "J/kg",
    "A_calcination": "1/s",
    "E_calcination": "J/mol",
    "A_clinker": "1/s",
    "E_clinker": "J/mol",
    "fuel_lhv": "J/kg",
    "air_fuel_ratio": "-",
    "excess_air": "-",
    "flame_length": "m",
    "emissivity_gas": "-",
    "h_convective": "W/(m^2 K)",
    "h_wall_bed": "W/(m^2 K)",
    "T_feed": "K",
    "T_secondary_air": "K",
    "T_ambient": "K",
    "fuel_min": "kg/s",
    "precision_floor": "-",
    "fuel_max": "kg/s",
    "rpm_min": "rpm",
    "rpm_max": "rpm",
    "fuel_nominal": "kg/s",
    "rpm_nominal": "rpm",
    "feed_noise_std": "kg/s",
    "lime_band": "-",
    "T_bz_max": "K",
    "T_bz_min": "K",
    "lime_max": "-",
    "fuel_weight": "-",
    "coal_price_usd": "USD/t",
    "coal_price_basis": "J/t",
    "usd_per_eur": "USD/EUR",
    "co2_factor": "t/J",
    "co2_price": "EUR/t",
    "clinker_value": "EUR/t",
    "off_spec_value": "EUR/t",
    "off_spec_per_percent": "EUR/t per %",
}


@struct.dataclass
class CementKilnState(EnvState):
    T_solid: jnp.ndarray  # (n_zones,) K
    T_wall: jnp.ndarray  # (n_zones,) K
    alpha: jnp.ndarray  # (n_zones,) residual calcination extent
    lime: jnp.ndarray  # (n_zones,) free lime fraction
    T_gas: jnp.ndarray  # (n_zones,) K, quasi-steady
    T_exhaust: jnp.ndarray  # K at the kiln inlet (to the precalciner)
    fuel: jnp.ndarray  # kg/s
    rpm: jnp.ndarray
    raw_meal: jnp.ndarray  # kg/s (the disturbance)
    target_lime: jnp.ndarray

    actuator_held: jax.Array = actuator_field(2)

    # ---------------------------------------------------------------------------
    # Geometry and material flow
    # ---------------------------------------------------------------------------


def zone_length(params: CementKilnParams) -> float:
    return params.length / params.n_zones


def zone_centres(params: CementKilnParams) -> jnp.ndarray:
    return (jnp.arange(params.n_zones) + 0.5) * zone_length(params)


def kiln_feed_rate(raw_meal, params: CementKilnParams):
    """Hot meal actually entering the kiln.

    Calcination sheds CO2: CaCO3 -> CaO + CO2 loses 44 % of the carbonate mass,
    and 92 % of that has already happened in the precalciner. Feeding the kiln
    the *raw* meal rate overstates its thermal load by nearly 50 %.
    """
    co2 = params.caco3_fraction * 0.44
    return raw_meal * (1.0 - params.calcination_upstream * co2)


def residence_time(rpm, params: CementKilnParams):
    """Sullivan's correlation, the standard for rotary kilns (seconds)."""
    return (
        1.77
        * params.length
        * jnp.sqrt(params.angle_of_repose)
        / (params.slope * params.diameter * jnp.maximum(rpm, 0.1))
    )


def flame_profile(params: CementKilnParams) -> jnp.ndarray:
    """Heat release decaying away from the burner, normalised to one.

    A point source at the burner end dumps the entire firing rate into one
    slice, exhausts the gas immediately and leaves the rest of the kiln cold.
    Real flames extend 15-25 m.
    """
    distance = params.length - zone_centres(params)
    w = jnp.exp(-distance / params.flame_length)
    return w / jnp.sum(w)


# ---------------------------------------------------------------------------
# Heat transfer
# ---------------------------------------------------------------------------


def h_radiative(T_hot, T_cold, params: CementKilnParams):
    """Linearised gray-gas radiation plus a convective floor.

    Radiation dominates everywhere above about 1000 C, which is most of the
    kiln.
    """
    return (
        params.emissivity_gas * SIGMA * (T_hot**2 + T_cold**2) * (T_hot + T_cold)
        + params.h_convective
    )


def gas_sweep(T_solid, T_wall, fuel, params: CementKilnParams):
    """Solve the counter-current gas profile quasi-steadily.

    Marches from the burner end toward the feed end, releasing combustion heat
    along the flame and giving it up to the bed and the wall. Quasi-steady is
    justified by the timescales: gas crosses the kiln in about 8 s against
    25 minutes for the solid, a factor of ~180.
    """
    dz = zone_length(params)
    A_gs = params.w_bed_gas * dz
    A_gw = params.w_wall_gas * dz
    gas_flow = fuel * params.air_fuel_ratio * params.excess_air
    capacity = gas_flow * params.cp_gas
    release = flame_profile(params) * fuel * params.fuel_lhv

    def march(T_g, zone):
        T_s, T_w, q_release = zone
        T_g = jnp.clip(T_g + q_release / capacity, 300.0, 2900.0)
        q_s = h_radiative(T_g, T_s, params) * A_gs * (T_g - T_s)
        q_w = h_radiative(T_g, T_w, params) * A_gw * (T_g - T_w)
        T_next = jnp.clip(T_g - (q_s + q_w) / capacity, 400.0, 2900.0)
        return T_next, (T_g, q_s, q_w)

    T_exhaust, (T_gas, Q_gs, Q_gw) = jax.lax.scan(
        march,
        params.T_secondary_air,
        (T_solid, T_wall, release),
        reverse=True,
    )
    return T_gas, Q_gs, Q_gw, T_exhaust


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def _upwind(x, inlet):
    """Advective increment for material carried from the feed end."""
    return jnp.concatenate([jnp.array([inlet]), x[:-1]]) - x


def solid_flow(rpm, raw_meal, params: CementKilnParams):
    """The holdup of a zone (kg) and the rate the solid crosses it (1/s)."""
    feed = kiln_feed_rate(raw_meal, params)
    m_zone = feed * residence_time(rpm, params) / params.n_zones
    return m_zone, feed / jnp.maximum(m_zone, 1e-3)


def calcination_step(alpha, T_solid, rpm, raw_meal, h, params: CementKilnParams):
    """Calcination and its advection over ``h``, temperatures held.

    Returns ``alpha`` at the end and the mean calcination rate of each zone
    (1/s), which is what the step's reaction heat has to come from. The rate
    constant at the burning zone is 40 times what an explicit step of 30 s can
    follow, so the residual r = 1 - alpha takes the exponential Euler step
    (Hochbruck and Ostermann 2010, eq. 1.6), exact for a decay with a constant
    inflow s, at lam = k + v and phi = (1 - exp(-lam h)) / (lam h):

        r_end = exp(-lam h) r + h phi v s
        r_mean = phi r + (1 - phi) v s / lam

    Each zone's inflow is the mean of the one before it, marched down the kiln
    from the raw inlet as ``gas_sweep`` marches up it, so what a zone passes on
    over the step is what the next receives. Every weight is positive and they
    sum to at most 1, so a fraction stays a fraction at any ``h`` with no clip,
    and the ODE's steady states are the step's.
    """
    p = params
    v = solid_flow(rpm, raw_meal, p)[1]
    T = jnp.clip(T_solid, 300.0, 2400.0)
    k = p.A_calcination * jnp.exp(-p.E_calcination / (R_GAS * T))
    lam = k + v
    phi = -jnp.expm1(-lam * h) / (lam * h)

    def march(inflow, zone):
        r, k_i, lam_i, phi_i = zone
        mean = phi_i * r + (1.0 - phi_i) * v * inflow / lam_i
        return mean, (jnp.exp(-lam_i * h) * r + h * phi_i * v * inflow, k_i * mean)

    _, (residual, rate) = jax.lax.scan(
        march, jnp.ones_like(T[0]), (1.0 - alpha, k, lam, phi)
    )
    return 1.0 - residual, rate


def compute_velocity(
    position, action, raw_meal, params: CementKilnParams, calcination=None
):
    """Time derivatives of the stacked ``[T_solid, T_wall, alpha, lime]``.

    ``action`` is ``(fuel [kg/s], rpm)``. ``calcination`` is the rate of each
    zone (1/s) when a step has already worked it out; by default it is the
    ODE's own, k (1 - alpha).
    """
    n = params.n_zones
    T_solid = position[0:n]
    T_wall = position[n : 2 * n]
    alpha = jnp.clip(position[2 * n : 3 * n], 0.0, 1.0)
    lime = jnp.clip(position[3 * n : 4 * n], 0.0, 1.0)
    fuel, rpm = action
    p = params

    dz = zone_length(p)
    A_ws = p.w_wall_bed * dz
    A_shell = jnp.pi * p.diameter * dz
    C_wall = A_shell * p.refractory_thickness * p.rho_refractory * p.cp_refractory

    m_zone, v_adv = solid_flow(rpm, raw_meal, p)

    T_solid = jnp.clip(T_solid, 300.0, 2400.0)
    T_wall = jnp.clip(T_wall, 300.0, 2400.0)
    T_gas, Q_gs, Q_gw, _ = gas_sweep(T_solid, T_wall, fuel, p)
    Q_ws = p.h_wall_bed * A_ws * (T_wall - T_solid)

    # -- reactions ------------------------------------------------------------
    k_calc = p.A_calcination * jnp.exp(-p.E_calcination / (R_GAS * T_solid))
    k_sint = p.A_clinker * jnp.exp(-p.E_clinker / (R_GAS * T_solid))
    d_alpha = k_calc * (1.0 - alpha) if calcination is None else calcination
    d_lime = -k_sint * lime

    caco3_left = (1.0 - p.calcination_upstream) * p.caco3_fraction
    Q_reaction = m_zone * (
        caco3_left * p.h_calcination * d_alpha - p.h_clinkerisation * d_lime
    )

    dT_solid = (Q_gs + Q_ws - Q_reaction) / (m_zone * p.cp_solid) + v_adv * _upwind(
        T_solid, p.T_feed
    )
    dT_wall = (Q_gw - Q_ws - p.U_shell * A_shell * (T_wall - p.T_ambient)) / C_wall
    dalpha = d_alpha + v_adv * _upwind(alpha, 0.0)
    dlime = d_lime + v_adv * _upwind(lime, 1.0)

    return jnp.concatenate([dT_solid, dT_wall, dalpha, dlime]), None


def advance(position, action, raw_meal, params: CementKilnParams, method: str):
    """One env step of ``[T_solid, T_wall, alpha, lime]`` under ``action``.

    ``calcination_step`` takes alpha over each substep ``h``, and ``method``'s
    integrator takes the other states with the mean rate that step found, held.
    Handing RK4 the instantaneous rate instead overdraws the heat: past k h of
    about 2 its stages charge a zone for far more carbonate than it holds. Lime
    stays with RK4: it is stable up to 1898 K at 30 s, above the operating
    range, and RK4 is what keeps the tracked output accurate.
    """
    order, substeps = method.split("_")
    n, h = params.n_zones, params.delta_t / int(substeps)
    for _ in range(int(substeps)):
        alpha, rate = calcination_step(
            position[2 * n : 3 * n], position[:n], action[1], raw_meal, h, params
        )
        position = integrate_dynamics(
            positions=position,
            delta_t=h,
            method=f"{order}_1",
            compute_velocity=partial(
                compute_velocity,
                action=action,
                raw_meal=raw_meal,
                params=params,
                calcination=rate,
            ),
        )[0]
        position = position.at[2 * n : 3 * n].set(alpha)
    return position


def compute_next_state(
    action_raw,
    state: CementKilnState,
    params: CementKilnParams,
    key: jax.Array,
    integration_method: str = "rk4_1",
):
    """``action_raw`` is ``[fuel, kiln_speed]``, each in [-1, 1]."""
    p = params
    action_raw = jnp.atleast_1d(action_raw)
    fuel = convert_raw_action_to_range(
        action_raw[0], min_action=p.fuel_min, max_action=p.fuel_max
    )
    rpm = convert_raw_action_to_range(
        action_raw[1], min_action=p.rpm_min, max_action=p.rpm_max
    )

    # OU raw-meal feed. The innovation is drawn from a key folded with
    # ``state.time`` so a caller passing a constant key still gets a genuine
    # zero-mean process.
    noise = jax.random.normal(jax.random.fold_in(key, state.time))
    # The innovation that keeps the feed's spread at ``feed_noise_std``.
    decay = ou_decay(FEED_OU_THETA, p.delta_t)
    sigma = stationary_innovation(p.feed_noise_std, decay)
    raw_meal = (
        p.raw_meal_nominal
        + decay * (state.raw_meal - p.raw_meal_nominal)
        + sigma * noise
    )
    raw_meal = jnp.clip(raw_meal, 0.5 * p.raw_meal_nominal, 1.5 * p.raw_meal_nominal)

    packed = jnp.concatenate([state.T_solid, state.T_wall, state.alpha, state.lime])
    new_packed = advance(packed, (fuel, rpm), raw_meal, p, integration_method)
    n = p.n_zones
    T_solid = jnp.clip(new_packed[0:n], 300.0, 2400.0)
    T_wall = jnp.clip(new_packed[n : 2 * n], 300.0, 2400.0)
    alpha = jnp.clip(new_packed[2 * n : 3 * n], 0.0, 1.0)
    lime = jnp.clip(new_packed[3 * n : 4 * n], 0.0, 1.0)
    T_gas, _, _, T_exhaust = gas_sweep(T_solid, T_wall, fuel, p)

    return (
        state.replace(
            T_solid=T_solid,
            T_wall=T_wall,
            alpha=alpha,
            lime=lime,
            T_gas=T_gas,
            T_exhaust=T_exhaust,
            fuel=fuel,
            rpm=rpm,
            raw_meal=raw_meal,
            time=state.time + 1,
        ),
        None,
    )


# ---------------------------------------------------------------------------
# Observation, reward, termination
# ---------------------------------------------------------------------------


def burning_zone_temperature(state: CementKilnState):
    """What the burning-zone pyrometer sees: the hottest part of the charge."""
    return jnp.max(state.T_solid)


def discharge_lime(state: CementKilnState):
    return state.lime[-1]


# Deliberately not jitted. It was decorated with
# ``@partial(jax.jit, static_argnames=["params"])``, which keys the compilation
# cache on the params object: a fresh ``Params(...)`` -- what every sweep, tuner
# and MPC builds -- was a cache miss and a full recompile, measured at ~1600x the
# cost of a cached call. Callers that want it fused already jit ``step_env``,
# which traces this inline.
def get_obs(state: CementKilnState, params: CementKilnParams):
    """Plant instrumentation only.

    ``[lime_pct, T_burning_zone, T_exhaust, T_back_end, feed_rate, fuel_pct,
    speed_pct, target_lime_pct]``

    A kiln has a burning-zone pyrometer, a back-end gas thermocouple, a
    back-end material pyrometer, a weighfeeder on the raw meal and a discharge
    free-lime measurement, and it knows its own fuel and speed demands. It does
    **not** see the axial profile: ``n_zones x 4`` states are dynamic and a
    handful of numbers come out. This is not a modelling convenience -- kiln
    operators really do run the process on a few readings, which is a large
    part of why the job is famously hard.
    """
    return jnp.array(
        [
            100.0 * discharge_lime(state),
            burning_zone_temperature(state),
            state.T_exhaust,
            state.T_solid[0],
            state.raw_meal,
            100.0
            * (state.fuel - params.fuel_min)
            / (params.fuel_max - params.fuel_min),
            100.0 * (state.rpm - params.rpm_min) / (params.rpm_max - params.rpm_min),
            100.0 * state.target_lime,
        ]
    )


def check_is_terminal(state: CementKilnState, params: CementKilnParams, xp=jnp):
    """Both failure modes are irrecoverable in practice.

    Overheating sinters the charge into rings that block the kiln; a kiln that
    goes cold stops reacting and takes hours to bring back. Cold is read two
    ways: a burning zone below ``T_bz_min``, or raw clinker, discharge free
    lime at or above ``lime_max``.
    """
    T_bz = xp.max(state.T_solid)
    overheat = T_bz >= params.T_bz_max
    gone_cold = xp.logical_or(
        T_bz <= params.T_bz_min, discharge_lime(state) >= params.lime_max
    )
    terminated = xp.logical_or(overheat, gone_cold)
    truncated = state.time >= params.max_steps_in_episode
    return terminated, truncated


def clinker_rate(raw_meal, params: CementKilnParams):
    """The clinker the kiln makes, kg/s: the raw meal less its carbonate's CO2,
    as ``specific_heat_consumption`` reads it."""
    return raw_meal * (1.0 - params.caco3_fraction * 0.44)


def coal_cost_per_joule(params: CementKilnParams):
    """``(fuel, carbon)``: EUR per joule of the kiln burner's coal, its price on
    its heating-value basis and its CO2 at the allowance price."""
    fuel = params.coal_price_usd / params.usd_per_eur / params.coal_price_basis
    return fuel, params.co2_factor * params.co2_price


def compute_reward_terms(
    state: CementKilnState, params: CementKilnParams, xp=jnp, tripped=None
):
    """The score's terms in EUR for the step, each >= 0 (v1 item 2,
    docs/proposals/v1-cement-kiln.md): the kiln burner's coal, the coal's CO2,
    and the clinker made while discharge free lime is over the day's limit
    (``target_lime``), at ``off_spec_value`` a tonne, plus
    ``off_spec_per_percent`` a tonne for each percent over (0 as scored, the
    bracket's low end otherwise). Process CO2 and kiln speed are not charged.

    ``tripped`` overrides the trip check on ``state``, for a measured copy,
    whose noise must not fire or hide a trip (``base.measured_reward``).
    """
    if tripped is None:
        tripped, _ = check_is_terminal(state, params, xp)
    p = params
    coal_j = state.fuel * p.delta_t * p.fuel_lhv
    fuel_eur, carbon_eur = coal_cost_per_joule(p)
    clinker_t = clinker_rate(state.raw_meal, p) * p.delta_t / 1000.0
    over = discharge_lime(state) - state.target_lime
    per_t = xp.where(over > 0.0, p.off_spec_value, 0.0) + (
        p.off_spec_per_percent * 100.0 * xp.maximum(over, 0.0)
    )
    terms = {
        "fuel": coal_j * fuel_eur,
        "carbon": coal_j * carbon_eur,
        "off_spec": clinker_t * per_t,
    }
    return R.with_trip(terms, tripped, R.trip_cost(params), xp)


def stored_heat(state: CementKilnState, params: CementKilnParams):
    """The heat the solids and the lining hold above ambient, J: each zone's
    holdup (``solid_flow``) and lining (``compute_velocity``'s ``C_wall``)."""
    p = params
    m_zone, _ = solid_flow(state.rpm, state.raw_meal, p)
    dz = zone_length(p)
    c_wall = jnp.pi * p.diameter * dz * p.refractory_thickness * p.rho_refractory
    c_wall = c_wall * p.cp_refractory
    solids = jnp.sum(m_zone * p.cp_solid * (state.T_solid - p.T_ambient))
    return solids + jnp.sum(c_wall * (state.T_wall - p.T_ambient))


def stored_value(state: CementKilnState, params: CementKilnParams):
    """``stored_heat`` in EUR at the coal's fuel and carbon cost per joule, the
    edge charge's price: a lower bound on what reheating costs, since the burner
    puts less than all of its coal's heat into the kiln."""
    fuel_eur, carbon_eur = coal_cost_per_joule(params)
    return stored_heat(state, params) * (fuel_eur + carbon_eur)


def compute_reward_v1(state: CementKilnState, params: CementKilnParams, xp=jnp):
    """Free-lime tracking minus fuel.

    Tracking is log-scaled (``utils.log_scaled_reward``): every halving of the
    error is worth the same increment, from the plant's operating envelope down
    to ``precision_floor``, the finest error its instrument can resolve. Below
    that the reward stops paying, because further "improvement" is noise.

    This replaced a clipped squared band, which was flat -- exactly zero, no
    gradient -- for any error outside the band, and which stopped
    discriminating just where a good controller operates. See
    docs/reward-shaping.md.

    """
    err = xp.abs(discharge_lime(state) - state.target_lime)
    # Free lime is a mass fraction, so the envelope is the full [0, 1] range.
    quality = log_scaled_reward(err, params.precision_floor, 1.0, xp)
    fuel = (state.fuel - params.fuel_min) / (params.fuel_max - params.fuel_min)
    return quality * (1.0 - params.fuel_weight * fuel)


def compute_reward(state: CementKilnState, params: CementKilnParams, xp=jnp):
    return R.select(
        params.reward_version,
        compute_reward_v1(state, params, xp),
        R.total(compute_reward_terms(state, params, xp), xp),
        xp,
    )


def specific_heat_consumption(state: CementKilnState, params: CementKilnParams):
    """Plant heat use in MJ per kg clinker -- for reporting and validation.

    The kiln burner is about 40 % of plant firing; the precalciner takes the
    rest.
    """
    co2 = params.caco3_fraction * 0.44
    clinker = state.raw_meal * (1.0 - co2)
    return state.fuel * params.fuel_lhv / 0.40 / clinker / 1e6


def steady_profile(params: CementKilnParams, fuel=None, rpm=None, n_iter=4000, dt=10.0):
    """March the model to its steady axial profile.

    Used by ``reset_env`` and by the tests. A kiln started from an arbitrary
    profile would spend hours of episode time relaxing, which is an artefact
    rather than a control problem.
    """
    p = params
    fuel = p.fuel_nominal if fuel is None else fuel
    rpm = p.rpm_nominal if rpm is None else rpm
    n = p.n_zones
    packed = jnp.concatenate(
        [
            jnp.linspace(p.T_feed, 1750.0, n),
            jnp.linspace(p.T_feed, 1850.0, n),
            jnp.linspace(0.1, 1.0, n),
            jnp.linspace(1.0, 0.02, n),
        ]
    )

    def body(_, y):
        meal = p.raw_meal_nominal
        alpha, rate = calcination_step(y[2 * n : 3 * n], y[:n], rpm, meal, dt, p)
        d, _ = compute_velocity(y, (fuel, rpm), meal, p, calcination=rate)
        y = y + dt * d
        return jnp.concatenate(
            [
                jnp.clip(y[0 : 2 * n], 300.0, 2400.0),
                alpha,
                jnp.clip(y[3 * n :], 0.0, 1.0),
            ]
        )

    packed = jax.lax.fori_loop(0, n_iter, body, packed)
    return (
        packed[0:n],
        packed[n : 2 * n],
        packed[2 * n : 3 * n],
        packed[3 * n : 4 * n],
    )
