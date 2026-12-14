"""The glass furnace task (attempt 3): a float melter, its refiner's own cooling loop, the
walks that move it with the valve held, and a reward in money.

The score is the operator's job (REALITY.md, section 6): fuel at its price; glass charged
while the canal is under its target, or not fined, is lost to cullet at its price, on the
pull actually charged, and so are the plates the cold end rejects for the defects the
tank blocks give off when their temperature rises and for reboil (REALITY.md, section 10). The silica crown's 1620 C is the plant's own override (owner,
2026-11-08; a known deviation, since no source shows such a protection): a limit control
trims the valve so the hottest face stays under it, and the agent sees the valve it got.
The refiner's cooling loop holds the canal just above its target, as a plant's local loop
does, and the agent sees how hard it works.

The agent reads what operators read (REALITY.md, section 1): crown and bottom couples, the
canal, the fining share and the defects per plate only at the cold end a transit later,
the cullet ratio the batch plant holds, the batch line on its camera's cadence, and the
pull plan as far ahead as its notice. Gas quality, blanket thickness and sulfate stay hidden. The episode is established
operation: it starts from the settled design state, the walks where the seed puts them,
and a planned pull change or a gas swing comes at a time the seed draws inside its window.
"""

import functools
import hashlib
import pathlib
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces

from target_gym import reward as R
from target_gym.base import (
    ChannelReading,
    EnvParams,
    EnvState,
    actuate,
    actuator_field,
    canonical_reset,
    finish_step,
    measured_obs,
)
from target_gym.expert_access import RegistryExperts
from target_gym.glass_furnace import physical as P
from target_gym.glass_furnace.rendering import _render
from target_gym.video import SavesVideo

WALKS = ("gas", "pull", "cullet", "thickness", "sulfate")
OBS_NAMES = (
    "crown couple, K",
    "floor under bay 3, K",
    "floor at the melter's end, K",
    "canal, K",
    "fining share read at the cold end",
    "fining pass mark",
    "refiner cooling, share of its capacity",
    "fuel, kg/s",
    "pull, kg/s",
    "pull planned, kg/s",
    "cullet ratio",
    "batch line, m",
    "defects per plate read at the cold end",
    "boost power, MW",
    "cullet silo, t",
    "gas heating value read, MJ/kg",
)
#: The settled design point: crown face 1590 C in bay 3, canal 1101 C
#: (``scripts/glass_slow_settle.py``), its blocks at their glass's temperature and its
#: glass free of defects, as a settled furnace's are.
DESIGN_STATE = pathlib.Path(__file__).with_name("design_state.npz")
#: The file's digest, here so that the version stamp, which reads code, changes with it.
DESIGN_STATE_SHA256 = "82416411bf5367ff9916d76a2e823eb81f302eea1407248523f00d4e4093e7a1"
#: The fining share's reading scatter (ours), and the tolerance a controller is told.
FINING_SCATTER = 0.005
#: The plant's process gas chromatograph (owner, 2026-12-11; REALITY.md section 1): one
#: result a cycle, its sample taken at the cycle's start, s. Cycles of 3 to 5 min are
#: read (Emerson 770XA, 3 min; ABB NGC8206, about 5 min): two control steps here. Its
#: scatter, MJ/kg: the ABB's repeatability over its temperature range, 0.025 % of the
#: value, at the fuel's 50 MJ/kg.
GAS_CYCLE = 240.0
GAS_SCATTER = 0.0125


@functools.lru_cache(maxsize=1)
def design_state():
    """``(fuel kg/s, cooling W, plant fields)`` of the settled design point."""
    digest = hashlib.sha256(DESIGN_STATE.read_bytes()).hexdigest()
    if digest != DESIGN_STATE_SHA256:
        raise ValueError(f"{DESIGN_STATE.name} changed: update DESIGN_STATE_SHA256")
    d = np.load(DESIGN_STATE)
    fields = {k: d[k] for k in d.files if k not in ("fuel", "cooling")}
    return float(d["fuel"]), float(d["cooling"]), fields


@struct.dataclass
class GlassFurnaceParams(EnvParams):
    delta_t: float = 120.0  # s: the surface current's Courant number
    max_steps_in_episode: int = 5040  # seven days of established operation
    plant: P.PhysicalParams = P.PhysicalParams()
    grid: P.Grid = struct.field(pytree_node=False, default=P.Grid())
    gas_price: float = 60.5  # EUR/MWh, Eurostat, EU non-household, H2 2025
    lost_glass_price: float = 600.0  # EUR/t, ours (owner's pick); no source found
    pull: float = 5.79  # kg/s, 500 t/d, W2000b
    cullet: float = 0.25
    thickness: float = 0.2  # m, blanket as laid
    sulfate: float = 0.01  # Na2SO4 per kg batch, Laimbock
    canal_target: float = 1373.15  # K: "minimum 1100 C before entering the bath"
    # Fixed before any run: glass passes when, flow-weighted at the canal, it has on
    # average passed the middle of Beerkens' sulfate fining band, 1420 to 1500 C [S31].
    # Ours, inside that band.
    fining_pass: float = 0.5
    e_floor: float = FINING_SCATTER  # the tolerance on the fining share (benchmark)
    # K, 1630 C: silica's theoretical limit, visible degradation from 1620 C (SEFPRO).
    # The override protects it; the crown's wear is priced by its cycling (owner,
    # 2026-12-08), so the limit no longer shapes normal running.
    crown_high: float = 1903.15
    fuel_min: float = 0.25  # kg/s, the valve's range
    fuel_max: float = 0.75
    # The crown override: PI on the hottest face held under the limit by a margin (ours),
    # by SIMC on the fuel step's 808 K per kg/s and 4.1 h lag, closed loop in 30 min.
    override_margin: float = 5.0
    override_gain: float = 0.0101  # kg/s per K
    override_ti: float = 7200.0  # s
    # No capacity was found. Ours: twice what holds the canal at the design point.
    cooling_max: float = 1.54e6
    cooling_above: float = 1.0  # K over the target the loop holds, ours
    cooling_gain: float = 2.619e5  # W/K, SIMC on a 5 % cooling step (scripts)
    cooling_ti: float = 7680.0  # s, same recipe
    # gas: ENTSOG's 4 to 6 MJ/m3 swings on about 50, read as four spreads, daily;
    # pull: +-2 % wander (US11261117B2) as two spreads; cullet, blanket: the owner's
    # +-10 points and +-20 % as two spreads; sulfate: ours.
    walk_sd: tuple = (0.02, 0.01, 0.05, 0.10, 0.17)
    walk_hours: tuple = (24.0, 12.0, 12.0, 12.0, 12.0)
    # A planned pull change: its size (fraction, 0 in the normal scenario), its window
    # for the start time the seed draws, its ramp and its notice. Float sizes, notice and
    # ramps were not found; sizes are ours inside the family's 2 % float wander to the
    # 29 to 42 % of a container plant's two pulls (glass-sources-6); notice and ramp ours.
    pull_change: float = 0.0
    pull_change_window_h: tuple = (24.0, 96.0)
    pull_ramp_h: float = 2.0
    pull_notice_h: float = 8.0
    # An unannounced gas quality swing (fraction of heating value; 0 in the normal
    # scenario), over a ramp, at a time the seed draws in the same window.
    gas_swing: float = 0.0
    gas_swing_h: float = 6.0
    #: Hours a pull change or a gas swing holds from its start before it goes back
    #: over its own ramp. Only a stream sets it (``physical_scenarios``); in a
    #: window the event holds to the end.
    event_hold_h: float = 1.0e9
    # The levers the owner added on 2026-12-08 (docs/proposals/glass-furnace-levers.md).
    # Electricity for the boost, EUR/MWh: Eurostat, EU non-household, H2 2025, the gas
    # price's own release and band (read in its coverage).
    electricity_price: float = 183.7
    # CO2 at the ETS's 2025 average, EUR/t (ESMA, carbon markets report 2026), on the
    # gas at 56.1 t per TJ (IPCC 2006 default for natural gas), t per MWh.
    co2_price: float = 74.0
    gas_co2: float = 0.20196
    # Boost power, W: a tenth of the design firing (owner, 2026-12-08: unsourced,
    # accepted), inside the 25 % container furnaces boost (Barroso). Off at design: a
    # MWh into the glass costs 216 EUR by boost against about 134 by gas.
    boost_max: float = 2.4e6
    # The firing's tilt along the ports (``physical.port_shares``), ours; its design
    # value is the normal day's steady optimum (``scripts/glass_slow_settle.py tilt``).
    tilt_max: float = 0.3
    tilt: float = 0.0
    # The cullet share charged, ours, around the design 0.25 (``cullet``).
    cullet_min: float = 0.10
    cullet_max: float = 0.45
    # The silo, kg: it starts a day of the design supply (ours), fills at the supply
    # (``cullet`` of the pull charged, with the cullet walk) and empties at the draw.
    silo_start: float = 125064.0
    # Gas saved per unit of cullet share, as a share of the gas: 2.5 % per 10 points
    # (AGC [S22]; Deloitte for Glass for Europe, 2016). It prices cullet drawn beyond
    # the supply (``cullet_worth``).
    cullet_saving: float = 0.25
    # The crown's wear: one campaign, 35 MEUR over 18 years (a float rebuild, 2008
    # [S37]), times the square of its day deviation over ``crown_sd_ref``, the
    # deviation of a 27.5 K peak-to-peak sine, where one crown's corrosion doubled
    # [TR5]. The square is ours (owner, 2026-12-08: unsourced, accepted).
    crown_campaign_cost: float = 35.0e6
    crown_campaign_years: float = 18.0
    crown_sd_ref: float = 9.722718241315029
    crown_day_h: float = 24.0
    reward_version: int = 2
    # No trip: the crown is protected and the canal and fining are zones, priced.
    failure_cost: float = 0.0
    restart_steps: int = 0


PARAM_UNITS = {
    "gas_price": "EUR/MWh",
    "lost_glass_price": "EUR/t",
    "pull": "kg/s",
    "cullet": "-",
    "thickness": "m",
    "sulfate": "-",
    "canal_target": "K",
    "fining_pass": "-",
    "e_floor": "-",
    "crown_high": "K",
    "fuel_min": "kg/s",
    "fuel_max": "kg/s",
    "override_margin": "K",
    "override_gain": "kg/s per K",
    "override_ti": "s",
    "cooling_max": "W",
    "cooling_above": "K",
    "cooling_gain": "W/K",
    "cooling_ti": "s",
    "pull_change": "-",
    "pull_ramp_h": "h",
    "pull_notice_h": "h",
    "gas_swing": "-",
    "gas_swing_h": "h",
    "event_hold_h": "h",
    "electricity_price": "EUR/MWh",
    "co2_price": "EUR/t",
    "gas_co2": "t/MWh",
    "boost_max": "W",
    "tilt_max": "-",
    "tilt": "-",
    "cullet_min": "-",
    "cullet_max": "-",
    "silo_start": "kg",
    "cullet_saving": "-",
    "crown_campaign_cost": "EUR",
    "crown_campaign_years": "years",
    "crown_sd_ref": "K",
    "crown_day_h": "h",
    "reward_version": "-",
    "failure_cost": "reward",
    "restart_steps": "steps",
}


@struct.dataclass
class GlassFurnaceState(EnvState):
    plant: P.Fields
    walk: jax.Array  # deviations, in WALKS order: hidden
    cooling: jax.Array  # W, the refiner loop's output
    integral: jax.Array  # W, its integral
    fuel: jax.Array  # kg/s on the valve after the override, last step
    limit: jax.Array  # the override's integral, kg/s, reset to the valve
    pull: jax.Array  # kg/s charged, last step: measured
    cullet: jax.Array  # cullet ratio charged, last step: measured
    events: jax.Array  # h: when the pull change and the gas swing start
    actuator_held: jax.Array = actuator_field(4)
    #: The levers of 2026-12-08, as the last step applied them: the boost (W), the
    #: tilt, the silo (kg), what it supplied and gave (kg/s), and the hottest face's
    #: day moments (``crown_moments``).
    boost: jax.Array = struct.field(default_factory=lambda: jnp.zeros(()), kw_only=True)
    tilt: jax.Array = struct.field(default_factory=lambda: jnp.zeros(()), kw_only=True)
    silo: jax.Array = struct.field(default_factory=lambda: jnp.zeros(()), kw_only=True)
    supplied: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(()), kw_only=True
    )
    drawn: jax.Array = struct.field(default_factory=lambda: jnp.zeros(()), kw_only=True)
    crown_mean: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(()), kw_only=True
    )
    crown_var: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(()), kw_only=True
    )
    #: When each goes back (h), and its size as it started (``event_sizes``): an
    #: event carries its own size, so it runs to its return whatever the params do
    #: meanwhile (docs/proposals/long-strata.md, S1). Never, in a window.
    event_until: jax.Array = struct.field(
        default_factory=lambda: jnp.full(2, 1.0e9), kw_only=True
    )
    event_size: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros(2), kw_only=True
    )
    #: The step the events' clock counts hours from: 0 in a window; a stream
    #: rebases it at each event, so the clock stays exact however long it runs.
    event_t0: jax.Array = struct.field(
        default_factory=lambda: jnp.zeros((), jnp.int32), kw_only=True
    )


def _decay(params):
    phi = jnp.exp(-params.delta_t / (3600.0 * jnp.asarray(params.walk_hours)))
    return phi, jnp.asarray(params.walk_sd) * jnp.sqrt(1.0 - phi**2)


def walk_step(walk, key, params):
    """One step of each walk: first order, stationary at its spread."""
    phi, kick = _decay(params)
    return phi * walk + kick * jax.random.normal(key, walk.shape)


def walks(key, n, params):
    """``n`` steps of the walks from a stationary start, ``(n, len(WALKS))``."""
    k0, k1 = jax.random.split(key)
    start = jnp.asarray(params.walk_sd) * jax.random.normal(k0, (len(WALKS),))
    keys = jax.random.split(k1, n)
    return jax.lax.scan(lambda w, k: (walk_step(w, k, params),) * 2, start, keys)[1]


def to_fuel(action, params):
    """kg/s for a raw action in [-1, 1]."""
    span = params.fuel_max - params.fuel_min
    return params.fuel_min + 0.5 * (jnp.clip(action, -1.0, 1.0) + 1.0) * span


def _span(raw, lo, hi):
    return lo + 0.5 * (jnp.clip(raw, -1.0, 1.0) + 1.0) * (hi - lo)


def _raw(value, lo, hi):
    return 2.0 * (value - lo) / (hi - lo) - 1.0


def to_boost(action, params):
    """W of boost for a raw action in [-1, 1]."""
    return _span(action, 0.0, params.boost_max)


def to_tilt(action, params):
    """The firing's tilt for a raw action in [-1, 1]."""
    return _span(action, -params.tilt_max, params.tilt_max)


def to_cullet(action, params):
    """The cullet share asked for a raw action in [-1, 1]."""
    return _span(action, params.cullet_min, params.cullet_max)


def to_action(fuel, params, boost=0.0, tilt=None, cullet=None):
    """The raw action, shape (4,), that asks ``fuel`` kg/s, ``boost`` W, ``tilt`` and
    the cullet share ``cullet``: by default the boost off and the tilt and cullet at
    their design values."""
    tilt = params.tilt if tilt is None else tilt
    cullet = params.cullet if cullet is None else cullet
    p = params
    return jnp.stack([
        jnp.reshape(_raw(fuel, p.fuel_min, p.fuel_max), ()),
        jnp.reshape(_raw(boost, 0.0, p.boost_max), ()),
        jnp.reshape(_raw(tilt, -p.tilt_max, p.tilt_max), ()),
        jnp.reshape(_raw(cullet, p.cullet_min, p.cullet_max), ()),
    ]).astype(jnp.float32)  # fmt: skip


def crown_moments(mean, var, hot, params):
    """The hottest face's day mean and variance after one more step at ``hot``, K and
    K^2: exponential moments over ``crown_day_h``."""
    a = params.delta_t / (3600.0 * params.crown_day_h)
    d = hot - mean
    return mean + a * d, (1.0 - a) * (var + a * d * d)


def crown_price(params):
    """EUR a step for one campaign of wear: its cost over its years."""
    hours = params.crown_campaign_years * 365.25 * 24.0
    return params.crown_campaign_cost / hours * params.delta_t / 3600.0


def cullet_worth(params):
    """EUR a kg of cullet drawn beyond the supply: the gas it would save later, at the
    design point's gas per kg of glass (its fired valve over the pull), ``cullet_saving``
    of it, at the gas price and its CO2."""
    fuel0 = design_state()[0] * P.mean_firing(params.plant)
    mwh_per_kg = fuel0 * params.plant.LHV / params.pull / 3.6e9
    return (
        params.cullet_saving
        * mwh_per_kg
        * (params.gas_price + params.co2_price * params.gas_co2)
    )


def _ramp(hours, start, length):
    return jnp.clip((hours - start) / jnp.maximum(length, 1e-9), 0.0, 1.0)


def event_hours(time, state, params):
    """Hours at step ``time`` on the events' clock, counted from ``event_t0``."""
    return (time - state.event_t0) * params.delta_t / 3600.0


def event_sizes(params):
    """An event's size as it starts: the pull change and the gas swing, as
    fractions, from the scenario's params."""
    return jnp.stack([jnp.asarray(params.pull_change), jnp.asarray(params.gas_swing)])


def _shape(hours, i, state, length):
    """Event ``i``'s share of its size at ``hours``: up a ramp from its start, back
    down the same ramp from its return."""
    up = _ramp(hours, state.events[i], length)
    return up - _ramp(hours, state.event_until[i], length)


def planned_pull(hours, state, params):
    """The pull the plan sets at ``hours``, kg/s, before the wander."""
    shape = _shape(hours, 0, state, params.pull_ramp_h)
    return params.pull * (1.0 + state.event_size[0] * shape)


def gas_factor(walk, time, state, params):
    """The gas's heating value off nominal, as a fraction, at step ``time``."""
    hours = event_hours(time, state, params)
    return walk[0] + state.event_size[1] * _shape(hours, 1, state, params.gas_swing_h)


def batch_line(plant, params):
    """m from the back wall that the blanket covers, as a camera would read it."""
    a = P.layout(params.grid)
    return jnp.sum(P.cover(plant.m) * a.dx[: a.nm])


def override(asked, hot, limit, params):
    """The plant's crown protection: ``(valve, integral)``. A PI loop on the hottest face,
    held under the top limit, selects against the asked valve; its integral is reset
    toward the valve chosen, so it does not wind up."""
    p = params
    cap = limit + p.override_gain * (p.crown_high - p.override_margin - hot)
    u = jnp.clip(jnp.minimum(asked, cap), p.fuel_min, p.fuel_max)
    return u, limit + p.delta_t / p.override_ti * (u - limit)


def costs(fuel, canal, fining, pull, params, defects=0.0):
    """Costs of one step, EUR: ``running`` the ``fuel`` kg/s burnt at nominal heating
    value, ``tracking`` the share of the step's charged ``pull`` that is lost: all of
    it if the canal is under its target or the glass under-fined, else the plates the
    cold end rejects, ``1 - exp(-defects)`` of them at ``defects`` expected per plate.
    """
    dt = params.delta_t
    lost = (canal < params.canal_target) | (fining < params.fining_pass)
    share = jnp.where(lost, 1.0, -jnp.expm1(-jnp.maximum(defects, 0.0)))
    return dict(
        running=fuel * dt * params.plant.LHV / 3.6e9 * params.gas_price,
        tracking=share * (pull * dt / 1000.0 * params.lost_glass_price),
    )


def operating(state, fired, params):
    """EUR of the step's running beyond the gas bill (owner, 2026-12-08): the gas's CO2,
    the boost's electricity, the cullet drawn beyond the supply (credited under it) at
    ``cullet_worth``, and the crown's wear by its day variance."""
    p, dt = params, params.delta_t
    gas_mwh = fired * dt * p.plant.LHV / 3.6e9
    return (
        gas_mwh * p.co2_price * p.gas_co2
        + state.boost * dt / 3.6e9 * p.electricity_price
        + (state.drawn - state.supplied) * dt * cullet_worth(p)
        + crown_price(p) * state.crown_var / p.crown_sd_ref**2
    )


def compute_reward_terms(state, params, tripped=None, xp=jnp):
    """The reward's additive cost terms in EUR per step (``target_gym.reward``)."""
    read = P.sensors(state.plant, params.grid, params.plant)
    gas = gas_factor(state.walk, state.time, state, params)
    fired = state.fuel * P.mean_firing(params.plant) * (1.0 + gas)
    terms = costs(
        fired, read["canal"], read["fining"], state.pull, params, read["defects"]
    )
    terms["running"] = terms["running"] + operating(state, fired, params)
    tripped = False if tripped is None else tripped
    return R.with_trip(terms, tripped, R.trip_cost(params), xp)


def compute_reward_v1(state, params):
    """Version 1, kept constructible (``reward.select``): the share of the step's
    glass that is good, 1 for all of it and 0 for a step lost."""
    worth = state.pull * params.delta_t / 1000.0 * params.lost_glass_price
    return 1.0 - compute_reward_terms(state, params)["tracking"] / worth


def compute_reward(state, params):
    """Minus the step's cost in EUR: the fuel burnt, at its heating value and the gas
    price, plus the lost share of the step's charged pull at the lost glass price: all
    of it when the canal is under its target or the glass leaving is under-fined, else
    the plates its defects reject. Nothing trips."""
    terms = compute_reward_terms(state, params)
    return R.select(
        params.reward_version, compute_reward_v1(state, params), R.total(terms)
    )


class GlassFurnace(
    RegistryExperts,
    SavesVideo,
    environment.Environment[GlassFurnaceState, GlassFurnaceParams],
):
    """A regenerative float glass furnace, its melt in two dimensions.

    Observation (16,): OBS_NAMES.
    Action (4,): [fuel valve, boost, port tilt, cullet share] each in [-1, 1]: the fuel
    valve (``fuel_min`` to ``fuel_max`` kg/s), the boost (0 to ``boost_max`` W), the
    firing's tilt along the ports (``-tilt_max`` to ``tilt_max``) and the cullet share
    asked (``cullet_min`` to ``cullet_max``).
    """

    #: What a trip's restart carries over (``base.failure_kernel``): the outside
    #: world and the records, never the plant (docs/proposals/long-strata.md, S2).
    OUTSIDE_WORLD = (
        "walk",
        "pull",
        "cullet",
        "events",
        "event_until",
        "event_size",
        "event_t0",
        "silo",
    )
    #: Runs as a continuing plant (``target_gym.stream``): its pull changes and gas
    #: swings start through ``start_event``, carry their size and go back, and
    #: their clock is rebased at each event.
    STREAM_READY = True

    registry_name: str = "glass_furnace"
    obs_value_index: int = 4  # the fining share read at the cold end
    obs_target_index: int = 5  # its pass mark
    tracked_names: tuple = ("fining share read at the cold end",)

    # Crown and bottom couples and the canal pyrometer at the shipped couple's 0.36 K
    # (ours for the three without a figure); the fining share at the cold end 0.3 h
    # late (ours, family range 14 to 20 min: a 50 m bath and a 100 m lehr at 7.5 to
    # 10.4 m/min), its noise ours; the batch line every 30 min (Klemiato 2021); the
    # defects per plate from the same scanners, as late, at the fining reading's
    # scatter for want of their own (ours); the gas's heating value from the plant's
    # chromatograph, a result each ``GAS_CYCLE`` reporting the sample taken at the
    # cycle's start, so one cycle old (the sample line's own delay, given by no source,
    # taken as none: ours).
    readings: tuple = (
        ChannelReading(channel=0, sigma=0.36),
        ChannelReading(channel=1, sigma=0.36),
        ChannelReading(channel=2, sigma=0.36),
        ChannelReading(channel=3, sigma=0.36),
        ChannelReading(channel=4, sigma=FINING_SCATTER, dead_time=1080.0),
        ChannelReading(channel=11, sigma=0.0, interval=1800.0, sampled=True),
        ChannelReading(channel=12, sigma=FINING_SCATTER, dead_time=1080.0),
        ChannelReading(
            channel=15,
            sigma=GAS_SCATTER,
            interval=GAS_CYCLE,
            dead_time=GAS_CYCLE,
            sampled=True,
        ),
    )

    render_furnace = classmethod(_render)

    def __init__(self, integration_method: str = "euler_1"):
        # The plant steps its own explicit scheme at a step its advection's Courant
        # number allows, split into pieces when the current passes it
        # (``physical.guarded_step``); no other family is offered.
        if integration_method != "euler_1":
            raise ValueError(
                f"glass_furnace steps euler_1 only, not {integration_method}"
            )
        self.integration_method = integration_method
        self.obs_shape = (len(OBS_NAMES),)

    @property
    def default_params(self) -> GlassFurnaceParams:
        return GlassFurnaceParams()

    def compute_reward(self, state, params):
        return compute_reward(state, params)

    def reward_terms(self, state, params, tripped=None):
        return compute_reward_terms(state, params, tripped=tripped)

    def step_env(
        self,
        key: chex.PRNGKey,
        state: GlassFurnaceState,
        action: jnp.ndarray,
        params: GlassFurnaceParams = None,
    ):
        p = self.default_params if params is None else params
        action, state = actuate(self, state, jnp.reshape(action, (4,)), p)
        hot = P.sensors(state.plant, p.grid, p.plant)["hot"]
        fuel, limit = override(to_fuel(action[0], p), hot, state.limit, p)
        boost, tilt = to_boost(action[1], p), to_tilt(action[2], p)
        # Drawn from the key and the step, so a caller passing one key every step still
        # meets a fresh innovation (test_env_conformance).
        walk = walk_step(state.walk, jax.random.fold_in(key, state.time), p)
        _, pull, cullet, thick, sulfate = (walk[i] for i in range(len(WALKS)))
        time = state.time + 1
        charge = planned_pull(event_hours(time, state, p), state, p) * (1.0 + pull)
        # The silo, held by supply: it fills at the design share of the pull charged,
        # with the cullet walk, and gives what is asked, never below empty.
        supplied = jnp.maximum(p.cullet + cullet, 0.0) * charge
        drawn = jnp.minimum(
            to_cullet(action[3], p) * charge, supplied + state.silo / p.delta_t
        )
        silo = jnp.maximum(state.silo + (supplied - drawn) * p.delta_t, 0.0)
        share = drawn / charge
        plant_p = p.plant.replace(
            delta_t=p.delta_t, sulfate_batch=p.sulfate * (1.0 + sulfate)
        )
        plant = P.guarded_step(
            state.plant, fuel, charge, share, p.thickness * (1.0 + thick),
            state.cooling, p.grid, plant_p, lhv=gas_factor(walk, time, state, p),
            boost=boost, tilt=tilt,
        )  # fmt: skip
        crown_mean, crown_var = crown_moments(
            state.crown_mean,
            state.crown_var,
            P.sensors(plant, p.grid, plant_p)["hot"],
            p,
        )
        # The refiner's own loop: PI on the canal, clamped to what the coolers can take.
        e = (
            P.sensors(plant, p.grid, plant_p)["canal"]
            - p.canal_target
            - p.cooling_above
        )
        integral = jnp.clip(
            state.integral + p.cooling_gain * e * p.delta_t / p.cooling_ti,
            0.0,
            p.cooling_max,
        )
        cooling = jnp.clip(p.cooling_gain * e + integral, 0.0, p.cooling_max)
        new = state.replace(
            time=time, plant=plant, walk=walk, cooling=cooling, integral=integral,
            fuel=fuel, limit=limit, pull=charge, cullet=share, boost=boost, tilt=tilt,
            silo=silo, supplied=supplied, drawn=drawn, crown_mean=crown_mean,
            crown_var=crown_var,
        )  # fmt: skip
        new, reward, terminated, info = finish_step(self, key, state, new, p)
        return self.get_obs(new, p), new, reward, terminated, info

    @measured_obs
    def get_obs(self, state: GlassFurnaceState, params: GlassFurnaceParams = None):
        p = self.default_params if params is None else params
        read = P.sensors(state.plant, p.grid, p.plant)
        hours = event_hours(state.time, state, p)
        values = (
            read["crown"],
            read["floor_bay"],
            read["floor"],
            read["canal"],
            read["fining"],
            p.fining_pass,
            state.cooling / p.cooling_max,
            state.fuel,
            state.pull,
            planned_pull(hours + p.pull_notice_h, state, p),
            state.cullet,
            batch_line(state.plant, p),
            read["defects"],
            state.boost / 1.0e6,
            state.silo / 1000.0,
            p.plant.LHV / 1.0e6 * (1.0 + gas_factor(state.walk, state.time, state, p)),
        )
        return jnp.stack([jnp.asarray(v, jnp.float32) for v in values])

    def render(self, screen, state, params, frames, clock):
        return self.render_furnace(screen, state, params, frames, clock)

    def is_terminated(
        self, state: GlassFurnaceState, params: GlassFurnaceParams
    ) -> jnp.ndarray:
        """Nothing trips: the crown is protected, and the zones are priced."""
        return jnp.asarray(False)

    @canonical_reset
    def reset_env(
        self, key: chex.PRNGKey, params: GlassFurnaceParams = None
    ) -> Tuple[jnp.ndarray, GlassFurnaceState]:
        p = self.default_params if params is None else params
        fuel, cooling, fields = design_state()
        k_walk, k_events = jax.random.split(key)
        walk = jnp.asarray(p.walk_sd) * jax.random.normal(k_walk, (len(WALKS),))
        lo, hi = p.pull_change_window_h
        events = jax.random.uniform(k_events, (2,), minval=lo, maxval=hi)
        state = GlassFurnaceState(
            time=0,
            plant=P.Fields(**{k: jnp.asarray(v) for k, v in fields.items()}),
            walk=walk,
            cooling=jnp.asarray(cooling, jnp.float32),
            integral=jnp.asarray(cooling, jnp.float32),
            fuel=jnp.asarray(fuel, jnp.float32),
            limit=jnp.asarray(fuel, jnp.float32),
            pull=jnp.zeros(()),
            cullet=jnp.asarray(p.cullet, jnp.float32),
            events=events,
            event_until=events + p.event_hold_h,
            event_size=event_sizes(p),
            event_t0=jnp.zeros((), jnp.int32),
        )
        charged = planned_pull(0.0, state, p) * (1.0 + walk[WALKS.index("pull")])
        supply = jnp.maximum(p.cullet + walk[WALKS.index("cullet")], 0.0) * charged
        hot = P.sensors(state.plant, p.grid, p.plant)["hot"]
        state = state.replace(
            pull=charged, boost=jnp.zeros(()), tilt=jnp.asarray(p.tilt, jnp.float32),
            silo=jnp.asarray(p.silo_start, jnp.float32), supplied=supply,
            drawn=p.cullet * charged, crown_mean=hot, crown_var=jnp.zeros(()),
        )  # fmt: skip
        return self.get_obs(state, params), state

    def start_event(
        self, state: GlassFurnaceState, key: chex.PRNGKey, params: GlassFurnaceParams
    ) -> GlassFurnaceState:
        """The stream's event hook (docs/proposals/long-strata.md, S1): the
        scenario's event starts now. A pull change is announced now and starts
        ``pull_notice_h`` later, as the plan shows it; a gas swing starts at once.
        Each holds ``event_hold_h`` from its start, goes back over its own ramp, and
        carries the size it started with.

        One change of each kind at a time: one drawn while its kind is under way,
        from its announcement until its return has ramped, is absorbed (ours). The
        events' clock is rebased on now. Sizes and times are the scenario's, so
        ``key`` is unused.
        """
        del key
        p = params
        now = event_hours(state.time, state, p)
        lead = jnp.stack([jnp.asarray(p.pull_notice_h), jnp.zeros(())])
        ramps = jnp.stack([jnp.asarray(p.pull_ramp_h), jnp.asarray(p.gas_swing_h)])
        busy = (now >= state.events - lead) & (now < state.event_until + ramps)
        sizes = event_sizes(p)
        fresh = (sizes != 0.0) & jnp.logical_not(busy)
        return state.replace(
            event_t0=jnp.asarray(state.time, jnp.int32),
            events=jnp.where(fresh, lead, state.events - now),
            event_until=jnp.where(
                fresh, lead + p.event_hold_h, state.event_until - now
            ),
            event_size=jnp.where(fresh, sizes, state.event_size),
        )

    def initial_action(self, state: GlassFurnaceState, params: GlassFurnaceParams):
        """The raw action that keeps the design valve, the boost off and the tilt and
        cullet share at design."""
        return to_action(state.fuel, params)

    def action_space(self, params: GlassFurnaceParams | None = None) -> spaces.Box:
        return spaces.Box(
            low=-jnp.ones(4), high=jnp.ones(4), shape=(4,), dtype=jnp.float32
        )

    def observation_space(self, params: GlassFurnaceParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        return spaces.Box(-inf, inf, self.obs_shape, dtype=jnp.float32)

    def state_space(self, params: GlassFurnaceParams) -> spaces.Box:
        inf = jnp.finfo(jnp.float32).max
        n = len(GlassFurnaceState.__dataclass_fields__)
        return spaces.Box(-inf, inf, n, dtype=jnp.float32)
