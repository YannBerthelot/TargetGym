"""Each aircraft expert's TECS constants against its own plant's flight test.

Contract, from ArduPilot's TECS tuning guide [P409, TECS] as plane/PHYSICS.md
quotes it, not from the constants: ``TECS_CLMB_MAX`` is at most the climb full
throttle sustains and ``TECS_SINK_MAX`` at most the descent idle gives, wherever
the aircraft flies, so the guide's worst case binds: the highest level and the
heaviest load for the climb, the lowest level and the heaviest load for the
descent (at a cruise speed the drag is mostly parasite, so a heavier aircraft
sinks slower at idle). ``TRIM_THROTTLE`` is a throttle that holds level cruise
somewhere in the envelope. Each expert's envelope is its task's assigned levels
at the scored 73.5 t and at the sorties' heaviest mass, 78 t; ``plane`` and
``wake_surf`` stop at the mass's recommended maximum altitude, FL350 at 73.5 t
and FL330 at 78 t (audit tasks-aircraft-1 and -3, owner 2026-12-25).

Oracle: the plant's own flight test (``scripts/tune_aircraft_guidance.py``,
``flight_test_levels``): the throttle held, pitch holding the reset's airspeed,
the climb averaged over the last minute. ``wake_surf``'s two aircraft are
plane's airframe on plane's M 0.78 schedule, so they are tested on plane's plant
at wake_surf's levels: wake_surf's own reset puts the follower in the lead's
wake, which upsets it at idle.
"""

import functools
import importlib
import pathlib
import sys

import pytest

from target_gym.patrol.env import lead_autopilot
from target_gym.registry import REGISTRY

#: Each corner is a 240 s flight test at five throttles, seconds apiece.
pytestmark = pytest.mark.medium

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
tune = importlib.import_module("tune_aircraft_guidance")

FL = 100.0 * 0.3048  # one flight level, m
SCORED, HEAVY = 73_500.0, 78_000.0
CLASS_LEVELS = (3_000.0, 8_000.0)  # PlaneParams and PlaneParams3D's band

#: The expert's name: the plant its levels are flown on, the low corners (the
#: lowest level, at each mass) and the high corners (the highest level each mass
#: is assigned).
ENVELOPES = {
    "plane": (
        "plane",
        [(290 * FL, SCORED), (290 * FL, HEAVY)],
        [(350 * FL, SCORED), (330 * FL, HEAVY)],
    ),
    "plane_sine": (
        "plane_sine",
        [(CLASS_LEVELS[0], SCORED), (CLASS_LEVELS[0], HEAVY)],
        [(CLASS_LEVELS[1], SCORED), (CLASS_LEVELS[1], HEAVY)],
    ),
    "plane_energy": (
        "plane_energy",
        [(3_400.0, SCORED), (3_400.0, HEAVY)],
        [(7_300.0, SCORED), (7_300.0, HEAVY)],
    ),
    # Heading select starts at FL100, under which 250 KIAS binds [14 CFR 91.117].
    "plane3d_heading": (
        "plane3d_heading",
        [(100 * FL, SCORED), (100 * FL, HEAVY)],
        [(CLASS_LEVELS[1], SCORED), (CLASS_LEVELS[1], HEAVY)],
    ),
    "plane3d_circle": (
        "plane3d_circle",
        [(CLASS_LEVELS[0], SCORED), (CLASS_LEVELS[0], HEAVY)],
        [(CLASS_LEVELS[1], SCORED), (CLASS_LEVELS[1], HEAVY)],
    ),
    "plane3d_figure8": (
        "plane3d_figure8",
        [(CLASS_LEVELS[0], SCORED), (CLASS_LEVELS[0], HEAVY)],
        [(CLASS_LEVELS[1], SCORED), (CLASS_LEVELS[1], HEAVY)],
    ),
    # The holds, FL100 to FL260 (plane3d/PHYSICS.md).
    "plane3d_racetrack": (
        "plane3d_racetrack",
        [(100 * FL, SCORED), (100 * FL, HEAVY)],
        [(260 * FL, SCORED), (260 * FL, HEAVY)],
    ),
    "wake_surf": (
        "plane",
        [(310 * FL, SCORED), (310 * FL, HEAVY)],
        [(350 * FL, SCORED), (330 * FL, HEAVY)],
    ),
    "wake_surf lead": (
        "plane",
        [(310 * FL, SCORED), (310 * FL, HEAVY)],
        [(350 * FL, SCORED), (330 * FL, HEAVY)],
    ),
}


def _tecs(name):
    """The TECS constants the expert ``name`` flies (the lead's autopilot is
    the plant's own, ``patrol.env.lead_autopilot``)."""
    if name == "wake_surf lead":
        return lead_autopilot(REGISTRY["wake_surf"].make_test_params()).tecs
    return REGISTRY[name].make_pid().controller.params.tecs


@functools.cache
def _flight_test(plant, level, mass):
    (row,) = tune.flight_test_levels(plant, (level,), (mass,))
    return row


@pytest.mark.parametrize("name", sorted(ENVELOPES))
def test_the_expert_demands_no_climb_its_plant_cannot_sustain(name):
    plant, _, highs = ENVELOPES[name]
    climbs = {c: _flight_test(plant, *c)["climb_full_ms"] for c in highs}
    tecs = _tecs(name)
    assert float(tecs.climb_max) <= min(climbs.values()), climbs


@pytest.mark.parametrize("name", sorted(ENVELOPES))
def test_the_expert_demands_no_descent_steeper_than_idle(name):
    plant, lows, _ = ENVELOPES[name]
    sinks = {c: _flight_test(plant, *c)["sink_idle_ms"] for c in lows}
    tecs = _tecs(name)
    assert float(tecs.sink_max) <= min(sinks.values()), sinks


@pytest.mark.parametrize("name", sorted(ENVELOPES))
def test_the_expert_s_cruise_figures_are_flown_in_its_envelope(name):
    """``TRIM_THROTTLE`` holds level, and ``TECS_SINK_MIN`` is the idle sink,
    at some point of the envelope."""
    plant, lows, highs = ENVELOPES[name]
    rows = {c: _flight_test(plant, *c) for c in lows + highs}
    trims = [r["trim_throttle"] for r in rows.values()]
    sinks = [r["sink_idle_ms"] for r in rows.values()]
    tecs = _tecs(name)
    assert min(trims) <= float(tecs.thr_trim) <= max(trims), rows
    assert min(sinks) <= float(tecs.sink_min) <= max(sinks), rows


@pytest.mark.parametrize("name", sorted(ENVELOPES))
def test_the_expert_engages_at_a_pitch_that_holds_level_cruise(name):
    """``PTCH_TRIM_DEG`` is level cruise's attitude [P409, TECS]: the pitch the
    flight test holds at the trim throttle, somewhere in the envelope. An
    autopilot that engages off it noses away from the level it was given."""
    plant, lows, highs = ENVELOPES[name]
    pitches = [_flight_test(plant, *c)["trim_pitch_rad"] for c in lows + highs]
    tecs = _tecs(name)
    assert min(pitches) <= float(tecs.pitch_trim) <= max(pitches), pitches


def test_plane_sines_sinusoid_asks_no_climb_its_expert_and_airframe_cannot_fly():
    """The sinusoid's peak vertical rate, 2 pi A / T, is within the expert's
    climb limit, which the envelope tests hold under the airframe's
    full-throttle climb at the band's top level and heaviest sortie mass:
    a bandwidth probe that saturates the aircraft probes the throttle, not the
    loop (plane_sine-v8; owner, 2026-12-27, 160 m)."""
    import math

    import target_gym as tg

    _, params = tg.make("plane_sine")
    peak = 2.0 * math.pi * float(params.target_amplitude) / float(params.target_period)
    assert peak <= float(_tecs("plane_sine").climb_max)
