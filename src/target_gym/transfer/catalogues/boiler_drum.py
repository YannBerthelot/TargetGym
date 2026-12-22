"""boiler_drum's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (2 s steps). Written before any controller ran on these plants (charter
D1); each source was fetched twice (2026-12-07). Its readings are the design's
own instruments (PHYSICS.md, section 3): a guided wave radar on the level, a
pressure transmitter, a vortex meter on the steam.

The documented deviation is the feedwater's temperature, fixed at 240 C in the
design where [S1] reads it as an input (``hidden.boiler_drum``).

Left out, with the reason: the error of a density-compensated
differential-pressure level (no figure found; the design reads a radar); the
level's coloured noise and its delay ([S3] fits them without stating units);
the firing lag (the design's 20 s is ours, and no time constant was found);
the valves' lags (valves answer in 1 to 2 s, against the design's own 1 s
feedwater lag and its rate limits).
"""

from target_gym.transfer.catalogues import (
    RANGE,
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    thirds,
)
from target_gym.transfer.perturbations import Entry

_RADAR = (
    "Rosemount 5300 data sheet 00813-0100-4530 Rev KJ, p. 33 (https://www."
    "emerson.com/documents/automation/73580.pdf)"
)
_3051 = (
    "Rosemount 3051P data sheet 00813-0100-4680 Rev BD, pp. 1 and 11 (https://"
    "www.emerson.com/documents/automation/product-data-sheet-rosemount-3051p-in-"
    "line-pressure-transmitter-en-us-326784.pdf)"
)
_8800 = (
    "Rosemount 8800D data sheet 00813-0100-4004 Rev KK, Tables 21 and 23 "
    "(https://www.emerson.com/documents/automation/product-data-sheet-rosemount-"
    "8800d-vortex-flowmeter-en-73468.pdf)"
)
#: bar, ours: the 85 bar drum at 85 % of its transmitter's span.
_SPAN = 100.0
#: kg/s, the nominal steam flow (BoilerDrumParams.q_steam_nominal).
_STEAM = 93.35

ENTRIES = (
    Entry(
        "drum_level_bias", "generic", "bias", 0, thirds(0.003),
        f"the design's level radar: '± 0.12 in. (3 mm)' reference accuracy ({_RADAR})",
    ),
    Entry(
        "drum_level_noise", "generic", "noise", 0, thirds(0.001),
        f"the same radar's repeatability, ±1 mm ({_RADAR})",
    ),
    Entry(
        "drum_pressure_bias", "generic", "bias", 1,
        (0.0, 0.0004 * _SPAN, 0.0014 * _SPAN, 0.002 * _SPAN),
        "levels 0.04 % of span (reference accuracy), 0.14 % (installed) and "
        f"0.2 % (ten years' stability) ({_3051}), of a 100 bar span (ours: the "
        "85 bar drum at 85 % of it)",
    ),
    Entry(
        "steam_flow_bias", "generic", "bias", 2,
        (0.0, 0.010 * _STEAM, 0.016 * _STEAM, 0.025 * _STEAM),
        "levels ±1.0 % of rate (volumetric), ±1.6 % (steam mass flow at 800 "
        f"psia) and ±2.5 % (at 2,000 psia) ({_8800}), the 85 bar drum between "
        "the last two, of the 93.35 kg/s nominal flow",
    ),
    Entry(
        "feedwater_valve_dead_band", "generic", "dead_band", 1, VALVE_LEVELS,
        f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
    ),
    Entry(
        "fuel_valve_dead_band", "generic", "dead_band", 0, VALVE_LEVELS,
        f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "feedwater_temperature", "deviation", "range", "feedwater_drop", RANGE,
        "the documented deviation: with its HP heaters isolated a unit's "
        "economizer inlet ran 46 F (25.6 K) colder (Labbe, 'Coordinated feedwater "
        "heater energy control', POWER, 1 Feb 2013, https://www.powermag.com/"
        "coordinated-feedwater-heater-energy-control/), against the design's "
        "fixed 240 C",
        bounds=(0.0, 25.6),
    ),
)  # fmt: skip


def hidden_env():
    """The boiler on colder feedwater (``hidden.boiler_drum``)."""
    from target_gym.transfer.hidden.boiler_drum import ColdFeedBoiler

    return ColdFeedBoiler()
