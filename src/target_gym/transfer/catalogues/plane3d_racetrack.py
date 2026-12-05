"""plane3d_racetrack's hidden-plant catalogue, a draft for the room probe of
2026-12-05 (the owner's addition, relayed by the pilot: the generic errors on
all five next tasks). Time in seconds, the task's ``delta_t`` unit.

Written before any controller ran on it (charter D1). Where a figure is
certification data it is cited; where it is ours it says so, with the
rationale, for the catalogue session to source before any record. Levels: a
source's one figure sets level 3, levels 1 and 2 at a third and two thirds of
it (``thirds``).

``ENTRIES`` holds the generic instrument and actuator errors. ``PARAMETERS``
holds the parameter errors a hold meets (mass, drag), run apart on the
owner's "if cheap" (``transfer.register``).

Observation channels (``get_obs_racetrack``): 2 height, 4 pitch, 6 bank,
11 and 12 position from the pattern's centre, 23 true airspeed. Actions:
0 throttle, 1 pitch demand, 2 bank demand, each on [-1, 1].

Left out, with the reason: an altimeter drift (the holds fly flight levels on
the standard setting, so no QNH change reaches the reading); a throttle rate
(the engine's own response is in the plant, ``power_response_rate``).
"""

from target_gym.transfer.catalogues import RANGE, thirds
from target_gym.transfer.perturbations import Entry

_FT, _KT, _DEG = 0.3048, 1852.0 / 3600.0, 3.141592653589793 / 180.0

#: RVSM altimetry system error: the mean ASE of a group "shall not exceed
#: 80 ft" (ICAO Doc 9574, 2nd ed., 4.2; FAA AC 91-85B, 2.3). The holds sit
#: under RVSM airspace, on the same altimetry.
_ASE = "ICAO Doc 9574 4.2 and FAA AC 91-85B: mean altimetry system error <= 80 ft"
#: Airspeed system error: "3 percent of the calibrated airspeed or 5 knots,
#: whichever is greater" (EASA CS 25.1323(b), FAA 14 CFR 25.1323(b)); at the
#: hold's 230 kt, 3 % is 6.9 kt, 3.55 m/s.
_ASI = "EASA CS 25.1323(b) / 14 CFR 25.1323(b): 3 % of CAS or 5 kt, the greater"
#: GPS SPS horizontal accuracy, 95 %: <= 8 m (GPS SPS Performance Standard,
#: 5th ed. 2020, Table 3.8-1), so 8 / 2.45 = 3.3 m a horizontal axis.
_GPS = "GPS SPS Performance Standard 5th ed. (2020), Table 3.8-1: <= 8 m (95 %)"
#: Airbus normal law's roll rate demand, at most 15 deg/s with the stick at its
#: stop (Airbus A320 FCTM, flight controls, normal law, lateral): the bank
#: demand's 90 deg stroke in 6 s.
_ROLL = "Airbus A320 FCTM, normal law: maximum roll rate 15 deg/s (90 deg in 6 s)"

ENTRIES = (
    Entry("altimeter_bias", "generic", "bias", 2, thirds(80.0 * _FT), _ASE),
    Entry(
        "static_port_delay",
        "generic",
        "delay",
        2,
        thirds(1.0),
        "ours: the static line's pneumatic lag, about a second on a long line, "
        "taken as dead time; rounded to whole 1 s steps",
    ),
    Entry("airspeed_bias", "generic", "bias", 23, thirds(3.55), _ASI),
    Entry(
        "airspeed_drift",
        "generic",
        "drift",
        23,
        thirds(1.0 * _KT / 1200.0),
        "ours: a pitot or total-temperature probe drifting a knot over the "
        "20 min window (water in a line, a probe heater's cycling)",
    ),
    Entry("gps_noise_x", "generic", "noise", 11, thirds(3.3), _GPS),
    Entry("gps_noise_y", "generic", "noise", 12, thirds(3.3), _GPS),
    Entry(
        "pitch_attitude_bias",
        "generic",
        "bias",
        4,
        thirds(0.5 * _DEG),
        "ours: an AHRS's attitude error, half a degree at the worst",
    ),
    Entry(
        "bank_attitude_bias",
        "generic",
        "bias",
        6,
        thirds(0.5 * _DEG),
        "ours: an AHRS's attitude error, half a degree at the worst",
    ),
    Entry(
        "throttle_lag",
        "generic",
        "lag",
        0,
        thirds(2.0),
        "ours: the autothrust and FADEC answering up to 2 s slower than the "
        "design engine (engine-to-engine and age spread)",
    ),
    Entry("bank_demand_rate", "generic", "rate", 2, thirds(6.0), _ROLL),
    Entry(
        "pitch_demand_dead_band",
        "generic",
        "dead_band",
        1,
        thirds(0.01),
        "ours: 1 % of the pitch demand's span (0.3 deg) of play between the "
        "autopilot's command and the elevator's servo loop",
        splits=("test",),
    ),
)

PARAMETERS = (
    Entry(
        "mass_error",
        "spread",
        "scale",
        "initial_mass",
        thirds(0.03),
        "ours: the load sheet's mass 3 % off (2.2 t at 73.5 t), the order of "
        "a passenger and bag standard-mass error on a full A320",
    ),
    Entry(
        "airframe_drag",
        "spread",
        "range",
        "cd0",
        RANGE,
        "ours: an ageing airframe's zero-lift drag up to 4 % over the design's "
        "(seals, steps and gaps, repairs), the order airlines monitor as a "
        "performance factor; drag only grows",
        bounds=(0.02, 0.02 * 1.04),
    ),
    Entry(
        "throttle_lag_test",
        "generic",
        "lag",
        0,
        thirds(2.0),
        "as throttle_lag, carried by test alone so the core's check holds",
        splits=("test",),
    ),
)
