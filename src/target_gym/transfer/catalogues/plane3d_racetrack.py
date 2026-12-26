"""plane3d_racetrack's hidden-plant catalogue (owner, 2026-12-05: the generic
errors on all five next tasks, the mass and drag case beside them). Time in
seconds, the task's ``delta_t`` unit.

Written before any controller ran on it (charter D1); the magnitudes of the
first draft that had no source were replaced on 2026-12-05 by sourced ones
where a search found any (each page fetched twice). What is still unsourced
says so (``UNSOURCED``) and waits on the owner. Levels: a source's one figure
sets level 3, levels 1 and 2 at a third and two thirds of it (``thirds``).

``ENTRIES`` holds the generic instrument and actuator errors and, from
transfer v2 (audit s2r-13, 2026-12-25), the mass and drag spreads a hold meets
(``PARAMETERS``), which earlier records ran apart. The
altimeter's and the airspeed system's errors are fields of the hidden plant
(``transfer.hidden.plane3d_racetrack``), not readings' biases, so the hold's
level band and speed limit read them as the crew and ATC do (owner,
2026-12-06, "Bands on indicated values").
Observation channels (``get_obs_racetrack``): 2 height, 4 pitch, 6 bank, 11
and 12 position from the pattern's centre, 23 true airspeed. Actions: 0
throttle, 1 pitch demand, 2 bank demand, each on [-1, 1].

Left out, with the reason: an altimeter drift (the holds fly flight levels on
the standard setting, so no QNH change reaches the reading); a slower engine
(the design engine already takes the certification's 5 s from flight idle to
95 % thrust [14 CFR 33.73(b)], ``plane3d.env.power_response_rate``, so a
slower one is not certifiable).
"""

from target_gym.transfer.catalogues import acting_on, graded, thirds
from target_gym.transfer.perturbations import Entry

_FT, _KT, _DEG = 0.3048, 1852.0 / 3600.0, 3.141592653589793 / 180.0
#: The entries whose magnitude no search found a source for, for the owner.
UNSOURCED = ("airspeed_drift", "pitch_demand_dead_band")

_ASE = (
    "FAA AC 91-85B, App. A, A.5.2.1: a group's mean altimetry system error "
    "'should not exceed 80 ft' (https://www.faa.gov/documentLibrary/media/"
    "Advisory_Circular/AC_91-85B.pdf); 14 CFR 91 App. G: 'may not exceed 80 feet'"
)
_ASI = (
    "14 CFR 25.1323(c): airspeed system error 'may not exceed three percent or "
    "five knots, whichever is greater' (https://www.ecfr.gov/current/title-14/"
    "section-25.1323), as a fraction of the airspeed"
)
_GPS = (
    "GPS SPS Performance Standard, 5th ed. (2020), Table 3.8-3: '<= 8 m 95% "
    "Horizontal Error' (https://www.gps.gov/sites/default/files/2025-07/"
    "2020-SPS-performance-standard.pdf); 8 / 2.45 m an axis"
)
_ROLL = (
    "A320 family FCOM, quoted by NTSB DCA19LA134: roll at a 'maximum rate of "
    "15 deg/second when the sidestick is at the stop' (https://data.ntsb.gov/Docket/"
    "Document/docBLOB?ID=10016489&FileExtension=pdf&FileName=DCA19LA134+-+Ops+HP+"
    "Group+Factual+-+FINAL-Rel.pdf); the bank demand's 90 deg in 6 s"
)
_IRS = (
    "Honeywell Laseref VI (special missions): 'Attitude 0.05 degree 2 sigma' "
    "(https://www.honeywellaerospace.com/us/en/learn/products/sensors/laseref-vi-"
    "micro-inertial-reference-system-special-missions); weak: a flight-inspection "
    "unit, no figure found for the A320's own IRS"
)
_STATIC = (
    "US 5,349,347 (AlliedSignal, 1994): 'a one to two second delay in the static "
    "pressure measurement' from a lag can (https://patents.google.com/patent/"
    "US5349347A/en); NASA TN D-7819: 'several seconds at high altitudes' "
    "(YF-12A); weak: no airliner figure; taken as a first-order response of "
    "up to 2 s, the lag can's"
)

ENTRIES = (
    Entry(
        "altimeter_bias",
        "deviation",
        "shift",
        "altimeter_error",
        thirds(80.0 * _FT),
        _ASE,
    ),  # fmt: skip
    Entry("static_port_delay", "generic", "response", 2, thirds(2.0), _STATIC),
    Entry(
        "airspeed_bias",
        "deviation",
        "shift",
        "airspeed_error",
        thirds(0.03),
        _ASI,
    ),  # fmt: skip
    Entry(
        "airspeed_drift",
        "deviation",
        "shift",
        "airspeed_drift",
        thirds(1.0 * _KT / 1200.0),
        "UNSOURCED, ours: a pitot or total-temperature probe drifting a knot "
        "over the 20 min window (water in a line, a probe heater's cycling)",
    ),
    Entry("gps_noise_x", "generic", "noise", 11, thirds(8.0 / 2.45), _GPS),
    Entry("gps_noise_y", "generic", "noise", 12, thirds(8.0 / 2.45), _GPS),
    Entry("pitch_attitude_bias", "generic", "bias", 4, thirds(0.05 * _DEG), _IRS),
    Entry("bank_attitude_bias", "generic", "bias", 6, thirds(0.05 * _DEG), _IRS),
    Entry("bank_demand_rate", "generic", "rate", 2, thirds(6.0), _ROLL),
    Entry(
        "pitch_demand_dead_band",
        "generic",
        "dead_band",
        1,
        thirds(0.01),
        "UNSOURCED, ours: 1 % of the pitch demand's span (0.3 deg) of play "
        "between the autopilot's command and the elevator; FAA AC 25.629-1C "
        "treats freeplay qualitatively, and no airliner figure was found",
        splits=("test",),
    ),
)

_EASA_MASS = (
    "EASA, Passenger and baggage masses survey (NEA, 2009): adults 86 kg against "
    "the 84 kg standard, European checked bags 16 kg against 13 kg (https://"
    "www.easa.europa.eu/sites/default/files/dfu/Weight%20Survey%20R20090095%20"
    "Final.pdf); on 180 passengers about 0.8 t, 1.1 % of 73.5 t, under-declared"
)
_BOEING_DRAG = (
    "Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration "
    "~ 0.65%' in service (https://web.archive.org/web/20220503184916/https://"
    "www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-"
    "OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf); as "
    "zero-lift drag, about half the drag near green dot, 1.3 %"
)

PARAMETERS = (
    Entry(
        "passenger_mass",
        "spread",
        "scale",
        "initial_mass",
        thirds(0.011),
        _EASA_MASS,
        signed=False,
    ),
    Entry(
        "airframe_drag",
        "spread",
        "range",
        "cd0",
        (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0),
        _BOEING_DRAG,
        bounds=(0.02, 0.02 * 1.013),
    ),
    Entry(
        "empty_mass_growth",
        "spread",
        "scale",
        "initial_mass",
        thirds(0.0057),
        "Boeing (D. Anderson), ICAO workshop 2002, as above: operating empty "
        "weight grows 0.1 to 0.2 % a year, near 1 % after 5 years; 1 % of an "
        "A320's 42 t empty mass is 0.57 % of 73.5 t. Test split only",
        signed=False,
        splits=("test",),
    ),
)


ENTRIES = ENTRIES + PARAMETERS


ENTRIES = graded(
    ENTRIES,
    ours=("airspeed_drift", "pitch_demand_dead_band"),
    weak=("static_port_delay", "pitch_attitude_bias", "bank_attitude_bias"),
)


ENTRIES = acting_on(
    ENTRIES, instrument=("altimeter_bias", "airspeed_bias", "airspeed_drift")
)


def hidden_env():
    from target_gym.transfer.hidden.plane3d_racetrack import IndicatedHold

    return IndicatedHold()
