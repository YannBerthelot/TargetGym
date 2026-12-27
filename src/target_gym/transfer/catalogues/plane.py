"""plane's hidden-plant catalogue (v1 build, 2026-12-06). Time in seconds, the
task's ``delta_t`` unit.

Written before any controller ran on these magnitudes (charter D1). The
instrument figures and their sources are the racetrack session's, checked twice
there (4b321f35, ``plane3d_racetrack``), carried to plane's channels and its
cruise: 3 % of the true airspeed is of the 231 m/s a cruise at M 0.78 and
FL350 flies (plane/PHYSICS.md). What is unsourced says so (``UNSOURCED``) and
waits on the owner. Levels: a source's one figure sets level 3, levels 1 and 2
at a third and two thirds of it (``thirds``).

Observation channels (``Airplane2D.obs_index``): 1 height, 3 pitch, 10 true
airspeed. Actions: 0 throttle, 1 pitch demand, each on [-1, 1].

The bands read the instruments (``hidden_env``, owner 2026-12-06), so the
altimeter's and the airspeed indicator's systematic errors cost through the
control and the fuel they move, not as a band no policy can see.

Left out, with the reason:

- a slower engine: the design engine already takes the certification's 5 s from
  flight idle to 95 % thrust [14 CFR 33.73(b)], so a slower one is not
  certifiable;
- a mass spread: plane's scenarios set the mass (heavy_high 78 t, light_low
  60 t), and a spread on a field a scenario sets is refused;
- an altimeter drift: cruise flies flight levels on the standard setting, so no
  QNH change reaches the reading.

plane's documented deviation is the drag rise above FL330 the plant's polar
lacks: above 33 000 ft it meets neither Airbus's ECON curve nor its zero-climb
curve (Safety First #21, p. 6; plane/PHYSICS.md, D5; owner, 2026-12-07). The
card names it; the hidden plants do not carry it.
"""

from target_gym.transfer.catalogues import RANGE, graded, thirds
from target_gym.transfer.perturbations import Entry

_FT, _KT, _DEG = 0.3048, 1852.0 / 3600.0, 3.141592653589793 / 180.0
#: plane's cruise true airspeed (M 0.78 at FL350) and window, s.
CRUISE_TAS, WINDOW = 231.0, 1800.0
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
    "section-25.1323); 3 % of {flight}'s {tas:g} m/s TAS"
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
_BOEING_DRAG = (
    "Boeing (D. Anderson), ICAO workshop 2002: 'Total Airframe Drag Deterioration "
    "~ 0.65%' in service (https://web.archive.org/web/20220503184916/https://"
    "www.icao.int/Meetings/EnvironmentalWorkshops/Documents/2002-Workshop-"
    "OperationalMeasures-for-FuelEmissionsReduction/dave_anderson.pdf); as "
    "zero-lift drag, about half the drag in cruise, 1.3 %"
)


def entries(tas: float, flight: str = "the cruise") -> tuple:
    """The 2D airliner's entries on a flight at ``tas`` m/s true airspeed
    (``flight`` names it in the airspeed source): the airspeed bias is 3 % of
    it. plane_energy and plane_sine take these on their own airspeeds."""
    return graded(_entries(tas, flight), **_GRADES)


#: How well each entry's source supports it (``Entry.basis``).
_GRADES = dict(
    ours=("airspeed_drift", "pitch_demand_dead_band"),
    weak=("static_port_delay", "pitch_attitude_bias"),
)


def _entries(tas: float, flight: str) -> tuple:
    return (
        Entry("altimeter_bias", "generic", "bias", 1, thirds(80.0 * _FT), _ASE),
        Entry("static_port_delay", "generic", "response", 1, thirds(2.0), _STATIC),
        Entry(
            "airspeed_bias",
            "generic",
            "bias",
            10,
            thirds(0.03 * tas),
            _ASI.format(flight=flight, tas=tas),
        ),
        Entry(
            "airspeed_drift",
            "generic",
            "drift",
            10,
            thirds(1.0 * _KT / WINDOW),
            "UNSOURCED, ours: a pitot or total-temperature probe drifting a knot "
            "over the 30 min window (water in a line, a probe heater's cycling)",
        ),
        Entry("pitch_attitude_bias", "generic", "bias", 3, thirds(0.05 * _DEG), _IRS),
        Entry(
            "airframe_drag",
            "spread",
            "range",
            "cd0",
            RANGE,
            _BOEING_DRAG,
            bounds=(0.02, 0.02 * 1.013),
        ),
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


ENTRIES = entries(CRUISE_TAS)


def hidden_env():
    """plane with its bands on the instruments (``transfer.hidden.plane``)."""
    from target_gym.transfer.hidden.plane import IndicatedBandsPlane

    return IndicatedBandsPlane()
