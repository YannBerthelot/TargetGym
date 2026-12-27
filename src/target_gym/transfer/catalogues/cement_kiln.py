"""cement_kiln's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (30 s steps). Written before any controller ran on these plants (charter
D1); the sources were each read by one agent and re-read by a second
(docs/proposals/v1-cement-kiln.md, 2026-12-05).

Two of the design model's documented deviations are here: the fuel's transport
and burner dynamics, which the model omits (PHYSICS.md, "Fuel transport lag and
burner dynamics": heat release follows the fuel command directly), as a lag on
the fuel; and the hot meal's temperature, 800 C in the design against the 850
to 900 C the sources give after the lowest cyclone (owner, 2026-12-05: "put the
sourced 850 to 900 C into the hidden-plant catalogue as a documented
deviation"), as the hidden kiln's ``hot_meal_rise`` (``hidden.cement_kiln``).

Left out, with the reason: the kiln drive's rate (no published limit in
operation: its 60 s is a start-up ramp, Blaiklock, World Cement, May 2011); a
coal's lot-to-lot heating value and the feed's short-term scatter (not found);
the raw meal's burnability (free lime moves 0.33 points per point of lime
saturation at 1400 C, Miller via the CII manual p. 28, but mapping it onto
``A_clinker`` takes a fit not made); the shell's heat loss (the CII manual's 25
to 35 kcal/kg, p. 54, against a model loss not yet compared).
"""

from target_gym.transfer.catalogues import (
    RANGE,
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    graded,
    thirds,
)
from target_gym.transfer.perturbations import Entry

#: The design raw meal, kg/s (CementKilnParams.raw_meal_nominal).
_MEAL = 53.82
_HEGDE = (
    "Hegde, 'Pyroprocessing and Kiln Operation', Indian Cement Review, 13 Dec "
    "2022 (https://indiancementreview.com/2022/12/13/pyroprocessing-and-kiln-"
    "operation)"
)
_CII = (
    "CII-Godrej GBC, Manual on Thermal Energy Efficiency in Cement Industry, 2012 "
    "(https://energy.greenbusinesscentre.com/mv/greencementech/pub24/16.%20Thermal"
    "%20Energy%20Efficiency%20manual.pdf)"
)

ENTRIES = (
    Entry(
        "burning_zone_pyrometer_bias", "generic", "bias", 1, thirds(15.0),
        "ours: the ISR 6 sheet's repeatability excludes kiln dust and flame "
        "(PHYSICS.md, Readings); about 1 % of 1750 K at level 3",
    ),
    Entry(
        "back_end_pyrometer_bias", "generic", "bias", 3, thirds(10.0),
        "ours: as the burning-zone pyrometer, about 1 % of the back end at level 3",
    ),
    Entry(
        "exhaust_thermocouple_bias", "generic", "bias", 2, thirds(3.0),
        "ours: a Type S couple aged in kiln gas, past IEC 60584 class 2 at level 3",
    ),
    Entry(
        "free_lime_assay_bias", "generic", "bias", 0, thirds(0.15),
        "ours: 0.15 points of free lime between the XRD's calibration and wet "
        "titration at level 3 (PHYSICS.md, Readings: titration is about ten times "
        "worse than the XRD figure)",
    ),
    Entry(
        "free_lime_lab_delay", "generic", "delay", 0, thirds(1800.0),
        "ours: sampling, transport and preparation, up to half an hour more at "
        "level 3 (the hourly interval is itself assumed, PHYSICS.md)",
    ),
    Entry(
        "weighfeeder_bias", "generic", "bias", 4,
        (0.0, 0.005 * _MEAL, 0.03 * _MEAL, 0.08 * _MEAL),
        "levels 0.5 % (a weighfeeder's stated accuracy), 3 % and 8 % (what belt "
        "weighfeeders achieved in practice at one plant): 'supposed to have 0.5-1 % "
        "accuracy, but in practice, they only achieve 3-8 %' (K. Miller in M. "
        "Thompson, ZKG 9/2018, https://www.zkg.de/en/artikel/zkg_Improving_kiln_"
        "stability_at_The_Monarch_Cement_Company_3224953.html), of the 53.82 kg/s "
        "feed",
    ),
    Entry(
        "fuel_feed_lag", "generic", "lag", 0, thirds(180.0),
        "PHYSICS.md's deviation 'Fuel transport lag and burner dynamics' (heat "
        "release follows the fuel command directly); real coal mills and feeders "
        "add lags of minutes (PHYSICS.md); 3 min at level 3, ours",
    ),
    Entry(
        "fuel_feed_dead_band", "generic", "dead_band", 0, VALVE_LEVELS,
        "ours: valve figures as stand-in for the coal feeder's resolution; levels "
        f"1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "secondary_air_temperature", "spread", "range", "T_secondary_air", RANGE,
        f"800 to 1050 C ({_HEGDE}: 'in the range of 800-1050'), up to 1250 C from "
        f"the newest coolers ({_CII}, p. 43); the design's 1100 C lies inside",
        bounds=(1073.15, 1523.15),
    ),
    Entry(
        "hot_meal_calcination", "spread", "range", "calcination_upstream", RANGE,
        f"90 to 95 % calcination after the lowest cyclone ({_HEGDE}: 'to ensure "
        "calcination between 90 per cent to 95 per cent'); the design's 92 % lies "
        "inside",
        bounds=(0.90, 0.95),
    ),
    Entry(
        "hot_meal_temperature", "deviation", "range", "hot_meal_rise", RANGE,
        "the documented deviation (owner, 2026-12-05): the lowest cyclone at 850 "
        f"to 900 C, held to +-10 C ({_HEGDE}), against the design's 800 C: a "
        "rise of 50 to 100 K",
        bounds=(50.0, 100.0),
    ),
)  # fmt: skip


ENTRIES = graded(
    ENTRIES,
    ours=(
        "burning_zone_pyrometer_bias",
        "back_end_pyrometer_bias",
        "exhaust_thermocouple_bias",
        "free_lime_assay_bias",
        "free_lime_lab_delay",
        "fuel_feed_lag",
        "fuel_feed_dead_band",
    ),
)


def hidden_env():
    """The kiln on a hotter hot meal (``hidden.cement_kiln``)."""
    from target_gym.transfer.hidden.cement_kiln import HotMealKiln

    return HotMealKiln()
