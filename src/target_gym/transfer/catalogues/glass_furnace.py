"""glass_furnace's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (a step is 120 s, so a delay rounds to whole 2 min steps).

The couples are platinum-rhodium (REALITY.md section 1: in platinum thimbles), graded
by IEC 60584-1 as the BIPM's thermocouple guide quotes it (``iec_60584``). The design
model's readings are read at the scored configuration's reset: crown 1554.6 C, bay
floor 1317.8 C, floor 1301.1 C, canal 1100.3 C, pull 5.79 kg/s design.

Left out, with the reason: the fuel valve's lag and rate (valves answer in 1 to 2 s,
McMillan 2012, as cstr's catalogue cites, under the 120 s step); a couple's drift
within the 7-day window (type B lost about 12 K in 10 000 h at 1600 K, Glawe and
Szaniszlo 1971: 0.2 K a week; its accumulated offset is ``crown_couple_aged``);
parameter spreads (``ours.json`` gives no family range for glass, and PHYSICS.md's
unsourced numbers carry none); the cooling share and the planned pull (computed, not
measured); the boost's and the cullet feeder's own lags (power electronics and dosing
answer within the 120 s step); the silo's load cells (its supply is read off the level's
change, which a constant bias leaves alone).

Two magnitudes are unsourced and the ripple's shape is ours; the owner accepted
all three (2026-12-07). The couples' excursions take the floor's sourced size; the
crown's size and their pace are ours, accepted by the owner (2026-12-08). All are
listed in ``UNSOURCED``.
"""

import math

from target_gym.transfer.catalogues import (
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    acting_on,
    graded,
    thirds,
)
from target_gym.transfer.hidden.glass_furnace import LocalGlassFurnace
from target_gym.transfer.perturbations import Entry

_BIPM = (
    "BIPM/CCT Guide on Secondary Thermometry, Thermocouple Thermometry 1 (2025), "
    "type B p. 48, types R and S pp. 54-55: R/S class 1 1.0 C or 1 + 0.003 (t - "
    "1100), class 2 1.5 C or 0.0025 t, B class 3 4.0 C or 0.005 t "
    "(https://bipm.org/documents/20126/41773843/Thermocouple_Thermometry_Part1.pdf)"
)
#: The fining share and the defects come from the cold end's scanners, after the bath
#: and the lehr: the design reads them 18 min late (PHYSICS.md, cold-end transit).
_TRANSIT = (
    "a lehr 'up to 200 meter' (Grenzebach, The Annealing Lehr for Quality Glass: "
    "https://grenzebach.com/en/markets/glass/production-technologies/annealing-lehr) "
    "behind a 50 m bath, at 7.5 m/min (PHYSICS.md's line speeds): 250 m in 33 min, "
    "15 min past the design's 18 min at level 3"
)


def iec_60584(celsius):
    """Levels 0 to 3 for a platinum-rhodium couple at ``celsius`` (above 1100 C):
    type R or S class 1, class 2, then type B class 3."""
    t = abs(celsius)
    return (0.0, 1.0 + 0.003 * (t - 1100.0), 0.0025 * t, 0.005 * t)


ENTRIES = (
    Entry("crown_couple_bias", "generic", "bias", 0, iec_60584(1554.6), _BIPM),
    Entry("floor_bay_couple_bias", "generic", "bias", 1, iec_60584(1317.8), _BIPM),
    Entry("floor_couple_bias", "generic", "bias", 2, iec_60584(1301.1), _BIPM),
    Entry(
        "crown_couple_aged",
        "generic",
        "bias",
        0,
        thirds(12.0),
        "a type B couple drifted about -12 K over 10 000 h at 1600 K (Glawe and "
        "Szaniszlo, NASA TM X-67813, 1971, abstract: https://ntrs.nasa.gov/api/"
        "citations/19710015775/downloads/19710015775.pdf): the offset of a couple a "
        "year in service; either sign, the source's read low",
        splits=("test",),
    ),
    Entry(
        "crown_thimble_delay",
        "generic",
        "response",
        0,
        thirds(500.0 / math.log(10.0)),
        "a couple in a triple ceramic tube answers with t50 195 s, t90 500 s "
        "(Endress+Hauser TI00251T, Omnigrad S TAF12T, 'Response time', p. 5: https://"
        "www.lenntech.com/Data-sheets/Endress-Hauser-Omnigrad-S-TAF11-TAF12x-TAF16-EN"
        "-L.pdf): at level 3 a first-order response reaching 90 % at the "
        "published t90 (its 50 % then comes at 150 s, against the published "
        "195 s)",
    ),
    Entry(
        "canal_pyrometer_bias",
        "generic",
        "bias",
        3,
        thirds(0.003 * 1100.3 + 1.0),
        "a molten-glass pyrometer's uncertainty, 0.3 % of reading + 1 C below 1500 C "
        "(Advanced Energy IMPAC IS 50-LO/GL, Pyrometer Overview, p. 20: https://www."
        "advancedenergy.com/getmedia/337cf3b5-5065-44c8-8712-094a377863c9/ENG-"
        "Pyrometer-Overview-261-022823.pdf)",
    ),
    Entry(
        "pull_scale_bias",
        "generic",
        "bias",
        8,
        thirds(0.001 * 5.79),
        "a float batch house's dosing precision, under 0.1 % of the scale's nominal "
        "(Drescher, Advanced batch house technology for float glass, Glass Sci. "
        "Technol. 75, 2002, p. 2: https://oa.tib.eu/renate/server/api/core/bitstreams/"
        "c2a8ada1-23af-405e-a2b4-c6b65fc8b2e1/content), on the 5.79 kg/s pull",
    ),
    Entry(
        "fining_transit",
        "generic",
        "delay",
        4,
        thirds(900.0),
        _TRANSIT,
        draw="cold_end_transit",
    ),
    Entry(
        "defects_transit",
        "generic",
        "delay",
        12,
        thirds(900.0),
        f"{_TRANSIT}; the same scanners as the fining share",
        draw="cold_end_transit",
    ),
    Entry(
        "fining_reading_bias",
        "generic",
        "bias",
        4,
        thirds(0.005),
        "unsourced, accepted by the owner (2026-12-07): one reading scatter (0.005 of share) at level 3; the design's "
        "scatter is itself ours (PHYSICS.md, quality reading noise)",
    ),
    Entry(
        "batch_line_bias",
        "generic",
        "bias",
        11,
        thirds(0.5),
        "unsourced, accepted by the owner (2026-12-07): half a metre at level 3; the camera system reports the line "
        "normalised to its range, with no accuracy (REALITY.md [S23])",
    ),
    Entry(
        "fuel_valve_dead_band",
        "generic",
        "dead_band",
        0,
        VALVE_LEVELS,
        f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
    ),
    Entry(
        "boost_meter_bias",
        "generic",
        "bias",
        13,
        thirds(0.005 * 2.4),
        "a transformer-operated active-energy meter of class 0.5S, the widest class of "
        "IEC 62053-22:2020 (0.1S, 0.2S, 0.5S; IEC webstore abstract: https://webstore."
        "iec.ch/en/publication/29987), 0.5 % on the boost's 2.4 MW full scale",
    ),
    Entry(
        "cullet_scale_bias",
        "generic",
        "bias",
        10,
        thirds(0.001 * 0.25),
        "a float batch house's dosing precision, under 0.1 % of the scale's nominal "
        "(Drescher 2002, as ``pull_scale_bias``), on the design's 0.25 cullet share",
    ),
    Entry(
        "tilt_valve_dead_band",
        "generic",
        "dead_band",
        2,
        VALVE_LEVELS,
        "the port valves that set the firing's tilt, at the fuel valve's levels: "
        f"1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
    ),
    Entry(
        "gas_chromatograph_bias",
        "generic",
        "bias",
        15,
        (0.0, 0.0035 * 50.0, 0.005 * 50.0, 0.010 * 50.0),
        "a calorific value device's maximum permissible error, class A 0.50 %, "
        "classes B and C 1.00 % (OIML R 140:2007, Table 2, p. 20: https://www.oiml."
        "org/en/files/pdf_r/r140-e07.pdf), and before 2017 Ofgem's 0.14 MJ/m3 "
        "against its own '0.2MJ/m3 (approx. 0.5%)', about 0.35 % (Ofgem decision "
        "letter on approved CVDDs, 13 April 2017, p. 1: https://www.ofgem.gov.uk/"
        "system/files/docs/2017/04/approvedcvdddecisionletter130417final_0.pdf): "
        "0.35, 0.5 and 1 % of the design gas's 50 MJ/kg",
    ),
    Entry(
        "gas_sample_line_delay",
        "generic",
        "delay",
        15,
        thirds(600.0),
        "sample systems 'often fail to achieve the industry standard of a one-minute "
        "response'; 100 ft of 1/2 in tubing at 5 L/min delays a gas sample 10 min "
        "at 285 psig, 1 min regulated to 15 psig (Nordstrom and Waters, Swagelok, "
        "Understanding and Measuring Time Delay, 2017, pp. 1 and 3: https://"
        "swagelok.com/-/media/distributor-media/c-g/calgary/services/content-"
        "download/understanding-and-measuring-time-delay.ashx): the unregulated "
        "line at level 3, on top of the analyser's own cycle",
    ),
    Entry(
        "crown_reversal_ripple",
        "deviation",
        "shift",
        "reversal_ripple",
        thirds(15.0),
        "amplitude sourced, shape and phase ours (owner, 2026-12-07): PHYSICS.md "
        "deviation 9; a crown cycled through 25 to 30 C "
        "with the flame's periodic changes (Balandis and Nizeviciene, Sci. Sintering "
        "43, 2011, pp. 301-302: https://epubl.ktu.edu/object/elaba:3184407/3184407.pdf), "
        "not named as the reversal; half of 30 C at level 3. "
        "The triangle over a 50 min cycle is ours",
        signed=False,
    ),
)

_CHMELAR = (
    "the refiner bottom's standard deviation, 3.1 before and 1.1 after advanced "
    "control (Chmelar, Bodi and Muysenberg, Glastech. Ber. Glass Sci. Technol. 73, "
    "2000, Fig. 12, p. 283: https://doi.org/10.34657/13113), read as the ceiling of a "
    "couple's local part; couples carry about 1 C of fast noise (Huisman, PhD thesis, "
    "TU Eindhoven, 2005, p. 35: https://doi.org/10.6100/IR586128)"
)
_PACE = (
    "The pace is ours, accepted by the owner (2026-12-08): an excursion every 2 h on average, decaying over 30 min, inside "
    "the sources' bounds, minutes (the couples' noise) to the 2 h of a convection "
    "cycle (Oda and Tajima, Ceramics-Silikaty 67, 2023, Table 3: https://doi.org/"
    "10.13168/cs.2023.0057)"
)
LOCAL = (
    Entry(
        "floor_couple_excursions",
        "deviation",
        "shift",
        "floor_excursion",
        thirds(1.1),
        f"one standard deviation of each floor couple's local departure, 1.1 K at "
        f"level 3: {_CHMELAR}. {_PACE}",
        signed=False,
    ),
    Entry(
        "crown_couple_excursions",
        "deviation",
        "shift",
        "crown_excursion",
        thirds(1.1),
        "ours, accepted by the owner (2026-12-08): the floor's 1.1 K at level 3. "
        "No source gives a crown couple's local "
        "part; under control the crowns swung 5 to 8 K over 2 to 3 h (Chmelar 2000, "
        "Fig. 10, read off the plot), the furnace's own moves, not a couple's spot. "
        f"{_PACE}",
        signed=False,
    ),
)
ENTRIES = ENTRIES + LOCAL

#: Entries the owner accepted with an unsourced magnitude or shape (2026-12-07).
UNSOURCED = ("fining_reading_bias", "batch_line_bias", "crown_reversal_ripple")
#: The couples' excursions: the crown's size and both entries' pace, accepted by the
#: owner (2026-12-08); the floor's size is sourced.
UNSOURCED += ("floor_couple_excursions", "crown_couple_excursions")


ENTRIES = graded(
    ENTRIES,
    ours=("fining_reading_bias", "batch_line_bias", "crown_couple_excursions"),
    weak=("crown_reversal_ripple", "floor_couple_excursions"),
)


ENTRIES = acting_on(
    ENTRIES,
    instrument=(
        "crown_reversal_ripple",
        "floor_couple_excursions",
        "crown_couple_excursions",
    ),
)


def hidden_env():
    return LocalGlassFurnace()
