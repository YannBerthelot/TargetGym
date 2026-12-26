"""ph_neutralization's hidden-plant catalogue. Time in seconds, the task's
``delta_t`` unit (5 s steps).

Left out, with the reason: electrode drift within an episode (the one rate
found, 0.002 pH a day under lab conditions, moves a reading 2e-4 pH in a 2 h
window; McMillan, Control Global, 5 Nov 2025); valve lag and rate (valves
answer in 1 to 2 s, McMillan 2012, under the 5 s step; their slow answer to
small steps is the dead band's); every spread (no source gives a family range
for any of the task's numbers: ours.json, owner 2026-11-12); a second buffer
species (D2: no source sizes one); the upsets and the permit (the scenarios'
and the job's).
"""

from target_gym.transfer.catalogues import (
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    acting_on,
    thirds,
)
from target_gym.transfer.hidden.ph_neutralization import CoatedPH
from target_gym.transfer.perturbations import Entry

_MCMILLAN_2024 = (
    "McMillan, pH Measurement Best Practices, 79th ISA Instrumentation and "
    "Automation Symposium, 2024, https://emersonautomationexperts.com/wp-content/"
    "uploads/2024/10/MKOPSC-Symposium-2024-IAS-McMillan-pH-Best-Practices-Paper.pdf"
)
_BIAS = (
    "levels a month's bias from the lab, 'rarely better than' 0.05 pH even with "
    f"weekly checks, and 0.2 pH between three healthy electrodes after a buffer "
    f"calibration ({_MCMILLAN_2024}, p. 6); 0.1 pH, what a buffer calibration 'may "
    "not be able improve the accuracy beyond' (McMillan, Control Global, 5 Feb "
    "2013, https://controlglobal.com/articles/2013/mcmillan-ph-response-accuracy-"
    "reliability)"
)
_DB = f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}"
#: The influent's nominal flow, ``q1`` (mL/s).
_Q1 = 16.6

ENTRIES = (
    Entry("discharge_probe_bias", "generic", "bias", 0, (0.0, 0.05, 0.1, 0.2), _BIAS),
    Entry("stage1_probe_bias", "generic", "bias", 4, (0.0, 0.05, 0.1, 0.2), _BIAS),
    Entry(
        "influent_meter_bias",
        "generic",
        "bias",
        6,
        tuple(_Q1 * x for x in (0.0, 0.0015, 0.002, 0.0025)),
        "percent of the 16.6 mL/s influent: Rosemount 8700M '±0.25% of rate' "
        "standard and ±0.15 % with the high-accuracy option (PDS 00813-0100-4444 "
        "Rev. AO, PDF p. 59, https://www.emerson.com/documents/automation/product-"
        "data-sheet-rosemount-8700m-magnetic-flowmeter-platform-en-176006.pdf); "
        "level 2 between them",
    ),
    Entry(
        "reagent_valve_dead_band",
        "generic",
        "dead_band",
        0,
        VALVE_LEVELS,
        _DB,
        splits=("test",),
    ),
    Entry(
        "trim_valve_dead_band",
        "generic",
        "dead_band",
        1,
        VALVE_LEVELS,
        _DB,
        splits=("test",),
    ),
    Entry(
        "coated_electrodes",
        "deviation",
        "shift",
        "coating_lag",
        thirds(147.0),
        "PHYSICS.md D1: a 1 mm coating 'can increase the T86 response time ... "
        f"from 6 s to 5 min' ({_MCMILLAN_2024}, p. 8); T86 is two time constants "
        "(McMillan, Control Global, 5 Nov 2025, https://www.controlglobal.com/control-"
        "talk-column/article/55328201/mastering-ph-sensor-design-installation-and-"
        "maintenance-for-accurate-measurements), so the coating adds (300 - 6) / 2 "
        "= 147 s of lag at level 3",
        signed=False,
    ),
)


ENTRIES = acting_on(ENTRIES, instrument=("coated_electrodes",))


def hidden_env():
    return CoatedPH()
