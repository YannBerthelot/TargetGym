"""hvac's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (a step is 900 s).

Left out, with the reason: drift (the SHT45's under 0.03 C a year); actuator
errors (the supply is a mixing loop's setpoint, settled within the 15 min
step); ``occupants_per_m2`` (the comfort price is derived from it, which the
score fixes); the radiant share (hvac/PHYSICS.md section 7; it needs the
zone's solve split, past this budget). ``cop_carnot_fraction`` (0.50 to 0.57
about 0.52) and ``concrete_conductivity`` (1.5 to 3.5 about 2.0) are cut to
their symmetric parts (asked).
"""

from target_gym.transfer.catalogue import IEC_60751, iec_60751, thirds
from target_gym.transfer.hidden.hvac import CapacityHVAC
from target_gym.transfer.perturbations import Entry

_SHEET = (
    "Dimplex SI 90TU EN 14511 data sheet, p. 1, compressor 1: 45.5 kW B0/W35, "
    "42.5 B0/W45, 37.3 B-5/W45 (https://www.dimplex.co.uk/sites/g/files/"
    "emiian551/files/2024-03/Technical_data_SI90TU_Issue_0.pdf)"
)
_PROBE = f"a Pt100 in a protection pipe [12, p. 12] at about 25 C; {IEC_60751}"

ENTRIES = (
    Entry(
        "room_sensor_bias",
        "generic",
        "bias",
        0,
        (0.0, 0.1, 0.2, 0.3),
        "SHT45 class: ±0.1 C typical, ±0.3 C at most (Sensirion SHT4x data "
        "sheet v7.3, section 2.2, Fig. 13: https://sensirion.com/resource/"
        "datasheet/sht4x); level 2 between",
    ),
    Entry("slab_probe_bias", "generic", "bias", 3, iec_60751(25.0), _PROBE),
    Entry("return_probe_bias", "generic", "bias", 4, iec_60751(25.0), _PROBE),
    Entry(
        "outdoor_sensor_in_sun",
        "generic",
        "bias",
        1,
        thirds(2.5),
        "a screen in strong sun and calm reads up to 2.5 K high (WMO-No. 8 "
        "Vol. I, ch. 2, 2018 prelim., section 2.5.1, p. 28); 'often wrong ... "
        "sun on it' [11, p. 1]; held all day, ours",
        splits=("test",),
        signed=False,
    ),
    Entry(
        "heat_pump_efficiency",
        "spread",
        "shift",
        "cop_carnot_fraction",
        thirds(0.02),
        "ours.json, 0.50 to 0.57 from brine heat-pump data sheets [18], cut to "
        "±0.02 about 0.52",
    ),
    Entry(
        "brine_temperature",
        "spread",
        "shift",
        "T_brine",
        thirds(5.0),
        "ours.json, -5 to 5 C for a ground loop in the heating season",
    ),
    Entry(
        "concrete_heat_capacity",
        "spread",
        "shift",
        "concrete_heat_capacity",
        thirds(200.0),
        "ours.json, 800 to 1200 J/(kg K), ISO 10456 as quoted",
    ),
    Entry(
        "concrete_conductivity",
        "spread",
        "shift",
        "concrete_conductivity",
        thirds(0.5),
        "ours.json, 1.5 to 3.5 W/(m K), ISO 10456 as quoted, cut to ±0.5 about 2.0",
    ),
    Entry(
        "capacity_with_brine",
        "deviation",
        "shift",
        "capacity_brine_slope",
        thirds(5.2 / 45.5 / 5.0),
        f"PHYSICS.md section 7; 5.2 kW over 5 K of brine at W45; {_SHEET}",
        signed=False,
    ),
    Entry(
        "capacity_with_supply",
        "deviation",
        "shift",
        "capacity_supply_slope",
        thirds(3.0 / 45.5 / 10.0),
        f"PHYSICS.md section 7; 3.0 kW over W35 to W45 at B0; {_SHEET}",
        signed=False,
    ),
)


def hidden_env():
    return CapacityHVAC()
