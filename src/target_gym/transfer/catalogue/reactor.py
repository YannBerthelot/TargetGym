"""reactor's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (a control step is 30 s).

Left out, with the reason: drift (NUREG/CR-5560's ±0.2 C RTD drift band
builds over a cycle, not a day); ``boron_worth`` (ours.json couples it to
``alpha_coolant``, and the core draws entries apart; asked); the rods and the
turbine's rate (stepped and computed commands, no valve); ``restart_steps``
and ``floor_allowed`` (a trip's price and a technical specification's time,
which the score fixes). ``alpha_coolant``'s range, -18 to -9e-5 about -12e-5,
is cut to its symmetric part (asked).
"""

from target_gym.transfer.catalogue import VALVE_DEAD_BAND, VALVE_LEVELS, thirds
from target_gym.transfer.hidden.reactor import BoronMeterReactor
from target_gym.transfer.perturbations import Entry

_STS = (
    "NUREG-1431 Rev. 1 Bases B 3.3.1, pp. B 3.3-51, 52 "
    "(https://www.osti.gov/servlets/purl/87030)"
)
_RTD = (
    "levels 0.07, 0.23 (random sum) and 0.32 C (systematic sum), narrow-range "
    "RTD cross-calibration accuracy (NUREG/CR-5560, Hashemian, AMS, 1990, "
    "section 23.3, p. 148: https://www.osti.gov/servlets/purl/7072109)"
)

ENTRIES = (
    Entry(
        "power_range_calibration",
        "generic",
        "bias",
        0,
        thirds(0.02),
        f"SR 3.3.1.2: the channel is adjusted daily once the calorimetric "
        f"exceeds it by more than 2 % RTP, so it runs up to that far off; {_STS}",
    ),
    Entry(
        "flux_difference_calibration",
        "generic",
        "bias",
        6,
        thirds(0.03),
        f"SR 3.3.1.3: the excore AFD is adjusted every 31 EFPD once it differs "
        f"from the incore's by 3 % or more; {_STS}",
    ),
    Entry("hot_leg_rtd_bias", "generic", "bias", 1, (0.0, 0.07, 0.23, 0.32), _RTD),
    Entry("tavg_rtd_bias", "generic", "bias", 4, (0.0, 0.07, 0.23, 0.32), _RTD),
    Entry(
        "boration_valve_dead_band",
        "generic",
        "dead_band",
        1,
        VALVE_LEVELS,
        f"the boron flow's valve; levels 1, 5, 8 %; {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "mtc_start_of_cycle",
        "spread",
        "shift",
        "alpha_coolant",
        thirds(3.0e-5),
        "ours.json alpha_coolant, -18 to -9e-5 1/K (the physics review's "
        "judgment), cut to ±3e-5 about the design's -12e-5",
    ),
    Entry(
        "mtc_end_of_cycle",
        "spread",
        "shift",
        "alpha_coolant_end",
        thirds(15.0e-5),
        "ours.json alpha_coolant_end, -75 to -45e-5 1/K",
    ),
    Entry(
        "boron_line_delay",
        "spread",
        "shift",
        "boron_delay",
        thirds(10.0),
        "ours.json boron_delay, 10 to 30 steps: 5 to 15 min from the command to "
        "the core (REALITY.md [S2]), the plant's piping",
    ),
    Entry(
        "loading_stop_setpoint",
        "spread",
        "shift",
        "loading_stop",
        thirds(10.0 / 1.8),
        "ours.json loading_stop, 10 to 20 F under the program (C-16; a "
        "training card's 10 F is the design's)",
        signed=False,
    ),
    Entry(
        "boronmeter_scatter",
        "deviation",
        "shift",
        "boron_meter_noise",
        thirds(0.07),
        "PHYSICS.md D7: 'noise of the order of 7%' (Areva US 8,489,338, "
        "Background: https://patents.google.com/patent/US8489338B2/en), taken "
        "of the reading: the patent filters ln C",
        signed=False,
    ),
)


def hidden_env():
    return BoronMeterReactor()
