"""reactor's hidden-plant catalogue. Time in seconds, the task's ``delta_t``
unit (a control step is 30 s).

Left out, with the reason: drift (NUREG/CR-5560's ±0.2 C RTD drift band
builds over a cycle, not a day); the rods and the turbine's rate (stepped and
computed commands, no valve); ``restart_steps`` and ``floor_allowed`` (a
trip's price and a technical specification's time, which the score fixes);
the flux difference's calibration bias (SR 3.3.1.3 lets the excore AFD run up
to 3 % off the incore between calibrations, but the score charges the band and
its penalty clock on the true flux difference, where a real unit charges them
on the indicated reading, and observation 15 reads the true state).
``boron_delay`` is an int the core writes as a float: the reset casts it to
int32, its only reader.
"""

from target_gym.transfer.catalogues import (
    RANGE,
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    acting_on,
    graded,
    thirds,
)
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
    Entry("hot_leg_rtd_bias", "generic", "bias", 1, (0.0, 0.07, 0.23, 0.32), _RTD),
    Entry("tavg_rtd_bias", "generic", "bias", 4, (0.0, 0.07, 0.23, 0.32), _RTD),
    Entry(
        "boration_valve_dead_band",
        "generic",
        "split_dead_band",
        1,
        VALVE_LEVELS,
        "the makeup line's two valves, makeup water below zero and boric acid "
        "above, each with this band of its own stroke and closed at a zero "
        f"command; levels 1, 5, 8 %; {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "mtc_start_of_cycle",
        "spread",
        "range",
        "alpha_coolant",
        RANGE,
        "ours.json alpha_coolant, -18 to -9e-5 1/K (the physics review's "
        "judgment), coupled with boron_worth: the most negative with the largest",
        bounds=(-18.0e-5, -9.0e-5),
        draw="core_boron",
    ),
    Entry(
        "boron_worth_start_of_cycle",
        "spread",
        "range",
        "boron_worth",
        RANGE,
        "ours.json boron_worth, -10.9 to -6.7e-5 1/ppm (BEAVRS hot zero power; "
        "NRC summaries at power), on alpha_coolant's draw",
        bounds=(-10.9e-5, -6.7e-5),
        draw="core_boron",
    ),
    Entry(
        "mtc_end_of_cycle",
        "spread",
        "range",
        "alpha_coolant_end",
        RANGE,
        "ours.json alpha_coolant_end, -75 to -45e-5 1/K",
        bounds=(-75.0e-5, -45.0e-5),
    ),
    Entry(
        "boron_line_delay",
        "spread",
        "range",
        "boron_delay",
        RANGE,
        "ours.json boron_delay, 10 to 30 steps: 5 to 15 min from the command to "
        "the core (REALITY.md [S2]), the plant's piping",
        bounds=(10.0, 30.0),
    ),
    Entry(
        "loading_stop_setpoint",
        "spread",
        "range",
        "loading_stop",
        RANGE,
        "ours.json loading_stop, 10 to 20 F under the program (C-16; a "
        "training card's 10 F is the design's)",
        bounds=(10.0 / 1.8, 20.0 / 1.8),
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


ENTRIES = graded(ENTRIES, ours=("mtc_start_of_cycle", "mtc_end_of_cycle"))


ENTRIES = acting_on(ENTRIES, instrument=("boronmeter_scatter",))


def hidden_env():
    return BoronMeterReactor()
