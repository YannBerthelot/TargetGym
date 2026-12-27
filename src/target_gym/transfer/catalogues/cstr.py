"""cstr's hidden-plant catalogue. Time in minutes, the task's ``delta_t`` unit.

Left out, with the reason: drift (the transmitter's 0.04 C a year, TMT82
p. 16, moves a reading 2e-5 K in a 4 h window); valve lag and rate (valves
answer in 1 to 2 s, McMillan 2012, under the 15 s step; their slow answer to
steps under 1 % is the dead band's); the flows' readings (no meter accuracy
found); ``T_band`` and ``setpoint_ramp`` (the job's definition, which the
score fixes).
"""

from target_gym.pc_gym.cstr.env import CSTRParams
from target_gym.transfer.catalogues import (
    IEC_60751,
    RANGE,
    VALVE_DEAD_BAND,
    VALVE_LEVELS,
    acting_on,
    graded,
    iec_60751,
    thirds,
)
from target_gym.transfer.hidden.cstr import CoolerLoopCSTR
from target_gym.transfer.perturbations import Entry

#: UA's share lost to one TEMA fouling allowance, 1 / (1 + 1 / (U R)), at its
#: largest: U 1500 W/m2K clean water-water shell and tube, R 0.35 m2K/kW for
#: cooling-tower water.
_FOULED = 1.0 / (1.0 + 1.0 / (1500.0 * 0.35e-3))
_UA = CSTRParams().UA

ENTRIES = (
    Entry(
        "reactor_thermometer_bias",
        "generic",
        "bias",
        0,
        iec_60751(58.0),
        f"Pt100 at the 58 C setpoint [S1]; {IEC_60751}",
    ),
    Entry(
        "jacket_thermometer_bias",
        "generic",
        "bias",
        1,
        iec_60751(47.0),
        f"Pt100 at the cooler's 47 C [S1, Tables 3, 4]; {IEC_60751}",
    ),
    Entry(
        "thick_thermowell",
        "generic",
        "response",
        0,
        thirds(32.0 / 60.0),
        "a thick-walled well's 45 s against the shipped thin well's 13 s, 63 % "
        "in flowing water [S10, WIKA WP007, Fig. 2, PDF p. 4]; the extra 32 s "
        "taken as a first-order response in series with the design's",
    ),
    Entry(
        "water_valve_dead_band",
        "generic",
        "dead_band",
        0,
        VALVE_LEVELS,
        f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "feed_valve_dead_band",
        "generic",
        "dead_band",
        1,
        VALVE_LEVELS,
        f"levels 1 % (spec), 5 % (new valves), 8 % (found); {VALVE_DEAD_BAND}",
        splits=("test",),
    ),
    Entry(
        "jacket_fouling",
        "spread",
        "range",
        "UA",
        RANGE,
        "fouling only lowers UA, taken clean at S1's day: down to one TEMA "
        "allowance, cooling-tower water 0.18 to 0.35 m2K/kW (Panchal "
        "and Rabas, Argonne, Table 2, p. 5: https://rosap.ntl.bts.gov/view/dot/"
        "42036/dot_42036_DS1.pdf) on a clean U of 800 to 1500 W/m2K "
        "(https://www.energiazero.org/cartelle/macchine/Typical-Heat-Transfer-"
        "Coefficients-1.pdf, p. 1), 34 % of UA at most",
        bounds=(_UA * (1.0 - _FOULED), _UA),
    ),
    Entry(
        "feed_turndown",
        "spread",
        "range",
        "q_min",
        RANGE,
        "ours.json q_min, 0 to 2.4 L/min: PARSEX's feed range starts at 0 [S1, "
        "Table 1] and no turndown was found; the design's 40 g/s floor is the top",
        bounds=(0.0, 2.4),
    ),
    Entry(
        "cooler_loop_transit",
        "deviation",
        "shift",
        "cooler_delay",
        thirds(2.0),
        "PHYSICS.md D1, the external cooler [S1, p. 3, Fig. 1]; S1 gives no loop "
        "figure, so 2 min, one plant's jacket loop dead time [S6, Lipták, "
        "Control Global, 14 Oct 2006], bounds level 3",
        signed=False,
    ),
)


ENTRIES = graded(ENTRIES, weak=("feed_turndown",))


ENTRIES = acting_on(ENTRIES, actuator=("feed_turndown",))


def hidden_env():
    return CoolerLoopCSTR()
