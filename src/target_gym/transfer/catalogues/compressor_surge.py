"""compressor_surge's hidden-plant catalogue. Time in seconds, the task's
``delta_t`` unit (0.1 s steps).

Left out, with the reason: the flow transmitter's extra delay (C10's 200 ms at
most against the design's 150 ms lag adds 50 ms, under half a step, which a
plant's delay rounds to nothing); extra reading noise (no figure beyond the
design's own); the drive's speed reading (no accuracy found); the speed
setpoint's resolution (none found); ``demand_range`` and ``demand_ramp_s`` (the
scenarios'); the score's prices and the control line (the job's definition).
"""

from target_gym.transfer.catalogues import RANGE, acting_on, thirds
from target_gym.transfer.hidden.compressor_surge import DischargePlenumCompressor
from target_gym.transfer.perturbations import Entry

#: The header-pressure transmitter's calibrated span, 0 to 50 kPa (PHYSICS.md,
#: precision_floor: ours), in the reading's kPa.
_SPAN_KPA = 50.0
_ROSEMOUNT_3051 = (
    "Rosemount 3051 PDS 00813-0100-4001 Rev. WI: 3051C reference accuracy "
    "'± 0.04% of span' (PDF p. 76), total performance 0.14 % of span and stability "
    "'±0.2% of URL for 10 years' (p. 78), https://www.emerson.com/documents/"
    "automation/product-data-sheet-rosemount-3051-pressure-transmitter-en-73134.pdf"
)
#: The suction flow at the established point, the reading's mean over 64
#: resets of the scored configuration (kg/s).
_FLOW = 12.26

ENTRIES = (
    Entry(
        "header_pressure_bias",
        "generic",
        "bias",
        0,
        tuple(_SPAN_KPA * x for x in (0.0, 0.0004, 0.0014, 0.002)),
        "levels the 3051C's reference accuracy (0.04 %), total performance "
        "(0.14 %) and 10-year stability (0.2 %, of the upper range limit, taken "
        f"on the span) on the 0 to 50 kPa span; {_ROSEMOUNT_3051}",
    ),
    Entry(
        "header_pressure_delay",
        "generic",
        "response",
        0,
        thirds(0.1),
        "C10, pp. 29-30: 300 to 400 ms acceptable on pressure, against the "
        "design's 0.3 s lag; the extra 100 ms taken as a first-order response "
        "in series with it",
    ),
    Entry(
        "suction_flow_bias",
        "generic",
        "bias",
        1,
        tuple(_FLOW * x for x in (0.0, 0.01, 0.0175, 0.02)),
        "percent of the 12.26 kg/s established flow: a newly calibrated orifice "
        "'1% or so' (Liptak, Control Global, 12 Apr 2021, https://www."
        "controlglobal.com/articles/2021/orifice-flowmeter-inaccuracies), a "
        "compact conditioning orifice '±1.75% of flow rate' and option P ±2.00 % "
        "(Rosemount 3051 PDS, PDF p. 77, as above)",
    ),
    Entry(
        "recycle_valve_dead_band",
        "generic",
        "dead_band",
        1,
        (0.0, 0.002, 0.02, 0.10),
        "anti-surge valves: dead band and resolution 'must be minimized to less "
        "than 0.2%', and on-off valves posing as throttling valves show '2 to 10% "
        "deadband and resolution' (McMillan, Compressor Surge Modeling and "
        "Control, AIChE Spring Meeting 2019, PDF p. 5, https://www."
        "emersonautomationexperts.com/wp-content/uploads/2019/04/2019-AIChE-"
        "Spring-Mtg-Compressor-Surge-Modeling-and-Control.pdf)",
        splits=("test",),
    ),
    Entry(
        "slow_recycle_valve",
        "spread",
        "range",
        "valve_lag",
        RANGE,
        "ours.json valve_lag: the dead time before the valve moves, inside C7's "
        "150 to 300 ms; the design's 0.15 s is the lower end",
        bounds=(0.15, 0.3),
    ),
    Entry(
        "surge_line_spread",
        "spread",
        "range",
        "line_shift_max",
        RANGE,
        "C14: the true surge line 2.6 to 7 % off the map at low suction pressure "
        "(PHYSICS.md, line_shift_max); the design draws within 5 %",
        bounds=(0.026, 0.07),
    ),
    Entry(
        "plenum_discharge_temperature",
        "deviation",
        "shift",
        "plenum_heating",
        thirds(1.0),
        "PHYSICS.md D3: the plenum's gas is at least isentropically warmer than "
        "suction, 23.7 K on the rated peak; level 3 carries the whole isentropic "
        "rise, a lower bound on a real compressor's",
        signed=False,
    ),
)


ENTRIES = acting_on(ENTRIES, actuator=("slow_recycle_valve",))


def hidden_env():
    return DischargePlenumCompressor()
