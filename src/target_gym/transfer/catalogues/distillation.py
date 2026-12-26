"""distillation's hidden-plant catalogue. Time in minutes, the task's
``delta_t`` unit.

Left out, with the reason: drift (the transmitter's 0.04 C a year, TMT82
p. 16); actuator errors (reflux and boilup are flow controllers' setpoints,
FC 2 and FC 3 [D4, p. 5], whose loops answer in seconds, McMillan 2012, under
the 1 min step); the feed meter (no accuracy found, PHYSICS.md Readings);
parameter spreads (ours.json gives none, and no cited spread was found for
Column A's numbers).
"""

from target_gym.transfer.catalogues import IEC_60751, acting_on, iec_60751, thirds
from target_gym.transfer.hidden.distillation import PressureColumn
from target_gym.transfer.perturbations import Entry

_GC = (
    "a calibration off by up to the GC8000's accuracy, ±2 % of its 0.04 full "
    "scale at 2 sigma (PHYSICS.md, Readings: https://www.yokogawa.com/be-nl/"
    "solutions/products-and-services/measurement/analyzers/gas-analyzers/"
    "process-gas-chromatographs/process-gas-chromatograph-gc8000/)"
)
_LATE = (
    "the analyser's total delay runs 3 to 30 min [D5, US 5,464,504]; the "
    "design's 5 min cycle and 5 min dead time leave up to 20 min more"
)

ENTRIES = (
    Entry(
        "tray_thermometer_bias",
        "generic",
        "bias",
        6,
        iec_60751(78.0),
        f"Pt100 at stage 15's 78 C (351.4 K at the reset); {IEC_60751}",
    ),
    Entry("top_analyser_bias", "generic", "bias", 0, thirds(8e-4), _GC),
    Entry("bottom_analyser_bias", "generic", "bias", 1, thirds(8e-4), _GC),
    Entry(
        "top_analyser_late",
        "generic",
        "delay",
        0,
        thirds(20.0),
        _LATE,
        splits=("test",),
    ),
    Entry(
        "bottom_analyser_late",
        "generic",
        "delay",
        1,
        thirds(20.0),
        _LATE,
        splits=("test",),
    ),
    Entry(
        "column_pressure",
        "deviation",
        "shift",
        "pressure_offset",
        thirds(8.0 / 114.7),
        "PHYSICS.md D1; pressure 'significantly affects' tray temperature [D3, "
        "Riggs]; a column floating 100 to 92 psig, summer to winter (Rossiter, "
        "Chemical Processing, 11 Dec 2018: https://chemicalprocessing.com/"
        "articles/2018/tis-the-season-to-save-energy), 8 psi on 114.7 psia; the "
        "tray moves as Linsley's de-ethanizer (OGJ, 24 Mar 1997: https://www."
        "ogj.com/home/article/17241555/technology-new-simpler-equations-"
        "calculate-pressure-compensated-temperatures)",
    ),
)


ENTRIES = acting_on(ENTRIES, instrument=("column_pressure",))


def hidden_env():
    return PressureColumn()
