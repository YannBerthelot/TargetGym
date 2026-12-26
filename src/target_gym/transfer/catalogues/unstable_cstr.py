"""unstable_cstr's hidden-plant catalogue. Time in seconds, the task's
``delta_t`` unit (1 s steps).

Left out, with the reason: the thermocouple's drift (no in-service rate found);
extra reading noise (no figure beyond the design's 0.5 K); the six literature
kinetic sets of [L2, Table 4] as a spread (their propagation constant at 513 K
spans fifty times, and the thesis gives their units three ways, so they need
the original papers first); the initiator's efficiency and the mixture's heat
capacity (ours, no family range: ours.json); the events and the 1 K band (the
scenarios' and the job's); the operating pressure (the grades of the Repsol
Sines autoclave run at 1250 to 1950 barg [L2, Table 1, PDF p. 37], but an
operator sets and reads a grade's pressure, so it is no hidden error: earlier
records drew it as a spread, removed in transfer v2, audit s2r-20).
"""

from target_gym.transfer.catalogues import acting_on, thirds
from target_gym.transfer.hidden.unstable_cstr import MixedZoneCSTR
from target_gym.transfer.perturbations import Entry

_EH = "https://bdih-download.endress.com/"
_THERMOCOUPLE = (
    "the zone at 240 C, the larger of each class's two terms: ASTM E230 special "
    "limits '±1.1 or ±0.4%' (Endress+Hauser TI00111R, PDF p. 9, "
    f"{_EH}files/DLA/005056A500261EDFBFB741D8560379DB/TI00111REN_1725-00.pdf), "
    "IEC 60584 class 1 '±1.5 °C (-40 to 375 °C)' and class 2 '±2.5 °C (-40 to "
    "333 °C)' (Endress+Hauser TI00251T, PDF p. 8, "
    f"{_EH}file/27de9692e42dffca83d7947e32ca98af/TI00251TEN_1625-00.pdf)"
)

_CALIANI = (
    "Caliani et al. fit Chan et al.'s mixing model to the Politeno autoclave "
    "[L1, p. 5, https://skoge.folk.ntnu.no/prost/proceedings/icheap8-pres07/"
    "icheap8webpapers/191%20Caliani.pdf]"
)

ENTRIES = (
    Entry(
        "zone_thermocouple_bias",
        "generic",
        "bias",
        0,
        (0.0, 1.1, 1.5, 2.5),
        _THERMOCOUPLE,
    ),
    Entry(
        "slow_zone_probe",
        "generic",
        "response",
        0,
        thirds(5.7),
        "a known high-pressure polyethylene probe's time constant 'reached after "
        "7.7 seconds' (BASF, US 6,543,934 B1, FIG. 2 and 5, for plants at 500 to "
        "5000 bar: https://patents.google.com/patent/US6543934B1/en) against the "
        "design's 2 s lag; the extra 5.7 s taken as a first-order response in "
        "series with it",
        splits=("test",),
    ),
    Entry(
        "initiator_pump_calibration",
        "generic",
        "scale",
        "I_f_max",
        (0.0, 0.01, 0.02, 0.03),
        "the pump delivers its command times 1 + v: API 675's steady-state "
        "accuracy ±1 % at level 1 and linearity ±3 % of rated capacity at level "
        "3, as Wanner's metering glossary states them (pp. 4-5, https://"
        "wannerpumps.com/wp-content/uploads/partner-portal/us-documents/"
        "technical-misc/hcms-glossary-03-10.pdf)",
    ),
    Entry(
        "plug_flow_tail",
        "deviation",
        "shift",
        "tail_share",
        thirds(0.30),
        f"PHYSICS.md D1: {_CALIANI}, the mixed segment 'of 0.70 for all "
        "sections', so up to 0.30 of the vessel in plug flow",
        signed=False,
    ),
    Entry(
        "zone_recycle",
        "deviation",
        "shift",
        "recycle",
        thirds(0.30),
        f"PHYSICS.md D1: {_CALIANI}, recycle ratios '0.15, 0.30, 0.15, 0.15 "
        "and 0.05', 0.15 and 0.30 in the sections held at 513 K; level 3 the "
        "largest",
        signed=False,
    ),
)


ENTRIES = acting_on(ENTRIES, actuator=("initiator_pump_calibration",))


def hidden_env():
    return MixedZoneCSTR()
